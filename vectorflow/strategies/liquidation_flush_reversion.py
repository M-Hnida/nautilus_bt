#!/usr/bin/env python3
"""Intraday liquidation-flush mean reversion (PRE-REGISTERED FALSIFICATION).

FROZEN SPEC (written before running; do not change after results are known)
---------------------------------------------------------------------------
Universe:
    BTCUSDT and ETHUSDT only, hourly bars from
    ``data/{sym}_1h_futures_with_funding.csv``.
Mechanism:
    Forced sellers (liquidation cascades, stop runs) create transient
    liquidity vacuums; the bounce after the vacuum accrues to whoever
    provides liquidity into it. Long-only, short holding period. Trades a
    different clock (hours) and return source (forced-selling
    microstructure) than the incumbent daily book.
Flush definition (all three must hold on signal bar t):
    (a) Adverse down-move: close[t]/close[t-6] - 1 <= -DOWNMOVE_THRESH.
    (b) Volume exhaustion: volume[t] >= M * median(volume[t-47..t]).
    (c) Deceleration: bar_range[t] <= 0.9 * max(bar_range[t-6..t-1]) with
        close[t] < open[t] (still falling, but the cascade is contracting,
        not accelerating). bar_range = (high-low)/open.
Entry:
    Long at the NEXT hour's open (t+1). The signal series is explicitly
    ``.shift(1)`` before execution -- any fill without that lag is
    lookahead bias, not edge.
Exit (whichever comes first):
    (a) Fixed 16-hour hold, or
    (b) intraday time-stop: if after 8 held bars the position has never
        printed a profit vs its entry (dead bounce), exit at that bar's
        close.
Sizing:
    Two sleeves (one per symbol), each seeded with half the equity. Each
    sleeve trades 50% of its own equity per signal (25% of total each,
    50% max gross). One open position per sleeve at a time.
Costs:
    PROPR_TAKER_FEE = 0.00075 (7.5bp, the real venue fee) + 1bp slippage,
    charged on entry AND exit notional.
Funding:
    8h funding convention per ``funding_ledger`` (longs pay positive
    funding). The CSV forward-fills the 8h rate onto each hour, so funding
    is charged ONLY on bars at 00:00/08:00/16:00 UTC:
    pnl_frac = -position_frac * funding_rate.
Pre-declared grid (4 configs; select on IS only):
    volume multiple M in {2.0, 3.0} x down-move threshold in
    {1.5%, 2.5%}. Selection metric: highest IS net Sharpe. Trial count = 4.
    No parameter tuning on OOS. One OOS touch, reported once.

This module deliberately does NOT reuse ``simulate_bracket_execution``
(which assumes daily rebalance at the 00:00 UTC open). It runs a small
explicit hourly event loop and emits an HOURLY equity series.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

PROPR_TAKER_FEE: float = 0.00075  # 7.5bp real venue fee
SLIPPAGE: float = 0.0001          # 1bp per side
LOOKBACK_BARS: int = 6            # down-move / deceleration window
VOL_MEDIAN_WINDOW: int = 48       # rolling median volume window
DECEL_RATIO: float = 0.9          # contraction vs peak flush bar
HOLD_BARS: int = 16               # fixed max hold
TIME_STOP_BARS: int = 8           # dead-bounce time-stop
SLEEVE_NOTIONAL: float = 0.50     # fraction of sleeve equity per trade
FUNDING_HOURS = (0, 8, 16)        # 8h funding marks (UTC)


@dataclass(frozen=True)
class FlushConfig:
    volume_mult: float
    downmove_thresh: float


GRID: Tuple[FlushConfig, ...] = (
    FlushConfig(2.0, 0.015),
    FlushConfig(2.0, 0.025),
    FlushConfig(3.0, 0.015),
    FlushConfig(3.0, 0.025),
)


def compute_flush_signal(
    df: pd.DataFrame, cfg: FlushConfig
) -> pd.Series:
    """Boolean flush signal on the SIGNAL bar (filled at next open)."""
    close = df["close"].astype(float)
    open_ = df["open"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    volume = df["volume"].astype(float)

    down_move = close / close.shift(LOOKBACK_BARS) - 1.0
    cond_down = down_move <= -cfg.downmove_thresh

    med_vol = volume.rolling(VOL_MEDIAN_WINDOW, min_periods=VOL_MEDIAN_WINDOW).median()
    cond_vol = volume >= cfg.volume_mult * med_vol

    bar_range = (high - low) / open_
    peak_range = bar_range.shift(1).rolling(LOOKBACK_BARS, min_periods=LOOKBACK_BARS).max()
    cond_decel = (bar_range <= DECEL_RATIO * peak_range) & (close < open_)

    return (cond_down & cond_vol & cond_decel).fillna(False)


def run_sleeve(
    df: pd.DataFrame, signal: pd.Series
) -> Tuple[pd.Series, List[Tuple[pd.Timestamp, pd.Timestamp, float]]]:
    """Explicit hourly event loop for one symbol sleeve.

    Returns (hourly sleeve equity, fraction of sleeve, starting at 1.0)
    and the list of (entry_time, exit_time, notional_return) trades.
    Execution uses signal.shift(1): a signal on bar t fills at open[t+1].
    """
    # CAUSAL EXECUTION: shift the signal by one bar -- entry computed from
    # bar t information transacts at bar t+1's open. No same-bar fills.
    entry_flag = signal.shift(1).fillna(False).to_numpy(dtype=bool)

    open_ = df["open"].to_numpy(dtype=float)
    close = df["close"].to_numpy(dtype=float)
    funding = df["funding"].to_numpy(dtype=float)
    hours = pd.DatetimeIndex(pd.to_datetime(df.index, utc=True)).hour.to_numpy()

    n = len(df)
    equity = np.ones(n, dtype=np.float64)
    eq = 1.0
    pos_notional = 0.0   # fraction of sleeve equity held long
    entry_px = 0.0
    bars_held = 0
    ever_profitable = False
    trades: List[Tuple[pd.Timestamp, pd.Timestamp, float]] = []
    entry_time: pd.Timestamp | None = None
    idx = df.index

    for t in range(n):
        if pos_notional > 0.0:
            # Mark to close of the current bar, accrue funding at 8h marks.
            px_ret = close[t] / close[t - 1] - 1.0 if t > 0 else 0.0
            eq *= 1.0 + pos_notional * px_ret
            if hours[t] in FUNDING_HOURS:
                # funding_ledger convention: longs pay positive funding.
                eq *= 1.0 - pos_notional * funding[t]
            bars_held += 1
            if close[t] > entry_px:
                ever_profitable = True
            exit_now = bars_held >= HOLD_BARS or (
                bars_held >= TIME_STOP_BARS and not ever_profitable
            )
            if exit_now:
                # Exit at this bar's close; pay exit costs on notional.
                eq *= 1.0 - pos_notional * (PROPR_TAKER_FEE + SLIPPAGE)
                ret = close[t] / entry_px - 1.0
                trades.append((entry_time, idx[t], float(ret)))
                pos_notional, bars_held = 0.0, 0
                ever_profitable = False
        elif entry_flag[t]:
            # Enter at this bar's OPEN (signal came from bar t-1).
            # Constant 50% sleeve fraction (rebalanced hourly by construction).
            pos_notional = SLEEVE_NOTIONAL
            entry_px = open_[t]
            entry_time = idx[t]
            bars_held = 0
            ever_profitable = close[t] > entry_px
            # Entry costs on traded notional.
            eq *= 1.0 - pos_notional * (PROPR_TAKER_FEE + SLIPPAGE)
            # Same-bar open->close move accrues from entry.
            eq *= 1.0 + pos_notional * (close[t] / open_[t] - 1.0)
            bars_held = 1
            if hours[t] in FUNDING_HOURS:
                eq *= 1.0 - pos_notional * funding[t]
            if bars_held >= HOLD_BARS:  # degenerate guard; HOLD_BARS >> 1
                eq *= 1.0 - pos_notional * (PROPR_TAKER_FEE + SLIPPAGE)
                trades.append((entry_time, idx[t], float(close[t] / entry_px - 1.0)))
                pos_notional, bars_held = 0.0, 0
        equity[t] = eq
    return pd.Series(equity, index=df.index, name="sleeve_equity"), trades


def run_book(
    data: Dict[str, pd.DataFrame], cfg: FlushConfig
) -> Tuple[pd.Series, Dict[str, List[Tuple[pd.Timestamp, pd.Timestamp, float]]]]:
    """Run both sleeves; total equity = mean of sleeve equities (each seeded 1/2)."""
    sleeves = {}
    all_trades = {}
    for sym, df in data.items():
        sig = compute_flush_signal(df, cfg)
        eq, trades = run_sleeve(df, sig)
        sleeves[sym] = eq
        all_trades[sym] = trades
    panel = pd.DataFrame(sleeves).dropna()
    total = panel.mean(axis=1)
    total.name = "equity_frac"
    return total, all_trades
