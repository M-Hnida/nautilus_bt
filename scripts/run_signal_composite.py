#!/usr/bin/env python3
"""
Signal Research: Orthogonal Sleeves vs the Daily Multi-Factor Book
===================================================================
Goal: lift the composite Sharpe of the trading book toward the ~2.5 that a
30% CAGR needs at prop-barrier-compatible volatility (CAGR ~ S*sigma -
sigma^2/2 -> S ~ 2.5 at sigma ~ 12.3%), by adding ORTHOGONAL return streams
(STRATEGY breadth). Asset breadth was already tested and REJECTED
(scripts/research/run_propr_breadth.py: 26 assets lowered Sharpe 1.831 -> 1.623 and
worsened the worst unit day). Strategy breadth is a different mechanism:
sleeves built on different return drivers (carry, reversal, forced-flow
mean reversion) can decorrelate even on the same 10 assets.

Streams (all causal .shift(1), 5 bp friction per traded notional, same
10-liquid-perp universe on one venue -- realistic crypto execution):

  book        the production daily multi-factor book at unit gear
              (vectorflow/validation/intraday_brackets.py engine; executed
              reference Sharpe 1.831)
  carry{1,3}  cross-sectional funding-carry sleeve: long the most NEGATIVE
              funding perps (shorts pay longs), short the most POSITIVE,
              dollar-neutral gross 1.0, inverse-vol weights within legs,
              funding cash flows CREDITED at TRUE scale (see FUNDING
              ACCOUNTING below; long pays f, short receives f).
              Signal = 1-day or 3-day mean funding. Based on the book's
              strongest measured factor (inverted funding IC +0.0297,
              t = 2.98).
  rev{1,2,3}  short-term reversal sleeve: long the k-day losers, short the
              k-day winners, dollar-neutral gross 1.0. Published evidence:
              daily reversal is among the strongest crypto cross-sectional
              effects (Finance Research Letters 2021; Dobrynskaya), and the
              book's own 5d/15d momentum IC is negative (-0.0087).
  flush_long  liquidation-flush mean-reversion engine on BTC + ETH hourly
              bars (gates inlined below -- the strategy module was deleted
              by the 2026-09-09 Sharpe audit; defaults unchanged), executed
              CAUSALLY: gates evaluated on close[t], fills at
              open[t+1], close-based SL/TP/MA/timeout exits filled at the
              next open. The strategy's own create_portfolio filled same-bar,
              which this repo's audit standard (AGENTS.MD Rule 3) forbids.
  flush_both  same engine allowing short entries on pump flushes (long
              gates take priority; one net position at a time).
  carry3_r{5,10}
              ITERATION 2 (added after iteration 1): the 3-day carry signal
              with legs rebalanced only every 5th / 10th day. Iteration 1
              showed the daily-rebalanced carry sleeve pays ~9%/yr in
              friction against a ~5%/yr true funding spread --
              friction-dominated, not edge-free. These variants test
              whether stickier legs rescue the family.
  mom{1,2,3}  ITERATION 2: sign-flipped reversal (long winners / short
              losers). Iteration 1's reversal sleeves were strongly negative
              (Sharpe -1.3 .. -2.1), i.e. this universe showed short-term
              CONTINUATION at 1-3 day horizons; friction is direction-
              independent, so these measure the other side net of the same
              costs.

FUNDING ACCOUNTING (bug fix vs iteration 1):
  The CSV `funding` column stores the RAW 8-HOUR funding rate forward-filled
  onto every hourly row (vectorflow/core/binance_client.py::build_hourly_frame
  reindexes the 3-per-day funding events with method="ffill"; verified in the
  raw CSV: the value is constant within each 8h window and changes exactly at
  00/08/16 UTC). A daily .sum() over 24 hourly rows therefore multiplies the
  true daily funding by ~8x. Iteration 1 credited carry P&L with that
  inflated series -- its carry Sharpe 1.84 and book+carry3 composite 2.716
  were artifacts (the old plots/signal_composite_log.txt is superseded).
  This run divides daily funding by FUNDING_FFILL_FACTOR = 8 to restore the
  real cash flow. The carry SIGNAL is unchanged (rank-based,
  scale-invariant); only P&L crediting changes. The book is unaffected (its
  factors z-score funding cross-sectionally and its simulation engine
  credits no funding cash flows).

PRE-REGISTERED PROTOCOL (fixed before running):
* Sleeve eligibility for composites: standalone Sharpe >= 0.5 AND
  |corr(sleeve, book)| <= 0.5.
* family winner = best variant per family (carry / rev / mom / flush) by
  standalone Sharpe (full-sample, IN-SAMPLE selection, labeled as such).
* Candidate composites (inverse-vol weighted): book; book + each eligible
  best-family sleeve; book + each pair of eligible family sleeves; book +
  all eligible family sleeves. Ranked by composite Sharpe; the best is the
  recommendation.
* Success: composite Sharpe >= 2.2. Stretch: >= 2.5.
* Every result is printed regardless of outcome (Rule 2, AGENTS.MD).

Run: python scripts/run_signal_composite.py
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vectorflow.core.config_manager import load_strategy_config
from vectorflow.core.data_loader import load_universe as _load_universe
from vectorflow.core.paths import get_plot_path
from vectorflow.strategies.daily_multi_factor import extract_resampled_series
from vectorflow.validation.intraday_brackets import (
    ANNUAL_DAYS,
    build_hourly_ohlc,
    build_signal_weights,
    simulate_bracket_execution,
)

# =====================================================================
# Constants (identical to scripts/run_propr_cppi.py)
# =====================================================================
DEFAULT_SYMBOLS: List[str] = [
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "DOGEUSDT", "AVAXUSDT",
    "NEARUSDT", "LINKUSDT", "BNBUSDT", "ADAUSDT", "APTUSDT",
]
FLUSH_SYMBOLS: List[str] = ["BTCUSDT", "ETHUSDT"]

TAKER_FEE: float = 0.00055
SLIPPAGE: float = 0.0001
COST_RATE: float = TAKER_FEE + SLIPPAGE

VOL_WINDOW: int = 20          # matches the book's volatility_window
N_LEGS: int = 3               # long 3 / short 3 of the 10-asset cross-section
REVERSAL_HORIZONS: List[int] = [1, 2, 3]
CARRY_WINDOWS: List[int] = [1, 3]
CARRY_REBALANCE_DAYS: List[int] = [5, 10]  # iteration 2: sticky-leg carry
FUNDING_FFILL_FACTOR: float = 8.0  # hourly CSV repeats the raw 8h rate 8x/day

TARGET_CAGR: float = 0.30
SUCCESS_SHARPE: float = 2.2
STRETCH_SHARPE: float = 2.5
MIN_SLEEVE_SHARPE: float = 0.5
MAX_SLEEVE_CORR: float = 0.5

WIDTH: int = 100


def rule(char: str = "=") -> None:
    print(char * WIDTH)


def section(title: str) -> None:
    print()
    rule()
    print(f"  {title}")
    rule()


def load_universe(symbols: List[str] = DEFAULT_SYMBOLS) -> Dict[str, pd.DataFrame]:
    """Thin wrapper over the shared loader (see vectorflow.core.data_loader)."""
    return _load_universe(symbols)


# =====================================================================
# Sleeve construction
# =====================================================================
def leg_weights(signal: pd.DataFrame, vol: pd.DataFrame, n_legs: int) -> pd.DataFrame:
    """
    Dollar-neutral weights from a cross-sectional ranking of `signal`.

    Long the `n_legs` LOWEST signal values, short the `n_legs` HIGHEST
    (both sleeves want the low tail: carry = most negative funding,
    reversal = biggest losers). Inverse-vol weights within each leg; each
    leg carries 0.5 notional (gross 1.0). Assets with missing vol are
    excluded from the legs that day.
    """
    ranks = signal.rank(axis=1, ascending=True)
    n = signal.shape[1]
    long_mask = ranks <= n_legs
    short_mask = ranks > (n - n_legs)
    inv_vol = (1.0 / vol).where(vol > 0.0).fillna(0.0)

    long_w = long_mask.astype(float) * inv_vol
    short_w = short_mask.astype(float) * inv_vol
    long_sum = long_w.sum(axis=1)
    short_sum = short_w.sum(axis=1)
    long_w = long_w.div(long_sum.where(long_sum > 0.0), axis=0).fillna(0.0) * 0.5
    short_w = short_w.div(short_sum.where(short_sum > 0.0), axis=0).fillna(0.0) * -0.5
    return long_w + short_w


def rebalance(weights: pd.DataFrame, every: int) -> pd.DataFrame:
    """
    Hold weights fixed between every-Nth-day rebalance dates.

    Causal: the sampled weights still only execute from the next day via
    sleeve_returns' `.shift(1)`.
    """
    if every <= 1:
        return weights
    take = pd.Series(np.arange(len(weights)) % every == 0, index=weights.index)
    return weights.where(take).ffill().fillna(0.0)


def sleeve_returns(
    weights: pd.DataFrame,
    rets: pd.DataFrame,
    fundings: Optional[pd.DataFrame],
) -> Tuple[pd.Series, float]:
    """
    Causal daily return stream of a dollar-neutral sleeve.

    Weights decided at the day d-1 close (`.shift(1)`) are applied to day d
    price returns; funding accrued on day d is credited (longs pay f,
    shorts receive f); friction is charged on the full daily weight change.
    Returns `(daily_returns, mean_daily_turnover)`.
    """
    executed = weights.shift(1).fillna(0.0)
    price_pnl = (executed * rets).sum(axis=1)
    if fundings is not None:
        carry_pnl = -(executed * fundings).sum(axis=1)
    else:
        carry_pnl = pd.Series(0.0, index=executed.index)
    turnover = executed.diff().abs().sum(axis=1)
    turnover.iloc[0] = executed.iloc[0].abs().sum()
    friction = turnover * COST_RATE
    stream = price_pnl + carry_pnl - friction
    return stream, float(turnover.mean())


# =====================================================================
# Liquidation-flush engine with causal (next-open) execution
# =====================================================================
# Gate primitives inlined verbatim from the deleted strategy module
# vectorflow/strategies/liquidation_flush.py (audit Sharpe 0.37 < 0.8
# deletion rule, scripts/research/run_strategy_sharpe_audit.py, 2026-09-09).
@dataclass
class LiquidationFlushParameters:
    """Gate configuration for the liquidation-flush mean-reversion engine."""
    flush_lookback_hours: int = 16
    flush_percent: float = 0.05
    volume_lookback_hours: int = 480
    volume_spike_mult: float = 2.5
    accel_mult: float = 1.5
    deceleration_bounce_percent: float = 0.015
    target_ma_hours: int = 24
    stop_loss_percent: float = 0.035
    take_profit_percent: float = 0.045
    holding_hours: int = 16
    cooldown_hours: int = 8
    use_accel_filter: bool = True
    use_volume_filter: bool = True
    use_reversal_filter: bool = True


def compute_flush_gates(
    dataframe: pd.DataFrame,
    parameters: LiquidationFlushParameters,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Raw (pre-lifecycle) entry gates and the mean-reversion target MA.

    Returns `(raw_long_signals, raw_short_signals, target_ma)` as numpy arrays
    aligned with `dataframe.index`.
    """
    if "close" not in dataframe.columns:
        raise ValueError("DataFrame must contain a 'close' column.")

    close_series = dataframe["close"]
    open_series = dataframe["open"] if "open" in dataframe.columns else close_series
    low_series = dataframe["low"] if "low" in dataframe.columns else close_series
    high_series = dataframe["high"] if "high" in dataframe.columns else close_series

    # 1. Price flush (fast move over lookback)
    rolling_flush_return = close_series.pct_change(parameters.flush_lookback_hours)
    secondary_return = close_series.pct_change(max(parameters.flush_lookback_hours, 24))

    # 2. Capitulation proxy: volume spike well above average = forced selling,
    #    not organic drift. Skipped when no volume column is available.
    if "volume" in dataframe.columns:
        avg_volume = (
            dataframe["volume"]
            .rolling(parameters.volume_lookback_hours, min_periods=parameters.volume_lookback_hours)
            .mean()
            .shift(1)
        )
        volume_spike = dataframe["volume"] >= parameters.volume_spike_mult * avg_volume
        volume_spike = volume_spike.fillna(False)
    else:
        volume_spike = pd.Series(True, index=dataframe.index)

    # 3. Crowding proxy: parabolic acceleration of the pre-flush move.
    half_window = max(1, parameters.flush_lookback_hours // 2)
    first_half_return = close_series.pct_change(half_window).shift(half_window)
    second_half_return = close_series.pct_change(half_window)
    accelerating_down = (
        (first_half_return < 0)
        & (second_half_return < 0)
        & (second_half_return.abs() >= parameters.accel_mult * first_half_return.abs())
    )
    accelerating_up = (
        (first_half_return > 0)
        & (second_half_return > 0)
        & (second_half_return.abs() >= parameters.accel_mult * first_half_return.abs())
    )

    # Long conditions: accelerating selloff + capitulation volume + deceleration reversal
    long_flushed = (rolling_flush_return <= -parameters.flush_percent) | (secondary_return <= -parameters.flush_percent * 1.25)
    long_bounce = close_series / low_series.rolling(3).min() - 1.0
    long_reversal = (close_series > open_series) & (
        (long_bounce >= parameters.deceleration_bounce_percent) | 
        (close_series.pct_change(1) >= parameters.deceleration_bounce_percent)
    )

    long_gate = long_flushed.copy()
    if parameters.use_accel_filter:
        long_gate &= accelerating_down
    if parameters.use_volume_filter:
        long_gate &= volume_spike
    if parameters.use_reversal_filter:
        long_gate &= long_reversal
    raw_long_signals = long_gate.to_numpy()

    # Short conditions: accelerating pump + capitulation volume + deceleration reversal down
    short_pumped = (rolling_flush_return >= parameters.flush_percent) | (secondary_return >= parameters.flush_percent * 1.25)
    short_drop = 1.0 - close_series / high_series.rolling(3).max()
    short_reversal = (close_series < open_series) & (
        (short_drop >= parameters.deceleration_bounce_percent) | 
        (close_series.pct_change(1) <= -parameters.deceleration_bounce_percent)
    )

    short_gate = short_pumped.copy()
    if parameters.use_accel_filter:
        short_gate &= accelerating_up
    if parameters.use_volume_filter:
        short_gate &= volume_spike
    if parameters.use_reversal_filter:
        short_gate &= short_reversal
    raw_short_signals = short_gate.to_numpy()

    # Mean-reversion target moving average
    target_ma = close_series.rolling(parameters.target_ma_hours, min_periods=1).mean().to_numpy()

    return raw_long_signals, raw_short_signals, target_ma


def flush_engine_daily_returns(
    data: Dict[str, pd.DataFrame],
    symbols: List[str],
    allow_short: bool,
) -> Tuple[pd.Series, Dict[str, Any]]:
    """
    Hourly causal walk of the liquidation-flush gates on each symbol.

    State machine per symbol: gates fire on close[t]; entries and exits fill
    at open[t+1] with 5 bp friction per side; exits are evaluated on closes
    (SL / TP / 24h-MA target / 16h timeout) from the actual fill price --
    no same-bar execution anywhere. One net position at a time; long gates
    take priority over short gates. Engine capital is split 50/50 across
    symbols with daily rebalancing.
    """
    parameters = LiquidationFlushParameters()  # module defaults, calibrated on real data
    per_symbol: Dict[str, pd.Series] = {}
    stats: Dict[str, Any] = {"allow_short": allow_short, "per_symbol": {}}

    for symbol in symbols:
        frame = data[symbol]
        raw_long, raw_short, target_ma = compute_flush_gates(frame, parameters)
        close = frame["close"].to_numpy(dtype=np.float64)
        opens = frame["open"].to_numpy(dtype=np.float64)
        n_bars = len(close)
        hourly = np.zeros(n_bars)

        FLAT, ENTERING, HOLDING, EXITING = 0, 1, 2, 3
        state = FLAT
        direction = 0
        enter_dir = 0
        pending_dir = 0
        entry_price = 0.0
        entry_bar = -1
        prev_mark = 0.0
        last_entry_bar = -10**9
        trades = 0
        hours_in_position = 0

        for h in range(n_bars):
            if state == EXITING:
                # Position closed at this bar's open.
                leg = pending_dir * (opens[h] / prev_mark - 1.0)
                hourly[h] = (1.0 + leg) * (1.0 - COST_RATE) - 1.0
                trades += 1
                state = FLAT
            elif state == ENTERING:
                # Position opened at this bar's open, marked to this close.
                leg = enter_dir * (close[h] / opens[h] - 1.0)
                hourly[h] = (1.0 - COST_RATE) * (1.0 + leg) - 1.0
                direction = enter_dir
                entry_bar = h
                entry_price = opens[h]
                last_entry_bar = h
                hours_in_position += 1
                state = HOLDING
            elif state == HOLDING:
                base = opens[h] if h == entry_bar else close[h - 1]
                hourly[h] = direction * (close[h] / base - 1.0)
                hours_in_position += 1

            if state == HOLDING and h + 1 < n_bars:
                bars_held = h - entry_bar
                pnl = direction * (close[h] / entry_price - 1.0)
                hit_sl = pnl <= -parameters.stop_loss_percent
                hit_tp = pnl >= parameters.take_profit_percent
                if direction < 0:
                    hit_ma = bars_held >= 1 and close[h] <= target_ma[h]
                else:
                    hit_ma = bars_held >= 1 and close[h] >= target_ma[h]
                hit_timeout = bars_held >= parameters.holding_hours
                if hit_sl or hit_tp or hit_ma or hit_timeout:
                    prev_mark = close[h]
                    pending_dir = direction
                    state = EXITING

            if state == FLAT and h + 1 < n_bars:
                if raw_long[h]:
                    gate_dir = 1
                elif allow_short and raw_short[h]:
                    gate_dir = -1
                else:
                    gate_dir = 0
                if gate_dir != 0 and (h - last_entry_bar) >= parameters.cooldown_hours:
                    enter_dir = gate_dir
                    state = ENTERING

        hourly_series = pd.Series(hourly, index=frame.index)
        daily = (1.0 + hourly_series).groupby(hourly_series.index.normalize()).prod() - 1.0
        per_symbol[symbol] = daily
        stats["per_symbol"][symbol] = {
            "trades": trades,
            "exposure_fraction": hours_in_position / n_bars,
        }

    engine = pd.DataFrame(per_symbol).mean(axis=1)
    stats["n_days"] = int(len(engine))
    return engine, stats


# =====================================================================
# Metrics
# =====================================================================
def stream_metrics(r: pd.Series) -> Dict[str, float]:
    mean = float(r.mean())
    std = float(r.std(ddof=1))
    downside = r[r < 0.0]
    dstd = float(np.sqrt(np.mean(downside**2))) if len(downside) else 0.0
    equity = (1.0 + r).cumprod()
    dd = float((equity / equity.cummax() - 1.0).min())
    return {
        "annualized_return": mean * ANNUAL_DAYS,
        "annualized_volatility": std * np.sqrt(ANNUAL_DAYS),
        "sharpe_ratio": mean / (std + 1e-12) * np.sqrt(ANNUAL_DAYS),
        "sortino_ratio": mean / (dstd + 1e-12) * np.sqrt(ANNUAL_DAYS),
        "max_drawdown": dd,
        "worst_day": float(r.min()),
        "n_days": int(len(r)),
    }


def composite_stream(streams: Dict[str, pd.Series]) -> pd.Series:
    """Inverse-volatility weighted combination (equal risk per stream)."""
    frame = pd.DataFrame(streams)
    inv_vol = 1.0 / frame.std(ddof=1)
    weights = inv_vol / inv_vol.sum()
    return frame.mul(weights, axis=1).sum(axis=1)


def vol_needed_for_target_cagr(sharpe: float, target_cagr: float = TARGET_CAGR) -> Optional[float]:
    """Smallest annualized vol reaching target_cagr at this Sharpe."""
    disc = sharpe * sharpe - 2.0 * target_cagr
    if disc <= 0.0:
        return None
    return sharpe - float(np.sqrt(disc))


# =====================================================================
# Main
# =====================================================================
def main() -> None:
    started = time.time()
    report: Dict[str, Any] = {"protocol": {
        "target_cagr": TARGET_CAGR,
        "funding_ffill_factor": FUNDING_FFILL_FACTOR,
        "success_sharpe": SUCCESS_SHARPE,
        "stretch_sharpe": STRETCH_SHARPE,
        "min_sleeve_sharpe": MIN_SLEEVE_SHARPE,
        "max_sleeve_corr": MAX_SLEEVE_CORR,
        "cost_rate": COST_RATE,
    }}

    section("0. SETUP")
    data = load_universe()
    ohlc, symbols, hour_index = build_hourly_ohlc(data)
    params = load_strategy_config("prop_firm_multi_factor").get("parameters", {})
    signal_weights = build_signal_weights(data, params)
    simulation = simulate_bracket_execution(
        ohlc, symbols, hour_index, signal_weights,
        stop_loss_pct=None, trailing_take_profit_pct=None,
        fee_rate=TAKER_FEE, slippage=SLIPPAGE,
        cascade_range_threshold=None,
    )
    book_daily = pd.Series(simulation.unit_daily_paths, index=simulation.day_index)
    print(f"  universe: {len(symbols)} perps   hourly bars: {len(hour_index):,}   days: {len(book_daily):,}")
    print(f"  window: {book_daily.index[0].date()} -> {book_daily.index[-1].date()}")
    print("  cost model: 4 bp taker + 1 bp slippage per traded notional, causal .shift(1) everywhere")
    print(f"  funding accounting: daily funding = hourly column sum / {FUNDING_FFILL_FACTOR:.0f} "
          f"(CSV repeats the raw 8h rate on every hourly row)")

    closes, volumes, fundings = extract_resampled_series(data, timeframe="1D")
    # The hourly funding column is the raw 8h rate forward-filled on every
    # row (binance_client.build_hourly_frame), so the daily .sum() above
    # inflates true daily funding ~8x. Restore the real cash flow; the carry
    # signal is rank-based (scale-invariant), so only P&L crediting changes.
    fundings = fundings / FUNDING_FFILL_FACTOR
    rets = closes.pct_change()
    vol = rets.rolling(VOL_WINDOW).std()
    print(f"  daily cross-section: {closes.shape[0]} days x {closes.shape[1]} symbols")

    section("1. SLEEVES")
    streams: Dict[str, pd.Series] = {"book": book_daily}
    turnover_report: Dict[str, float] = {}

    for window in CARRY_WINDOWS:
        signal = fundings if window == 1 else fundings.rolling(window).mean()
        weights = leg_weights(signal, vol, N_LEGS)
        stream, turnover = sleeve_returns(weights, rets, fundings)
        streams[f"carry{window}"] = stream
        turnover_report[f"carry{window}"] = turnover
        print(f"  carry{window}: built ({window}-day funding signal, {N_LEGS}x{N_LEGS} legs)")

    for horizon in REVERSAL_HORIZONS:
        signal = closes.pct_change(horizon)
        weights = leg_weights(signal, vol, N_LEGS)
        stream, turnover = sleeve_returns(weights, rets, None)
        streams[f"rev{horizon}"] = stream
        turnover_report[f"rev{horizon}"] = turnover
        print(f"  rev{horizon}: built ({horizon}-day formation, {N_LEGS}x{N_LEGS} legs)")

    # ITERATION 2 (in-sample additions, clearly labeled): sticky-leg carry
    # variants and the sign-flipped reversal (momentum) family.
    signal3 = fundings.rolling(3).mean()
    for every in CARRY_REBALANCE_DAYS:
        weights = rebalance(leg_weights(signal3, vol, N_LEGS), every)
        stream, turnover = sleeve_returns(weights, rets, fundings)
        streams[f"carry3_r{every}"] = stream
        turnover_report[f"carry3_r{every}"] = turnover
        print(f"  carry3_r{every}: built (3-day funding signal, rebalanced every {every} days)")
    for horizon in REVERSAL_HORIZONS:
        weights = leg_weights(-closes.pct_change(horizon), vol, N_LEGS)
        stream, turnover = sleeve_returns(weights, rets, None)
        streams[f"mom{horizon}"] = stream
        turnover_report[f"mom{horizon}"] = turnover
        print(f"  mom{horizon}: built ({horizon}-day formation, long winners / short losers)")

    flush_long, flush_long_stats = flush_engine_daily_returns(data, FLUSH_SYMBOLS, allow_short=False)
    streams["flush_long"] = flush_long
    flush_both, flush_both_stats = flush_engine_daily_returns(data, FLUSH_SYMBOLS, allow_short=True)
    streams["flush_both"] = flush_both
    for name, stats in (("flush_long", flush_long_stats), ("flush_both", flush_both_stats)):
        per = stats["per_symbol"]
        trades = sum(s["trades"] for s in per.values())
        exposure = float(np.mean([s["exposure_fraction"] for s in per.values()]))
        print(f"  {name}: built (BTC+ETH, {trades} trades, {exposure:.1%} of hours in position)")

    # Align every stream on the common daily index.
    aligned = pd.DataFrame(streams).dropna(how="all")
    aligned = aligned.loc[:, lambda df: df.notna().any()]
    # Keep days where the book trades (sleeves warm up later; their early
    # days are flat/zero, which is the honest 'not yet trading' state).
    common = aligned.index.intersection(book_daily.index)
    aligned = aligned.loc[common]
    print(f"  aligned streams: {aligned.shape[0]} days x {aligned.shape[1]} streams")

    section("2. STANDALONE METRICS (all streams, full sample)")
    print(f"  {'stream':<12}{'ann ret':>9}{'ann vol':>9}{'Sharpe':>8}{'Sortino':>9}{'MaxDD':>8}{'worst d':>9}")
    print("  " + "-" * (WIDTH - 4))
    metrics: Dict[str, Dict[str, float]] = {}
    for name in aligned.columns:
        m = stream_metrics(aligned[name])
        metrics[name] = m
        extra = f"   turnover {turnover_report[name]:.0%}/day" if name in turnover_report else ""
        print(
            f"  {name:<12}{m['annualized_return']:>9.1%}{m['annualized_volatility']:>9.1%}"
            f"{m['sharpe_ratio']:>8.2f}{m['sortino_ratio']:>9.2f}{m['max_drawdown']:>8.1%}"
            f"{m['worst_day']:>9.2%}{extra}"
        )
    report["standalone"] = metrics
    report["turnover"] = turnover_report
    report["flush_stats"] = {"flush_long": flush_long_stats, "flush_both": flush_both_stats}

    section("3. CORRELATION MATRIX (daily returns)")
    corr = aligned.corr()
    cols = list(aligned.columns)
    header = "  " + f"{'':<12}" + "".join(f"{c[:10]:>11}" for c in cols)
    print(header)
    for row in cols:
        cells = "".join(f"{corr.loc[row, c]:>11.2f}" for c in cols)
        print(f"  {row:<12}{cells}")
    report["correlation"] = {row: {c: float(corr.loc[row, c]) for c in cols} for row in cols}

    section("4. ELIGIBILITY AND FAMILY SELECTION (pre-registered)")
    book_corr = corr["book"]
    eligible: Dict[str, str] = {}
    family_best: Dict[str, Tuple[str, float]] = {}
    for name in cols:
        if name == "book":
            continue
        c = float(book_corr[name])
        s = metrics[name]["sharpe_ratio"]
        ok = (s >= MIN_SLEEVE_SHARPE) and (abs(c) <= MAX_SLEEVE_CORR)
        verdict = "ELIGIBLE" if ok else (
            f"excluded ({'Sharpe ' + f'{s:.2f}' if s < MIN_SLEEVE_SHARPE else ''}"
            f"{' | ' if s < MIN_SLEEVE_SHARPE and abs(c) > MAX_SLEEVE_CORR else ''}"
            f"{'corr ' + f'{c:+.2f}' if abs(c) > MAX_SLEEVE_CORR else ''})"
        )
        print(f"  {name:<12} Sharpe {s:>6.2f}  corr(book) {c:>+6.2f}  -> {verdict}")
        family = name.split("_")[0].rstrip("0123456789")
        if family not in family_best or s > family_best[family][1]:
            family_best[family] = (name, s)
        if ok:
            eligible[name] = name
    print()
    print("  family winners by standalone Sharpe (IN-SAMPLE selection, labeled):")
    for family, (name, s) in sorted(family_best.items()):
        tag = "eligible" if name in eligible else "NOT eligible"
        print(f"    {family:<8} -> {name:<12} Sharpe {s:.2f}  ({tag})")
    report["family_best"] = {k: {"stream": v[0], "sharpe": v[1]} for k, v in family_best.items()}

    section("5. COMPOSITE CANDIDATES (inverse-vol weighted, ranked)")
    best_names = [v[0] for v in family_best.values() if v[0] in eligible]
    combos: List[Tuple[str, List[str]]] = [("book", ["book"])]
    for name in best_names:
        combos.append((f"book+{name}", ["book", name]))
    for i in range(len(best_names)):
        for j in range(i + 1, len(best_names)):
            pair = [best_names[i], best_names[j]]
            combos.append(("book+" + "+".join(pair), ["book"] + pair))
    if len(best_names) >= 3:
        combos.append(("book+all", ["book"] + best_names))

    rows: List[Dict[str, Any]] = []
    for label, names in combos:
        comp = composite_stream({n: aligned[n] for n in names})
        m = stream_metrics(comp)
        vol30 = vol_needed_for_target_cagr(m["sharpe_ratio"])
        rows.append({"label": label, "streams": names, **m, "vol_for_30pct_cagr": vol30})
    rows.sort(key=lambda r: r["sharpe_ratio"], reverse=True)

    print(f"  {'composite':<28}{'Sharpe':>8}{'ann vol':>9}{'ann ret':>9}{'MaxDD':>8}{'worst d':>9}{'vol@30%':>9}")
    print("  " + "-" * (WIDTH - 4))
    for r in rows:
        vol30 = f"{r['vol_for_30pct_cagr']:.1%}" if r["vol_for_30pct_cagr"] else "n/a"
        print(
            f"  {r['label']:<28}{r['sharpe_ratio']:>8.2f}{r['annualized_volatility']:>9.1%}"
            f"{r['annualized_return']:>9.1%}{r['max_drawdown']:>8.1%}{r['worst_day']:>9.2%}{vol30:>9}"
        )
    report["composites"] = rows

    section("6. VERDICT (pre-registered thresholds)")
    winner = rows[0]
    book_sharpe = metrics["book"]["sharpe_ratio"]
    print(f"  book alone:        Sharpe {book_sharpe:.3f}")
    print(f"  best composite:    {winner['label']}  Sharpe {winner['sharpe_ratio']:.3f}")
    print(f"  success (>= {SUCCESS_SHARPE:.1f}): {'YES' if winner['sharpe_ratio'] >= SUCCESS_SHARPE else 'NO'}")
    print(f"  stretch (>= {STRETCH_SHARPE:.1f}): {'YES' if winner['sharpe_ratio'] >= STRETCH_SHARPE else 'NO'}")
    # What a single orthogonal sleeve would need, given the measured book
    # correlation of the carry family winner: for two inverse-vol weighted
    # streams, S_composite = (S_book + S_sleeve) / sqrt(2 (1 + rho)).
    required: Dict[str, float] = {}
    if "carry" in family_best:
        cname = family_best["carry"][0]
        rho = float(corr.loc["book", cname])
        for target in (SUCCESS_SHARPE, STRETCH_SHARPE):
            need = float(target * np.sqrt(2.0 * (1.0 + rho)) - book_sharpe)
            required[f"composite_{target:.1f}"] = need
            print(f"  a single sleeve at corr(book) {rho:+.2f} would need standalone Sharpe "
                  f"{need:.2f} to lift the two-stream composite to {target:.1f}")
    if winner["vol_for_30pct_cagr"]:
        v = winner["vol_for_30pct_cagr"]
        print(f"  30% CAGR at the winning Sharpe needs {v:.1%} annualized vol "
              f"({v / max(metrics['book']['annualized_volatility'], 1e-9):.1f}x the book's realized vol)")
    else:
        print("  30% CAGR is unreachable at the winning Sharpe (S^2 <= 2 x 30%)")
    report["verdict"] = {
        "required_sleeve_sharpe": required,
        "winner": winner["label"],
        "winner_sharpe": winner["sharpe_ratio"],
        "book_sharpe": book_sharpe,
        "success": bool(winner["sharpe_ratio"] >= SUCCESS_SHARPE),
        "stretch": bool(winner["sharpe_ratio"] >= STRETCH_SHARPE),
    }

    section("7. ARTIFACTS")
    payload_path = get_plot_path("signal_composite.json")
    payload_path.write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    print(f"  wrote {payload_path}")
    print()
    print(f"  total runtime {time.time() - started:.1f}s")
    rule()


if __name__ == "__main__":
    main()
