#!/usr/bin/env python3
"""Slow, low-turnover cross-sectional momentum on 26 assets (PRE-REGISTERED).

FROZEN SPEC (written before running; do not change after results are known)
---------------------------------------------------------------------------
Why: literature says momentum survives a 7.5bp taker fee only in SLOW,
low-turnover form (hold >= 5d). The earlier 26-asset breadth rejection
tested only the DMFD daily composite, and our production momentum factor
measured as pure noise (IC -0.0024, t -0.20) -- this tests whether the
failure was the HORIZON rather than the factor.
Universe: exactly 26 full-history assets, common inner-join from
2023-09-09: BTC, ETH, SOL, DOGE, AVAX, NEAR, LINK, BNB, ADA, APT, XRP, LTC,
TRX, BCH, DOT, UNI, ATOM, FIL, ARB, OP, AAVE, LDO, INJ, RUNE, SUI, SEI.
ORDI/TIA/WIF excluded (late listings, short history).
Signal: cross-sectional trailing total return over horizon H (63d or 126d)
on closed daily bars (last hourly close of each UTC day). Rank the 26.
Construction A (long-only): top-3 equal weight (1/3 each) gated by
BTC close > BTC SMA50 (SMA min_periods=1, warming up; gate closed = flat).
Construction B (dollar-neutral): long top-3 at +0.5/3, short bottom-3 at
-0.5/3. No regime gate.
Execution: signal-day weight frame, filled at NEXT day's open via the
simulator's causal .shift(1). Tolerance band 6% (shared
apply_tolerance_band; suppresses reform trades only). Positions frozen
between reforms (hold 5d or 10d; re-formed only at hold expiry) -- no
daily churn.
Costs: 7.5bp taker + 1bp slippage, both sides. Funding ledger ON (longs
pay positive funding). Gear: fixed 0.30, no CPPI.
Split: IS 2023-09-09 -> 2025-03-31, OOS 2025-04-01 -> 2026-09-06.
IS-select ONLY (unit-book net Sharpe). One OOS touch of the winner.
Pre-registered grid (6 configs; full 2x2x2 minus 2 pruned BLIND to cap
trials while keeping both horizons, both constructions, and both holds
represented -- pruned (126d, long-only, 5d) and (63d, DN, 10d)):
  1. horizon 63d, long-only top-3 + BTC gate, hold 5d
  2. horizon 63d, long-only top-3 + BTC gate, hold 10d
  3. horizon 63d, DN 3-long/3-short, hold 5d
  4. horizon 126d, long-only top-3 + BTC gate, hold 10d
  5. horizon 126d, DN 3-long/3-short, hold 5d
  6. horizon 126d, DN 3-long/3-short, hold 10d
Trial count = 6. No OOS tuning.

Weight frames are daily unit-gross in SIGNAL-day space. The runner builds
the hourly path with simulate_bracket_execution (brackets OFF; persistent
targets represent multi-day holds exactly with ~zero non-reform turnover).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import pandas as pd

from vectorflow.strategies.daily_multi_factor import apply_tolerance_band

FEE_RATE: float = 0.00075
SLIPPAGE: float = 0.0001
GEAR: float = 0.30
TOLERANCE_BAND: float = 0.06  # pre-registered within the 5-8% window
BTC_SMA_WINDOW: int = 50
TOP_N: int = 3


@dataclass(frozen=True)
class SlowMomConfig:
    horizon_days: int  # 63 or 126
    long_only: bool    # True: top-3 + BTC gate; False: DN 3/3
    hold_days: int     # 5 or 10


GRID: Tuple[SlowMomConfig, ...] = (
    SlowMomConfig(63, True, 5),
    SlowMomConfig(63, True, 10),
    SlowMomConfig(63, False, 5),
    SlowMomConfig(126, True, 10),
    SlowMomConfig(126, False, 5),
    SlowMomConfig(126, False, 10),
)


def build_slow_momentum_weights(
    daily_closes: pd.DataFrame,
    day_index: pd.DatetimeIndex,
    cfg: SlowMomConfig,
) -> pd.DataFrame:
    """Daily unit-gross weight frame in SIGNAL-day space (shift applied downstream)."""
    closes = daily_closes.reindex(day_index).ffill()
    trailing = closes / closes.shift(cfg.horizon_days) - 1.0
    raw = pd.DataFrame(0.0, index=day_index, columns=closes.columns)
    btc = closes["BTCUSDT"] if "BTCUSDT" in closes.columns else None
    sma = btc.rolling(BTC_SMA_WINDOW, min_periods=1).mean() if btc is not None else None
    for day in day_index[:: cfg.hold_days]:
        row = trailing.loc[day].dropna()
        if len(row) < 2 * TOP_N:
            continue
        ranked = row.sort_values(ascending=False)
        if cfg.long_only:
            if sma is not None and not (btc.loc[day] > sma.loc[day]):
                continue  # BTC regime gate closed -> flat
            raw.loc[day, ranked.index[:TOP_N]] = 1.0 / TOP_N
        else:
            raw.loc[day, ranked.index[:TOP_N]] = 0.5 / TOP_N
            raw.loc[day, ranked.index[-TOP_N:]] = -0.5 / TOP_N
    frozen = raw.where(raw.ne(0.0).any(axis=1)).ffill().fillna(0.0)
    return apply_tolerance_band(frozen, tolerance_band=TOLERANCE_BAND)
