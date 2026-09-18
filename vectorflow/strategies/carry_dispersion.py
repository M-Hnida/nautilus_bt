#!/usr/bin/env python3
"""Carry DISPERSION falsification candidate (PRE-REGISTERED).

FROZEN SPEC (written before running; do not change after results are known)
---------------------------------------------------------------------------
Mechanism: NOT carry level (which decayed: measured IS +0.048 -> OOS -0.012)
but the cross-sectional funding SPREAD: short the highest-funding legs,
long the lowest-funding legs, dollar-neutral. Different mechanism on
already-paid-for data; no prior rejection touches it.
Universe: exactly 26 full-history assets, common inner-join from
2023-09-09: BTC, ETH, SOL, DOGE, AVAX, NEAR, LINK, BNB, ADA, APT, XRP, LTC,
TRX, BCH, DOT, UNI, ATOM, FIL, ARB, OP, AAVE, LDO, INJ, RUNE, SUI, SEI
(all ``{SYM}USDT_1h_futures_with_funding.csv``). ORDI/TIA/WIF excluded
(late listings, short history).
Signal: trailing funding level per asset (mean of daily-sampled funding
over the lookback, min_periods=1), computed on closed daily 00:00 UTC
bars. Sort the 26-asset cross-section; short the top legs, long the
bottom legs. Equal weight within legs, dollar-neutral at unit gross
(each leg 0.5 gross: +/-0.5/N per asset).
Execution: positions entered at the NEXT day's open (causal ``.shift(1)``,
handled inside ``simulate_bracket_execution`` via execution_lag_days=1).
Tolerance band 5% (no rebalance inside the band, via the shared
``apply_tolerance_band``). Holds of 3 or 5 days (positions re-formed only
at hold expiry). NO BTC-regime gate (named follow-up ablation, not here).
Costs: 7.5bp taker fee per traded notional + 1bp slippage, both sides.
Funding ledger ON (longs pay positive funding). Fixed gear 0.30 (same
proxy convention as config/propr_classic_1step.yaml). NO CPPI rescue.
Split: IS 2023-09-09 -> 2025-03-31 (~70%), OOS 2025-04-01 -> 2026-09-06.
Select on IS ONLY (unit-book net Sharpe). One OOS touch of the winner.
Pre-registered grid (6 trials; 8-combination full factorial minus 2
pruned: (24h, 3/3, 3d) and (72h, 2/2, 5d), pruned blind to cap trials):
  1. lookback 24h, legs 2/2, hold 3d
  2. lookback 24h, legs 2/2, hold 5d
  3. lookback 24h, legs 3/3, hold 5d
  4. lookback 72h, legs 2/2, hold 3d
  5. lookback 72h, legs 3/3, hold 3d
  6. lookback 72h, legs 3/3, hold 5d
Trial count = 6. No parameter tuning on OOS.

This module builds DAILY unit-gross target weight frames only. The hourly
equity path is built by the runner with ``simulate_bracket_execution``
(brackets OFF -- it accepts arbitrary daily weight frames and multi-day
holds are represented exactly by persistent targets with ~zero turnover
on non-reform days), plus explicit funding steps at 8h marks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import pandas as pd

from vectorflow.strategies.daily_multi_factor import apply_tolerance_band

FEE_RATE: float = 0.00075       # 7.5bp taker, both sides
SLIPPAGE: float = 0.0001        # 1bp, both sides
GEAR: float = 0.30              # fixed falsification gear (proxy convention)
TOLERANCE_BAND: float = 0.05    # 5% no-rebalance band
FUNDING_MARK_HOURS = (0, 8, 16)  # 8h funding marks (UTC)

ASSETS: Tuple[str, ...] = (
    "BTC", "ETH", "SOL", "DOGE", "AVAX", "NEAR", "LINK", "BNB", "ADA",
    "APT", "XRP", "LTC", "TRX", "BCH", "DOT", "UNI", "ATOM", "FIL",
    "ARB", "OP", "AAVE", "LDO", "INJ", "RUNE", "SUI", "SEI",
)


@dataclass(frozen=True)
class CarryConfig:
    lookback_days: int   # 1 (=24h) or 3 (=72h) trailing funding level
    legs: int            # N long / N short
    hold_days: int       # reform every N days


GRID: Tuple[CarryConfig, ...] = (
    CarryConfig(1, 2, 3),
    CarryConfig(1, 2, 5),
    CarryConfig(1, 3, 5),
    CarryConfig(3, 2, 3),
    CarryConfig(3, 3, 3),
    CarryConfig(3, 3, 5),
)


def daily_funding_frame(data: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Daily funding level per asset: sum of 8h-mark rates.

    The CSV forward-fills each 8h rate onto every hour, so only bars at
    00:00/08:00/16:00 UTC carry distinct payments; summing all 24 hourly
    values would 8x-overcharge. The 00:00 mark is assigned to the day it
    opens (the SOD baseline it settles against).
    """
    per: Dict[str, pd.Series] = {}
    for sym, df in data.items():
        idx = pd.DatetimeIndex(pd.to_datetime(df.index, utc=True))
        marks = df.loc[idx.hour.isin(FUNDING_MARK_HOURS), "funding"].astype(float)
        marks.index = idx[idx.hour.isin(FUNDING_MARK_HOURS)]
        daily = marks.groupby(marks.index.floor("1D")).sum()
        daily.index = daily.index.tz_convert(None)
        per[sym] = daily
    frame = pd.DataFrame(per).sort_index()
    frame.index = pd.to_datetime(frame.index, utc=True)
    return frame


def build_carry_weights(
    funding_daily: pd.DataFrame,
    day_index: pd.DatetimeIndex,
    cfg: CarryConfig,
) -> pd.DataFrame:
    """Daily unit-gross dollar-neutral weight frame in SIGNAL-day space.

    Signal uses closed daily bars only; the simulator's execution_lag_days
    shifts everything by one day so fills happen at the NEXT day's open.
    Reforms happen every ``hold_days`` from the first day; between reforms
    the target is frozen (multi-day hold). The 5% tolerance band is applied
    last and can only suppress reform trades, never create them.
    """
    level = funding_daily.reindex(day_index).ffill().rolling(
        cfg.lookback_days, min_periods=1
    ).mean()
    raw = pd.DataFrame(0.0, index=day_index, columns=funding_daily.columns)
    reform_days = day_index[:: cfg.hold_days]
    for day in reform_days:
        row = level.loc[day].dropna().sort_values()
        if len(row) < 2 * cfg.legs:
            continue
        longs = row.index[: cfg.legs]
        shorts = row.index[-cfg.legs :]
        raw.loc[day, longs] = 0.5 / cfg.legs
        raw.loc[day, shorts] = -0.5 / cfg.legs
    # Freeze targets between reforms (forward-fill the reform snapshots).
    frozen = raw.where(raw.ne(0.0).any(axis=1)).ffill().fillna(0.0)
    return apply_tolerance_band(frozen, tolerance_band=TOLERANCE_BAND)


def top_bottom_quintiles(funding_daily: pd.DataFrame) -> pd.DataFrame:
    """Daily top-5 / bottom-5 membership flags (for the persistence check)."""
    top = pd.DataFrame(False, index=funding_daily.index, columns=funding_daily.columns)
    bot = pd.DataFrame(False, index=funding_daily.index, columns=funding_daily.columns)
    for day, row in funding_daily.dropna(how="all").iterrows():
        r = row.dropna().sort_values()
        if len(r) >= 10:
            bot.loc[day, r.index[:5]] = True
            top.loc[day, r.index[-5:]] = True
    return top, bot
