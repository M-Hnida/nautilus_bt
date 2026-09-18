#!/usr/bin/env python3
"""Spot-perp basis falsification candidate (PRE-REGISTERED, FROZEN).

VENUE CAVEAT (do not skip): the target venue (Propr) is PERP-ONLY on
Hyperliquid — a cash-and-carry trade needs a SPOT leg it cannot place. This
study may therefore be RESEARCH-VALID BUT NOT PROPR-EXECUTABLE. It WOULD be
executable on HyroTrader (own Bybit account, spot+perp). No basis result from
this module may be presented as Propr-deployable without that caveat.

Why this one: He/Manela/Ross/von Wachter document the highest Sharpe in the
reviewed literature for BTC random-maturity arbitrage (1.8-1.92 under high
retail costs, 3.5-3.94 zero-fee); Schmeling et al. corroborate a large carry
premium. Unlike the killed funding-LEVEL signal, the basis has a PRICE leg
(convergence) — a different return source.

FROZEN SPEC (written before running; not changed after results are known)
--------------------------------------------------------------------------
Universe: 10 production assets with both legs (BTC/ETH/SOL/DOGE/AVAX/NEAR/
LINK/BNB/ADA/APT); spot = data/{SYM}_spot.csv (OHLCV, no funding column),
perp = data/{SYM}_1h_futures_with_funding.csv.
Basis: (perp_close - spot_close)/spot_close on aligned hourly bars -> daily
last closes. Basis z-score: (basis - trailing-60d mean)/trailing-60d std,
causal, min 60d warmup.
(a) DELTA-NEUTRAL CARRY: on reform day D (every hold_days from the first
valid-z day), eligible = basis>0 AND z>entry_thresh; take top-3 by z (legs=3;
if 1-2 eligible, weight 0.5/n per side; 0 eligible -> flat that window);
targets: SHORT perp -0.5/n and LONG spot +0.5/n per selected asset at unit
gross (0.5 spot + 0.5 perp = 1.0). Earns funding (short receives) +
convergence. Fixed hold, no early exit; re-screen at expiry.
(b) BASIS Z-SCORE TIMING (perp only): eligible longs z<-thresh, eligible
shorts z>+thresh; top-3 |z| per side; require >=1 asset each side else flat;
weights +/-0.5/n_side. Convergence bet, direction = -sign(z). Fixed hold.
Execution: signal-day targets, fills at NEXT day's open (causal .shift(1)
inside simulate_bracket_execution). Tolerance band 5% via the shared
apply_tolerance_band (suppresses churn only).
Costs: 7.5bp taker + 1bp slip on EVERY leg (spot AND perp independently —
two legs means double the turnover cost; modelled honestly).
Funding: ledger ON; short-perp allocations are negative so the ledger term
-funding*alloc is POSITIVE for positive funding (received). Spot leg earns
no funding.
Gear: fixed 0.30. No CPPI.
Pre-registered grid (6; 10d hold tested only at the stricter 1.5σ entry —
fewer, higher-conviction spreads held longer):
  1. (a, 1.0σ, 5d)  2. (a, 1.5σ, 5d)  3. (a, 1.0σ, 10d)
  4. (b, 1.0σ, 5d)  5. (b, 1.5σ, 5d)  6. (b, 1.5σ, 10d)
Split: IS 2023-09-09 -> 2025-03-31, OOS 2025-04-01 -> 2026-09-06.
IS-select ONLY (unit-book net Sharpe). One OOS touch of the winner.

This module builds DAILY unit-gross target weight frames (perp leg + spot
leg) in signal-day space only. The hourly path is built by the runner.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from vectorflow.strategies.daily_multi_factor import apply_tolerance_band

FEE_RATE: float = 0.00075
SLIPPAGE: float = 0.0001
GEAR: float = 0.30
TOLERANCE_BAND: float = 0.05
Z_WINDOW: int = 60
LEGS: int = 3

ASSETS: Tuple[str, ...] = (
    "BTC", "ETH", "SOL", "DOGE", "AVAX", "NEAR", "LINK", "BNB", "ADA", "APT",
)


@dataclass(frozen=True)
class BasisConfig:
    construction: str  # "carry" (a) or "timing" (b)
    entry_sigma: float  # 1.0 or 1.5
    hold_days: int  # 5 or 10


GRID: Tuple[BasisConfig, ...] = (
    BasisConfig("carry", 1.0, 5),
    BasisConfig("carry", 1.5, 5),
    BasisConfig("carry", 1.0, 10),
    BasisConfig("timing", 1.0, 5),
    BasisConfig("timing", 1.5, 5),
    BasisConfig("timing", 1.5, 10),
)


def daily_basis_frame(spot_daily: pd.DataFrame, perp_daily: pd.DataFrame) -> pd.DataFrame:
    """(perp - spot)/spot on aligned daily closes."""
    common = spot_daily.index.intersection(perp_daily.index)
    return (perp_daily.reindex(common) - spot_daily.reindex(common)) / spot_daily.reindex(common)


def basis_zscore(basis: pd.DataFrame, window: int = Z_WINDOW) -> pd.DataFrame:
    mu = basis.rolling(window, min_periods=window).mean()
    sd = basis.rolling(window, min_periods=window).std(ddof=1)
    return (basis - mu) / sd.replace(0, np.nan)


def build_basis_weights(
    basis: pd.DataFrame,
    day_index: pd.DatetimeIndex,
    cfg: BasisConfig,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Perp-leg and spot-leg unit-gross target frames in SIGNAL-day space."""
    z = basis_zscore(basis.reindex(day_index).ffill())
    cols = list(basis.columns)
    w_perp = pd.DataFrame(0.0, index=day_index, columns=cols)
    w_spot = pd.DataFrame(0.0, index=day_index, columns=cols)
    first_valid = day_index[z.notna().all(axis=1)][0]
    reform_days = day_index[(day_index >= first_valid)
                            & (((day_index - first_valid).days % cfg.hold_days) == 0)]
    for day in reform_days:
        row_z = z.loc[day].dropna()
        row_b = basis.reindex(day_index).ffill().loc[day]
        if cfg.construction == "carry":
            elig = row_z[(row_z > cfg.entry_sigma) & (row_b > 0)].sort_values(ascending=False)
            pick = list(elig.index[:LEGS])
            n = len(pick)
            if n == 0:
                continue
            w_perp.loc[day, pick] = -0.5 / n
            w_spot.loc[day, pick] = +0.5 / n
        else:
            longs = row_z[row_z < -cfg.entry_sigma].sort_values().index[:LEGS]
            shorts = row_z[row_z > cfg.entry_sigma].sort_values(ascending=False).index[:LEGS]
            if len(longs) == 0 or len(shorts) == 0:
                continue
            w_perp.loc[day, list(longs)] = +0.5 / len(longs)
            w_perp.loc[day, list(shorts)] = -0.5 / len(shorts)
    frozen_p = w_perp.where(w_perp.ne(0.0).any(axis=1)).ffill().fillna(0.0)
    frozen_s = w_spot.where(w_spot.ne(0.0).any(axis=1)).ffill().fillna(0.0)
    return (apply_tolerance_band(frozen_p, tolerance_band=TOLERANCE_BAND),
            apply_tolerance_band(frozen_s, tolerance_band=TOLERANCE_BAND))
