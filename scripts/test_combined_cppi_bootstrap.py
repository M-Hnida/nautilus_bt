#!/usr/bin/env python3
"""
Test Combined CPPI Stationary Block Bootstrap:
Champion Momentum (Bull) + Alt Residual Z-Score Reversion (Cash)
================================================================
Compares the baseline Champion against the combined strategy under:
1. Realized historical walk (2023 - 2026)
2. 2,000-path Stationary Block Bootstrap (Politis & Romano 1994)
3. Propr Classic 1-Step constraints: +10% target, -6% floor, -3% daily limit
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vectorflow.core.config_manager import load_strategy_config
from vectorflow.core.data_loader import load_universe as _load_universe
from vectorflow.strategies.residual_fip_multi_factor import (
    compute_residual_fip_allocations,
    DEFAULT_BENCHMARK_SYMBOL,
)
from vectorflow.validation.intraday_brackets import (
    bootstrap_day_paths,
    build_hourly_ohlc,
    dynamic_gear_barrier_outcomes,
    dynamic_gear_walk,
    simulate_bracket_execution,
)

DEFAULT_SYMBOLS = [
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "DOGEUSDT", "AVAXUSDT",
    "NEARUSDT", "LINKUSDT", "BNBUSDT", "ADAUSDT", "APTUSDT",
]
PROPR_CAPITAL = 25000.0
PROPR_STATIC_BARRIER = 0.06
PROPR_DAILY_LOSS = 0.03
PROPR_TARGET = 0.10
CUSHION_MULTIPLIER = 5.0
GEAR_CAP = 0.40
TAKER_FEE = 0.00055
SLIPPAGE = 0.00010
BOOTSTRAP_SIMULATIONS = 2000
BOOTSTRAP_SEED = 42
MONTHS_PER_DAY = 30.4375


def load_universe(symbols: List[str] = DEFAULT_SYMBOLS) -> Dict[str, pd.DataFrame]:
    """Thin wrapper over the shared loader (see vectorflow.core.data_loader)."""
    return _load_universe(symbols)


def compute_mr_sleeve_weights(closes: pd.DataFrame, cash_mask: pd.Series, scale: float = 0.04) -> pd.DataFrame:
    """Compute Alt Residual Z-Score Reversion weights during cash periods."""
    returns = closes.pct_change().fillna(0.0)
    btc_sym = DEFAULT_BENCHMARK_SYMBOL
    alt_cols = [c for c in closes.columns if c != btc_sym]

    rolling_cov = returns[alt_cols].rolling(30, min_periods=15).cov(returns[btc_sym])
    rolling_var = returns[btc_sym].rolling(30, min_periods=15).var()
    betas = rolling_cov.div(rolling_var, axis=0).fillna(1.0)
    residuals = returns[alt_cols].sub(betas.mul(returns[btc_sym], axis=0), axis=0)
    cum_res = residuals.rolling(7).sum()
    res_mean = cum_res.rolling(30).mean()
    res_std = cum_res.rolling(30).std().replace(0, np.nan)
    res_z = (cum_res - res_mean) / res_std

    long_res = (res_z < -1.5).astype(float) * scale
    short_res = (res_z > 1.5).astype(float) * -scale
    mr_weights = pd.DataFrame(0.0, index=closes.index, columns=closes.columns)
    for c in alt_cols:
        mr_weights[c] = np.where(cash_mask, long_res[c].fillna(0.0) + short_res[c].fillna(0.0), 0.0)
    # Beta hedge with BTC
    mr_weights[btc_sym] = -mr_weights[alt_cols].sum(axis=1) * 0.5
    return mr_weights


def main():
    config = load_strategy_config("residual_fip_multi_factor")
    params = config.get("parameters", {})

    data = load_universe()
    ohlc, symbols, hour_index = build_hourly_ohlc(data)

    closes_dict = {s: df["close"].resample("1D").last() for s, df in data.items()}
    closes = pd.DataFrame(closes_dict).dropna()
    volumes = pd.DataFrame({s: df["volume"].resample("1D").sum() for s, df in data.items()}).reindex(closes.index).fillna(0.0)
    fundings = pd.DataFrame(
        {s: df["funding"].resample("1D").sum() if "funding" in df.columns else df["fundingRate"].resample("1D").sum() for s, df in data.items()}
    ).reindex(closes.index).fillna(0.0)

    btc_sym = DEFAULT_BENCHMARK_SYMBOL
    btc_sma50 = closes[btc_sym].rolling(50).mean()
    bull_mask = (closes[btc_sym] > btc_sma50)
    cash_mask = ~bull_mask

    # 1. Baseline Champion Weights
    champ_weights = compute_residual_fip_allocations(closes, volumes, fundings, params)

    # 2. Combined Weights (Champion + Alt Residual Reversion in Cash)
    mr_weights = compute_mr_sleeve_weights(closes, cash_mask, scale=0.04)
    combined_weights = champ_weights + mr_weights

    # Simulate hourly execution for Baseline
    print("Simulating hourly execution for Baseline Champion...")
    sim_base = simulate_bracket_execution(
        ohlc=ohlc,
        symbols=symbols,
        hour_index=hour_index,
        signal_weights=champ_weights,
        fee_rate=TAKER_FEE,
        slippage=SLIPPAGE,
    )

    print("Simulating hourly execution for Combined Strategy...")
    sim_comb = simulate_bracket_execution(
        ohlc=ohlc,
        symbols=symbols,
        hour_index=hour_index,
        signal_weights=combined_weights,
        fee_rate=TAKER_FEE,
        slippage=SLIPPAGE,
    )

    n_days = sim_base.n_days
    day_indices = np.arange(n_days)
    realized_paths = day_indices[None, :]

    # Realized historical outcomes
    outcomes_real_base = dynamic_gear_barrier_outcomes(
        sim_base,
        realized_paths,
        cushion_multiplier=CUSHION_MULTIPLIER,
        gear_cap=GEAR_CAP,
        target_profit_pct=PROPR_TARGET,
        barrier_drawdown_pct=PROPR_STATIC_BARRIER,
        is_static_drawdown=True,
        horizon_days=n_days,
        daily_loss_limit_pct=PROPR_DAILY_LOSS,
    )

    outcomes_real_comb = dynamic_gear_barrier_outcomes(
        sim_comb,
        realized_paths,
        cushion_multiplier=CUSHION_MULTIPLIER,
        gear_cap=GEAR_CAP,
        target_profit_pct=PROPR_TARGET,
        barrier_drawdown_pct=PROPR_STATIC_BARRIER,
        is_static_drawdown=True,
        horizon_days=n_days,
        daily_loss_limit_pct=PROPR_DAILY_LOSS,
    )

    # Calculate realized walks
    gears_b, opens_b = dynamic_gear_walk(
        sim_base, day_indices, cushion_multiplier=CUSHION_MULTIPLIER, gear_cap=GEAR_CAP,
        barrier_drawdown_pct=PROPR_STATIC_BARRIER, is_static_drawdown=True,
    )
    factors_b = 1.0 + gears_b[:, None] * sim_base.unit_intraday_paths
    marks_b = opens_b[:, None] * factors_b
    worst_sod_draw_b = float((marks_b.min(axis=1) / opens_b - 1.0).min())
    min_eq_b = float(marks_b.min()) * PROPR_CAPITAL

    gears_c, opens_c = dynamic_gear_walk(
        sim_comb, day_indices, cushion_multiplier=CUSHION_MULTIPLIER, gear_cap=GEAR_CAP,
        barrier_drawdown_pct=PROPR_STATIC_BARRIER, is_static_drawdown=True,
    )
    factors_c = 1.0 + gears_c[:, None] * sim_comb.unit_intraday_paths
    marks_c = opens_c[:, None] * factors_c
    worst_sod_draw_c = float((marks_c.min(axis=1) / opens_c - 1.0).min())
    min_eq_c = float(marks_c.min()) * PROPR_CAPITAL

    print("\n" + "=" * 85)
    print("REALIZED HISTORICAL COMPARISON (2023 - 2026)")
    print("=" * 85)
    pass_day_b = outcomes_real_base['pass_timeline_days']['median']
    pass_day_c = outcomes_real_comb['pass_timeline_days']['median']
    print(f"Baseline Champion:  Pass Day={pass_day_b:.0f} ({pass_day_b/MONTHS_PER_DAY:.1f} mo), "
          f"Worst SOD Draw={worst_sod_draw_b*100:.2f}%, Lowest Equity=${min_eq_b:,.2f}")
    print(f"Combined Strategy:  Pass Day={pass_day_c:.0f} ({pass_day_c/MONTHS_PER_DAY:.1f} mo), "
          f"Worst SOD Draw={worst_sod_draw_c*100:.2f}%, Lowest Equity=${min_eq_c:,.2f}")

    # 2,000-Path Stationary Block Bootstrap
    print("\n" + "=" * 85)
    print("2,000-PATH STATIONARY BLOCK BOOTSTRAP RESAMPLING (Politis & Romano 1994)")
    print("=" * 85)
    print("Bootstrapping Baseline...")
    paths_base, bl_base = bootstrap_day_paths(sim_base, n_simulations=BOOTSTRAP_SIMULATIONS, seed=BOOTSTRAP_SEED)
    b_base = dynamic_gear_barrier_outcomes(
        sim_base,
        paths_base,
        cushion_multiplier=CUSHION_MULTIPLIER,
        gear_cap=GEAR_CAP,
        target_profit_pct=PROPR_TARGET,
        barrier_drawdown_pct=PROPR_STATIC_BARRIER,
        is_static_drawdown=True,
        horizon_days=n_days,
        daily_loss_limit_pct=PROPR_DAILY_LOSS,
    )

    print("Bootstrapping Combined Strategy...")
    paths_comb, bl_comb = bootstrap_day_paths(sim_comb, n_simulations=BOOTSTRAP_SIMULATIONS, seed=BOOTSTRAP_SEED)
    b_comb = dynamic_gear_barrier_outcomes(
        sim_comb,
        paths_comb,
        cushion_multiplier=CUSHION_MULTIPLIER,
        gear_cap=GEAR_CAP,
        target_profit_pct=PROPR_TARGET,
        barrier_drawdown_pct=PROPR_STATIC_BARRIER,
        is_static_drawdown=True,
        horizon_days=n_days,
        daily_loss_limit_pct=PROPR_DAILY_LOSS,
    )

    print("\n" + "=" * 85)
    print(f"{'Metric':<35} | {'Baseline (Cash Idle)':<22} | {'Combined (+ MR Sleeve)':<22}")
    print("-" * 85)
    print(f"{'P(Pass Target +10%)':<35} | {b_base['pass_probability']*100:>20.1f}% | {b_comb['pass_probability']*100:>20.1f}%")
    print(f"{'P(Ruin - Static Floor)':<35} | {b_base['ruin_by_max_drawdown_probability']*100:>20.1f}% | {b_comb['ruin_by_max_drawdown_probability']*100:>20.1f}%")
    print(f"{'P(Ruin - Daily Loss -3%)':<35} | {b_base['ruin_by_daily_loss_probability']*100:>20.1f}% | {b_comb['ruin_by_daily_loss_probability']*100:>20.1f}%")
    print(f"{'Overall P(Ruin)':<35} | {b_base['ruin_probability']*100:>20.1f}% | {b_comb['ruin_probability']*100:>20.1f}%")
    print(f"{'Median Time to Pass':<35} | {b_base['pass_timeline_days']['median']:>17.0f} days | {b_comb['pass_timeline_days']['median']:>17.0f} days")
    print(f"{'Median Months to Pass':<35} | {b_base['pass_timeline_days']['median']/MONTHS_PER_DAY:>15.1f} months | {b_comb['pass_timeline_days']['median']/MONTHS_PER_DAY:>15.1f} months")
    print(f"{'25th Percentile Time':<35} | {b_base['pass_timeline_days']['fastest_25_percent']/MONTHS_PER_DAY:>15.1f} months | {b_comb['pass_timeline_days']['fastest_25_percent']/MONTHS_PER_DAY:>15.1f} months")
    print(f"{'75th Percentile Time':<35} | {b_base['pass_timeline_days']['slowest_75_percent']/MONTHS_PER_DAY:>15.1f} months | {b_comb['pass_timeline_days']['slowest_75_percent']/MONTHS_PER_DAY:>15.1f} months")
    print(f"{'Mean Realized Gear':<35} | {b_base['mean_realized_gear']:>20.3f} | {b_comb['mean_realized_gear']:>20.3f}")
    print("=" * 85)


if __name__ == "__main__":
    main()
