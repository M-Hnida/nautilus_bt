#!/usr/bin/env python3
"""
Compare Baseline Champion Momentum vs Champion + Orthogonal MR Sleeve
======================================================================
Directly compares the Champion with 100% Cash Defense against
Champion + Alt Residual Reversion MR Sleeve during cash periods.

Uses the exact production pipeline from scripts/run_residual_fip_multi_factor.py.
"""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_residual_fip_multi_factor import (
    load_universe,
    DEFAULT_SYMBOLS,
    PROPR_CAPITAL,
    PROPR_TARGET,
    PROPR_STATIC_BARRIER,
    PROPR_DAILY_LOSS,
    CUSHION_MULTIPLIER,
    GEAR_CAP,
    TAKER_FEE,
    SLIPPAGE,
    BOOTSTRAP_SIMULATIONS,
    BOOTSTRAP_SEED,
    MONTHS_PER_DAY,
)
from vectorflow.core.config_manager import load_strategy_config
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


def compute_mr_sleeve(closes: pd.DataFrame, cash_mask: pd.Series, scale: float = 0.04) -> pd.DataFrame:
    """Alt Residual Z-Score Reversion weights during cash periods."""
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

    # 1. Baseline weights
    weights_base = compute_residual_fip_allocations(closes, volumes, fundings, params)

    # 2. Combined weights (+ MR Sleeve during cash)
    mr_weights = compute_mr_sleeve(closes, cash_mask, scale=0.04)
    weights_comb = weights_base + mr_weights

    # Simulate hourly execution
    print("Simulating hourly bracket execution (Baseline)...")
    sim_base = simulate_bracket_execution(
        ohlc=ohlc,
        symbols=symbols,
        hour_index=hour_index,
        signal_weights=weights_base,
        stop_loss_pct=None,
        trailing_take_profit_pct=None,
        fee_rate=TAKER_FEE,
        slippage=SLIPPAGE,
        cascade_range_threshold=None,
    )

    print("Simulating hourly bracket execution (Combined with MR Sleeve)...")
    sim_comb = simulate_bracket_execution(
        ohlc=ohlc,
        symbols=symbols,
        hour_index=hour_index,
        signal_weights=weights_comb,
        stop_loss_pct=None,
        trailing_take_profit_pct=None,
        fee_rate=TAKER_FEE,
        slippage=SLIPPAGE,
        cascade_range_threshold=None,
    )

    n_days = sim_base.n_days
    day_indices = np.arange(n_days)
    realized_paths = day_indices[None, :]

    # Realized outcomes
    v_real_b = dynamic_gear_barrier_outcomes(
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

    v_real_c = dynamic_gear_barrier_outcomes(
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

    # Realized gear walks
    gears_b, opens_b = dynamic_gear_walk(
        sim_base, day_indices, cushion_multiplier=CUSHION_MULTIPLIER, gear_cap=GEAR_CAP,
        barrier_drawdown_pct=PROPR_STATIC_BARRIER, is_static_drawdown=True,
    )
    factors_b = 1.0 + gears_b[:, None] * sim_base.unit_intraday_paths
    marks_b = opens_b[:, None] * factors_b
    worst_sod_b = float((marks_b.min(axis=1) / opens_b - 1.0).min())
    min_eq_b = float(marks_b.min()) * PROPR_CAPITAL

    gears_c, opens_c = dynamic_gear_walk(
        sim_comb, day_indices, cushion_multiplier=CUSHION_MULTIPLIER, gear_cap=GEAR_CAP,
        barrier_drawdown_pct=PROPR_STATIC_BARRIER, is_static_drawdown=True,
    )
    factors_c = 1.0 + gears_c[:, None] * sim_comb.unit_intraday_paths
    marks_c = opens_c[:, None] * factors_c
    worst_sod_c = float((marks_c.min(axis=1) / opens_c - 1.0).min())
    min_eq_c = float(marks_c.min()) * PROPR_CAPITAL

    pass_day_b = int(v_real_b["pass_timeline_days"]["median"])
    pass_day_c = int(v_real_c["pass_timeline_days"]["median"])

    print("\n" + "=" * 88)
    print("REALIZED HISTORICAL COMPARISON (2023 - 2026)")
    print("=" * 88)
    print(f"  Baseline (Cash Idle):   Pass Day {pass_day_b} ({pass_day_b/MONTHS_PER_DAY:.1f} mo) | Worst Day {worst_sod_b:>6.2%} | Lowest Equity ${min_eq_b:,.2f}")
    print(f"  Combined (+ MR Sleeve): Pass Day {pass_day_c} ({pass_day_c/MONTHS_PER_DAY:.1f} mo) | Worst Day {worst_sod_c:>6.2%} | Lowest Equity ${min_eq_c:,.2f}")

    # Bootstrap 2,000 paths
    print("\n" + "=" * 88)
    print("2,000-PATH STATIONARY BLOCK BOOTSTRAP RESAMPLING (Politis & Romano 1994)")
    print("=" * 88)
    print("Running Baseline Bootstrap...")
    paths_b, bl_b = bootstrap_day_paths(sim_base, n_simulations=BOOTSTRAP_SIMULATIONS, seed=BOOTSTRAP_SEED)
    b_base = dynamic_gear_barrier_outcomes(
        sim_base, paths_b, cushion_multiplier=CUSHION_MULTIPLIER, gear_cap=GEAR_CAP,
        target_profit_pct=PROPR_TARGET, barrier_drawdown_pct=PROPR_STATIC_BARRIER,
        is_static_drawdown=True, horizon_days=n_days, daily_loss_limit_pct=PROPR_DAILY_LOSS,
    )

    print("Running Combined Bootstrap...")
    paths_c, bl_c = bootstrap_day_paths(sim_comb, n_simulations=BOOTSTRAP_SIMULATIONS, seed=BOOTSTRAP_SEED)
    b_comb = dynamic_gear_barrier_outcomes(
        sim_comb, paths_c, cushion_multiplier=CUSHION_MULTIPLIER, gear_cap=GEAR_CAP,
        target_profit_pct=PROPR_TARGET, barrier_drawdown_pct=PROPR_STATIC_BARRIER,
        is_static_drawdown=True, horizon_days=n_days, daily_loss_limit_pct=PROPR_DAILY_LOSS,
    )

    t_b = b_base["pass_timeline_days"]
    t_c = b_comb["pass_timeline_days"]

    print("\n" + "=" * 88)
    print(f"{'Metric':<36} | {'Baseline (Cash Idle)':<22} | {'Combined (+ MR Sleeve)':<22}")
    print("-" * 88)
    print(f"{'P(Pass Target +10%)':<36} | {b_base['pass_probability']:>20.1%} | {b_comb['pass_probability']:>20.1%}")
    print(f"{'P(Ruin by Static Floor -6%)':<36} | {b_base['ruin_by_max_drawdown_probability']:>20.1%} | {b_comb['ruin_by_max_drawdown_probability']:>20.1%}")
    print(f"{'P(Ruin by Daily Loss Limit -3%)':<36} | {b_base['ruin_by_daily_loss_probability']:>20.1%} | {b_comb['ruin_by_daily_loss_probability']:>20.1%}")
    print(f"{'Overall P(Ruin)':<36} | {b_base['ruin_probability']:>20.1%} | {b_comb['ruin_probability']:>20.1%}")
    print(f"{'Median Time to Pass':<36} | {t_b['median']:>17.0f} days | {t_c['median']:>17.0f} days")
    print(f"{'Median Months to Pass':<36} | {t_b['median']/MONTHS_PER_DAY:>15.1f} months | {t_c['median']/MONTHS_PER_DAY:>15.1f} months")
    print(f"{'25th Percentile Time (Fastest 25%)':<36} | {t_b['fastest_25_percent']/MONTHS_PER_DAY:>15.1f} months | {t_c['fastest_25_percent']/MONTHS_PER_DAY:>15.1f} months")
    print(f"{'75th Percentile Time (Slowest 75%)':<36} | {t_b['slowest_75_percent']/MONTHS_PER_DAY:>15.1f} months | {t_c['slowest_75_percent']/MONTHS_PER_DAY:>15.1f} months")
    print(f"{'Mean Realized Gear':<36} | {b_base['mean_realized_gear']:>20.3f} | {b_comb['mean_realized_gear']:>20.3f}")
    print("=" * 88)


if __name__ == "__main__":
    main()
