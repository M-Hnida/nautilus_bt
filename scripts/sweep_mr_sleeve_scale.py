#!/usr/bin/env python3
"""
Sweep MR Sleeve Scaling to find optimal sizing during cash regimes
===================================================================
Tests scale = 0.02, 0.04, 0.06, 0.08, 0.10 under CPPI and 2,000 bootstrap paths.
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


def compute_mr_sleeve(closes: pd.DataFrame, cash_mask: pd.Series, scale: float) -> pd.DataFrame:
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

    weights_base = compute_residual_fip_allocations(closes, volumes, fundings, params)

    scales = [0.0, 0.02, 0.04, 0.06, 0.08]
    results = []

    for sc in scales:
        if sc == 0.0:
            weights = weights_base
        else:
            mr_w = compute_mr_sleeve(closes, cash_mask, scale=sc)
            weights = weights_base + mr_w

        sim = simulate_bracket_execution(
            ohlc=ohlc, symbols=symbols, hour_index=hour_index,
            signal_weights=weights, stop_loss_pct=None, trailing_take_profit_pct=None,
            fee_rate=TAKER_FEE, slippage=SLIPPAGE, cascade_range_threshold=None,
        )

        n_days = sim.n_days
        day_indices = np.arange(n_days)
        realized_paths = day_indices[None, :]

        # Realized walk
        gears, opens = dynamic_gear_walk(
            sim, day_indices, cushion_multiplier=CUSHION_MULTIPLIER, gear_cap=GEAR_CAP,
            barrier_drawdown_pct=PROPR_STATIC_BARRIER, is_static_drawdown=True,
        )
        factors = 1.0 + gears[:, None] * sim.unit_intraday_paths
        marks = opens[:, None] * factors
        worst_sod = float((marks.min(axis=1) / opens - 1.0).min())
        min_eq = float(marks.min()) * PROPR_CAPITAL

        # Bootstrap
        paths, _ = bootstrap_day_paths(sim, n_simulations=1000, seed=BOOTSTRAP_SEED)
        b = dynamic_gear_barrier_outcomes(
            sim, paths, cushion_multiplier=CUSHION_MULTIPLIER, gear_cap=GEAR_CAP,
            target_profit_pct=PROPR_TARGET, barrier_drawdown_pct=PROPR_STATIC_BARRIER,
            is_static_drawdown=True, horizon_days=n_days, daily_loss_limit_pct=PROPR_DAILY_LOSS,
        )
        t = b["pass_timeline_days"]

        results.append({
            "scale": sc,
            "gross_exp": sc * 4,
            "p_pass": b["pass_probability"],
            "p_ruin": b["ruin_probability"],
            "p_daily_ruin": b["ruin_by_daily_loss_probability"],
            "med_days": t["median"],
            "med_months": t["median"] / MONTHS_PER_DAY,
            "q25_months": t["fastest_25_percent"] / MONTHS_PER_DAY,
            "worst_sod": worst_sod,
            "min_eq": min_eq,
        })

    print("=" * 105)
    print(f"{'Scale':<6} | {'Gross':<6} | {'P(Pass)':<8} | {'P(Ruin)':<8} | {'P(Daily Ruin)':<12} | {'Med Mo':<8} | {'Q25 Mo':<8} | {'Worst Day':<10} | {'Lowest Eq':<10}")
    print("=" * 105)
    for r in results:
        print(f"{r['scale']:<6.2f} | {r['gross_exp']:<6.2f} | {r['p_pass']*100:>6.1f}% | {r['p_ruin']*100:>6.1f}% | {r['p_daily_ruin']*100:>10.1f}% | {r['med_months']:>6.1f}mo | {r['q25_months']:>6.1f}mo | {r['worst_sod']*100:>8.2f}% | ${r['min_eq']:>9.2f}")
    print("=" * 105)


if __name__ == "__main__":
    main()
