#!/usr/bin/env python3
"""
Inspect Bull Trend Capture in residual_fip_multi_factor
======================================================
Diagnoses why the champion strategy does not catch bullish trends efficiently,
and tests targeted adjustments to capture stronger upside while auditing
Propr barrier compliance (Worst SOD > -3.0%, Static Floor > $23,500).
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))

import pandas as pd
from vectorflow.backtest.runner import BacktestRunner

def main():
    runner = BacktestRunner("residual_fip_multi_factor")
    
    # 1. Baseline
    print("Running Baseline...")
    res_base = runner.run(evaluate_propr=True)
    pf_base = res_base.portfolio
    
    # Check actual gross exposure
    pos_val = pf_base.asset_value()
    tot_val = pf_base.value()
    if isinstance(pos_val, pd.DataFrame):
        gross_exposure = pos_val.abs().sum(axis=1) / tot_val
    else:
        gross_exposure = pos_val.abs() / tot_val
    print("\n[Baseline Metrics]")
    print(f"  Total Return:    {res_base.metrics['total_return_pct']:+.2f}%")
    print(f"  Sharpe:          {res_base.metrics['sharpe_ratio']:.3f}")
    print(f"  MaxDD:           {res_base.metrics['max_drawdown_pct']:.2f}%")
    print(f"  Worst SOD:       {res_base.prop_firm['worst_daily_drawdown_pct']:.2f}%")
    print(f"  Days to Target:  {res_base.prop_firm['days_to_target']}")
    print(f"  Mean Exposure:   {gross_exposure.mean():.3f} (Max: {gross_exposure.max():.3f})")
    
    # 2. Experiment A: Target Volatility Scaling
    # Currently target_vol = 0.15, while crypto assets have 70-100% vol!
    print("\n--- Experiment A: Target Volatility Sweeps (0.15 -> 0.40) ---")
    for tv in [0.15, 0.25, 0.35, 0.50, 1.0]:
        r = runner.run(parameters={"target_vol": tv}, evaluate_propr=True)
        pf = r.portfolio
        pv = pf.asset_value()
        tv_series = pf.value()
        exp = (pv.abs().sum(axis=1) / tv_series).mean() if isinstance(pv, pd.DataFrame) else (pv.abs() / tv_series).mean()
        print(f"  target_vol={tv:<4} | Ret: {r.metrics['total_return_pct']:>+6.2f}% | "
              f"Sharpe: {r.metrics['sharpe_ratio']:>5.3f} | MaxDD: {r.metrics['max_drawdown_pct']:>5.2f}% | "
              f"Worst SOD: {r.prop_firm['worst_daily_drawdown_pct']:>5.2f}% | "
              f"Days: {str(r.prop_firm['days_to_target']):>3} | Mean Exp: {exp:.2f} | Status: {r.prop_firm['status']}")

    # 3. Experiment B: FIP Penalty Impact
    # Does FIP penalty suppress explosive bull runners?
    print("\n--- Experiment B: Residual vs Unpurged Momentum Weight ---")
    for rw, bw in [(0.3, 0.7), (0.1, 0.9), (0.0, 1.0), (0.5, 0.5)]:
        r = runner.run(parameters={"residual_weight": rw, "base_score_weight": bw}, evaluate_propr=True)
        print(f"  resid_w={rw:.1f}, base_w={bw:.1f} | Ret: {r.metrics['total_return_pct']:>+6.2f}% | "
              f"Sharpe: {r.metrics['sharpe_ratio']:>5.3f} | MaxDD: {r.metrics['max_drawdown_pct']:>5.2f}% | "
              f"Worst SOD: {r.prop_firm['worst_daily_drawdown_pct']:>5.2f}% | "
              f"Days: {str(r.prop_firm['days_to_target']):>3} | Status: {r.prop_firm['status']}")

    # 4. Experiment C: Lookback Windows (Fast vs Slow Momentum)
    print("\n--- Experiment C: Fast vs Slow Momentum Lookbacks ---")
    for fast, slow in [(3, 14), (5, 20), (2, 7), (1, 5)]:
        r = runner.run(parameters={"lookback_fast": fast, "lookback_slow": slow}, evaluate_propr=True)
        print(f"  fast={fast}, slow={slow:<2} | Ret: {r.metrics['total_return_pct']:>+6.2f}% | "
              f"Sharpe: {r.metrics['sharpe_ratio']:>5.3f} | MaxDD: {r.metrics['max_drawdown_pct']:>5.2f}% | "
              f"Worst SOD: {r.prop_firm['worst_daily_drawdown_pct']:>5.2f}% | "
              f"Days: {str(r.prop_firm['days_to_target']):>3} | Status: {r.prop_firm['status']}")

    # 5. Experiment D: Max Asset Weight & Top Assets Count
    print("\n--- Experiment D: Concentration vs Diversification ---")
    for top_n, max_w in [(4, 0.25), (3, 0.33), (2, 0.50), (5, 0.20)]:
        r = runner.run(parameters={"top_assets_count": top_n, "max_asset_weight": max_w}, evaluate_propr=True)
        print(f"  top_n={top_n}, max_w={max_w:.2f} | Ret: {r.metrics['total_return_pct']:>+6.2f}% | "
              f"Sharpe: {r.metrics['sharpe_ratio']:>5.3f} | MaxDD: {r.metrics['max_drawdown_pct']:>5.2f}% | "
              f"Worst SOD: {r.prop_firm['worst_daily_drawdown_pct']:>5.2f}% | "
              f"Days: {str(r.prop_firm['days_to_target']):>3} | Status: {r.prop_firm['status']}")

if __name__ == "__main__":
    main()
