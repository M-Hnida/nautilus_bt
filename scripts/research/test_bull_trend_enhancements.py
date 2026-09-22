#!/usr/bin/env python3
"""
Test Bull Trend Enhancements
============================
Evaluates specific architectural enhancements to unlock bullish upside:
1. Concentration: Top 3 vs Top 4 assets
2. Macro Bull Gearing: Scaling gear cap from 0.40 to 0.45 / 0.50 when equity cushion grows
3. Factor Tuning: Softening FIP penalty during bull trends
4. Fast Macro Entry: Using EMA-30 or 40-SMA to catch bull reversals faster
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))

import pandas as pd
from vectorflow.backtest.runner import BacktestRunner

def main():
    runner = BacktestRunner("residual_fip_multi_factor")
    
    print("=" * 80)
    print(" BULL TREND ENHANCEMENT EXPERIMENTS (Audited on Propr $25k Challenge)")
    print("=" * 80)
    
    configs = [
        ("Baseline (Top 4, Gear 0.40)", {}),
        ("A: Top 3 Concentration (max_w=0.33)", {"top_assets_count": 3, "max_asset_weight": 0.33}),
        ("B: Top 2 Concentration (max_w=0.50)", {"top_assets_count": 2, "max_asset_weight": 0.50}),
        ("C: Top 3 + Gear 0.45 + Cushion 6.0", {"top_assets_count": 3, "max_asset_weight": 0.33, "gear_cap": 0.45, "cushion_multiplier": 6.0}),
        ("D: Top 3 + Faster 40d BTC Regime", {"top_assets_count": 3, "max_asset_weight": 0.33, "btc_regime_window": 40}),
        ("E: Top 3 + Gear 0.45 + Resid 0.50", {"top_assets_count": 3, "max_asset_weight": 0.33, "gear_cap": 0.45, "residual_weight": 0.50, "base_score_weight": 0.50}),
    ]
    
    for label, params in configs:
        r = runner.run(parameters=params, evaluate_propr=True)
        pf = r.portfolio
        pv = pf.asset_value()
        tv = pf.value()
        exp = (pv.abs().sum(axis=1) / tv).mean() if isinstance(pv, pd.DataFrame) else (pv.abs() / tv).mean()
        print(f"{label:<38} | Ret: {r.metrics['total_return_pct']:>+6.2f}% | "
              f"Sharpe: {r.metrics['sharpe_ratio']:>5.3f} | MaxDD: {r.metrics['max_drawdown_pct']:>5.2f}% | "
              f"Worst SOD: {r.prop_firm['worst_daily_drawdown_pct']:>5.2f}% | "
              f"Days: {str(r.prop_firm['days_to_target']):>3} | Mean Exp: {exp:.2f} | Status: {r.prop_firm['status']}")

if __name__ == "__main__":
    main()
