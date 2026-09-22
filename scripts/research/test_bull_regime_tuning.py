#!/usr/bin/env python3
"""
Test Bull Trend Regime Tuning
=============================
Tests modifications to enhance bullish trend capture:
1. Graded vs Binary BTC regime gate
2. Regime window sweeps (20, 30, 40, 50)
3. Concentration (top_n=3, max_w=0.33) + combined parameters
4. Dynamic bull gear scaling
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))

from vectorflow.backtest.runner import BacktestRunner

def main():
    runner = BacktestRunner("residual_fip_multi_factor")
    
    print("--- 1. Testing Graded vs Binary Macro Gate ---")
    for spec in ["binary", "graded"]:
        r = runner.run(parameters={"gate_spec": spec}, evaluate_propr=True)
        print(f"  gate_spec={spec:<6} | Ret: {r.metrics['total_return_pct']:>+6.2f}% | "
              f"Sharpe: {r.metrics['sharpe_ratio']:>5.3f} | MaxDD: {r.metrics['max_drawdown_pct']:>5.2f}% | "
              f"Worst SOD: {r.prop_firm['worst_daily_drawdown_pct']:>5.2f}% | "
              f"Days: {str(r.prop_firm['days_to_target']):>3} | Status: {r.prop_firm['status']}")

    print("\n--- 2. Testing Concentration with Top-3 Assets ---")
    for rw, bw in [(0.3, 0.7), (0.4, 0.6), (0.5, 0.5)]:
        r = runner.run(parameters={"top_assets_count": 3, "max_asset_weight": 0.33, "residual_weight": rw, "base_score_weight": bw}, evaluate_propr=True)
        print(f"  top3, resid_w={rw:.1f} | Ret: {r.metrics['total_return_pct']:>+6.2f}% | "
              f"Sharpe: {r.metrics['sharpe_ratio']:>5.3f} | MaxDD: {r.metrics['max_drawdown_pct']:>5.2f}% | "
              f"Worst SOD: {r.prop_firm['worst_daily_drawdown_pct']:>5.2f}% | "
              f"Days: {str(r.prop_firm['days_to_target']):>3} | Status: {r.prop_firm['status']}")

    print("\n--- 3. Testing Cushion Multiplier & Gear Cap for Bull Run Capture ---")
    for mult, cap in [(5.0, 0.40), (6.0, 0.45), (4.0, 0.40), (5.0, 0.45)]:
        r = runner.run(parameters={"top_assets_count": 3, "max_asset_weight": 0.33, "cushion_multiplier": mult, "gear_cap": cap}, evaluate_propr=True)
        print(f"  mult={mult}, cap={cap} | Ret: {r.metrics['total_return_pct']:>+6.2f}% | "
              f"Sharpe: {r.metrics['sharpe_ratio']:>5.3f} | MaxDD: {r.metrics['max_drawdown_pct']:>5.2f}% | "
              f"Worst SOD: {r.prop_firm['worst_daily_drawdown_pct']:>5.2f}% | "
              f"Days: {str(r.prop_firm['days_to_target']):>3} | Status: {r.prop_firm['status']}")

    print("\n--- 4. IS/OOS Split Validation on Best Candidate ---")
    # Test top_n=3, max_w=0.33 on 60% IS / 40% OOS
    from vectorflow.strategies.residual_fip_multi_factor import create_portfolio
    from vectorflow.backtest.metrics import calculate_performance_metrics, evaluate_prop_firm_barriers
    
    data = runner.load_data()
    n_bars = len(next(iter(data.values()))) if isinstance(data, dict) else len(data)
    split_idx = int(n_bars * 0.60)
    
    is_data = {k: v.iloc[:split_idx] for k, v in data.items()} if isinstance(data, dict) else data.iloc[:split_idx]
    oos_data = {k: v.iloc[split_idx:] for k, v in data.items()} if isinstance(data, dict) else data.iloc[split_idx:]
    
    params = runner.config.get("parameters", {}).copy()
    params.update({"top_assets_count": 3, "max_asset_weight": 0.33})
    
    pf_is = create_portfolio(is_data, params=params)
    m_is = calculate_performance_metrics(pf_is)
    b_is = evaluate_prop_firm_barriers(pf_is)
    
    pf_oos = create_portfolio(oos_data, params=params)
    m_oos = calculate_performance_metrics(pf_oos)
    b_oos = evaluate_prop_firm_barriers(pf_oos)
    
    print(f"  IS (60%):  Ret: {m_is['total_return_pct']:>+6.2f}% | Sharpe: {m_is['sharpe_ratio']:>5.3f} | MaxDD: {m_is['max_drawdown_pct']:>5.2f}% | Worst SOD: {b_is['worst_daily_drawdown_pct']:>5.2f}% | Status: {b_is['status']}")
    print(f"  OOS (40%): Ret: {m_oos['total_return_pct']:>+6.2f}% | Sharpe: {m_oos['sharpe_ratio']:>5.3f} | MaxDD: {m_oos['max_drawdown_pct']:>5.2f}% | Worst SOD: {b_oos['worst_daily_drawdown_pct']:>5.2f}% | Status: {b_oos['status']}")
    deg = m_oos['sharpe_ratio'] / max(m_is['sharpe_ratio'], 1e-9)
    print(f"  Degradation Ratio (OOS/IS): {deg:.3f} ({'PASS >= 0.60' if deg >= 0.60 else 'FAIL'})")

if __name__ == "__main__":
    main()
