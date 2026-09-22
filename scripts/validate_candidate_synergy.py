#!/usr/bin/env python3
"""
Pre-Modification Strategy Candidate Validation Runner
===================================================
Executes mandatory Rule 7 quantitative validation battery:
1. Chronological Out-of-Sample (OOS) Holdout Split (70% IS / 30% OOS).
2. 1,000-iteration Stationary Block Bootstrap Monte Carlo (Politis & Romano 1994).
3. 1,000-run Prop Firm Knock-Out Barrier Simulation (Propr 1-Step & FTMO).
4. Rolling Walk-Forward Analysis (WFA) across changing regimes.
5. Exogenous Shock (-15% flash dump) & Elevated Friction Stress Testing.

Comparing:
- Baseline: config/residual_fip_multi_factor.yaml
- Candidate: Synergy Candidate from Deep Ablation Suite (#35)
"""
# ruff: noqa: E402

import json
import sys
from pathlib import Path
from typing import Any, Dict, Tuple
import pandas as pd

# Ensure project root is on path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from vectorflow.backtest.runner import BacktestRunner
from vectorflow.strategies.residual_fip_multi_factor import create_portfolio
from vectorflow.validation.oos_suite import (
    WalkForwardConfig,
    daily_returns_from_equity,
    performance_metrics,
    walk_forward_select,
)
from vectorflow.validation.quant_validator import (
    run_bootstrap_monte_carlo,
    run_prop_barrier_monte_carlo,
    run_stress_test_analysis,
)

# Institutional Validation Thresholds
MIN_OOS_STABILITY_RATIO: float = 0.60
MAX_OOS_DRAWDOWN_PROPR: float = 0.06
MAX_PROPR_RUIN_PROBABILITY: float = 0.00
MIN_PROPR_PASS_PROBABILITY: float = 0.85
MAX_DAILY_LOSS_LIMIT: float = 0.030

SYNERGY_CANDIDATE_PARAMS: Dict[str, Any] = {
    "momentum_spec": "multi_horizon",
    "forecast_cap": 1.5,
    "residual_momentum_window": 7,
    "top_assets_count": 3,
    "cushion_multiplier": 6.0,
    "gear_cap": 0.45,
}


def load_universe_data() -> Dict[str, pd.DataFrame]:
    runner = BacktestRunner("residual_fip_multi_factor", time_range=None)
    return runner.load_data()


def evaluate_daily_sod_drawdown(equity_series: pd.Series) -> Tuple[float, float, int]:
    daily_resampled = equity_series.resample("1D").last().dropna()
    daily_returns = daily_resampled.pct_change().dropna()
    worst_daily = float(daily_returns.min())
    breach_count = int((daily_returns < -MAX_DAILY_LOSS_LIMIT).sum())
    lowest_equity = float(equity_series.min())
    return worst_daily, lowest_equity, breach_count


def run_candidate_validation_suite():
    print("=" * 78)
    print("      MANDATORY PRE-MODIFICATION QUANTITATIVE VALIDATION BATTERY       ")
    print("=" * 78)
    
    data_dict = load_universe_data()
    n_assets = len(data_dict)
    n_bars = len(next(iter(data_dict.values())))
    print(f"[DATA] Loaded {n_assets} assets across {n_bars} hourly bars.\n")

    # 1. Backtest Full Sample for Baseline and Candidate
    print("-" * 78)
    print("RUNNING FULL SAMPLE COMPARISON (100% CAUSAL LAG, BYBIT FRICTION)")
    print("-" * 78)

    base_portfolio = create_portfolio(data_dict, {})
    cand_portfolio = create_portfolio(data_dict, SYNERGY_CANDIDATE_PARAMS)

    base_equity = base_portfolio.value()
    cand_equity = cand_portfolio.value()

    base_returns = daily_returns_from_equity(base_equity)
    cand_returns = daily_returns_from_equity(cand_equity)

    base_perf = performance_metrics(base_returns)
    cand_perf = performance_metrics(cand_returns)

    base_worst_sod, base_min_eq, base_breaches = evaluate_daily_sod_drawdown(base_equity)
    cand_worst_sod, cand_min_eq, cand_breaches = evaluate_daily_sod_drawdown(cand_equity)

    print("  BASELINE (config/residual_fip_multi_factor.yaml):")
    print(f"    Return: {base_perf['total_return']*100:+.2f}% | CAGR: {base_perf['annualized_return']*100:.2f}% | Sharpe: {base_perf['sharpe_ratio']:.3f}")
    print(f"    MaxDD:  {base_perf['max_drawdown']*100:.2f}% | Worst SOD: {base_worst_sod*100:+.2f}% | Lowest Equity: ${base_min_eq:,.2f}")
    print("  CANDIDATE (Multi-Horizon + ForecastCap 1.5 + ResMom 7d + Top3 + Gear 0.45):")
    print(f"    Return: {cand_perf['total_return']*100:+.2f}% | CAGR: {cand_perf['annualized_return']*100:.2f}% | Sharpe: {cand_perf['sharpe_ratio']:.3f}")
    print(f"    MaxDD:  {cand_perf['max_drawdown']*100:.2f}% | Worst SOD: {cand_worst_sod*100:+.2f}% | Lowest Equity: ${cand_min_eq:,.2f}\n")

    # -------------------------------------------------------------
    # PILLAR 1: CHRONOLOGICAL OUT-OF-SAMPLE (OOS) HOLDOUT (70% IS / 30% OOS)
    # -------------------------------------------------------------
    print("-" * 78)
    print("PILLAR 1: CHRONOLOGICAL OUT-OF-SAMPLE (OOS) HOLDOUT EVALUATION (70% IS / 30% OOS)")
    print("-" * 78)

    split_ratio = 0.30
    total_bars = n_bars
    split_bar = int(total_bars * (1.0 - split_ratio))

    is_data = {s: df.iloc[:split_bar].copy() for s, df in data_dict.items()}
    oos_data = {s: df.iloc[split_bar:].copy() for s, df in data_dict.items()}

    # Evaluate Baseline OOS
    base_is_pf = create_portfolio(is_data, {})
    base_oos_pf = create_portfolio(oos_data, {})
    base_is_ret = daily_returns_from_equity(base_is_pf.value())
    base_oos_ret = daily_returns_from_equity(base_oos_pf.value())
    base_is_perf = performance_metrics(base_is_ret)
    base_oos_perf = performance_metrics(base_oos_ret)
    base_stability = base_oos_perf["sharpe_ratio"] / max(base_is_perf["sharpe_ratio"], 1e-9)

    # Evaluate Candidate OOS
    cand_is_pf = create_portfolio(is_data, SYNERGY_CANDIDATE_PARAMS)
    cand_oos_pf = create_portfolio(oos_data, SYNERGY_CANDIDATE_PARAMS)
    cand_is_ret = daily_returns_from_equity(cand_is_pf.value())
    cand_oos_ret = daily_returns_from_equity(cand_oos_pf.value())
    cand_is_perf = performance_metrics(cand_is_ret)
    cand_oos_perf = performance_metrics(cand_oos_ret)
    cand_stability = cand_oos_perf["sharpe_ratio"] / max(cand_is_perf["sharpe_ratio"], 1e-9)

    print("  BASELINE Split:")
    print(f"    IS  (70%): Return {base_is_perf['total_return']*100:+.2f}% | Sharpe {base_is_perf['sharpe_ratio']:.3f} | MaxDD {base_is_perf['max_drawdown']*100:.2f}%")
    print(f"    OOS (30%): Return {base_oos_perf['total_return']*100:+.2f}% | Sharpe {base_oos_perf['sharpe_ratio']:.3f} | MaxDD {base_oos_perf['max_drawdown']*100:.2f}%")
    print(f"    Stability Ratio (OOS / IS): {base_stability:.3f}")

    print("  CANDIDATE Split:")
    print(f"    IS  (70%): Return {cand_is_perf['total_return']*100:+.2f}% | Sharpe {cand_is_perf['sharpe_ratio']:.3f} | MaxDD {cand_is_perf['max_drawdown']*100:.2f}%")
    print(f"    OOS (30%): Return {cand_oos_perf['total_return']*100:+.2f}% | Sharpe {cand_oos_perf['sharpe_ratio']:.3f} | MaxDD {cand_oos_perf['max_drawdown']*100:.2f}%")
    print(f"    Stability Ratio (OOS / IS): {cand_stability:.3f}")

    cand_oos_passed = bool(
        cand_stability >= MIN_OOS_STABILITY_RATIO
        and abs(cand_oos_perf["max_drawdown"]) <= MAX_OOS_DRAWDOWN_PROPR
        and cand_oos_perf["sharpe_ratio"] >= 1.20
    )
    print(f"  Pillar 1 Gate Verdict: [{'PASS' if cand_oos_passed else 'FAIL'}] (Stability >= 0.60 & OOS DD <= 6.0%)\n")

    # -------------------------------------------------------------
    # PILLAR 2: 1,000-RUN STATIONARY BLOCK BOOTSTRAP MONTE CARLO
    # -------------------------------------------------------------
    print("-" * 78)
    print("PILLAR 2: 1,000-RUN STATIONARY BLOCK BOOTSTRAP MONTE CARLO (POLITIS & ROMANO 1994)")
    print("-" * 78)

    base_mc = run_bootstrap_monte_carlo(base_returns, n_simulations=1000, seed=42)
    cand_mc = run_bootstrap_monte_carlo(cand_returns, n_simulations=1000, seed=42)

    print("  BASELINE:")
    print(f"    Auto Mean Block Length: {base_mc['mean_block_length_days']:.1f} days")
    print(f"    Sharpe 90% CI: [5th: {base_mc['sharpe_distribution']['percentile_5']:.2f}, Med: {base_mc['sharpe_distribution']['median']:.2f}, 95th: {base_mc['sharpe_distribution']['percentile_95']:.2f}]")
    print(f"    Drawdown VaR:  [Med: {base_mc['drawdown_distribution']['median_max_dd']*100:.2f}%, 95% VaR: {base_mc['drawdown_distribution']['var_95_max_dd']*100:.2f}%, 99% VaR: {base_mc['drawdown_distribution']['var_99_max_dd']*100:.2f}%]")
    print(f"    Timing Null p-value: {base_mc['empirical_p_value']:.4f}")

    print("  CANDIDATE:")
    print(f"    Auto Mean Block Length: {cand_mc['mean_block_length_days']:.1f} days")
    print(f"    Sharpe 90% CI: [5th: {cand_mc['sharpe_distribution']['percentile_5']:.2f}, Med: {cand_mc['sharpe_distribution']['median']:.2f}, 95th: {cand_mc['sharpe_distribution']['percentile_95']:.2f}]")
    print(f"    Drawdown VaR:  [Med: {cand_mc['drawdown_distribution']['median_max_dd']*100:.2f}%, 95% VaR: {cand_mc['drawdown_distribution']['var_95_max_dd']*100:.2f}%, 99% VaR: {cand_mc['drawdown_distribution']['var_99_max_dd']*100:.2f}%]")
    print(f"    Timing Null p-value: {cand_mc['empirical_p_value']:.4f}")

    cand_mc_passed = bool(
        cand_mc["is_statistically_significant"]
        and cand_mc["drawdown_distribution"]["var_99_max_dd"] <= 0.10
    )
    print(f"  Pillar 2 Gate Verdict: [{'PASS' if cand_mc_passed else 'FAIL'}] (p < 0.01 & 99% VaR <= 10.0%)\n")

    # -------------------------------------------------------------
    # PILLAR 3: PROP FIRM BARRIER KNOCK-OUT MONTE CARLO (1,000 RUNS)
    # -------------------------------------------------------------
    print("-" * 78)
    print("PILLAR 3: PROP FIRM KNOCK-OUT BARRIER SIMULATION (PROPR CLASSIC 1-STEP)")
    print("-" * 78)

    base_propr = run_prop_barrier_monte_carlo(
        daily_returns=base_returns,
        target_profit_pct=0.10,
        barrier_drawdown_pct=0.06,
        is_static_drawdown=True,
        n_simulations=1000,
        horizon_days=180,
        seed=42,
    )
    cand_propr = run_prop_barrier_monte_carlo(
        daily_returns=cand_returns,
        target_profit_pct=0.10,
        barrier_drawdown_pct=0.06,
        is_static_drawdown=True,
        n_simulations=1000,
        horizon_days=180,
        seed=42,
    )

    print("  BASELINE:")
    print(f"    P(Pass): {base_propr['pass_probability']*100:.1f}% | P(Ruin): {base_propr['ruin_probability']*100:.1f}% | P(Undecided): {base_propr['undecided_probability']*100:.1f}%")
    print(f"    Fastest 25% Time: {base_propr['pass_timeline_days']['fastest_25_percent']:.0f}d | Median Time: {base_propr['pass_timeline_days']['median']:.0f}d")

    print("  CANDIDATE:")
    print(f"    P(Pass): {cand_propr['pass_probability']*100:.1f}% | P(Ruin): {cand_propr['ruin_probability']*100:.1f}% | P(Undecided): {cand_propr['undecided_probability']*100:.1f}%")
    print(f"    Fastest 25% Time: {cand_propr['pass_timeline_days']['fastest_25_percent']:.0f}d | Median Time: {cand_propr['pass_timeline_days']['median']:.0f}d")

    cand_barrier_passed = bool(
        cand_propr["ruin_probability"] <= MAX_PROPR_RUIN_PROBABILITY
        and cand_propr["pass_probability"] >= MIN_PROPR_PASS_PROBABILITY
    )
    print(f"  Pillar 3 Gate Verdict: [{'PASS' if cand_barrier_passed else 'FAIL'}] (P(Ruin) == 0.0% & P(Pass) >= 85.0%)\n")

    # -------------------------------------------------------------
    # PILLAR 4: ROLLING WALK-FORWARD MODEL SELECTION (365d Train / 60d Test)
    # -------------------------------------------------------------
    print("-" * 78)
    print("PILLAR 4: ROLLING WALK-FORWARD ANALYSIS (365d TRAIN / 60d TEST)")
    print("-" * 78)

    candidates = {
        "baseline": base_returns,
        "synergy_candidate": cand_returns,
    }
    wf_config = WalkForwardConfig(train_days=365, test_days=60, min_folds=5)
    wf_res = walk_forward_select(candidates, config=wf_config, baseline="baseline")

    print(f"  Walk-Forward Folds: {wf_res['config']['n_folds']}")
    print(f"  Selected Model OOS Return: {wf_res['walk_forward']['total_return']*100:+.2f}% | Sharpe: {wf_res['walk_forward']['sharpe_ratio']:.3f} | MaxDD: {wf_res['walk_forward']['max_drawdown']*100:.2f}%")
    print(f"  Baseline Policy OOS Return: {wf_res['baseline_policy']['total_return']*100:+.2f}% | Sharpe: {wf_res['baseline_policy']['sharpe_ratio']:.3f} | MaxDD: {wf_res['baseline_policy']['max_drawdown']*100:.2f}%")
    print(f"  Delta Sharpe: {wf_res['delta_sharpe']:+.3f} | Delta MaxDD: {wf_res['delta_max_drawdown']*100:+.2f}%")
    print(f"  Folds Beating Baseline: {wf_res['folds_beating_baseline']}/{wf_res['config']['n_folds']}")
    print(f"  Selection Frequency: {wf_res['selection_frequency']}")
    print(f"  WFA Verdict: {wf_res['verdict']}")

    cand_wf_passed = bool(wf_res["delta_sharpe"] >= -0.05 and wf_res["walk_forward"]["sharpe_ratio"] >= 1.20)
    print(f"  Pillar 4 Gate Verdict: [{'PASS' if cand_wf_passed else 'FAIL'}]\n")

    # -------------------------------------------------------------
    # PILLAR 5: EXOGENOUS SHOCK & FRICTION STRESS TESTING
    # -------------------------------------------------------------
    print("-" * 78)
    print("PILLAR 5: EXOGENOUS SHOCK (-15% FLASH CRASH) & FRICTION SHOCK (2x FEES)")
    print("-" * 78)

    base_stress = run_stress_test_analysis(base_returns, market_dump_shock=-0.15, fee_shock_multiplier=2.0)
    cand_stress = run_stress_test_analysis(cand_returns, market_dump_shock=-0.15, fee_shock_multiplier=2.0)

    print("  BASELINE:")
    base_flash = base_stress["flash_crash_stress"]
    print(f"    Flash Crash MaxDD: {base_flash['max_drawdown_after_shock']*100:.2f}% (peak-to-trough, midpoint placement)")
    print(f"    Barrier Distance:  {base_flash['barrier_distance']*100:.2f}% [{base_flash['barrier_measure']}, worst-case shock day] (Survived: {base_flash['survived_prop_barrier']})")
    print(f"    2x Fee CAGR:       {base_stress['friction_shock']['shocked_cagr']*100:.2f}% | Sharpe: {base_stress['friction_shock']['shocked_sharpe']:.2f}")

    print("  CANDIDATE:")
    cand_flash = cand_stress["flash_crash_stress"]
    print(f"    Flash Crash MaxDD: {cand_flash['max_drawdown_after_shock']*100:.2f}% (peak-to-trough, midpoint placement)")
    print(f"    Barrier Distance:  {cand_flash['barrier_distance']*100:.2f}% [{cand_flash['barrier_measure']}, worst-case shock day] (Survived: {cand_flash['survived_prop_barrier']})")
    print(f"    2x Fee CAGR:       {cand_stress['friction_shock']['shocked_cagr']*100:.2f}% | Sharpe: {cand_stress['friction_shock']['shocked_sharpe']:.2f}")

    cand_stress_passed = bool(
        cand_stress["flash_crash_stress"]["survived_prop_barrier"]
        and cand_stress["friction_shock"]["remains_profitable"]
    )
    print(f"  Pillar 5 Gate Verdict: [{'PASS' if cand_stress_passed else 'FAIL'}]\n")

    # -------------------------------------------------------------
    # FINAL CERTIFICATION VERDICT
    # -------------------------------------------------------------
    all_passed = bool(
        cand_oos_passed
        and cand_mc_passed
        and cand_barrier_passed
        and cand_wf_passed
        and cand_stress_passed
        and cand_breaches == 0
    )

    print("=" * 78)
    print(f"FINAL CERTIFICATION STATUS: {'>>> PASSED ALL PILLARS <<<' if all_passed else '>>> REJECTED <<<'}")
    print("=" * 78)

    results_payload = {
        "candidate_params": SYNERGY_CANDIDATE_PARAMS,
        "all_passed": all_passed,
        "gates": {
            "oos_passed": cand_oos_passed,
            "mc_passed": cand_mc_passed,
            "barrier_passed": cand_barrier_passed,
            "walk_forward_passed": cand_wf_passed,
            "stress_passed": cand_stress_passed,
            "zero_daily_breaches": bool(cand_breaches == 0),
        },
        "full_sample": {
            "baseline": base_perf,
            "candidate": cand_perf,
        },
        "out_of_sample": {
            "baseline": {"is": base_is_perf, "oos": base_oos_perf, "stability": base_stability},
            "candidate": {"is": cand_is_perf, "oos": cand_oos_perf, "stability": cand_stability},
        },
        "monte_carlo": {
            "baseline": base_mc,
            "candidate": cand_mc,
        },
        "prop_barrier": {
            "baseline": base_propr,
            "candidate": cand_propr,
        },
        "walk_forward": wf_res,
        "stress_testing": {
            "baseline": base_stress,
            "candidate": cand_stress,
        },
    }

    out_path = PROJECT_ROOT / "reports" / "synergy_candidate_validation.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results_payload, f, indent=2, default=str)
    print(f"[REPORT] Saved full validation audit to: {out_path}\n")

    return results_payload


if __name__ == "__main__":
    run_candidate_validation_suite()
