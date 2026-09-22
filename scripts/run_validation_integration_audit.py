#!/usr/bin/env python3
"""
End-to-End Integration Audit of the Institutional Validation Framework
======================================================================
Runs the complete ``vectorflow.validation`` stack against a real, registered
strategy (default: ``residual_fip_multi_factor``) on real universe data loaded
through the canonical ``BacktestRunner`` orchestration path.

Coverage (Phase 2 layers 1-4):
    1. Research & Signal Edge  : decile monotonicity E[r|s], placebo falsification.
    2. Overfitting Controls    : purged K-fold leakage asserts, CPCV paths,
                                 Deflated Sharpe Ratio, PBO.
    3. Robustness & Regimes    : bull/bear + vol regime decomposition,
                                 parameter plateau audit.
    4. Execution & Latency     : execution delay sweep, friction breakeven curve.

Usage:
    PYTHONPATH=. python scripts/run_validation_integration_audit.py
    PYTHONPATH=. python scripts/run_validation_integration_audit.py --strategy residual_fip_multi_factor
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

from vectorflow.backtest.runner import BacktestRunner  # noqa: E402
from vectorflow.strategies.daily_multi_factor import extract_resampled_series  # noqa: E402
from vectorflow.strategies.residual_fip_multi_factor import (  # noqa: E402
    compute_residual_fip_allocations,
    compute_residual_fip_scores,
)
from vectorflow.validation.execution_sensitivity import (  # noqa: E402
    evaluate_execution_delay,
    evaluate_friction_sensitivity,
)
from vectorflow.validation.multiple_testing import (  # noqa: E402
    compute_deflated_sharpe_ratio,
    compute_probability_of_backtest_overfitting,
)
from vectorflow.validation.quant_validator import run_stress_test_analysis  # noqa: E402
from vectorflow.validation.purged_cv import (  # noqa: E402
    PurgedKFold,
    generate_cpcv_folds,
    run_cpcv_evaluation,
)
from vectorflow.validation.regime_robustness import (  # noqa: E402
    evaluate_parameter_plateau,
    evaluate_regime_robustness,
)
from vectorflow.validation.signal_diagnostics import (  # noqa: E402
    evaluate_signal_monotonicity,
    run_placebo_test,
)

# ── Audit hyper-parameters (declared, not tuned) ──────────────────────────────
PURGE_BARS: int = 2          # matches execution_lag_bars=1 with 1 bar of slack
EMBARGO_PCT: float = 0.02
N_SPLITS: int = 5
CPCV_GROUPS: int = 6
CPCV_TEST_GROUPS: int = 2
PLACEBO_SIMS: int = 500
RANDOM_SEED: int = 42


def _equity(portfolio) -> pd.Series:
    equity = portfolio.value()
    if isinstance(equity, pd.DataFrame):
        equity = equity.sum(axis=1)
    return equity


def _equity_returns(portfolio) -> pd.Series:
    return _equity(portfolio).pct_change().dropna()


def _annual_turnover(portfolio, equity: pd.Series) -> float:
    """
    Measured annual turnover = traded notional / mean equity / years, sourced
    directly from the executed order records (no assumed constant).
    """
    try:
        records = portfolio.orders.records_readable
        notional = float((records["Size"].abs() * records["Price"]).sum())
    except Exception:  # pragma: no cover - defensive against vbt API drift
        return float("nan")
    years = max(len(equity) / 365.25, 1e-9)
    return float(notional / max(float(equity.mean()), 1e-9) / years)


def _entering_exposure(portfolio, equity: pd.Series) -> Dict[str, pd.Series]:
    """
    Signed net and gross exposure (fraction of equity) actually carried *entering*
    each bar, sourced from the simulated position values. `asset_value[t]` is the
    end-of-bar position, so the exposure hit by a shock during bar t is the value
    held at t-1 -> shift(1).
    """
    asset_value = portfolio.asset_value(group_by=False)
    if isinstance(asset_value, pd.Series):
        asset_value = asset_value.to_frame()
    safe_equity = equity.replace(0.0, np.nan)
    net = (asset_value.sum(axis=1) / safe_equity).shift(1)
    gross = (asset_value.abs().sum(axis=1) / safe_equity).shift(1)
    return {"net": net, "gross": gross}


def _audit_purged_leakage(n_samples: int) -> Dict[str, Any]:
    """Programmatic proof of zero train/test overlap, purge and embargo."""
    cv = PurgedKFold(n_splits=N_SPLITS, purge_bars=PURGE_BARS, embargo_pct=EMBARGO_PCT)
    folds = []
    max_overlap = 0
    purge_violations = 0
    embargo_violations = 0
    embargo_bars = int(n_samples * EMBARGO_PCT)

    for train_idx, test_idx in cv.split(n_samples):
        train_set, test_set = set(train_idx), set(test_idx)
        max_overlap = max(max_overlap, len(train_set & test_set))

        test_start, test_end = test_idx[0], test_idx[-1] + 1
        purged = set(range(max(0, test_start - PURGE_BARS), test_start))
        embargoed = set(range(test_end, min(n_samples, test_end + embargo_bars)))

        purge_violations += len(train_set & purged)
        embargo_violations += len(train_set & embargoed)
        folds.append({
            "train_size": len(train_idx),
            "test_size": len(test_idx),
            "test_start": int(test_start),
            "test_end": int(test_end),
        })

    return {
        "n_splits": N_SPLITS,
        "purge_bars": PURGE_BARS,
        "embargo_pct": EMBARGO_PCT,
        "n_samples": n_samples,
        "train_test_overlap_count": max_overlap,
        "purge_violation_count": purge_violations,
        "embargo_violation_count": embargo_violations,
        "zero_leakage_verified": bool(
            max_overlap == 0 and purge_violations == 0 and embargo_violations == 0
        ),
        "folds": folds,
    }


def _audit_pbo_from_cpcv(asset_returns: pd.DataFrame) -> Dict[str, Any]:
    """
    PBO over the cross-sectional asset sleeve: for every CPCV fold, rank assets
    in-sample and check whether the IS-best asset underperforms the OOS median.
    """
    clean = asset_returns.dropna()
    n_samples = len(clean)
    folds = generate_cpcv_folds(
        n_samples=n_samples,
        n_groups=CPCV_GROUPS,
        k_test_groups=CPCV_TEST_GROUPS,
        purge_bars=PURGE_BARS,
        embargo_pct=EMBARGO_PCT,
    )

    is_matrix, oos_matrix = [], []
    for fold in folds:
        train_idx, test_idx = fold["train_indices"], fold["test_indices"]
        if len(train_idx) < 10 or len(test_idx) < 10:
            continue

        def _sharpe(block: np.ndarray) -> float:
            mu = np.mean(block, axis=0)
            sd = np.std(block, axis=0) + 1e-9
            return (mu / sd) * np.sqrt(365.25)

        is_matrix.append(_sharpe(clean.to_numpy()[train_idx]))
        oos_matrix.append(_sharpe(clean.to_numpy()[test_idx]))

    return compute_probability_of_backtest_overfitting(
        np.vstack(is_matrix), np.vstack(oos_matrix)
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strategy", default="residual_fip_multi_factor")
    parser.add_argument("--time-range", default=None)
    parser.add_argument(
        "--output",
        default="reports/validation_integration_audit.json",
        help="JSON report destination (relative to repo root).",
    )
    args = parser.parse_args()

    report: Dict[str, Any] = {"strategy": args.strategy}

    # ── 0. Canonical backtest orchestration ──────────────────────────────────
    runner = BacktestRunner(args.strategy, time_range=args.time_range)
    result = runner.run()
    params: Dict[str, Any] = dict(result.parameters or {})
    portfolio = result.portfolio
    data = runner.data

    strategy_returns = _equity_returns(portfolio)
    closes, volumes, fundings = extract_resampled_series(
        data, timeframe=str(params.get("timeframe", "1d"))
    )
    report["backtest_metrics"] = {
        k: float(v) for k, v in result.metrics.items() if isinstance(v, (int, float))
    }
    report["sample"] = {
        "n_bars": int(len(strategy_returns)),
        "start": str(strategy_returns.index[0]),
        "end": str(strategy_returns.index[-1]),
        "n_assets": int(closes.shape[1]),
        "timeframe": str(params.get("timeframe", "1d")),
    }

    # ── Layer 2: leakage asserts + CPCV paths + multiple testing ─────────────
    report["purged_kfold_leakage"] = _audit_purged_leakage(len(strategy_returns))
    report["cpcv"] = run_cpcv_evaluation(
        strategy_returns,
        n_groups=CPCV_GROUPS,
        k_test_groups=CPCV_TEST_GROUPS,
        purge_bars=PURGE_BARS,
        embargo_pct=EMBARGO_PCT,
    )
    report["deflated_sharpe_ratio"] = compute_deflated_sharpe_ratio(
        strategy_returns, n_trials=report["cpcv"]["total_combinations"]
    )
    asset_returns = closes.pct_change().fillna(0.0)
    report["probability_of_backtest_overfitting"] = _audit_pbo_from_cpcv(asset_returns)

    # ── Layer 1: signal edge diagnostics on the live factor score ────────────
    # NOTE: evaluate_signal_monotonicity / run_placebo_test apply tests.shift(-forward_bars)
    # internally, so `realized_returns` must be the contemporaneous bar returns indexed
    # by realization time (NOT pre-shifted), otherwise the alignment double-shifts.
    raw_scores = compute_residual_fip_scores(closes, volumes, fundings, params)
    realized_returns = closes.pct_change()
    # Two signal candidates: the raw blended factor score and the traded unit
    # allocation (the actual cross-sectional bet after risk parity / gating).
    unit_allocations = compute_residual_fip_allocations(closes, volumes, fundings, params)
    signal_inputs = {"raw_score": raw_scores, "unit_allocation": unit_allocations}

    report["signal_monotonicity_horizons"] = {
        f"{name}|{h}d": evaluate_signal_monotonicity(
            frame, realized_returns, n_bins=10, forward_bars=h
        )
        for name, frame in signal_inputs.items()
        for h in (1, 5)
    }
    report["placebo_tests"] = {
        f"{name}|{method}": run_placebo_test(
            frame,
            realized_returns,
            method=method,
            n_simulations=PLACEBO_SIMS,
            seed=RANDOM_SEED,
        )
        for name, frame in signal_inputs.items()
        for method in ("white_noise", "time_permute", "asset_shuffle")
    }

    # ── Layer 3: regime decomposition + parameter plateau ────────────────────
    btc_symbol = str(params.get("benchmark_symbol", "BTCUSDT"))
    benchmark_returns = closes[btc_symbol].pct_change().fillna(0.0)
    funding_series = fundings[btc_symbol] if btc_symbol in fundings.columns else None
    report["regime_robustness"] = evaluate_regime_robustness(
        strategy_returns, benchmark_returns, funding_series=funding_series
    )
    report["parameter_plateau"] = evaluate_parameter_plateau(
        portfolio_factory=runner.strategy_function,
        data=data,
        base_parameters=params,
        target_parameter="gear_cap",
    )

    # ── Layer 4: execution latency + friction ────────────────────────────────
    report["execution_delay"] = evaluate_execution_delay(
        portfolio_factory=runner.strategy_function,
        data=data,
        base_parameters=params,
    )
    measured_turnover = _annual_turnover(portfolio, _equity(portfolio))
    report["measured_annual_turnover"] = measured_turnover
    turnover_measured = bool(np.isfinite(measured_turnover) and measured_turnover > 0)
    audit_turnover = measured_turnover if turnover_measured else 12.0
    report["turnover_basis"] = "measured" if turnover_measured else "assumed_12x_fallback"
    report["friction_sensitivity"] = evaluate_friction_sensitivity(
        strategy_returns,
        annual_turnover=audit_turnover,
        returns_include_base_costs=True,
    )
    # Friction shock charged at the *measured* turnover, not the legacy flat daily fee.
    # The market dump is scaled by the MEASURED signed net exposure entering each bar
    # (a beta shock hits longs and shorts with opposite sign), scanned across every bar.
    # No fillna: the only NaN is bar 0 from shift(1), which strategy_returns already
    # excludes. Any other gap must trip the fail-closed check inside the engine.
    exposure = _entering_exposure(portfolio, _equity(portfolio))
    net_exposure = exposure["net"].reindex(strategy_returns.index)
    gross_exposure = exposure["gross"].reindex(strategy_returns.index)
    report["measured_exposure"] = {
        "net_mean": float(net_exposure.mean()),
        "net_min": float(net_exposure.min()),
        "net_max": float(net_exposure.max()),
        "gross_mean": float(gross_exposure.mean()),
        "gross_max": float(gross_exposure.max()),
    }
    report["stress_test"] = run_stress_test_analysis(
        strategy_returns,
        market_dump_shock=-0.15,
        fee_shock_multiplier=2.0,
        exposure_series=net_exposure,
        annual_turnover=audit_turnover,
    )
    # Gross-exposure variant: the conservative bound if every leg dumps together
    # (correlation breakdown where shorts do not hedge). Reported, not the headline.
    report["stress_test_gross_exposure"] = run_stress_test_analysis(
        strategy_returns,
        market_dump_shock=-0.15,
        fee_shock_multiplier=2.0,
        exposure_series=gross_exposure,
        annual_turnover=audit_turnover,
    )["flash_crash_stress"]

    out_path = ROOT / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, default=str))

    _print_summary(report, out_path)
    return 0


def _print_summary(report: Dict[str, Any], out_path: Path) -> None:
    def line(label: str, value: Any) -> None:
        print(f"  {label:<44} {value}")

    print(f"\n=== Validation Integration Audit: {report['strategy']} ===")
    m = report["backtest_metrics"]
    line("Total return", f"{m.get('total_return_pct', float('nan')):.2f}%")
    line("Sharpe", f"{m.get('sharpe_ratio', float('nan')):.3f}")
    line("Max drawdown", f"{m.get('max_drawdown_pct', float('nan')):.2f}%")

    print("\n[Layer 2] Overfitting controls")
    lk = report["purged_kfold_leakage"]
    line("Zero leakage verified", lk["zero_leakage_verified"])
    cpcv = report["cpcv"]
    line("CPCV paths", cpcv["total_combinations"])
    line("CPCV OOS Sharpe median", f"{cpcv['oos_sharpe_distribution']['median']:.3f}")
    line("CPCV OOS Sharpe p10", f"{cpcv['oos_sharpe_distribution']['percentile_10']:.3f}")
    line("CPCV % positive Sharpe paths", f"{cpcv['positive_sharpe_ratio'] * 100:.1f}%")
    dsr = report["deflated_sharpe_ratio"]
    line("DSR probability", f"{dsr['deflated_sharpe_ratio']:.4f}")
    line("DSR significant (>= 0.95)", dsr["is_statistically_significant"])
    pbo = report["probability_of_backtest_overfitting"]
    line("PBO (threshold)", f"{pbo['probability_of_backtest_overfitting']:.3f} (>{pbo['pbo_threshold']:.2f})")
    line("Is overfitted", pbo["is_overfitted"])

    print("\n[Layer 1] Signal edge")
    for horizon, sm in report["signal_monotonicity_horizons"].items():
        line(
            f"Spearman IC [{horizon}] (p={sm['p_value']:.3f})",
            f"{sm['spearman_ic']:.4f} mono={sm['monotonicity_score']:.2f} ok={sm['is_monotonic']}",
        )
    for method, res in report["placebo_tests"].items():
        line(
            f"Placebo [{method}] p-value",
            f"{res['empirical_p_value']:.4f} (passed={res['passed_placebo_falsification']})",
        )

    print("\n[Layer 3] Regime & parameter robustness")
    rr = report["regime_robustness"]
    line(
        "Bull / Bear Sharpe",
        f"{rr['trend_regimes']['bull_market']['sharpe_ratio']:.2f} / "
        f"{rr['trend_regimes']['bear_market']['sharpe_ratio']:.2f}",
    )
    trend = rr["trend_regimes"]
    line(
        "Bull / Bear log-return contribution",
        f"{trend['bull_log_return_contribution']:.3f} / {trend['bear_log_return_contribution']:.3f}",
    )
    line("Regime balanced", rr["is_regime_balanced"])
    pp = report["parameter_plateau"]
    line(f"Plateau [{pp['target_parameter']}] verdict", pp["verdict"])
    line("Plateau ratio", f"{pp['plateau_ratio']:.3f}")

    print("\n[Layer 4] Execution & friction")
    ed = report["execution_delay"]
    line("Latency decay ratio (+1 bar)", f"{ed['latency_decay_ratio']:.3f}")
    line(
        f"Worst-case decay ratio (<= +{ed['robustness_horizon_bars']} bars)",
        f"{ed['worst_case_decay_ratio']:.3f} (Sharpe {ed['worst_case_sharpe']:.3f} "
        f"@ +{ed['worst_case_additional_delay_bars']} bar)",
    )
    line("Latency robust (worst-case)", ed["is_latency_robust"])
    line("Baseline Sharpe SE (Mertens/Lo)", f"{ed['baseline_sharpe_standard_error']:.3f}")
    line(
        "Grid Sharpe spread",
        f"{ed['grid_sharpe_spread']:.3f} = {ed['grid_sharpe_spread_in_se']:.2f} SE "
        f"-> {ed['evidence_quality']}",
    )
    line("Monotonic decay across grid", ed["is_monotonic_decay"])
    fs = report["friction_sensitivity"]
    line(
        f"Annual turnover [{report['turnover_basis']}]",
        f"{report['measured_annual_turnover']:.2f}x equity/yr",
    )
    grid = f"{fs['friction_curve'][0]['multiplier']}x - {fs['friction_curve'][-1]['multiplier']}x"
    if fs["breakeven_reached"]:
        line("Breakeven friction multiplier", f"{fs['breakeven_multiplier']:.2f}x (within {grid})")
    else:
        line("Breakeven friction multiplier", f"NOT REACHED within {grid} (unmeasured)")
    line("Survives 2x baseline costs", fs["survives_2x_costs"])
    st = report["stress_test"]["friction_shock"]
    line("Friction shock drag basis", f"{st['drag_basis']} ({st['daily_drag'] * 10000:.3f} bps/day)")
    line("Friction-shocked CAGR", f"{st['shocked_cagr'] * 100:.2f}% profitable={st['remains_profitable']}")
    ex = report["measured_exposure"]
    line(
        "Measured entering exposure (net / gross)",
        f"mean {ex['net_mean']:.3f} [{ex['net_min']:.3f}, {ex['net_max']:.3f}] / "
        f"mean {ex['gross_mean']:.3f} max {ex['gross_max']:.3f}",
    )
    fc = report["stress_test"]["flash_crash_stress"]
    wc = fc["worst_case_shock"]
    line(
        f"Flash-crash worst-case [{fc['exposure_basis']}]",
        f"{fc['barrier_distance'] * 100:.2f}% vs {fc['static_drawdown_barrier'] * 100:.0f}% floor "
        f"-> survived={fc['survived_prop_barrier']} "
        f"(shock {wc['timestamp'][:10]}, exposure {wc['exposure_at_shock']:.3f}, "
        f"bar return {wc['shock_return_on_bar'] * 100:.2f}%)",
    )
    line(
        "  breach fraction over shock days",
        f"{fc['shock_day_breach_fraction'] * 100:.1f}% of {fc['shock_day_scan_points']} placements",
    )
    line("  midpoint placement (legacy)", f"{fc['midpoint_barrier_distance'] * 100:.2f}%")
    line("  baseline (unshocked)", f"{fc['baseline_barrier_distance'] * 100:.2f}%")
    gc = report["stress_test_gross_exposure"]
    line(
        "Flash-crash worst-case [gross, all legs dump]",
        f"{gc['barrier_distance'] * 100:.2f}% -> survived={gc['survived_prop_barrier']} "
        f"(breach fraction {gc['shock_day_breach_fraction'] * 100:.1f}%)",
    )

    print(f"\nReport written to {out_path}\n")


if __name__ == "__main__":
    raise SystemExit(main())
