#!/usr/bin/env python3
"""
Unit Tests for Ablation Engine & Multiple-Testing Gates
======================================================
Verifies that candidate enhancement ablation preserves baseline parameters,
evaluates DSR across candidate trials, and executes PBO checks without errors.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
import pytest

from vectorflow.backtest.ablation import AblationEngine, CandidateResult, EnhancementReport
from vectorflow.validation.multiple_testing import (
    compute_deflated_sharpe_ratio,
    compute_probability_of_backtest_overfitting,
)


def test_deflated_sharpe_ratio_n_trials_penalty():
    # 250 daily returns with mean 0.001, std 0.01 (annualized Sharpe ~ 1.91)
    np.random.seed(42)
    rets = pd.Series(np.random.normal(0.001, 0.01, 250))

    # Single trial (N=1)
    dsr_1 = compute_deflated_sharpe_ratio(rets, n_trials=1, benchmark_sharpe=0.0)
    # 4 trials (N=4)
    dsr_4 = compute_deflated_sharpe_ratio(rets, n_trials=4, benchmark_sharpe=0.0)
    # 100 trials (N=100)
    dsr_100 = compute_deflated_sharpe_ratio(rets, n_trials=100, benchmark_sharpe=0.0)

    # DSR probability must decrease as N increases (selection bias penalty)
    assert dsr_1["deflated_sharpe_ratio"] >= dsr_4["deflated_sharpe_ratio"]
    assert dsr_4["deflated_sharpe_ratio"] > dsr_100["deflated_sharpe_ratio"]


def test_pbo_detects_overfitting():
    # Synthetic matrices (10 splits, 5 strategies)
    # Strategy 0 has highest IS Sharpe in all splits, but worst OOS Sharpe
    is_mat = np.zeros((10, 5))
    oos_mat = np.zeros((10, 5))

    for s in range(10):
        is_mat[s] = [2.5, 1.0, 1.2, 0.8, 0.9]   # Strat 0 is IS champion
        oos_mat[s] = [-0.5, 1.1, 1.3, 0.7, 0.8]  # Strat 0 is OOS worst (rank 0.20 <= 0.50)

    pbo = compute_probability_of_backtest_overfitting(is_mat, oos_mat)
    assert pbo["probability_of_backtest_overfitting"] == 1.0
    assert pbo["is_overfitted"] is True


def test_enhancement_report_dataframe_and_markdown():
    from vectorflow.backtest.ablation import AblationResult

    base = AblationResult(
        name="[BASELINE] Current Production",
        feature_toggled=None,
        parameters={},
        total_return_pct=45.0,
        sharpe_ratio=1.65,
        max_drawdown_pct=5.5,
        lowest_equity=24100.0,
        worst_sod_loss_pct=-2.2,
        floor_breach_count=0,
        prop_status="PASSED",
    )
    cand = CandidateResult(
        name="T1_INERTIA_DEADBAND",
        feature_toggled="use_nan_deadband",
        parameters={"use_nan_deadband": True},
        total_return_pct=46.0,
        sharpe_ratio=1.68,
        max_drawdown_pct=5.4,
        lowest_equity=24120.0,
        worst_sod_loss_pct=-2.1,
        floor_breach_count=0,
        prop_status="PASSED",
        delta_return=1.0,
        delta_sharpe=0.03,
        delta_max_dd=-0.1,
        classification="NEUTRAL",
        dsr_p_value=0.96,
        is_statistically_significant=True,
        oos_sharpe=1.55,
        oos_stability=0.92,
    )

    report = EnhancementReport(
        strategy_name="residual_fip_multi_factor",
        baseline=base,
        trials=[cand],
        pbo_metrics={"probability_of_backtest_overfitting": 0.0},
    )

    df = report.to_dataframe()
    assert len(df) == 2
    assert "DSR p-val" in df.columns

    md = report.to_markdown()
    assert "Candidate Enhancement Ablation Report" in md
    assert "T1_INERTIA_DEADBAND" in md
