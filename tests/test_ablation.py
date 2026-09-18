#!/usr/bin/env python3
"""
Unit tests for the Ablation & Feature Sensitivity Engine (backtest/ablation.py)
"""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import vectorbt as vbt

from backtest.ablation import (
    AblationEngine,
    AblationReport,
    AblationResult,
    SensitivityReport,
)
from backtest.runner import BacktestResult, BacktestRunner


def test_ablation_result_dataclass():
    """Verify AblationResult attributes and defaults."""
    res = AblationResult(
        name="Test",
        feature_toggled="use_feature_x",
        parameters={"use_feature_x": False},
        total_return_pct=15.5,
        sharpe_ratio=1.25,
        max_drawdown_pct=8.0,
        lowest_equity=24500.0,
        worst_sod_loss_pct=-1.5,
        floor_breach_count=0,
        prop_status="PASSED",
        delta_return=-5.0,
        delta_sharpe=-0.20,
        delta_max_dd=1.5,
        classification="ESSENTIAL",
    )
    assert res.name == "Test"
    assert res.delta_sharpe == -0.20
    assert res.classification == "ESSENTIAL"


def test_ablation_report_markdown_and_dataframe():
    """Verify AblationReport conversion to DataFrame and Markdown audit table."""
    baseline = AblationResult(
        name="Baseline",
        feature_toggled=None,
        parameters={},
        total_return_pct=50.0,
        sharpe_ratio=1.50,
        max_drawdown_pct=9.0,
        lowest_equity=24900.0,
        worst_sod_loss_pct=-2.0,
        floor_breach_count=0,
        prop_status="PASSED",
    )
    trial = AblationResult(
        name="- Without Sleeve",
        feature_toggled="use_orthogonal_bear_sleeve",
        parameters={"use_orthogonal_bear_sleeve": False},
        total_return_pct=40.0,
        sharpe_ratio=1.35,
        max_drawdown_pct=10.5,
        lowest_equity=24800.0,
        worst_sod_loss_pct=-2.5,
        floor_breach_count=0,
        prop_status="PASSED",
        delta_return=-10.0,
        delta_sharpe=-0.15,
        delta_max_dd=1.5,
        classification="ESSENTIAL",
    )

    report = AblationReport(
        strategy_name="test_strat",
        baseline=baseline,
        trials=[trial],
    )

    df = report.to_dataframe()
    assert len(df) == 2
    assert "Δ Sharpe" in df.columns
    assert "Classification" in df.columns

    md = report.to_markdown()
    assert "# Drop-One Feature Ablation Report: test_strat" in md
    assert "ESSENTIAL" in md
    assert "use_orthogonal_bear_sleeve" in md


def test_ablation_engine_feature_discovery():
    """Verify auto-discovery of boolean feature flags."""
    engine = AblationEngine("residual_fip_multi_factor", use_demo_data=False)
    features = engine.discover_ablation_features()
    assert isinstance(features, list)
    assert len(features) >= 3
    assert "use_orthogonal_bear_sleeve" in features
    assert "use_correlation_governor" in features


def test_ablation_engine_drop_one_demo():
    """Verify drop-one ablation runs successfully with demo data."""
    runner = BacktestRunner("residual_fip_multi_factor", use_demo_data=True)
    engine = AblationEngine("residual_fip_multi_factor", runner=runner, evaluate_propr=True)

    # Test targeted ablation of one feature
    report = engine.run_drop_one(features=["use_orthogonal_bear_sleeve"])
    assert report.strategy_name == "residual_fip_multi_factor"
    assert report.baseline is not None
    assert len(report.trials) == 1
    assert report.trials[0].feature_toggled == "use_orthogonal_bear_sleeve"
    assert report.trials[0].classification in ("ESSENTIAL", "NEUTRAL", "PRUNE_CANDIDATE")


def test_ablation_engine_sensitivity_sweep_demo():
    """Verify parameter sensitivity sweep runs successfully."""
    runner = BacktestRunner("residual_fip_multi_factor", use_demo_data=True)
    engine = AblationEngine("residual_fip_multi_factor", runner=runner, evaluate_propr=True)

    sweep_report = engine.run_sensitivity_sweep("bear_sleeve_scale", [0.00, 0.04])
    assert sweep_report.parameter_name == "bear_sleeve_scale"
    assert len(sweep_report.trials) == 2
    df = sweep_report.to_dataframe()
    assert "bear_sleeve_scale" in df.columns
