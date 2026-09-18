#!/usr/bin/env python3
"""
Unit tests for NautilusTrader PCA Sprinter Strategy, Live Monitoring, and Balance Reconciliation.
"""

from datetime import datetime, timezone
import numpy as np
import pandas as pd
import pytest

from hyperbot.strategies.pca_sprinter import (
    PcaSprinterConfig,
    PcaSprinterStrategy,
    DEFAULT_INITIAL_CAPITAL,
    DEFAULT_STATIC_FLOOR,
    DEFAULT_TARGET_PROFIT_HALT,
    DEFAULT_GEAR_CAP,
    DEFAULT_DAILY_LOSS_LIMIT_BPS,
)
from hyperbot.execution.nodes.pca_sprinter_node import build_strategy_config, run_circuit_breaker_test, run_preflight_audit, main as node_main
from hyperbot.monitoring.account import (
    LiveAccountSnapshot,
    LiveMonitor,
    PositionSummary,
    DEFAULT_SAFETY_BUFFER,
    DEFAULT_PAYOUT_RATIO,
    calculate_ruin_probability,
    get_ruin_risk_label,
)
from hyperbot.validation.reconciliation import BalanceReconciliationEngine, ReconciliationMetrics


def test_pca_sprinter_config_defaults():
    """Verify configuration defaults align with Propr Classic 1-Step requirements."""
    cfg = PcaSprinterConfig()
    assert cfg.initial_capital == DEFAULT_INITIAL_CAPITAL
    assert cfg.static_floor == DEFAULT_STATIC_FLOOR
    assert cfg.target_profit_halt == DEFAULT_TARGET_PROFIT_HALT
    assert cfg.gear_cap == DEFAULT_GEAR_CAP
    assert cfg.daily_loss_limit_bps == DEFAULT_DAILY_LOSS_LIMIT_BPS
    assert cfg.cushion_multiplier == 4.0
    assert cfg.use_bear_sleeve is True
    assert cfg.rebalance_tolerance == 0.05
    assert len(cfg.instrument_ids) == 10


def test_pca_sprinter_strategy_instantiation():
    """Verify strategy instantiation and state attributes."""
    cfg = build_strategy_config(venue="BYBIT", capital=25000.0, gear_cap=0.75, use_bear_sleeve=True)
    strategy = PcaSprinterStrategy(cfg)
    assert strategy.cfg.venue == "BYBIT"
    assert strategy.sod_equity == 25000.0
    assert strategy.circuit_breaker_triggered is False
    assert strategy.target_reached is False
    assert strategy.current_gear == 0.0


def test_run_preflight_audit():
    """Verify preflight audit accepts valid capital and rejects breached capital."""
    valid_cfg = PcaSprinterConfig(initial_capital=25000.0, static_floor=23500.0)
    assert run_preflight_audit(valid_cfg, mode="paper") is True

    breached_cfg = PcaSprinterConfig(initial_capital=23000.0, static_floor=23500.0)
    assert run_preflight_audit(breached_cfg, mode="paper") is False


def test_circuit_breaker_stress():
    """Verify synthetic intraday drop triggers circuit breaker."""
    cfg = PcaSprinterConfig()
    strategy = PcaSprinterStrategy(cfg)
    success = run_circuit_breaker_test(strategy)
    assert success is True
    assert strategy.circuit_breaker_triggered is True


def test_live_monitoring_snapshot():
    """Verify operational risk monitor metrics and headroom calculations."""
    now = datetime.now(timezone.utc)
    snap = LiveAccountSnapshot(
        timestamp=now,
        equity=25500.0,
        static_floor=23500.0,
        target_profit=27500.0,
        session_sod_equity=25400.0,
        breaker_limit_bps=80,
        positions=[
            PositionSummary("ETHUSDT", "BUY", 0.5, 2500.0, 2550.0, 25.0, 0.05),
        ],
    )

    assert snap.cushion == 2000.0
    assert snap.target_distance == 2000.0
    assert snap.progress_pct == 20.0  # $500 gain out of $2500 target gain
    assert snap.session_pnl == 100.0
    assert abs(snap.session_pnl_bps - (100.0 / 25400.0) * 10000.0) < 1e-4
    # Breaker headroom should be session_pnl_bps - (-80)
    expected_headroom = snap.session_pnl_bps + 80.0
    assert abs(snap.breaker_headroom_bps - expected_headroom) < 1e-4

    monitor = LiveMonitor()
    text = monitor.render_terminal_dashboard(snap)
    assert "PROPR LIVE EXECUTION & RISK MONITOR" in text
    assert "$25,500.00" in text
    assert "ETHUSDT" in text


def test_balance_reconciliation_calculations():
    """Verify reconciliation engine computes tracking error, alpha drift, and correlation."""
    dates = pd.date_range("2025-01-01", periods=20, freq="1D", tz="UTC")
    # Base path
    base = 25000.0 * np.linspace(1.0, 1.05, 20)
    # Live path has slight drag
    live = base - np.linspace(0.0, 100.0, 20)

    s_base = pd.Series(base, index=dates)
    s_live = pd.Series(live, index=dates)

    engine = BalanceReconciliationEngine()
    metrics, df = engine.reconcile(live_equity=s_live, backtest_equity=s_base)

    assert metrics.days == 20
    assert metrics.alpha_drift_usd == -100.0
    assert metrics.live_final_equity == live[-1]
    assert metrics.backtest_final_equity == base[-1]
    assert metrics.daily_return_correlation > 0.90
    assert metrics.annualized_tracking_error >= 0.0
    assert metrics.max_equity_divergence_usd == 100.0

    report = engine.render_terminal_report(metrics)
    assert "BACKTEST VS. LIVE BALANCE RECONCILIATION AUDIT REPORT" in report
    assert "-100.00 USD" in report


def test_optimal_payout_and_ruin_risk_surplus():
    """Verify optimal payout computation and ruin reduction when equity exceeds safety buffer."""
    now = datetime.now(timezone.utc)
    snap = LiveAccountSnapshot(
        timestamp=now,
        equity=29715.35,
        static_floor=23500.0,
        safety_buffer=3000.0,
        payout_ratio=0.70,
    )

    # Cushion = 29,715.35 - 23,500 = 6,215.35
    assert abs(snap.cushion - 6215.35) < 1e-4
    # Excess cushion = 6,215.35 - 3,000 = 3,215.35
    assert abs(snap.excess_cushion - 3215.35) < 1e-4
    # Safe withdrawal = 3,215.35 * 0.70 = 2,250.745
    assert abs(snap.safe_withdrawal_amount - 2250.745) < 1e-4
    # Retained growth = 3,215.35 * 0.30 = 964.605
    assert abs(snap.retained_growth_amount - 964.605) < 1e-4
    # Post payout equity = 29,715.35 - 2,250.745 = 27,464.605
    assert abs(snap.post_payout_equity - 27464.605) < 1e-4
    # Post payout cushion = 27,464.605 - 23,500 = 3,964.605
    assert abs(snap.post_payout_cushion - 3964.605) < 1e-4
    # Post payout ruin risk is strictly lower than initial capital ruin risk (43%)
    assert snap.post_payout_ruin_probability < 0.15
    assert snap.current_ruin_probability < snap.post_payout_ruin_probability

    monitor = LiveMonitor()
    dashboard = monitor.render_terminal_dashboard(snap)
    assert "POINT-IN-TIME OPTIMAL CAPITAL PAYOUT & WITHDRAWAL ENGINE:" in dashboard
    assert "$      2,250.74 [SAFE TO WITHDRAW AT POINT t]" in dashboard
    assert "Post-Payout Equity:      $     27,464.60" in dashboard


def test_optimal_payout_and_ruin_risk_lockdown():
    """Verify payout engine enforces lockdown (zero withdrawal) when cushion is below safety buffer."""
    now = datetime.now(timezone.utc)
    snap = LiveAccountSnapshot(
        timestamp=now,
        equity=25450.0,
        static_floor=23500.0,
        safety_buffer=3000.0,
        payout_ratio=0.70,
    )

    # Cushion = 25,450 - 23,500 = 1,950 (< 3,000 safety threshold)
    assert snap.cushion == 1950.0
    assert snap.excess_cushion == 0.0
    assert snap.safe_withdrawal_amount == 0.0
    assert snap.retained_growth_amount == 0.0
    assert snap.post_payout_equity == 25450.0
    assert snap.post_payout_cushion == 1950.0

    monitor = LiveMonitor()
    dashboard = monitor.render_terminal_dashboard(snap)
    assert "LOCKDOWN - Cushion below $3,000 buffer" in dashboard
    assert "DO NOT WITHDRAW. Preserves capital to prevent risk of ruin." in dashboard


def test_ruin_probability_decay_monotonicity():
    """Verify analytical ruin probability decreases monotonically with larger cushion."""
    ruin_0 = calculate_ruin_probability(0.0)
    ruin_1500 = calculate_ruin_probability(1500.0)
    ruin_3000 = calculate_ruin_probability(3000.0)
    ruin_6000 = calculate_ruin_probability(6000.0)

    assert ruin_0 == 1.0
    # Calibrated to ~43% at 1500 buffer
    assert abs(ruin_1500 - 0.43) < 0.01
    assert ruin_1500 > ruin_3000 > ruin_6000
    assert ruin_6000 < 0.05

    label_safe = get_ruin_risk_label(0.01)
    label_crit = get_ruin_risk_label(0.45)
    assert "NEGLIGIBLE" in label_safe
    assert "CRITICAL" in label_crit


def test_pca_sprinter_node_check_payout_cli():
    """Verify node CLI supports auditing payout without starting execution loop."""
    exit_code = node_main(["--capital", "29715.35", "--check-payout", "--mode", "paper"])
    assert exit_code == 0
