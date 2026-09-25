"""Dual-engine contract for vectorflow.sim (AGENTS.md Rules 3 and 8).

Real-path tests on the local data files: every registered signal must be causal
(prefix-invariant), and the research simulator must reconcile with NautilusTrader bar by
bar with the prop layer's branches (breaker, barrier, target) actually exercised.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from vectorflow.sim import SIGNALS, RunSpec, compute_signal, load_market, run_simulation
from vectorflow.sim.simulator import ledger_fill

UNIVERSE = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "DOGEUSDT", "LINKUSDT", "ADAUSDT"]


@pytest.mark.parametrize("name", sorted(SIGNALS))
def test_signal_is_prefix_invariant(name: str) -> None:
    params = {
        "residual_fip_multi_factor": {"benchmark_symbol": "BTCUSDT"},
        # The optional drawdown controls cover the superset code path (trend filter, continuous
        # forecast, covariance-based vol targeting) -- all must be prefix-invariant too.
        "funding_carry": {"n_per_side": 2, "long_trend_window": 20, "weighting": "zscore",
                          "portfolio_vol_target": 0.35, "cov_window": 20},
        "blend": {"components": [
            {"strategy": "ts_trend", "weight": 0.5, "universe": ["BTCUSDT", "ETHUSDT", "SOLUSDT"]},
            {"strategy": "funding_carry", "weight": 0.5, "params": {"n_per_side": 2}},
        ]},
        "residual_reversal": {"n_per_side": 2, "lookback": 2, "beta_window": 20, "vol_window": 20},
        "funding_timing": {"n_per_side": 2, "pre_hours": 2, "vol_window": 48},
    }.get(name, {})
    timeframe = "1h" if name == "funding_timing" else "1D"
    spec = RunSpec(name="causality", strategy=name, params=params, universe=UNIVERSE,
                   start="2025-03-01", end="2025-06-30", warmup_days=150)
    market = load_market(spec)
    full = compute_signal(name, market.frames(), params, timeframe)
    live = full.index[full.index >= spec.trade_start]
    checkpoints = live[np.linspace(0, len(live) - 1, 6).astype(int)]
    for ts in checkpoints:
        upto = int(market.close_time.get_indexer([ts])[0]) + 1
        truncated = compute_signal(name, market.frames(upto), params, timeframe)
        assert truncated.index[-1] == ts
        np.testing.assert_array_equal(truncated.iloc[-1].to_numpy(), full.loc[ts].to_numpy())


def test_engines_reconcile_with_prop_branches_exercised() -> None:
    pytest.importorskip("nautilus_trader")
    from hyperbot.backtest.target_weight_harness import run_nautilus
    from hyperbot.validation.parity import compare_engines

    # Tight limits so the breaker, a daily-loss barrier and the target all fire.
    spec = RunSpec.model_validate({
        "name": "parity_test", "strategy": "ts_trend", "params": {"fast_window": 5, "slow_window": 15},
        "universe": ["BTCUSDT", "ETHUSDT", "SOLUSDT"], "initial_cash": 25_000,
        "start": "2024-10-01", "end": "2025-04-30", "warmup_days": 40,
        "sizing": {"mode": "cppi", "cushion_multiplier": 8.0, "gear_cap": 1.5},
        "deadband": {"mode": "l1", "threshold": 0.02},
        "prop": {"max_loss_pct": 0.10, "daily_loss_pct": 0.04, "breaker_pct": 0.01,
                 "profit_target_pct": 0.05, "halt_on_target": False},
    })
    market = load_market(spec)
    weights = compute_signal(spec.strategy, market.frames(), spec.params, "1D")
    research = run_simulation(spec, market, weights)
    nautilus = run_nautilus(spec, market, weights)

    kinds = {e["event"] for e in research.events}
    assert {"breaker", "passed", "failed"} <= kinds, kinds
    report = compare_engines(research, nautilus, spec.initial_cash)
    assert report["verdict"] == "PASS", report


def test_engines_reconcile_on_point_in_time_universe() -> None:
    """Listed alignment: WIF lists mid-window; both engines must trade it only once listed."""
    pytest.importorskip("nautilus_trader")
    from hyperbot.backtest.target_weight_harness import run_nautilus
    from hyperbot.validation.parity import compare_engines

    spec = RunSpec.model_validate({
        "name": "listed_parity", "strategy": "funding_carry", "params": {"n_per_side": 2},
        "universe": ["BTCUSDT", "ETHUSDT", "SOLUSDT", "ORDIUSDT", "WIFUSDT", "TIAUSDT"], "alignment": "listed",
        "start": "2024-01-01", "end": "2024-04-30", "warmup_days": 60,
        "sizing": {"mode": "fixed", "gross_scale": 1.0}, "deadband": {"mode": "l1", "threshold": 0.02},
    })
    market = load_market(spec)
    wif = market.symbols.index("WIFUSDT")
    assert not market.tradable[0, wif] and market.tradable[-1, wif]
    weights = compute_signal(spec.strategy, market.frames(), spec.params, "1D")
    research = run_simulation(spec, market, weights)
    listing = market.close_time[np.argmax(market.tradable[:, wif])]
    assert (research.fills.loc[research.fills.symbol == "WIFUSDT", "ts"] >= listing).all()
    for mode in ("precomputed", "online"):
        report = compare_engines(research, run_nautilus(spec, market, weights, signal_mode=mode), spec.initial_cash)
        assert report["verdict"] == "PASS", (mode, report)


def test_engines_reconcile_across_archive_holes_and_delisting() -> None:
    """LUNA 2022: archive holes (listed, not quoted) and the May delisting (forced exit)."""
    pytest.importorskip("nautilus_trader")
    from hyperbot.backtest.target_weight_harness import run_nautilus
    from hyperbot.validation.parity import compare_engines

    spec = RunSpec.model_validate({
        "name": "holes_delisting", "strategy": "funding_carry", "params": {"n_per_side": 2},
        "universe": ["BTCUSDT", "ETHUSDT", "LUNAUSDT", "FTMUSDT", "GRTUSDT", "ATOMUSDT"],
        "alignment": "listed", "data_source": "binance_um",
        "start": "2022-02-01", "end": "2022-06-30", "warmup_days": 45,
        "sizing": {"mode": "fixed", "gross_scale": 1.0}, "deadband": {"mode": "l1", "threshold": 0.02},
    })
    market = load_market(spec)
    if not (market.tradable & ~market.quoted).any():
        pytest.skip("no archive holes in the local binance_um data")
    weights = compute_signal(spec.strategy, market.frames(), spec.params, "1D")
    research = run_simulation(spec, market, weights)
    rows = market.close_time.get_indexer(research.fills.ts)
    cols = [market.symbols.index(s) for s in research.fills.symbol]
    assert market.quoted[rows, cols].all()                       # never a fill on a hole
    assert "delisting" in set(research.fills.loc[research.fills.symbol == "LUNAUSDT", "reason"])
    for mode in ("precomputed", "online"):
        report = compare_engines(research, run_nautilus(spec, market, weights, signal_mode=mode), spec.initial_cash)
        assert report["verdict"] == "PASS", (mode, report)


def test_hourly_decisions_execute_with_delay() -> None:
    """A signal as fast as the execution delay must still trade (decisions were once overwritten
    by the next bar's decision before they came due, giving zero fills)."""
    pytest.importorskip("nautilus_trader")
    from hyperbot.backtest.target_weight_harness import run_nautilus
    from hyperbot.validation.parity import compare_engines

    spec = RunSpec.model_validate({
        "name": "hourly_delay", "strategy": "ts_trend", "params": {"fast_window": 6, "slow_window": 24,
                                                                   "allow_short": True},
        "universe": ["BTCUSDT", "ETHUSDT", "SOLUSDT"], "start": "2025-02-01", "end": "2025-02-20", "warmup_days": 3,
        "execution": {"signal_timeframe": "1h", "execution_delay_bars": 1},
        "sizing": {"mode": "fixed", "gross_scale": 1.0},
    })
    market = load_market(spec)
    weights = compute_signal(spec.strategy, market.frames(), spec.params, "1h")
    research = run_simulation(spec, market, weights)
    assert len(research.fills) > 20
    report = compare_engines(research, run_nautilus(spec, market, weights), spec.initial_cash)
    assert report["verdict"] == "PASS", report


def test_netting_ledger_reduce_and_flip() -> None:
    qty, avg = np.zeros(1), np.zeros(1)
    balance, _ = ledger_fill(0, 2.0, 100.0, 0.001, qty, avg, 1000.0, 1_000.0)    # open long 2 @ 100, fee 0.2
    balance, _ = ledger_fill(0, 1.0, 110.0, 0.001, qty, avg, 1000.0, balance)    # add 1 @ 110, fee 0.11
    assert avg[0] == pytest.approx(310.0 / 3.0)
    balance, _ = ledger_fill(0, -4.0, 120.0, 0.001, qty, avg, 1000.0, balance)   # close 3, flip short 1, fee 0.48
    assert qty[0] == -1.0 and avg[0] == 120.0
    assert balance == pytest.approx(1_000.0 - 0.2 - 0.11 - 0.48 + 3 * (120.0 - 310.0 / 3.0))
    balance, _ = ledger_fill(0, 1.0, 90.0, 0.001, qty, avg, 1000.0, balance)     # close short: +30, fee 0.09
    assert qty[0] == 0.0 and avg[0] == 0.0
    assert balance == pytest.approx(1_000.0 - 0.88 + 50.0 + 30.0)


def test_same_bar_execution_is_labelled() -> None:
    spec = RunSpec(name="lag0", strategy="ts_trend", universe=["BTCUSDT"], start="2025-01-01",
                   end="2025-02-28", warmup_days=60, execution={"execution_delay_bars": 0})
    result = run_simulation(spec)
    assert result.summary["execution_label"] == "UNREALISTIC (SAME-BAR LOOKAHEAD BIAS)"
    assert isinstance(result.records.index, pd.DatetimeIndex)
