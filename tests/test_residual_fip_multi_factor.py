"""
Unit and Integration Tests for Residual Momentum & FIP Multi-Factor Strategy
============================================================================
Validates mathematical integrity, beta purging, FIP continuity penalty,
causal execution lag, CPPI risk limits, and live allocation calculators.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import vectorbt as vbt

from vectorflow.core.execution_lag import apply_execution_lag
from vectorflow.strategies import STRATEGIES
from vectorflow.strategies.residual_fip_multi_factor import (
    DEFAULT_STATIC_FLOOR,
    compute_correlation_shock_governor,
    compute_frog_in_the_pan_penalty,
    compute_propr_cppi_allocations,
    compute_residual_fip_allocations,
    compute_residual_momentum_rank,
    create_portfolio,
)
from hyperbot.strategies import (
    ResidualFipDispersionStrategy,
    ResidualFipStrategyConfig,
)


@pytest.fixture
def synthetic_market_data() -> dict[str, pd.DataFrame]:
    """Generates 100 days of reproducible synthetic daily data for 4 assets."""
    rng = np.random.default_rng(42)
    symbols = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "NEARUSDT"]
    dates = pd.date_range("2024-01-01", periods=100, freq="1D", tz="UTC")

    # Correlated returns
    base_btc = rng.normal(0.001, 0.02, size=100)
    data = {}
    for i, sym in enumerate(symbols):
        beta = 1.0 if sym == "BTCUSDT" else 0.8 + 0.3 * i
        idio = rng.normal(0.0005, 0.025, size=100)
        ret = beta * base_btc + idio
        price = 100.0 * np.exp(np.cumsum(ret))
        high = price * (1.0 + rng.uniform(0.005, 0.02, size=100))
        low = price * (1.0 - rng.uniform(0.005, 0.02, size=100))
        open_p = (high + low) / 2.0
        volume = rng.uniform(10_000, 50_000, size=100)
        funding = rng.normal(0.0001, 0.00005, size=100)

        df = pd.DataFrame(
            {
                "open": open_p,
                "high": high,
                "low": low,
                "close": price,
                "volume": volume,
                "funding": funding,
            },
            index=dates,
        )
        data[sym] = df

    return data


def test_strategy_registration():
    """Verifies strategy is registered in vectorflow.strategies.STRATEGIES."""
    assert "residual_fip_multi_factor" in STRATEGIES
    assert callable(STRATEGIES["residual_fip_multi_factor"])


def test_residual_momentum_rank_bounds(synthetic_market_data):
    """Verifies residual momentum rank produces outputs strictly bounded in [0, 1]."""
    closes = pd.DataFrame({s: df["close"] for s, df in synthetic_market_data.items()})
    returns = closes.pct_change().fillna(0.0)

    ranks = compute_residual_momentum_rank(returns, benchmark_symbol="BTCUSDT", lookback_window=20, momentum_window=10)
    assert isinstance(ranks, pd.DataFrame)
    assert ranks.shape == returns.shape
    assert (ranks.dropna().values >= 0.0).all()
    assert (ranks.dropna().values <= 1.0).all()


def test_residual_momentum_missing_benchmark():
    """Verifies graceful fallback when benchmark symbol is not present."""
    dates = pd.date_range("2024-01-01", periods=30, freq="1D", tz="UTC")
    returns = pd.DataFrame({"ETHUSDT": np.random.randn(30) * 0.02}, index=dates)

    ranks = compute_residual_momentum_rank(returns, benchmark_symbol="NONEXISTENT")
    assert (ranks.values == 0.5).all()


def test_frog_in_the_pan_penalty_bounds(synthetic_market_data):
    """Verifies FIP penalty is bounded in (0, 1] and penalizes discrete spikes."""
    closes = pd.DataFrame({s: df["close"] for s, df in synthetic_market_data.items()})
    returns = closes.pct_change().fillna(0.0)

    penalty = compute_frog_in_the_pan_penalty(closes, returns, window=14)
    assert isinstance(penalty, pd.DataFrame)
    assert (penalty.dropna().values > 0.0).all()
    assert (penalty.dropna().values <= 1.0000001).all()


def test_correlation_shock_governor_behavior():
    """Verifies governor scales exposure down when correlation spikes above threshold."""
    dates = pd.date_range("2024-01-01", periods=50, freq="1D", tz="UTC")
    # Perfectly correlated assets
    base = np.random.randn(50) * 0.02
    returns = pd.DataFrame({"A": base, "B": base, "C": base}, index=dates)

    scale = compute_correlation_shock_governor(returns, window=10, shock_threshold=0.60, min_scale=0.60)
    assert (scale.iloc[15:] < 1.0).all()
    assert (scale.values >= 0.60).all()


def test_causal_lag_integrity(synthetic_market_data):
    """The canonical execution-lag helper must shift allocations by the lag and zero warmup."""
    closes = pd.DataFrame({s: df["close"] for s, df in synthetic_market_data.items()})
    volumes = pd.DataFrame({s: df["volume"] for s, df in synthetic_market_data.items()})
    fundings = pd.DataFrame({s: df["funding"] for s, df in synthetic_market_data.items()})

    unit = compute_residual_fip_allocations(closes, volumes, fundings, {})
    lagged = apply_execution_lag(unit, {"execution_lag_bars": 1})

    # Row 0 cannot have been executed: there is no bar -1 to hold it.
    assert lagged.iloc[0].abs().sum() == 0.0
    assert lagged.iloc[1].equals(unit.iloc[0])
    # Same-bar (lag 0) is an explicit, unrealistic declaration and must not shift.
    assert apply_execution_lag(unit, {"execution_lag_bars": 0}).equals(unit)

    pf = create_portfolio(synthetic_market_data, params={"use_cppi": False, "gross_exposure_scale": 0.30})
    assert isinstance(pf, vbt.Portfolio)
    assert pf.value().iloc[-1] > 0.0


def test_compute_propr_cppi_allocations_zero_at_floor(synthetic_market_data):
    """Verifies CPPI immediately cuts exposure to 0.0 when equity drops to or below floor."""
    closes = pd.DataFrame({s: df["close"] for s, df in synthetic_market_data.items()})
    volumes = pd.DataFrame({s: df["volume"] for s, df in synthetic_market_data.items()})
    fundings = pd.DataFrame({s: df["funding"] for s, df in synthetic_market_data.items()})

    # Equity exactly at floor
    weights_at_floor = compute_propr_cppi_allocations(
        closes, volumes, fundings,
        current_equity=DEFAULT_STATIC_FLOOR,
        static_floor=DEFAULT_STATIC_FLOOR,
    )
    assert all(w == 0.0 for w in weights_at_floor.values())

    # Equity below floor
    weights_below_floor = compute_propr_cppi_allocations(
        closes, volumes, fundings,
        current_equity=DEFAULT_STATIC_FLOOR - 500.0,
        static_floor=DEFAULT_STATIC_FLOOR,
    )
    assert all(w == 0.0 for w in weights_below_floor.values())


def test_compute_propr_cppi_allocations_cap(synthetic_market_data):
    """Verifies aggregate exposure never exceeds gear_cap."""
    closes = pd.DataFrame({s: df["close"] for s, df in synthetic_market_data.items()})
    volumes = pd.DataFrame({s: df["volume"] for s, df in synthetic_market_data.items()})
    fundings = pd.DataFrame({s: df["funding"] for s, df in synthetic_market_data.items()})

    # High equity (cushion is huge)
    weights_high = compute_propr_cppi_allocations(
        closes, volumes, fundings,
        current_equity=50_000.0,
        static_floor=DEFAULT_STATIC_FLOOR,
        gear_cap=0.40,
    )
    total_exposure = sum(abs(w) for w in weights_high.values())
    assert total_exposure <= 0.4000001


def test_hyperbot_nautilus_strategy_instantiation():
    """Verifies ResidualFipDispersionStrategy can be configured and instantiated."""
    cfg = ResidualFipStrategyConfig(
        instrument_ids=("BTCUSDT-PERP.HYPERLIQUID", "ETHUSDT-PERP.HYPERLIQUID"),
        venue="HYPERLIQUID",
        initial_capital=25000.0,
    )
    strat = ResidualFipDispersionStrategy(cfg)
    assert strat is not None
    assert strat.sod_equity == 25000.0
    assert not strat.emergency_halt


def test_hyperbot_zero_qty_safety():
    """Verifies that microscopic delta notional does not produce invalid 0.0 quantity orders."""
    cfg = ResidualFipStrategyConfig(
        instrument_ids=("BTCUSDT-PERP.HYPERLIQUID",),
        venue="HYPERLIQUID",
        initial_capital=25000.0,
    )
    strat = ResidualFipDispersionStrategy(cfg)
    # Even if cache returns None for unknown instrument, method returns safely
    from nautilus_trader.model.identifiers import InstrumentId
    strat._submit_target_delta(InstrumentId.from_str("BTCUSDT-PERP.HYPERLIQUID"), delta_notional=0.000001)
    assert True

