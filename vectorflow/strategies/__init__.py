from typing import Any, Callable, Dict
import vectorbt as vbt

from vectorflow.strategies import (
    adaptive_trend_reversion,
    daily_multi_factor,
    diversified_hold,
    emerald_reversion,
    pivot_trend,
    prop_firm_multi_factor,
    pca_dispersion,
    residual_fip_multi_factor,
    ts_momentum,
)

StrategyPortfolioFunction = Callable[[Any, Any], vbt.Portfolio]

STRATEGIES: Dict[str, StrategyPortfolioFunction] = {
    "adaptive_trend_reversion": adaptive_trend_reversion.create_portfolio,
    "daily_multi_factor": daily_multi_factor.create_portfolio,
    "diversified_hold": diversified_hold.create_portfolio,
    "emerald_reversion": emerald_reversion.create_portfolio,
    "pca_dispersion": pca_dispersion.create_portfolio,
    "pivot_trend": pivot_trend.create_portfolio,
    "prop_firm_multi_factor": prop_firm_multi_factor.create_portfolio,
    "residual_fip_multi_factor": residual_fip_multi_factor.create_portfolio,
    "ts_momentum": ts_momentum.create_portfolio,
}

STRATEGY_REGISTRY: Dict[str, StrategyPortfolioFunction] = STRATEGIES


def get_strategy(strategy_name: str) -> StrategyPortfolioFunction:
    """Retrieve a strategy portfolio creation function by name."""
    if strategy_name not in STRATEGIES:
        available = ", ".join(sorted(STRATEGIES.keys()))
        raise KeyError(f"Unknown strategy '{strategy_name}'. Available strategies: [{available}]")
    return STRATEGIES[strategy_name]


def list_strategies() -> list[str]:
    """List all registered strategy names."""
    return sorted(list(STRATEGIES.keys()))


def register_strategy(strategy_name: str, strategy_function: StrategyPortfolioFunction) -> None:
    """Register a new strategy function into the strategy registry."""
    STRATEGIES[strategy_name] = strategy_function


__all__ = [
    "adaptive_trend_reversion",
    "daily_multi_factor",
    "diversified_hold",
    "emerald_reversion",
    "pivot_trend",
    "prop_firm_multi_factor",
    "pca_dispersion",
    "residual_fip_multi_factor",
    "ts_momentum",
    "STRATEGIES",
    "STRATEGY_REGISTRY",
    "get_strategy",
    "list_strategies",
    "register_strategy",
]


