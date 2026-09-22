from typing import Any, Callable, Dict
import vectorbt as vbt

from vectorflow.strategies import (
    adaptive_trend_reversion,
    daily_multi_factor,
    prop_firm_multi_factor,
    residual_fip_multi_factor,
)

StrategyPortfolioFunction = Callable[[Any, Any], vbt.Portfolio]

STRATEGIES: Dict[str, StrategyPortfolioFunction] = {
    "adaptive_trend_reversion": adaptive_trend_reversion.create_portfolio,
    "daily_multi_factor": daily_multi_factor.create_portfolio,
    "prop_firm_multi_factor": prop_firm_multi_factor.create_portfolio,
    "residual_fip_multi_factor": residual_fip_multi_factor.create_portfolio,
}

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
    "prop_firm_multi_factor",
    "residual_fip_multi_factor",
    "STRATEGIES",
    "get_strategy",
    "list_strategies",
    "register_strategy",
]


