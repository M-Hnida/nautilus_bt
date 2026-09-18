#!/usr/bin/env python3
"""
Explicit Strategy Portfolio Builder and Registry.
Statically registers and manages all trading strategies without dynamic imports.
"""

from typing import Any, Callable, Dict, List, Optional
import vectorbt as vbt

from vectorflow.core.config_manager import load_strategy_config

import vectorflow.strategies as strategy_modules
from vectorflow.strategies import STRATEGIES

StrategyPortfolioFunction = Callable[[Any, Optional[Dict[str, Any]]], vbt.Portfolio]

STRATEGY_REGISTRY: Dict[str, StrategyPortfolioFunction] = dict(STRATEGIES)


def register_strategy(name: str, strategy_function: StrategyPortfolioFunction) -> None:
    """Register a strategy portfolio creation function explicitly in the registry."""
    STRATEGY_REGISTRY[name] = strategy_function


def get_available_strategies() -> List[str]:
    """Get sorted list of available registered strategy names."""
    return sorted(list(STRATEGY_REGISTRY.keys()))


def get_default_parameters(strategy_name: str) -> Dict[str, Any]:
    """Get default parameters for a strategy from config file or directly from strategy module."""
    try:
        config = load_strategy_config(strategy_name)
        if "parameters" in config and config["parameters"]:
            return config["parameters"]
    except FileNotFoundError:
        pass

    mod = getattr(strategy_modules, strategy_name, None)
    if mod is not None and hasattr(mod, "DEFAULT_PARAMETERS"):
        return dict(getattr(mod, "DEFAULT_PARAMETERS"))

    return {}


def get_optimization_grid(strategy_name: str) -> Dict[str, Any]:
    """Get the parameter optimization grid from config file or strategy module."""
    try:
        config = load_strategy_config(strategy_name)
        if "optimization_grid" in config and config["optimization_grid"]:
            return config["optimization_grid"]
    except FileNotFoundError:
        pass

    mod = getattr(strategy_modules, strategy_name, None)
    if mod is not None and hasattr(mod, "OPTIMIZATION_GRID"):
        return dict(getattr(mod, "OPTIMIZATION_GRID"))

    return {}


def get_strategy_info() -> Dict[str, Dict[str, Any]]:
    """Get summary information about all registered strategies."""
    info = {}
    for name in get_available_strategies():
        default_parameters = get_default_parameters(name)
        optimization_grid = get_optimization_grid(name)

        info[name] = {
            "name": name,
            "has_optimization_grid": bool(optimization_grid),
            "number_of_parameters": len(optimization_grid),
            "default_parameters": default_parameters,
        }
    return info


def create_portfolio(
    strategy_name: str,
    data: Any,
    parameters: Optional[Dict[str, Any]] = None,
) -> vbt.Portfolio:
    """
    Instantiate and return a VectorBT portfolio for the specified strategy.

    Args:
        strategy_name: Name of registered strategy
        data: OHLCV DataFrame or dict of DataFrames
        parameters: Strategy parameters (falls back to defaults from config if None)

    Returns:
        vbt.Portfolio instance

    Raises:
        ValueError: If strategy_name is not in the registry
    """
    if strategy_name not in STRATEGY_REGISTRY:
        available_names = ", ".join(get_available_strategies())
        raise ValueError(
            f"Unknown strategy '{strategy_name}'. Available strategies: [{available_names}]"
        )

    portfolio_function = STRATEGY_REGISTRY[strategy_name]

    if parameters is None:
        parameters = get_default_parameters(strategy_name)

    return portfolio_function(data, parameters)

