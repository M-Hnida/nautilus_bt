#!/usr/bin/env python3
"""
Explicit Strategy Portfolio Builder and Registry.
Statically registers and manages all trading strategies without dynamic imports.
"""

from typing import Any, Callable, Dict, List, Optional
import pandas as pd
import vectorbt as vbt

from vectorflow.core.config_manager import load_strategy_config

# Static Strategy Imports
from vectorflow.strategies import (
    daily_multi_factor,
    diversified_hold,
    liquidation_flush,
    paa,
    prop_firm_multi_factor,
    risk_parity,
    supertrend_kalman,
    ts_momentum,
    vaa,
    xsm,
)

StrategyPortfolioFunction = Callable[[Any, Optional[Dict[str, Any]]], vbt.Portfolio]

STRATEGY_REGISTRY: Dict[str, StrategyPortfolioFunction] = {
    "daily_multi_factor": daily_multi_factor.create_portfolio,
    "diversified_hold": diversified_hold.create_portfolio,
    "liquidation_flush": liquidation_flush.create_portfolio,
    "paa": paa.create_portfolio,
    "prop_firm_multi_factor": prop_firm_multi_factor.create_portfolio,
    "risk_parity": risk_parity.create_portfolio,
    "supertrend_kalman": supertrend_kalman.create_portfolio,
    "ts_momentum": ts_momentum.create_portfolio,
    "vaa": vaa.create_portfolio,
    "xsm": xsm.create_portfolio,
}


def get_available_strategies() -> List[str]:
    """Get sorted list of available registered strategy names."""
    return sorted(list(STRATEGY_REGISTRY.keys()))


def get_default_parameters(strategy_name: str) -> Dict[str, Any]:
    """Get default parameters for a strategy from its configuration file."""
    try:
        config = load_strategy_config(strategy_name)
        return config.get("parameters", {})
    except FileNotFoundError:
        return {}


def get_optimization_grid(strategy_name: str) -> Dict[str, Any]:
    """Get the parameter optimization grid for a strategy from its config file."""
    try:
        config = load_strategy_config(strategy_name)
        return config.get("optimization_grid", {})
    except FileNotFoundError:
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
