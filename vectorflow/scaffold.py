#!/usr/bin/env python3
"""
VectorFlow Strategy Scaffolding Engine
======================================
Automates the creation, configuration, and registration of new quantitative strategies.
Eliminates boilerplate and friction while enforcing:
- Causal execution lag (.shift(1))
- Explicit static registration without dynamic imports
- Automatic matching config YAML generation
"""

from __future__ import annotations
import re
from pathlib import Path
from typing import Any, Dict, List, Optional
import yaml

from vectorflow.core.paths import CONFIG_DIRECTORY

ROOT_DIRECTORY = Path(__file__).resolve().parent.parent
STRATEGIES_DIRECTORY = ROOT_DIRECTORY / "vectorflow" / "strategies"
STRATEGIES_INIT_FILE = STRATEGIES_DIRECTORY / "__init__.py"

STRATEGY_TEMPLATE = '''#!/usr/bin/env python3
"""
{title_name} Quantitative Strategy
{title_underline}
Economic Thesis:
    [Describe the underlying market inefficiency, risk premium, or behavioral
    anomaly that this strategy captures. e.g. Cross-sectional momentum, mean-reversion
    after capitulation flushes, or funding carry harvesting.]

Execution Realism:
    Strictly causal 1-bar execution lag (.shift(1)), realistic taker fees (5 bps),
    and execution on subsequent bar open/close.
"""

from __future__ import annotations
from typing import Any, Dict, Optional, Union
import numpy as np
import pandas as pd
import vectorbt as vbt

from vectorflow.core.indicators import (
    compute_rsi,
    compute_kama_distance,
    apply_inertia_deadband,
)

# Default Strategy Parameters (Plain Python Defaults)
DEFAULT_PARAMETERS: Dict[str, Any] = {{
    "fast_window": 10,
    "slow_window": 30,
    "rsi_window": 14,
    "rsi_oversold": 30.0,
    "rsi_overbought": 70.0,
    "target_volatility": 0.15,
    "rebalance_tolerance": 0.05,
    "fee_rate": 0.00055,
    "slippage": 0.0001,
    "initial_cash": 10000.0,
}}

# Optimization Grid for Hyperparameter Exploration
OPTIMIZATION_GRID: Dict[str, List[Any]] = {{
    "fast_window": [5, 10, 15, 20],
    "slow_window": [20, 30, 50, 100],
    "rsi_window": [7, 14, 21],
}}


def create_portfolio(
    data: Union[pd.DataFrame, Dict[str, pd.DataFrame]],
    parameters: Optional[Dict[str, Any]] = None,
) -> vbt.Portfolio:
    """
    Generate VectorBT portfolio for {strategy_name}.

    Args:
        data: Single asset OHLCV DataFrame or dictionary of DataFrames.
        parameters: Strategy parameter overrides.

    Returns:
        vbt.Portfolio instance with strictly causal execution.
    """
    params = dict(DEFAULT_PARAMETERS)
    if parameters:
        params.update(parameters)

    fee_rate = float(params.get("fee_rate", 0.00055))
    slippage = float(params.get("slippage", 0.0001))
    initial_cash = float(params.get("initial_cash", 10000.0))
    fast_window = int(params.get("fast_window", 10))
    slow_window = int(params.get("slow_window", 30))
    rsi_window = int(params.get("rsi_window", 14))
    rsi_oversold = float(params.get("rsi_oversold", 30.0))
    rebalance_tolerance = float(params.get("rebalance_tolerance", 0.05))

    # Support single DataFrame or dictionary of DataFrames
    if isinstance(data, dict):
        close_series = {{sym: df["close"] for sym, df in data.items() if "close" in df}}
        close_panel = pd.DataFrame(close_series).dropna(how="all")
    else:
        close_panel = data["close"].to_frame(name="ASSET") if "close" in data else data

    # 1. Indicator Calculation
    fast_sma = close_panel.rolling(window=fast_window, min_periods=fast_window).mean()
    slow_sma = close_panel.rolling(window=slow_window, min_periods=slow_window).mean()
    trend_signal = (fast_sma > slow_sma).astype(float)

    # 2. Capitulation Reversion Filter
    rsi = compute_rsi(close_panel, window=rsi_window)
    reversion_signal = (rsi < rsi_oversold).astype(float)

    # 3. Blended Desired Allocation
    raw_weights = 0.70 * trend_signal + 0.30 * reversion_signal
    
    # Normalize weights across assets if multi-asset
    if raw_weights.shape[1] > 1:
        row_sums = raw_weights.sum(axis=1).replace(0, np.nan)
        normalized_weights = raw_weights.div(row_sums, axis=0).fillna(0.0)
    else:
        normalized_weights = raw_weights

    # 4. Inertia Deadband (Carver churn filter)
    smoothed_weights = apply_inertia_deadband(normalized_weights, tolerance=rebalance_tolerance)

    # 5. STRICT CAUSAL EXECUTION: Shift desired positions by 1 bar
    execution_weights = smoothed_weights.shift(1).fillna(0.0)

    # 6. Build VectorBT Portfolio
    portfolio = vbt.Portfolio.from_orders(
        close=close_panel,
        size=execution_weights,
        size_type="targetpercent",
        init_cash=initial_cash,
        fees=fee_rate,
        slippage=slippage,
        call_seq="auto",
    )

    return portfolio
'''


def validate_strategy_name(name: str) -> str:
    """Validate that the strategy name is a valid snake_case Python identifier."""
    cleaned_name = name.strip().lower()
    if not re.match(r"^[a-z][a-z0-9_]*$", cleaned_name):
        raise ValueError(
            f"Invalid strategy name '{name}'. Must start with a lowercase letter "
            f"and contain only lowercase alphanumeric characters and underscores."
        )
    return cleaned_name


def update_strategies_init_file(strategy_name: str) -> None:
    """
    Safely update vectorflow/strategies/__init__.py to import and export the new strategy.
    """
    content = STRATEGIES_INIT_FILE.read_text(encoding="utf-8")

    # Check if already imported
    if f"    {strategy_name}," in content:
        return

    # 1. Insert into imports: from vectorflow.strategies import ( ... )
    import_pattern = r"(from vectorflow\.strategies import \([\s\S]*?\n\))"
    match = re.search(import_pattern, content)
    if not match:
        raise ValueError("Could not find 'from vectorflow.strategies import (' block in __init__.py")

    import_block = match.group(1)
    new_import_block = import_block[:-1].rstrip() + f"\n    {strategy_name},\n)"
    content = content.replace(import_block, new_import_block)

    # 2. Insert into STRATEGIES map: "name": name.create_portfolio,
    strategies_pattern = r"(STRATEGIES: Dict\[str, StrategyPortfolioFunction\] = \{[\s\S]*?\n\})"
    strat_match = re.search(strategies_pattern, content)
    if not strat_match:
        raise ValueError("Could not find 'STRATEGIES: Dict[str, StrategyPortfolioFunction] = {' block in __init__.py")

    strategies_block = strat_match.group(1)
    new_strat_entry = f'    "{strategy_name}": {strategy_name}.create_portfolio,\n'
    new_strategies_block = strategies_block[:-1].rstrip() + f"\n{new_strat_entry}}}"
    content = content.replace(strategies_block, new_strategies_block)

    # 3. Insert into __all__
    all_pattern = r"(__all__ = \[[\s\S]*?\n\])"
    all_match = re.search(all_pattern, content)
    if all_match:
        all_block = all_match.group(1)
        new_all_entry = f'    "{strategy_name}",\n'
        new_all_block = all_block[:-1].rstrip() + f"\n{new_all_entry}]"
        content = content.replace(all_block, new_all_block)

    STRATEGIES_INIT_FILE.write_text(content, encoding="utf-8")


def scaffold_new_strategy(name: str, force: bool = False) -> Dict[str, Path]:
    """
    Scaffold a new quantitative strategy in VectorFlow.

    Creates:
    1. vectorflow/strategies/{name}.py
    2. config/{name}.yaml
    3. Updates vectorflow/strategies/__init__.py
    """
    strategy_name = validate_strategy_name(name)
    strategy_file = STRATEGIES_DIRECTORY / f"{strategy_name}.py"
    config_file = CONFIG_DIRECTORY / f"{strategy_name}.yaml"

    if strategy_file.exists() and not force:
        raise FileExistsError(
            f"Strategy file '{strategy_file}' already exists. Use force=True to overwrite."
        )

    # Format template
    title_name = " ".join(word.capitalize() for word in strategy_name.split("_"))
    title_underline = "=" * len(f"{title_name} Quantitative Strategy")
    rendered_code = STRATEGY_TEMPLATE.format(
        strategy_name=strategy_name,
        title_name=title_name,
        title_underline=title_underline,
    )

    # Write Python file
    strategy_file.write_text(rendered_code, encoding="utf-8")

    # Generate YAML Config
    config_data = {
        "name": strategy_name,
        "description": f"Quantitative strategy: {title_name}.",
        "csv_path": "data/BTCUSDT_1h_futures_with_funding.csv",
        "parameters": {
            "fast_window": 10,
            "slow_window": 30,
            "rsi_window": 14,
            "rsi_oversold": 30.0,
            "rsi_overbought": 70.0,
            "target_volatility": 0.15,
            "rebalance_tolerance": 0.05,
            "fee_rate": 0.00055,
            "slippage": 0.0001,
            "initial_cash": 10000.0,
        },
        "optimization_grid": {
            "fast_window": [5, 10, 15, 20],
            "slow_window": [20, 30, 50, 100],
            "rsi_window": [7, 14, 21],
        },
    }

    with open(config_file, "w", encoding="utf-8") as f:
        yaml.dump(config_data, f, default_flow_style=False, sort_keys=False)

    # Update __init__.py
    update_strategies_init_file(strategy_name)

    return {
        "strategy_file": strategy_file,
        "config_file": config_file,
        "init_file": STRATEGIES_INIT_FILE,
    }
