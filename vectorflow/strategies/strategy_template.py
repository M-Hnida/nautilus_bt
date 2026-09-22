#!/usr/bin/env python3
"""
Strategy Template & Onboarding Skeleton
======================================
Production-ready quantitative strategy template for VectorFlow and Hyperbot.
Copy or scaffold this file when engineering new strategies.

Enforces:
1. Causal execution lag (.shift(1) on signals before fill).
2. Explicit parameter schema with DEFAULT_PARAMETERS and OPTIMIZATION_GRID.
3. Realistic taker fees and exchange slippage.
4. Clean multi-asset and single-asset input handling.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Union
import numpy as np
import pandas as pd
import vectorbt as vbt

from vectorflow.core.data_loader import resample_panels
from vectorflow.core.execution_lag import apply_execution_lag
from vectorflow.validation.funding_ledger import funding_adjusted_closes

# Default Strategy Parameters
DEFAULT_PARAMETERS: Dict[str, Any] = {
    "fast_period": 10,
    "slow_period": 30,
    "timeframe": "1D",
    "fee_rate": 0.00055,
    "slippage": 0.0001,
    "initial_cash": 10000.0,
    "execution_lag_bars": 1,
    "use_funding": True,
}

# Optimization Grid for Hyperparameter Exploration
OPTIMIZATION_GRID: Dict[str, List[Any]] = {
    "fast_period": [5, 10, 15, 20],
    "slow_period": [20, 30, 50, 100],
}


def create_portfolio(
    data: Union[pd.DataFrame, Dict[str, pd.DataFrame]],
    parameters: Optional[Dict[str, Any]] = None,
    **kwargs: Any,
) -> vbt.Portfolio:
    """
    Generate VectorBT portfolio for strategy template.

    Args:
        data: Single OHLCV DataFrame or dictionary of {symbol: DataFrame}.
        parameters: Strategy parameter overrides.
        **kwargs: Additional parameters passed to Portfolio.from_orders.

    Returns:
        vbt.Portfolio instance with strictly causal execution and funding accounting.
    """
    params = dict(DEFAULT_PARAMETERS)
    if parameters:
        params.update(parameters)

    timeframe = str(params.get("timeframe", "1D")).upper()
    fee_rate = float(params.get("fee_rate", 0.00055))
    slippage = float(params.get("slippage", 0.0001))
    initial_cash = float(params.get("initial_cash", 10000.0))
    fast_period = int(params.get("fast_period", 10))
    slow_period = int(params.get("slow_period", 30))
    use_funding = bool(params.get("use_funding", True))

    panels = resample_panels(data, timeframe)
    closes = panels["close"]
    fundings = panels["funding"]

    fast_ma = closes.rolling(fast_period, min_periods=fast_period).mean()
    slow_ma = closes.rolling(slow_period, min_periods=slow_period).mean()

    # Target allocations: e.g. equal-weight across assets where fast > slow
    bull_mask = (fast_ma > slow_ma).astype(np.float64)
    asset_count = bull_mask.sum(axis=1).replace(0.0, np.nan)
    raw_allocations = bull_mask.div(asset_count, axis=0).fillna(0.0)

    # 1. Strictly causal execution lag (METHODOLOGY §8.1.1): decision at bar t fills at t+lag
    executed_allocations = apply_execution_lag(raw_allocations, params)

    # 2. Perpetual funding: real cost charged on deployed notional via execution closes
    execution_closes = funding_adjusted_closes(closes, fundings) if use_funding else closes

    return vbt.Portfolio.from_orders(
        close=execution_closes,
        size=executed_allocations,
        size_type="targetpercent",
        fees=fee_rate,
        slippage=slippage,
        freq=timeframe,
        init_cash=initial_cash,
        cash_sharing=True,
        **kwargs,
    )


