#!/usr/bin/env python3
"""
Diversified Hold Strategy

Multi-asset buy and hold portfolio with equal weight allocation.
Designed for decorrelated instruments across asset classes:
Forex, Indices, Crypto, Commodities.

Logic:
    - Buy all assets at first available date with equal weight
    - Hold indefinitely (no exits)
    - Uses from_orders with targetpercent for proper allocation

Parameters:
    - initial_cash: Starting capital (default: 100000)
    - fee: Transaction fee percentage (default: 0.001)
"""

import pandas as pd
import vectorbt as vbt
import numpy as np
from typing import Dict, Any

from vectorflow.core.data_loader import to_close_panel


def create_portfolio(
    data: pd.DataFrame,
    params: Dict[str, Any] = None,
    **kwargs,
) -> vbt.Portfolio:
    """
    Create a VectorBT Portfolio for the Diversified Hold strategy.

    Expects a multi-column close price DataFrame (one column per asset).
    Data download is the caller's responsibility — this function only
    builds the portfolio from provided price data.

    Args:
        data: DataFrame of close prices (multi-column, one per asset)
        params: Strategy parameters
        **kwargs: Additional arguments passed to from_orders

    Returns:
        VectorBT Portfolio object
    """
    if params is None:
        params = {}

    initial_cash = params.get("initial_cash", 100000)
    fee = params.get("fee", 0.001)
    freq = params.get("freq", "1d")

    # Normalize any supported shape (single OHLCV frame, wide panel, or dict) to a close panel
    close = to_close_panel(data)

    n_assets = len(close.columns)

    # Equal weights, set only at the first valid bar per asset
    # NaN = do nothing, weight = allocate
    equal_weight = 1.0 / n_assets
    size = np.full_like(close.values, np.nan, dtype=np.float64)

    for col_idx, col in enumerate(close.columns):
        first_valid = close[col].first_valid_index()
        if first_valid is not None:
            row_idx = close.index.get_loc(first_valid)
            size[row_idx, col_idx] = equal_weight

    size_df = pd.DataFrame(size, index=close.index, columns=close.columns)

    portfolio = vbt.Portfolio.from_orders(
        close=close,
        size=size_df,
        size_type="targetpercent",
        group_by=True,
        cash_sharing=True,
        call_seq="auto",
        init_cash=initial_cash,
        fees=fee,
        freq=freq,
        **kwargs,
    )

    return portfolio
