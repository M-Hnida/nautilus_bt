#!/usr/bin/env python3
"""
Academic Time-Series Momentum (TSM) Strategy
Based on Moskowitz, Ooi, & Pedersen (2012) - "Time Series Momentum"

Core Logic:
    1. Signal Generation: Sign of the past L-month excess return.
       Signal = +1 if return > 0, -1 if return < 0.
       We use a 12-month lookback as the standard academic baseline.
       
    2. Volatility Sizing: 
       Position size is inversely proportional to the asset's ex-ante volatility.
       Weight = (Target Volatility) / (Realized Volatility)
       
    3. Portfolio Construction:
       Combine multiple uncorrelated assets (Equities, Bonds, Gold, Crypto).
       Rebalance monthly to minimize transaction costs.

Parameters:
    - lookback_window: Period for momentum signal (default: 252 days / 12 months)
    - vol_window: Period for volatility calculation (default: 60 days)
    - target_volatility: Annualized target vol per asset (default: 0.15 / 15%)
    - max_leverage: Maximum leverage per asset (default: 2.0)
"""

import pandas as pd
import vectorbt as vbt
import numpy as np
from typing import Dict, Any

from vectorflow.core.data_loader import to_close_panel


def create_portfolio(
    data: pd.DataFrame,
    params: Dict[str, Any] = None,
    **kwargs
) -> vbt.Portfolio:
    """
    Create a VectorBT Portfolio for the Time-Series Momentum strategy.
    
    Args:
        data: Price data — single OHLCV frame, wide close panel, or dict of frames
        params: Strategy parameters dict
        **kwargs: Additional arguments passed to from_orders
    """
    if params is None:
        params = {}
    
    close = to_close_panel(data)

    lookback = params.get("lookback_window", 252)
    vol_window = params.get("vol_window", 60)
    target_vol = params.get("target_volatility", 0.15)
    max_leverage = params.get("max_leverage", 2.0)
    long_only = params.get("long_only", False)  # For equity portfolios, use True
    
    # Infer frequency and annualization factor
    freq = params.get("freq", kwargs.get("freq", "1d"))
    if freq.lower() in ['1d', 'd']:
        bars_per_year = 252  # Standard trading days
    else:
        bars_per_year = params.get("bars_per_year", 252)
        
    # 1. Calculate Momentum Signal
    # Moskowitz (2012) uses the sign of the historical return
    # If past return > 0, go long (+1). If < 0, go short (-1).
    # For long-only (equity portfolios): use 1 and 0 (go to cash when negative)
    past_return = close.pct_change(lookback)
    
    # SHIFT to avoid lookahead bias - use yesterday's signal to trade today
    if long_only:
        tsm_signal = np.sign(past_return).shift(1)
        tsm_signal = tsm_signal.applymap(lambda x: 1 if x > 0 else 0)
    else:
        tsm_signal = np.sign(past_return).shift(1).replace(0, 1)
    
    # 2. Calculate Ex-Ante Volatility (60-day realized)
    daily_returns = close.pct_change()
    realized_vol = daily_returns.rolling(window=vol_window).std() * np.sqrt(bars_per_year)
    
    # Handle NaNs and zeros in volatility
    realized_vol = realized_vol.replace(0, np.nan).ffill().fillna(0.15)
    
    # 3. Calculate Volatility-Adjusted Target Weights
    # shift(1) to avoid lookahead bias
    target_weights = (target_vol / realized_vol).shift(1)
    
    # Cap leverage to realistic levels
    target_weights = target_weights.clip(upper=max_leverage)
    
    # Combine Signal and Sizing
    final_weights = target_weights * tsm_signal
    
    # 4. Monthly Rebalancing Execution
    # Find the last trading day of each month
    monthly_indices = close.groupby([close.index.year, close.index.month]).apply(lambda x: x.index[-1])
    
    rebalance_mask = pd.Series(False, index=close.index)
    rebalance_mask.loc[monthly_indices] = True
    
    # Forward fill the weights ONLY on rebalance days
    executed_weights = final_weights.where(rebalance_mask).ffill()
    
    # Drop rows where we have no weights yet (the lookback period)
    executed_weights = executed_weights.dropna(how='all')
    
    if executed_weights.empty:
        raise ValueError(f"Not enough data to generate signals. Need at least {lookback} days.")
        
    valid_index = executed_weights.index[0]
    
    close_sliced = close.loc[valid_index:]
    weights_sliced = executed_weights.loc[valid_index:]
    
    # Create Portfolio
    # Crucial: group_by=True and cash_sharing=True treats columns as a single portfolio
    _kwargs = kwargs.copy()
    _kwargs.pop('freq', None)
    
    portfolio = vbt.Portfolio.from_orders(
        close=close_sliced,
        size=weights_sliced,
        size_type='targetpercent',
        group_by=True,
        cash_sharing=True,
        freq=freq,
        **_kwargs
    )
    
    return portfolio
