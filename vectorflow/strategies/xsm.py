#!/usr/bin/env python3
"""
Cross-Sectional Momentum (Relative Strength) Strategy

Logic:
    Exploits relative performance persistence. Assets that outperformed peers over 
    the past 3-12 months tend to continue outperforming in the near term.

Methodology:
    1. Score: Cumulative return over N months (e.g., 12m), excluding the most recent
       month (1m) to avoid short-term mean reversion. (Jegadeesh-Titman 1993)
    2. Rank: Cross-sectionally rank assets based on Score.
    3. Construct: Go long the top N assets, equal-weighted.
    4. Rebalance: Monthly to capture the momentum premium while minimizing fees.

Parameters:
    - lookback: Period for cumulative return in days (default: 252)
    - exclusion: Period to exclude in days to avoid 1m reversal (default: 21)
    - n_long: Number of top assets to hold (default: 3)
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
    if params is None:
        params = {}
    
    close = to_close_panel(data)

    lookback = params.get("lookback", 252)
    exclusion = params.get("exclusion", 21)
    n_long = params.get("n_long", 3)
    
    # 1. Calculate Score (Return over [t-252 to t-21])
    # This is equivalent to ret_252 - ret_21.
    ret_lookback = close.pct_change(lookback)
    ret_exclusion = close.pct_change(exclusion)
    score = ret_lookback - ret_exclusion
    
    # 2. Cross-Sectional Ranking
    # Rank descending (highest score gets rank 1)
    ranks = score.rank(axis=1, ascending=False)
    
    # 3. Create Weights
    # If rank <= n_long, weight is 1/n_long, else 0
    target_weights = (ranks <= n_long).astype(float) / n_long
    
    # 4. Monthly Rebalancing
    # Get last valid index for each month
    monthly_indices = close.groupby([close.index.year, close.index.month]).apply(lambda x: x.index[-1])
    
    rebalance_mask = pd.Series(False, index=close.index)
    rebalance_mask.loc[monthly_indices] = True
    
    # Apply weights only on month-end, ffill to hold them for the month
    executed_weights = target_weights.where(rebalance_mask).ffill()
    
    # Drop rows before we have enough data to calculate lookback
    executed_weights = executed_weights.dropna(how='all')
    
    if executed_weights.empty:
        raise ValueError(f"Not enough data to generate signals. Need at least {lookback} days.")
        
    valid_index = executed_weights.index[0]
    
    close_sliced = close.loc[valid_index:]
    weights_sliced = executed_weights.loc[valid_index:]
    
    freq = params.get("freq", kwargs.pop("freq", "1d"))
    
    # 5. Create Portfolio
    portfolio = vbt.Portfolio.from_orders(
        close=close_sliced,
        size=weights_sliced,
        size_type='targetpercent',
        group_by=True,       # Treat all columns as a single portfolio
        cash_sharing=True,   # Reallocate cash between assets
        freq=freq,
        **kwargs
    )
    
    return portfolio
