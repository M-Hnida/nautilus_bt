#!/usr/bin/env python3
"""
Protective Asset Allocation (PAA) Strategy
Author: Wouter J. Keller & Jan Willem Keuning

Methodology:
    1. Momentum Score (13612W): 
       Score = 12 * (P0/P1 - 1) + 4 * (P0/P3 - 1) + 2 * (P0/P6 - 1) + 1 * (P0/P12 - 1)

    2. Universes: Offensive vs Defensive

    3. Crash Protection Factor (p):
       Protection Fraction (p) = min(1.0, n / (N / 2))

    4. Allocation Rules:
       - Allocate (1 - p) of capital equally to the top 'Top_O' Offensive assets with Score > 0.
       - Allocate (p) of capital to the top 'Top_D' Defensive asset with Score > 0.
       - Rebalance Monthly (Fix applied to prevent daily micro-rebalancing).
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

    offensive = params.get("offensive_assets", [])
    defensive = params.get("defensive_assets", [])
    
    if not offensive or not defensive:
        raise ValueError("Must provide 'offensive_assets' and 'defensive_assets' lists.")
        
    missing_assets = [col for col in offensive + defensive if col not in close.columns]
    if missing_assets:
        raise ValueError(f"Assets not found in price data: {missing_assets}")
    
    N = len(offensive)
    top_o = params.get("top_o", max(1, N // 2))
    top_d = params.get("top_d", 1)
    
    m1 = close.pct_change(21)
    m3 = close.pct_change(63)
    m6 = close.pct_change(126)
    m12 = close.pct_change(252)
    
    mom_score = (12 * m1) + (4 * m3) + (2 * m6) + (1 * m12)
    
    monthly_indices = close.groupby([close.index.year, close.index.month]).apply(lambda x: x.index[-1])
    rebalance_mask = pd.Series(False, index=close.index)
    rebalance_mask.loc[monthly_indices] = True
    
    mom_monthly = mom_score.where(rebalance_mask).dropna(how='all')
    
    # Initialize with NaNs (hold position)
    executed_weights = pd.DataFrame(np.nan, index=close.index, columns=close.columns)
    
    for dt in mom_monthly.index:
        scores = mom_monthly.loc[dt]
        off_scores = scores[offensive]
        def_scores = scores[defensive]
        
        n_negative = (off_scores < 0).sum()
        prot_frac = min(1.0, n_negative / (N / 2.0))
        off_frac = 1.0 - prot_frac
        
        # Start day weights at 0.0 to force exit of unselected assets
        day_weights = pd.Series(0.0, index=close.columns)
        
        if off_frac > 0:
            valid_off = off_scores[off_scores > 0]
            if len(valid_off) > 0:
                selected_off = valid_off.nlargest(top_o)
                weight_per_asset = off_frac / len(selected_off)
                for asset in selected_off.index:
                    day_weights[asset] = weight_per_asset
            else:
                prot_frac = 1.0
                off_frac = 0.0
                
        if prot_frac > 0:
            valid_def = def_scores[def_scores > 0]
            if len(valid_def) > 0:
                selected_def = valid_def.nlargest(top_d)
                weight_per_asset = prot_frac / len(selected_def)
                for asset in selected_def.index:
                    day_weights[asset] = weight_per_asset
                    
        executed_weights.loc[dt] = day_weights

    valid_index = executed_weights.dropna(how='all').index[0]
    close_sliced = close.loc[valid_index:]
    weights_sliced = executed_weights.loc[valid_index:]
    
    freq = params.get("freq", kwargs.pop("freq", "1d"))
    
    portfolio = vbt.Portfolio.from_orders(
        close=close_sliced,
        size=weights_sliced,
        size_type='targetpercent',
        group_by=True,
        cash_sharing=True,
        freq=freq,
        **kwargs
    )
    
    return portfolio
