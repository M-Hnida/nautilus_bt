#!/usr/bin/env python3
"""
Vigilant Asset Allocation (VAA) Strategy
Author: Wouter J. Keller & Jan Willem Keuning

Methodology:
    1. Momentum Score (13612W): 
       A responsive momentum metric weighted towards recent returns.
       Score = 12 * (P0/P1 - 1) + 4 * (P0/P3 - 1) + 2 * (P0/P6 - 1) + 1 * (P0/P12 - 1)

    2. Universes:
       - Offensive: e.g., SPY, VEA, VWO, BND (Growth/Risk assets)
       - Defensive: e.g., SHY, IEF, LQD (Safety assets)

    3. Allocation Rules (VAA-G4 - 100% binary risk-on / risk-off):
       - If ALL Offensive assets have Score > 0: 
         Allocate 100% to the Offensive asset with the HIGHEST Score.
       - If ANY Offensive asset has Score < 0 (The Vigilant Crash Protection):
         Allocate 100% to the Defensive asset with the HIGHEST Score.
       - Rebalance Monthly.

    Note: The high concentration (100% in one asset) generates high CAGR, 
    but also results in a lumpier equity curve than PAA.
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
    
    # 1. Calculate Momentum Score
    m1 = close.pct_change(21)
    m3 = close.pct_change(63)
    m6 = close.pct_change(126)
    m12 = close.pct_change(252)
    
    mom_score = (12 * m1) + (4 * m3) + (2 * m6) + (1 * m12)
    
    # Filter to monthly evaluations
    monthly_indices = close.groupby([close.index.year, close.index.month]).apply(lambda x: x.index[-1])
    rebalance_mask = pd.Series(False, index=close.index)
    rebalance_mask.loc[monthly_indices] = True
    
    mom_monthly = mom_score.where(rebalance_mask).dropna(how='all')
    target_weights = pd.DataFrame(0.0, index=mom_monthly.index, columns=close.columns)
    
    # 2. Iterate and apply VAA rules
    for dt in mom_monthly.index:
        scores = mom_monthly.loc[dt]
        off_scores = scores[offensive]
        def_scores = scores[defensive]
        
        # Check if ANY offensive asset is negative
        any_negative = (off_scores < 0).any()
        
        if any_negative:
            # Risk-Off: 100% in best defensive asset (must be > 0)
            valid_def = def_scores[def_scores > 0]
            if len(valid_def) > 0:
                best_def = valid_def.idxmax()
                target_weights.loc[dt, best_def] = 1.0
        else:
            # Risk-On: 100% in best offensive asset
            valid_off = off_scores[off_scores > 0]
            if len(valid_off) > 0:
                best_off = valid_off.idxmax()
                target_weights.loc[dt, best_off] = 1.0

    # 3. Execution Mechanics
    executed_weights = target_weights.reindex(close.index).ffill().dropna(how='all')
    
    valid_index = executed_weights.index[0]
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
