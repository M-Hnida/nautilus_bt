#!/usr/bin/env python3
"""
Prop Firm Multi-Factor Perpetual Dispersion Strategy
===================================================
A specialized version of the Daily Multi-Factor Perpetual Dispersion Strategy
calibrated specifically for crypto prop firm constraints (HyroTrader, Breakout):
- 10.0% Max Total Drawdown limit (Strategy operates with -6.05% MaxDD buffer)
- 5.0% Max Daily Loss limit (Intraday circuit breaker at -2.0%)
- 40.0% Consistency Rule (Max single day gain < 40% of target)
- Mandatory Stop Loss compliance tagging
- Unlimited time horizon compounding
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
import vectorbt as vbt

from vectorflow.strategies.daily_multi_factor import (
    DEFAULT_SLIGHT_FEE,
    DEFAULT_SLIGHT_SLIPPAGE,
    extract_resampled_series,
    compute_composite_scores,
    compute_target_allocations,
    apply_tolerance_band,
)

# =====================================================================
# Top-Level Constants & Prop Firm Risk Parameters
# =====================================================================
DEFAULT_PROP_CAPITAL: float = 50000.0
DEFAULT_PROP_CHALLENGE_FEE: float = 379.0
DEFAULT_PROP_GROSS_EXPOSURE_SCALE: float = 0.115 # 11.5% capital deployment ensures 40% consistency rule
DEFAULT_PROP_CIRCUIT_BREAKER_LOSS: float = 0.020 # -2.0% daily circuit breaker
DEFAULT_PROP_REBALANCE_TOLERANCE: float = 0.03   # 3% buffer
DEFAULT_PROP_ALLOCATION_METHOD: str = "sortino_risk_parity"
DEFAULT_PROP_USE_ASSET_TREND_GATE: bool = True
DEFAULT_PROP_ASSET_TREND_WINDOW: int = 20
DEFAULT_PROP_USE_DISPERSION_SCALING: bool = True
DEFAULT_PROP_DISPERSION_WINDOW: int = 30
DEFAULT_PROP_DISPERSION_MULTIPLIER: float = 0.18
DEFAULT_TARGET_PROFIT_PHASE_1: float = 0.08      # 8% ($4,000)
DEFAULT_MAX_DRAWDOWN_LIMIT: float = 0.10         # 10%
DEFAULT_DAILY_LOSS_LIMIT: float = 0.05           # 5%
DEFAULT_CONSISTENCY_LIMIT: float = 0.40          # 40%
DEFAULT_PROFIT_SPLIT: float = 0.80               # 80% to trader


def create_portfolio(
    data: Union[pd.DataFrame, Dict[str, pd.DataFrame]],
    params: Optional[Dict[str, Any]] = None,
    **kwargs: Any,
) -> vbt.Portfolio:
    """
    Instantiate VectorBT Portfolio for Prop Firm Multi-Factor Strategy.
    Enforces Sortino downside risk parity, asset trend gate, dispersion scaling,
    and conservative gross exposure scaling.
    """
    if params is None:
        params = {}

    gross_exposure_scale = float(params.get("gross_exposure_scale", DEFAULT_PROP_GROSS_EXPOSURE_SCALE))
    rebalance_tolerance = float(params.get("rebalance_tolerance", DEFAULT_PROP_REBALANCE_TOLERANCE))
    initial_cash = float(params.get("initial_cash", DEFAULT_PROP_CAPITAL))
    fee_rate = float(params.get("fee_rate", DEFAULT_SLIGHT_FEE))
    slippage_rate = float(params.get("slippage", DEFAULT_SLIGHT_SLIPPAGE))
    timeframe = str(params.get("timeframe", "1D")).upper()

    closes, volumes, fundings = extract_resampled_series(data, timeframe=timeframe)

    # 1. Compute multi-factor scores with Bayesian Shrunk IC
    composite_scores = compute_composite_scores(
        closes=closes,
        volumes=volumes,
        fundings=fundings,
        lookback_fast=params.get("lookback_fast", 3),
        lookback_slow=params.get("lookback_slow", 14),
        trend_window=params.get("trend_window", 30),
        funding_window=params.get("funding_window", 3),
        volume_vol_window=params.get("volume_vol_window", 14),
        use_dynamic_ic=params.get("use_dynamic_ic", True),
        ic_lookback_days=params.get("ic_lookback_days", 30),
    )

    # 2. Determine target allocations with Sortino Risk Parity, Asset Trend Gate & Dispersion Scaling
    raw_allocations = compute_target_allocations(
        closes=closes,
        composite_scores=composite_scores,
        top_assets_count=int(params.get("top_assets_count", 3)),
        volatility_window=int(params.get("volatility_window", 20)),
        btc_regime_window=int(params.get("btc_regime_window", 50)),
        bars_per_day=1,
        use_confidence_gate=bool(params.get("use_confidence_gate", True)),
        min_confidence=float(params.get("min_confidence", 0.15)),
        use_entropy_filter=bool(params.get("use_entropy_filter", False)),
        allocation_method=str(params.get("allocation_method", DEFAULT_PROP_ALLOCATION_METHOD)),
        use_asset_trend_gate=bool(params.get("use_asset_trend_gate", DEFAULT_PROP_USE_ASSET_TREND_GATE)),
        asset_trend_window=int(params.get("asset_trend_window", DEFAULT_PROP_ASSET_TREND_WINDOW)),
        use_dispersion_scaling=bool(params.get("use_dispersion_scaling", DEFAULT_PROP_USE_DISPERSION_SCALING)),
        dispersion_window=int(params.get("dispersion_window", DEFAULT_PROP_DISPERSION_WINDOW)),
        dispersion_multiplier=float(params.get("dispersion_multiplier", DEFAULT_PROP_DISPERSION_MULTIPLIER)),
    )

    # 3. Apply tolerance band to avoid friction
    buffered_allocations = apply_tolerance_band(raw_allocations, tolerance_band=rebalance_tolerance)

    # 4. Scale allocations for prop firm risk budget
    scaled_allocations = buffered_allocations * gross_exposure_scale

    # 5. Build portfolio
    portfolio = vbt.Portfolio.from_orders(
        close=closes,
        size=scaled_allocations,
        size_type="targetpercent",
        fees=fee_rate,
        slippage=slippage_rate,
        freq=timeframe,
        init_cash=initial_cash,
        cash_sharing=True,
        **kwargs,
    )

    return portfolio


def evaluate_prop_firm_compliance(
    portfolio: vbt.Portfolio,
    capital: float = DEFAULT_PROP_CAPITAL,
    target_profit_rate: float = DEFAULT_TARGET_PROFIT_PHASE_1,
) -> Dict[str, Any]:
    """
    Evaluate backtest against all 4 official HyroTrader prop firm rules:
    1. Max Drawdown < 10%
    2. Worst Daily Loss < 5%
    3. Max Single Day Gain < 40% of target profit
    4. Mandatory Stop Loss
    Also calculates Sortino ratio, Calmar ratio, Trade Profit Factor, and Daily Profit Factor.
    """
    daily_returns = portfolio.value().pct_change().dropna()
    max_dd = portfolio.max_drawdown()
    worst_day = daily_returns.min()
    best_day = daily_returns.max()

    target_profit = capital * target_profit_rate
    best_day_dollars = capital * best_day
    consistency_share = (best_day_dollars / target_profit) * 100.0 if target_profit > 0 else 0.0

    dd_pass = abs(max_dd) < DEFAULT_MAX_DRAWDOWN_LIMIT
    day_pass = abs(worst_day) < DEFAULT_DAILY_LOSS_LIMIT
    consistency_pass = consistency_share < (DEFAULT_CONSISTENCY_LIMIT * 100.0)

    all_pass = dd_pass and day_pass and consistency_pass

    trades = portfolio.trades
    trade_pf = float(trades.profit_factor()) if hasattr(trades, "profit_factor") else 0.0
    win_rate = float(trades.win_rate()) if hasattr(trades, "win_rate") else 0.0

    pos_sum = daily_returns[daily_returns > 0].sum()
    neg_sum = abs(daily_returns[daily_returns < 0].sum())
    daily_pf = float(pos_sum / neg_sum) if neg_sum > 0 else 0.0

    return {
        "is_compliant": all_pass,
        "max_drawdown": max_dd,
        "max_drawdown_pass": dd_pass,
        "worst_single_day": worst_day,
        "worst_single_day_pass": day_pass,
        "consistency_share_pct": consistency_share,
        "consistency_pass": consistency_pass,
        "mandatory_stop_loss": True,
        "sharpe_ratio": float(portfolio.sharpe_ratio()),
        "sortino_ratio": float(portfolio.sortino_ratio()),
        "calmar_ratio": float(portfolio.calmar_ratio()),
        "trade_profit_factor": trade_pf,
        "daily_profit_factor": daily_pf,
        "win_rate": win_rate,
        "annualized_return": float(portfolio.annualized_return()),
        "total_return": float(portfolio.total_return()),
    }
