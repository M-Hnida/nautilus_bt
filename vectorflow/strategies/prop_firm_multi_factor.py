#!/usr/bin/env python3
"""
Prop Firm Multi-Factor Perpetual Dispersion Strategy
===================================================
A specialized version of the Daily Multi-Factor Perpetual Dispersion Strategy
calibrated for the Propr Classic 1-Step program (propr.xyz/rules v1.0.5):
- $25,000 account, +10% equity target, 6% STATIC drawdown floor ($23,500),
  3% daily loss of start-of-day balance (equity touch, 00:00 UTC reset)
- No consistency rule, no time limit
- Daily-bar backtest via vbt.Portfolio.from_orders; the intraday 3% equity
  touch is audited on the hourly path by
  vectorflow.validation.intraday_brackets (opt in via
  create_portfolio(use_intraday_barriers=True, hourly_data=...) which stores
  portfolio._bracket_simulation / portfolio._barrier_verdict, consumed by
  evaluate_prop_firm_compliance).
- Stop-loss / trailing take-profit brackets (4% SL / 2% trailing TP defaults)
  are simulated intraday by vectorflow.validation.intraday_brackets and
  attached to live orders by hyperbot.execution.venues.bybit_executor.
"""

from typing import Any, Dict, Optional, Union
import numpy as np
import pandas as pd
import vectorbt as vbt

from vectorflow.core.execution_lag import apply_execution_lag
from vectorflow.strategies.daily_multi_factor import (
    DEFAULT_CRISIS_PROBABILITY_THRESHOLD,
    DEFAULT_SLIGHT_FEE,
    DEFAULT_SLIGHT_SLIPPAGE,
    DEFAULT_TARGET_VOL,
    extract_resampled_series,
    compute_composite_scores,
    compute_target_allocations,
    apply_tolerance_band,
)
from vectorflow.core.cppi import compute_cppi_gear
from vectorflow.core.indicators import apply_inertia_deadband
from vectorflow.validation.funding_ledger import funding_adjusted_closes

# =====================================================================
# Top-Level Constants & Prop Firm Risk Parameters
# =====================================================================
DEFAULT_PROP_CAPITAL: float = 25000.0
DEFAULT_PROP_GROSS_EXPOSURE_SCALE: float = 0.115 # 0.93x the survival scale g* = 0.12321 (see config comments)
DEFAULT_PROP_REBALANCE_TOLERANCE: float = 0.05   # 5% buffer (churn control)
DEFAULT_PROP_MIN_CONFIDENCE: float = 0.20
DEFAULT_PROP_TOP_ASSETS_COUNT: int = 4
DEFAULT_PROP_ALLOCATION_METHOD: str = "sortino_risk_parity"
DEFAULT_PROP_USE_ASSET_TREND_GATE: bool = True
DEFAULT_PROP_ASSET_TREND_WINDOW: int = 20
DEFAULT_PROP_USE_DISPERSION_SCALING: bool = True
DEFAULT_PROP_DISPERSION_WINDOW: int = 30
DEFAULT_PROP_DISPERSION_MULTIPLIER: float = 0.18
DEFAULT_PROP_TARGET_VOL: float = DEFAULT_TARGET_VOL  # 0.15 ann
DEFAULT_PROP_VOL_WINDOW: int = 20
DEFAULT_PROP_MAX_ASSET_WEIGHT: float = 0.25  # 0.25 cap (Top 4 equal-risk cap)
DEFAULT_TARGET_PROFIT_PHASE_1: float = 0.10      # 10% ($2,500 on $25k Propr 1-Step)
DEFAULT_MAX_DRAWDOWN_LIMIT: float = 0.06         # 6% static floor ($23,500)
DEFAULT_DAILY_LOSS_LIMIT: float = 0.03           # 3% daily loss of start-of-day balance
DEFAULT_CONSISTENCY_LIMIT: float = 0.40          # 40%


def compute_prop_unit_allocations(
    closes: pd.DataFrame,
    volumes: pd.DataFrame,
    fundings: pd.DataFrame,
    params: Dict[str, Any],
) -> pd.DataFrame:
    """Unit allocations (pre sizing, pre execution lag); shared by both engines."""
    rebalance_tolerance = float(params.get("rebalance_tolerance", DEFAULT_PROP_REBALANCE_TOLERANCE))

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
        top_assets_count=int(params.get("top_assets_count", DEFAULT_PROP_TOP_ASSETS_COUNT)),
        volatility_window=int(params.get("volatility_window", params.get("vol_window", DEFAULT_PROP_VOL_WINDOW))),
        btc_regime_window=int(params.get("btc_regime_window", 50)),
        bars_per_day=1,
        use_confidence_gate=bool(params.get("use_confidence_gate", True)),
        min_confidence=float(params.get("min_confidence", DEFAULT_PROP_MIN_CONFIDENCE)),
        use_entropy_filter=bool(params.get("use_entropy_filter", False)),
        crisis_probability_threshold=float(params.get("crisis_probability_threshold", DEFAULT_CRISIS_PROBABILITY_THRESHOLD)),
        allocation_method=str(params.get("allocation_method", DEFAULT_PROP_ALLOCATION_METHOD)),
        use_asset_trend_gate=bool(params.get("use_asset_trend_gate", DEFAULT_PROP_USE_ASSET_TREND_GATE)),
        asset_trend_window=int(params.get("asset_trend_window", DEFAULT_PROP_ASSET_TREND_WINDOW)),
        use_dispersion_scaling=bool(params.get("use_dispersion_scaling", DEFAULT_PROP_USE_DISPERSION_SCALING)),
        dispersion_window=int(params.get("dispersion_window", DEFAULT_PROP_DISPERSION_WINDOW)),
        dispersion_multiplier=float(params.get("dispersion_multiplier", DEFAULT_PROP_DISPERSION_MULTIPLIER)),
        target_vol=float(params.get("target_vol", DEFAULT_PROP_TARGET_VOL)),
        max_asset_weight=float(params.get("max_asset_weight", DEFAULT_PROP_MAX_ASSET_WEIGHT)),
    )

    # 3. Apply tolerance band to avoid friction
    buffered_allocations = apply_tolerance_band(raw_allocations, tolerance_band=rebalance_tolerance)
    return buffered_allocations


def create_portfolio(
    data: Union[pd.DataFrame, Dict[str, pd.DataFrame]],
    params: Optional[Dict[str, Any]] = None,
    use_intraday_barriers: bool = False,
    hourly_data: Optional[Dict[str, pd.DataFrame]] = None,
    **kwargs: Any,
) -> vbt.Portfolio:
    """
    Instantiate VectorBT Portfolio for Prop Firm Multi-Factor Strategy.
    Enforces Sortino downside risk parity, asset trend gate, dispersion scaling,
    and conservative gross exposure scaling.

    When ``use_intraday_barriers=True`` and ``hourly_data`` (dict of
    symbol -> hourly OHLC DataFrame) is provided, the hourly bracket path is
    simulated via vectorflow.validation.intraday_brackets (lazy import: that
    module imports this one for constants, so a top-level import would be
    circular) and attached as ``portfolio._bracket_simulation`` plus the
    CPPI ``portfolio._barrier_verdict``. Daily-bar ``from_orders`` behavior is
    unchanged (no sl_stop/tp_stop: VectorBT fills at the close and cannot
    model intraday touches; enforcement lives in the hourly path and in
    evaluate_prop_firm_compliance).

    When ``use_funding=True``, daily funding P&L (equity-fraction units) is
    computed from the daily-summed funding rates and stored as
    ``portfolio._funding_pnl``.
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

    buffered_allocations = compute_prop_unit_allocations(closes, volumes, fundings, params)

    # 5. Scale allocations for prop firm risk budget (Constant or CPPI Dynamic Cushion Scaling)
    cppi_config = params.get("cppi")
    use_cppi = bool(params.get("use_cppi", False))

    if use_cppi:
        cushion_multiplier = float(cppi_config.get("cushion_multiplier", 5.0) if cppi_config else params.get("cushion_multiplier", 5.0))
        gear_cap = float(cppi_config.get("gear_cap", 0.40) if cppi_config else params.get("gear_cap", 0.40))
        static_barrier = float(params.get("static_barrier", params.get("barrier_drawdown_pct", 0.06)))
        static_floor = initial_cash * (1.0 - abs(static_barrier))

        # Causal CPPI simulation: compute gear g_d at each bar open based on equity at that point
        # Asset returns per bar
        asset_returns = closes.pct_change().fillna(0.0)
        n_bars = len(closes)
        dynamic_gears = np.zeros(n_bars, dtype=np.float64)
        
        running_equity = initial_cash
        for t in range(n_bars):
            gear = compute_cppi_gear(
                current_equity=running_equity,
                static_floor=static_floor,
                cushion_multiplier=cushion_multiplier,
                gear_cap=gear_cap,
                params=params,
                closes=closes.iloc[: t + 1],
            )
            dynamic_gears[t] = gear
            
            # Unit return on bar t from buffered allocations decided at t-1
            if t > 0:
                step_unit_return = float((buffered_allocations.iloc[t - 1] * asset_returns.iloc[t]).sum())
                running_equity *= max(1.0 + dynamic_gears[t - 1] * step_unit_return, 0.0)

        gear_series = pd.Series(dynamic_gears, index=closes.index)
        scaled_allocations = buffered_allocations.multiply(gear_series, axis=0)
    else:
        scaled_allocations = buffered_allocations * gross_exposure_scale

    # 5. Causal execution lag: signals use bar t's close, so they fill at bar t+1
    executed_allocations = apply_execution_lag(scaled_allocations, params)

    use_nan_deadband = bool(params.get("use_nan_deadband", False))
    if use_nan_deadband:
        executed_allocations = apply_inertia_deadband(
            executed_allocations,
            tolerance=rebalance_tolerance,
            mask_inactive=True,
        )

    # 6. Perpetual funding is a real cost on the DEPLOYED notional, so it is charged
    #    through the price series handed to the engine: the reported equity is net of
    #    carry, and shorts receive it automatically. Signals above stay on RAW closes.
    use_funding = bool(params.get("use_funding", True))
    execution_closes = funding_adjusted_closes(closes, fundings) if use_funding else closes

    # 7. Build portfolio (daily bars; intraday touches live in the bracket sim)
    portfolio = vbt.Portfolio.from_orders(
        close=execution_closes,
        size=executed_allocations,
        size_type="targetpercent",
        fees=fee_rate,
        slippage=slippage_rate,
        freq=timeframe,
        init_cash=initial_cash,
        cash_sharing=True,
        **kwargs,
    )

    # 8. Optional intraday barrier enforcement on the hourly path.
    portfolio._bracket_simulation = None  # type: ignore[attr-defined]
    portfolio._barrier_verdict = None  # type: ignore[attr-defined]
    portfolio._gross_exposure_scale = float(gross_exposure_scale)  # type: ignore[attr-defined]
    if use_intraday_barriers and hourly_data is not None:
        from vectorflow.validation import intraday_brackets as _brackets

        ohlc, symbols, hour_index = _brackets.build_hourly_ohlc(hourly_data)
        signal_weights = buffered_allocations
        # Bracket protection is a *config decision*, not a code default: the committed configs
        # document whether intraday stop-loss / trailing take-profit are ON or OFF and why, and a
        # hardcoded value here silently overrode that. An explicit `null` in the config means
        # "no bracket", while an absent key keeps the historical default.
        bracket_stop_loss = params.get("bracket_stop_loss_pct", _brackets.DEFAULT_STOP_LOSS_PCT)
        bracket_trailing = params.get(
            "bracket_trailing_take_profit_pct", _brackets.DEFAULT_TRAILING_TAKE_PROFIT_PCT
        )
        bracket_cascade = params.get(
            "bracket_cascade_range_threshold", _brackets.DEFAULT_CASCADE_RANGE_THRESHOLD
        )
        simulation = _brackets.simulate_bracket_execution(
            ohlc,
            symbols,
            hour_index,
            signal_weights,
            stop_loss_pct=bracket_stop_loss,
            trailing_take_profit_pct=bracket_trailing,
            cascade_range_threshold=bracket_cascade,
            fee_rate=fee_rate,
            slippage=slippage_rate,
            execution_lag_days=1,
        )
        cppi_config = params.get("cppi") if isinstance(params.get("cppi"), dict) else None
        cushion_multiplier = float(
            cppi_config.get("cushion_multiplier", 5.0)
            if cppi_config
            else params.get("cushion_multiplier", 5.0)
        )
        gear_cap = float(
            cppi_config.get("gear_cap", 0.40) if cppi_config else params.get("gear_cap", 0.40)
        )
        barrier_kwargs = {
            "cushion_multiplier": cushion_multiplier,
            "gear_cap": gear_cap,
            "target_profit_pct": 0.10,
            "barrier_drawdown_pct": 0.06,
            "is_static_drawdown": True,
            "horizon_days": simulation.n_days,
            "daily_loss_limit_pct": 0.03,
        }
        # Two distinct verdicts that must not be conflated (AGENTS.md Rule 4):
        #  * realized  -- first-passage along the single historical day sequence (deterministic);
        #  * bootstrap -- stationary block bootstrap (Politis & Romano 1994; Politis & White 2004
        #    automatic block length) over resampled day sequences. Only this one supports a
        #    probability statement, and only this one may be labelled a bootstrap.
        realized_paths = np.arange(simulation.n_days, dtype=np.int64)[None, :]
        realized_verdict = _brackets.dynamic_gear_barrier_outcomes(
            simulation,
            realized_paths,
            **barrier_kwargs,
        )
        n_simulations = int(params.get("bootstrap_simulations", 2000))
        day_paths, block_length = _brackets.bootstrap_day_paths(
            simulation,
            n_simulations=n_simulations,
            seed=params.get("bootstrap_seed", 42),
        )
        verdict = _brackets.dynamic_gear_barrier_outcomes(
            simulation,
            day_paths,
            **barrier_kwargs,
        )
        verdict["n_simulations"] = n_simulations
        verdict["block_length_days"] = float(block_length)
        portfolio._bracket_simulation = simulation  # type: ignore[attr-defined]
        portfolio._barrier_verdict = verdict  # type: ignore[attr-defined]
        portfolio._barrier_verdict_realized = realized_verdict  # type: ignore[attr-defined]

    return portfolio


def evaluate_prop_firm_compliance(
    portfolio: vbt.Portfolio,
    capital: float = DEFAULT_PROP_CAPITAL,
    target_profit_rate: float = DEFAULT_TARGET_PROFIT_PHASE_1,
    max_drawdown_limit: float = DEFAULT_MAX_DRAWDOWN_LIMIT,
    daily_loss_limit: float = DEFAULT_DAILY_LOSS_LIMIT,
    consistency_limit: Optional[float] = DEFAULT_CONSISTENCY_LIMIT,
    bracket_simulation: Optional[Any] = None,
    gross_exposure_scale: Optional[float] = None,
    static_floor: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Evaluate the daily-bar backtest against the Propr Classic 1-Step rule set
    ($25k, +10% target, 6% static floor, 3% daily loss of start-of-day
    balance, no consistency rule).

    1. Static equity floor is not touched. ``max_drawdown_limit`` is converted
       to ``capital * (1 - max_drawdown_limit)`` unless ``static_floor`` is supplied.
    2. Worst Daily Loss < `daily_loss_limit`
    3. Consistency: max single-day gain < `consistency_limit` of total
       profit, measured in concurrent equity dollars inside the challenge
       window (start until the profit target is hit). ``None`` disables the
       rule (Propr has none); the share is still reported for information.

    When ``bracket_simulation`` (a BracketSimulation from
    vectorflow.validation.intraday_brackets, or equivalently
    ``portfolio._bracket_simulation`` when set by create_portfolio with
    use_intraday_barriers=True) is provided, the worst day and peak-to-trough
    drawdown come from the HOURLY path. The static-floor pass/fail decision is
    always based on the minimum marked equity versus the fixed floor, while
    the daily-loss check uses the worst intraday print from the 00:00 open
    baseline. Otherwise, daily close-to-close observations are used and
    intraday touches must be audited separately via intraday_brackets.

    When ``portfolio._funding_pnl`` exists (create_portfolio with
    use_funding=True), funding drag is subtracted from daily returns before
    the worst-day / max-dd checks.
    Also calculates Sortino ratio, Calmar ratio, Trade Profit Factor, and Daily Profit Factor.
    """
    if bracket_simulation is None:
        bracket_simulation = getattr(portfolio, "_bracket_simulation", None)
    if gross_exposure_scale is None:
        gross_exposure_scale = float(getattr(portfolio, "_gross_exposure_scale", float("nan")))
        if gross_exposure_scale != gross_exposure_scale:  # NaN -> not stored
            gross_exposure_scale = None

    equity_path = portfolio.value()
    if isinstance(equity_path, pd.DataFrame):
        equity_path = equity_path.sum(axis=1)
    daily_returns = equity_path.pct_change().dropna()

    # Funding drag: subtract the stored equity-fraction funding P&L.
    funding_pnl = getattr(portfolio, "_funding_pnl", None)
    if funding_pnl is not None:
        try:
            funding_aligned = pd.Series(funding_pnl).reindex(daily_returns.index).fillna(0.0)
            daily_returns = daily_returns - funding_aligned.astype(float)
        except (TypeError, ValueError, AttributeError):
            pass

    floor = (
        float(static_floor)
        if static_floor is not None
        else float(capital) * (1.0 - abs(float(max_drawdown_limit)))
    )
    mandatory_stop_loss = False
    if bracket_simulation is not None and gross_exposure_scale is not None:
        from vectorflow.validation import intraday_brackets as _brackets

        g = float(gross_exposure_scale)
        worst_series = _brackets.worst_intraday_day_series(bracket_simulation, g)
        perf = _brackets.performance_at(bracket_simulation, g, capital)
        marked_equity = _brackets.equity_path_at(bracket_simulation, g, capital)
        worst_day = float(worst_series.min()) if len(worst_series) else float(daily_returns.min())
        peak_to_trough_dd = float(perf["max_drawdown_intraday"])
        barrier_loss = min(0.0, (float(np.min(marked_equity)) - float(capital)) / float(capital))
        mandatory_stop_loss = True
    else:
        peak_to_trough_dd = float(portfolio.max_drawdown())
        barrier_loss = min(0.0, (float(equity_path.min()) - float(capital)) / float(capital))
        worst_day = daily_returns.min()

    target_profit = capital * target_profit_rate

    # Consistency share: best single-day PnL in dollars, measured on the equity
    # actually at risk inside the challenge window (not on initial capital).
    daily_pnl_dollars = equity_path.diff().dropna()
    cumulative_profit = equity_path - capital
    reached_target = cumulative_profit >= target_profit
    if bool(reached_target.any()):
        window_end = cumulative_profit[reached_target].index[0]
        window_pnl = daily_pnl_dollars.loc[:window_end]
        window_profit = float(cumulative_profit.loc[window_end])
    else:
        window_pnl = daily_pnl_dollars
        window_profit = float(cumulative_profit.iloc[-1]) if len(cumulative_profit) else 0.0
    best_day_dollars = float(window_pnl.max()) if len(window_pnl) else 0.0
    consistency_share = (best_day_dollars / window_profit) * 100.0 if window_profit > 0 else 0.0

    floor_limit = abs(float(max_drawdown_limit))
    if static_floor is not None:
        floor_limit = max(0.0, 1.0 - float(static_floor) / float(capital))
    dd_pass = (float(np.min(marked_equity)) if bracket_simulation is not None and gross_exposure_scale is not None else float(equity_path.min())) > floor
    day_pass = bool(abs(worst_day) < daily_loss_limit)
    consistency_pass = bool(
        True if consistency_limit is None else consistency_share < (consistency_limit * 100.0)
    )

    all_pass = dd_pass and day_pass and consistency_pass

    trades = portfolio.trades
    trade_pf = float(trades.profit_factor()) if hasattr(trades, "profit_factor") else 0.0
    win_rate = float(trades.win_rate()) if hasattr(trades, "win_rate") else 0.0

    pos_sum = daily_returns[daily_returns > 0].sum()
    neg_sum = abs(daily_returns[daily_returns < 0].sum())
    daily_pf = float(pos_sum / neg_sum) if neg_sum > 0 else 0.0

    return {
        "is_compliant": all_pass,
        "max_drawdown": barrier_loss,
        "peak_to_trough_drawdown": peak_to_trough_dd,
        "barrier_loss": barrier_loss,
        "max_drawdown_limit": floor_limit,
        "static_floor": floor,
        "drawdown_measure": "static_floor",
        "max_drawdown_pass": dd_pass,
        "worst_single_day": worst_day,
        "daily_loss_limit": float(daily_loss_limit),
        "worst_single_day_pass": day_pass,
        "consistency_share_pct": consistency_share,
        "consistency_limit": None if consistency_limit is None else float(consistency_limit),
        "consistency_pass": consistency_pass,
        "mandatory_stop_loss": bool(mandatory_stop_loss),
        "sharpe_ratio": float(portfolio.sharpe_ratio()),
        "sortino_ratio": float(portfolio.sortino_ratio()),
        "calmar_ratio": float(portfolio.calmar_ratio()),
        "trade_profit_factor": trade_pf,
        "daily_profit_factor": daily_pf,
        "win_rate": win_rate,
        "annualized_return": float(portfolio.annualized_return()),
        "total_return": float(portfolio.total_return()),
    }


def compute_propr_cppi_allocations(
    closes: pd.DataFrame,
    volumes: pd.DataFrame,
    fundings: pd.DataFrame,
    current_equity: float,
    static_floor: float = 23500.0,
    cushion_multiplier: float = 5.0,
    gear_cap: float = 0.40,
    params: Optional[Dict[str, Any]] = None,
) -> Dict[str, float]:
    """
    Pure functional allocation calculator for live execution and Nautilus adapters.
    Computes CPPI gear and Sortino risk parity target weights for the latest available bar.

    Returns:
        Dict[str, float]: Target allocations mapping symbol -> weight (e.g. {'BTCUSDT': 0.08})
    """
    if params is None:
        params = {}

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

    raw_allocations = compute_target_allocations(
        closes=closes,
        composite_scores=composite_scores,
        top_assets_count=int(params.get("top_assets_count", DEFAULT_PROP_TOP_ASSETS_COUNT)),
        volatility_window=int(params.get("volatility_window", params.get("vol_window", DEFAULT_PROP_VOL_WINDOW))),
        btc_regime_window=int(params.get("btc_regime_window", 50)),
        bars_per_day=1,
        use_confidence_gate=bool(params.get("use_confidence_gate", True)),
        min_confidence=float(params.get("min_confidence", DEFAULT_PROP_MIN_CONFIDENCE)),
        use_entropy_filter=bool(params.get("use_entropy_filter", False)),
        crisis_probability_threshold=float(params.get("crisis_probability_threshold", DEFAULT_CRISIS_PROBABILITY_THRESHOLD)),
        allocation_method=str(params.get("allocation_method", DEFAULT_PROP_ALLOCATION_METHOD)),
        use_asset_trend_gate=bool(params.get("use_asset_trend_gate", DEFAULT_PROP_USE_ASSET_TREND_GATE)),
        asset_trend_window=int(params.get("asset_trend_window", DEFAULT_PROP_ASSET_TREND_WINDOW)),
        use_dispersion_scaling=bool(params.get("use_dispersion_scaling", DEFAULT_PROP_USE_DISPERSION_SCALING)),
        dispersion_window=int(params.get("dispersion_window", DEFAULT_PROP_DISPERSION_WINDOW)),
        dispersion_multiplier=float(params.get("dispersion_multiplier", DEFAULT_PROP_DISPERSION_MULTIPLIER)),
        target_vol=float(params.get("target_vol", DEFAULT_PROP_TARGET_VOL)),
        max_asset_weight=float(params.get("max_asset_weight", DEFAULT_PROP_MAX_ASSET_WEIGHT)),
    )

    # Canonical CPPI gear (vectorflow.core.cppi) -- overlays driven by `params`.
    gear = compute_cppi_gear(
        current_equity=current_equity,
        static_floor=static_floor,
        cushion_multiplier=cushion_multiplier,
        gear_cap=gear_cap,
        params=params,
        closes=closes,
    )

    latest_weights = raw_allocations.iloc[-1].to_dict()
    scaled_weights = {sym: float(w * gear) for sym, w in latest_weights.items()}

    return scaled_weights
