#!/usr/bin/env python3
"""
Residual Momentum & Information Discreteness Multi-Factor Strategy
==================================================================
An institutional-grade quantitative dispersion strategy designed for prop firm
barrier survival (Propr Classic 1-Step $25,000 challenge).

Key Academic Foundations:
1. Residual Momentum (Blitz & Hanauer 2024; Blitz, Huij & Martens 2011):
   Purges market beta (BTC) from asset returns, isolating genuine idiosyncratic
   relative strength and preventing synchronized market drawdowns.
2. Frog-in-the-Pan (FIP) Information Discreteness (Da, Gurun & Warachka 2014):
   Measures return path continuity vs discrete jump pumps. Continuous price
   drift indicates sustainable institutional accumulation, whereas jump pumps
   indicate retail lottery sentiment that reverses violently.
3. Correlation Shock Governor (Colin Bennett 2014):
   Smoothly scales down gross exposure during systemic market-wide liquidation
   cascades when cross-asset correlation spikes above 0.60.
4. Downside Semi-Variance Sortino Risk Parity:
   Weights assets inversely proportional to downside semi-variance, preserving
   upside volatility while aggressively penalizing crash tail risk.
5. Cushion-Proportional Portfolio Insurance (CPPI):
   Dynamically scales exposure with the distance to the static $23,500 drawdown
   floor: g_t = min(m * (E_t - floor) / E_t, gear_cap).
"""

from typing import Any, Dict, Optional, Union
import numpy as np
import pandas as pd
import vectorbt as vbt

from vectorflow.core.execution_lag import apply_execution_lag
from vectorflow.strategies.daily_multi_factor import (
    DEFAULT_SLIGHT_FEE,
    DEFAULT_SLIGHT_SLIPPAGE,
    DEFAULT_TARGET_VOL,
    extract_resampled_series,
    compute_composite_scores,
    compute_target_allocations,
    apply_tolerance_band,
)
from vectorflow.core.cppi import compute_cppi_gear
from vectorflow.core.data_loader import resample_panels
from vectorflow.core.indicators import (
    apply_inertia_deadband,
    compute_downside_jump_ratio,
    compute_djr_scale,
)
from vectorflow.validation.funding_ledger import funding_adjusted_closes

# =====================================================================
# Constants & Risk Parameters
# =====================================================================
DEFAULT_PROP_CAPITAL: float = 25000.0
DEFAULT_STATIC_FLOOR: float = 23500.0
DEFAULT_STATIC_BARRIER: float = 0.06
DEFAULT_DAILY_LOSS_LIMIT: float = 0.03
DEFAULT_TARGET_PROFIT: float = 0.10

DEFAULT_CPPI_CUSHION_MULTIPLIER: float = 5.0
DEFAULT_CPPI_GEAR_CAP: float = 0.40
DEFAULT_REBALANCE_TOLERANCE: float = 0.05
DEFAULT_MIN_CONFIDENCE: float = 0.20
DEFAULT_TOP_ASSETS_COUNT: int = 4
DEFAULT_MAX_ASSET_WEIGHT_PROP: float = 0.25

DEFAULT_RESIDUAL_LOOKBACK_DAYS: int = 30
DEFAULT_RESIDUAL_MOMENTUM_WINDOW: int = 14
DEFAULT_RESIDUAL_WEIGHT: float = 0.30
DEFAULT_BASE_SCORE_WEIGHT: float = 0.70

DEFAULT_FIP_WINDOW: int = 14
DEFAULT_CORRELATION_WINDOW: int = 20
DEFAULT_CORRELATION_SHOCK_THRESHOLD: float = 0.60
DEFAULT_CORRELATION_MIN_SCALE: float = 0.60
DEFAULT_BENCHMARK_SYMBOL: str = "BTCUSDT"
DEFAULT_USE_ORTHOGONAL_BEAR_SLEEVE: bool = True
DEFAULT_BEAR_SLEEVE_SCALE: float = 0.04
DEFAULT_KALMAN_PROCESS_NOISE: float = 1e-4
DEFAULT_KALMAN_MEASUREMENT_NOISE: float = 1e-2

# Advanced quantitative enhancement defaults (Rule 7: default-off in YAMLs)
DEFAULT_USE_NAN_DEADBAND: bool = False
DEFAULT_USE_TERMINAL_TAPER: bool = False
DEFAULT_TERMINAL_TAPER_THRESHOLD_PCT: float = 0.015
DEFAULT_EXPECTED_WIN_RETURN_PCT: float = 0.015
DEFAULT_TERMINAL_GEAR_FLOOR: float = 0.0
DEFAULT_USE_DOWNSIDE_JUMP_FILTER: bool = False
DEFAULT_DJR_THRESHOLD: float = 0.65
DEFAULT_DJR_MIN_SCALE: float = 0.50
DEFAULT_DJR_WINDOW: int = 5


def compute_residual_momentum_rank(
    returns: pd.DataFrame,
    benchmark_symbol: str = DEFAULT_BENCHMARK_SYMBOL,
    lookback_window: int = DEFAULT_RESIDUAL_LOOKBACK_DAYS,
    momentum_window: int = DEFAULT_RESIDUAL_MOMENTUM_WINDOW,
) -> pd.DataFrame:
    """
    Compute cross-sectional percentile rank of residual momentum purged of BTC beta.

    Parameters:
        returns: Daily percentage return matrix (bars x assets).
        benchmark_symbol: Benchmark asset to purge beta against (default: BTCUSDT).
        lookback_window: Rolling window for beta calculation.
        momentum_window: Rolling window for cumulative residual return summation.

    Returns:
        pd.DataFrame: Cross-sectional percentile rank (0.0 to 1.0) of residual momentum.
    """
    matched_bench = benchmark_symbol if benchmark_symbol in returns.columns else next(
        (col for col in returns.columns if "btc" in col.lower()), None
    )
    if matched_bench is None:
        return pd.DataFrame(0.5, index=returns.index, columns=returns.columns)

    btc_returns = returns[matched_bench]
    rolling_cov = returns.rolling(lookback_window, min_periods=lookback_window // 2).cov(btc_returns)
    rolling_var = btc_returns.rolling(lookback_window, min_periods=lookback_window // 2).var()
    beta_btc = rolling_cov.div(rolling_var, axis=0).fillna(1.0)

    residual_returns = returns.sub(beta_btc.mul(btc_returns, axis=0), axis=0)
    cumulative_residual = residual_returns.rolling(momentum_window, min_periods=momentum_window // 2).sum()
    return cumulative_residual.rank(axis=1, pct=True).fillna(0.5)


def compute_frog_in_the_pan_penalty(
    closes: pd.DataFrame,
    returns: pd.DataFrame,
    window: int = DEFAULT_FIP_WINDOW,
) -> pd.DataFrame:
    """
    Compute Frog-in-the-Pan (FIP) information discreteness multiplier.

    Continuous past momentum (frequent small positive days) indicates smooth,
    sustainable drift and receives minimal/no penalty (~1.0).
    Discrete jump past momentum (few giant jumps interspersed with negative days)
    indicates retail lottery pumps and receives an exponential decay penalty (< 1.0).

    Formula:
        ID = sign(Mom_14) * (% positive days - % negative days)
        Penalty = exp(-1.0 * max(0.0, ID))
    """
    momentum = closes / closes.shift(window) - 1.0
    positive_days = (returns > 0.0).astype(float).rolling(window, min_periods=window // 2).mean()
    negative_days = (returns < 0.0).astype(float).rolling(window, min_periods=window // 2).mean()

    id_metric = np.sign(momentum) * (positive_days - negative_days)
    fip_penalty = np.exp(-1.0 * np.maximum(0.0, id_metric.fillna(0.0)))
    return fip_penalty


def compute_correlation_shock_governor(
    returns: pd.DataFrame,
    window: int = DEFAULT_CORRELATION_WINDOW,
    shock_threshold: float = DEFAULT_CORRELATION_SHOCK_THRESHOLD,
    min_scale: float = DEFAULT_CORRELATION_MIN_SCALE,
) -> pd.Series:
    """
    Compute systemic correlation shock scale factor (Colin Bennett 2014).

    When average pairwise correlation spikes above shock_threshold (0.60),
    diversification breaks down and market-wide liquidation risk increases.
    Scales gross exposure down smoothly from 1.0 to min_scale (0.60).
    """
    n_bars, n_assets = returns.shape
    if n_assets <= 1 or n_bars < window:
        return pd.Series(1.0, index=returns.index)

    triu_indices = np.triu_indices(n_assets, k=1)
    mean_correlations = np.full(n_bars, 0.5, dtype=np.float64)

    return_values = returns.to_numpy(dtype=np.float64)
    for i in range(window, n_bars):
        sub_returns = return_values[i - window:i]
        cov = np.cov(sub_returns, rowvar=False)
        std = np.sqrt(np.diag(cov))
        std_outer = np.outer(std, std)
        corr = np.divide(cov, std_outer, out=np.zeros_like(cov), where=std_outer > 1e-12)
        mean_correlations[i] = np.nanmean(corr[triu_indices])

    excess_corr = np.maximum(0.0, mean_correlations - shock_threshold)
    governor_scale = np.clip(1.0 - 2.0 * excess_corr, min_scale, 1.0)
    return pd.Series(governor_scale, index=returns.index)


def compute_residual_fip_scores(
    closes: pd.DataFrame,
    volumes: pd.DataFrame,
    fundings: pd.DataFrame,
    params: Optional[Dict[str, Any]] = None,
) -> pd.DataFrame:
    """
    Compute blended factor scores combining Bayesian Shrunk IC Multi-Factor scores,
    Residual Momentum purged of BTC Beta, and Frog-in-the-Pan information discreteness.
    """
    if params is None:
        params = {}

    returns = closes.pct_change().fillna(0.0)

    # 1. Base Multi-Factor Scores (Bayesian Shrunk IC)
    base_scores = compute_composite_scores(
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
        disabled_factors=params.get("disabled_factors"),
        momentum_spec=str(params.get("momentum_spec", "legacy")),
        slope_window=int(params.get("slope_window", 20)),
        use_funding_slope=bool(params.get("use_funding_slope", False)),
        funding_slope_short=int(params.get("funding_slope_short", 3)),
        funding_slope_long=int(params.get("funding_slope_long", 30)),
        forecast_cap=params.get("forecast_cap", None),
    )

    # 2. Residual Momentum
    benchmark_sym = str(params.get("benchmark_symbol", DEFAULT_BENCHMARK_SYMBOL))
    resid_lookback = int(params.get("residual_lookback_days", DEFAULT_RESIDUAL_LOOKBACK_DAYS))
    resid_mom_window = int(params.get("residual_momentum_window", DEFAULT_RESIDUAL_MOMENTUM_WINDOW))
    resid_ranks = compute_residual_momentum_rank(
        returns=returns,
        benchmark_symbol=benchmark_sym,
        lookback_window=resid_lookback,
        momentum_window=resid_mom_window,
    )

    # 3. Frog-in-the-Pan Information Discreteness
    fip_window = int(params.get("fip_window", DEFAULT_FIP_WINDOW))
    fip_penalty = compute_frog_in_the_pan_penalty(
        closes=closes,
        returns=returns,
        window=fip_window,
    )

    # Blend: 70% Base + 30% Residual Momentum, modulated by FIP continuity
    w_base = float(params.get("base_score_weight", DEFAULT_BASE_SCORE_WEIGHT))
    w_resid = float(params.get("residual_weight", DEFAULT_RESIDUAL_WEIGHT))
    blended = (w_base * base_scores + w_resid * resid_ranks) * fip_penalty
    return blended


def compute_alt_residual_reversion_sleeve(
    closes: pd.DataFrame,
    cash_mask: pd.Series,
    benchmark_symbol: str = DEFAULT_BENCHMARK_SYMBOL,
    lookback_window: int = DEFAULT_RESIDUAL_LOOKBACK_DAYS,
    scale: float = DEFAULT_BEAR_SLEEVE_SCALE,
    z_entry: float = 1.25,
    process_noise: float = DEFAULT_KALMAN_PROCESS_NOISE,
    measurement_noise: float = DEFAULT_KALMAN_MEASUREMENT_NOISE,
) -> pd.DataFrame:
    """
    Alt Residual Kalman Bollinger Bands Reversion sleeve during cash defense periods (BTC <= 50 SMA).

    Beta-purged cumulative residuals are tracked by a 1D Kalman Local-Level Filter:
        Predict:  x_{t|t-1} = x_{t-1|t-1},  P_{t|t-1} = P_{t-1|t-1} + q
        Update:   K_t = P_{t|t-1} / (P_{t|t-1} + r)
                  x_{t|t} = x_{t|t-1} + K_t * (y_t - x_{t|t-1})
                  P_{t|t} = (1 - K_t) * P_{t|t-1}

    Assets with residual z-score < -z_entry (oversold vs Kalman mean) are bought.
    Assets with residual z-score > +z_entry (overbought) are shorted.
    Net alt exposure is beta-hedged against the benchmark.
    """
    matched_bench = benchmark_symbol if benchmark_symbol in closes.columns else next(
        (col for col in closes.columns if "btc" in col.lower()), None
    )
    if matched_bench is None or len(closes.columns) <= 1:
        return pd.DataFrame(0.0, index=closes.index, columns=closes.columns)

    returns = closes.pct_change().fillna(0.0)
    alt_cols = [c for c in closes.columns if c != matched_bench]

    # Rolling beta estimation (30-day window)
    btc_ret = returns[matched_bench]
    rolling_cov = returns[alt_cols].rolling(lookback_window, min_periods=lookback_window // 2).cov(btc_ret)
    rolling_var = btc_ret.rolling(lookback_window, min_periods=lookback_window // 2).var()
    betas = rolling_cov.div(rolling_var, axis=0).fillna(1.0)

    # Cumulative beta-purged residuals
    residuals = returns[alt_cols].sub(betas.mul(btc_ret, axis=0), axis=0)
    cum_res = residuals.cumsum()

    # 1D Kalman Local-Level Filter on cumulative residuals
    n = len(cum_res)
    kalman_means = np.zeros((n, len(alt_cols)), dtype=np.float64)
    for j, col in enumerate(alt_cols):
        x_hat = cum_res[col].iloc[0]
        p_var = 1.0
        for t in range(n):
            y = cum_res[col].iloc[t]
            p_pred = p_var + process_noise
            k = p_pred / (p_pred + measurement_noise)
            x_hat = x_hat + k * (y - x_hat)
            p_var = (1.0 - k) * p_pred
            kalman_means[t, j] = x_hat

    kalman_df = pd.DataFrame(kalman_means, index=cum_res.index, columns=alt_cols)
    spread = cum_res - kalman_df
    spread_std = spread.rolling(20, min_periods=5).std().replace(0.0, np.nan)
    res_z = (spread / spread_std).fillna(0.0)

    long_res = (res_z < -z_entry).astype(float) * scale
    short_res = (res_z > z_entry).astype(float) * -scale
    mr_weights = pd.DataFrame(0.0, index=closes.index, columns=closes.columns)
    for col in alt_cols:
        mr_weights[col] = np.where(cash_mask, (long_res[col] + short_res[col]).fillna(0.0), 0.0)

    # Beta-hedge net alt exposure with benchmark
    mr_weights[matched_bench] = -mr_weights[alt_cols].sum(axis=1) * 0.5
    return mr_weights




def compute_residual_fip_allocations(
    closes: pd.DataFrame,
    volumes: pd.DataFrame,
    fundings: pd.DataFrame,
    params: Optional[Dict[str, Any]] = None,
) -> pd.DataFrame:
    """
    Compute unit target allocations incorporating residual momentum, FIP continuity,
    Sortino downside risk parity, systemic correlation shock governing, and
    optional orthogonal residual mean reversion during cash defense.
    """
    if params is None:
        params = {}

    scores = compute_residual_fip_scores(closes, volumes, fundings, params)
    returns = closes.pct_change().fillna(0.0)

    # 1. Sortino Downside Semi-Variance Risk Parity & Trend Gating
    raw_allocations = compute_target_allocations(
        closes=closes,
        composite_scores=scores,
        top_assets_count=int(params.get("top_assets_count", DEFAULT_TOP_ASSETS_COUNT)),
        volatility_window=int(params.get("volatility_window", 20)),
        btc_regime_window=int(params.get("btc_regime_window", 50)),
        bars_per_day=1,
        use_confidence_gate=bool(params.get("use_confidence_gate", True)),
        min_confidence=float(params.get("min_confidence", DEFAULT_MIN_CONFIDENCE)),
        allocation_method=str(params.get("allocation_method", "sortino_risk_parity")),
        use_asset_trend_gate=bool(params.get("use_asset_trend_gate", True)),
        asset_trend_window=int(params.get("asset_trend_window", 20)),
        use_dispersion_scaling=bool(params.get("use_dispersion_scaling", True)),
        dispersion_window=int(params.get("dispersion_window", 30)),
        dispersion_multiplier=float(params.get("dispersion_multiplier", 0.18)),
        target_vol=float(params.get("target_vol", DEFAULT_TARGET_VOL)),
        max_asset_weight=float(params.get("max_asset_weight", DEFAULT_MAX_ASSET_WEIGHT_PROP)),
    )

    # 2. Colin Bennett Correlation Shock Governor
    use_corr_governor = bool(params.get("use_correlation_governor", True))
    if use_corr_governor:
        corr_scale = compute_correlation_shock_governor(
            returns=returns,
            window=int(params.get("correlation_window", DEFAULT_CORRELATION_WINDOW)),
            shock_threshold=float(params.get("correlation_shock_threshold", DEFAULT_CORRELATION_SHOCK_THRESHOLD)),
            min_scale=float(params.get("correlation_min_scale", DEFAULT_CORRELATION_MIN_SCALE)),
        )
        raw_allocations = raw_allocations.mul(corr_scale, axis=0)

    # 3. Orthogonal Alt Residual Reversion Sleeve during cash defense periods
    use_sleeve = bool(params.get("use_orthogonal_bear_sleeve", DEFAULT_USE_ORTHOGONAL_BEAR_SLEEVE))
    if use_sleeve:
        sleeve_scale = float(params.get("bear_sleeve_scale", DEFAULT_BEAR_SLEEVE_SCALE))
        sleeve_z_entry = float(params.get("sleeve_z_entry", 1.25))
        sleeve_process_noise = float(params.get("kalman_process_noise", DEFAULT_KALMAN_PROCESS_NOISE))
        sleeve_measurement_noise = float(params.get("kalman_measurement_noise", DEFAULT_KALMAN_MEASUREMENT_NOISE))
        # Cash periods are when trend allocation is idle (sum of absolute weights is 0)
        cash_mask = (raw_allocations.abs().sum(axis=1) == 0.0)
        sleeve_weights = compute_alt_residual_reversion_sleeve(
            closes=closes,
            cash_mask=cash_mask,
            benchmark_symbol=str(params.get("benchmark_symbol", DEFAULT_BENCHMARK_SYMBOL)),
            scale=sleeve_scale,
            z_entry=sleeve_z_entry,
            process_noise=sleeve_process_noise,
            measurement_noise=sleeve_measurement_noise,
        )
        raw_allocations = raw_allocations + sleeve_weights

    tolerance = float(params.get("rebalance_tolerance", DEFAULT_REBALANCE_TOLERANCE))
    return apply_tolerance_band(raw_allocations, tolerance_band=tolerance)


def compute_propr_cppi_allocations(
    closes: pd.DataFrame,
    volumes: pd.DataFrame,
    fundings: pd.DataFrame,
    current_equity: float,
    static_floor: float = DEFAULT_STATIC_FLOOR,
    cushion_multiplier: float = DEFAULT_CPPI_CUSHION_MULTIPLIER,
    gear_cap: float = DEFAULT_CPPI_GEAR_CAP,
    params: Optional[Dict[str, Any]] = None,
) -> Dict[str, float]:
    """
    Pure functional allocation calculator for live execution and Nautilus adapters.
    Computes CPPI dynamic gear and target portfolio weights for the latest available bar.

    Parameters:
        closes: Historical closes DataFrame (bars x assets).
        volumes: Historical volumes DataFrame.
        fundings: Historical funding rates DataFrame.
        current_equity: Live account equity in USD.
        static_floor: Static drawdown floor (default: $23,500 for $25k account).
        cushion_multiplier: CPPI cushion multiplier (default: 5.0).
        gear_cap: Maximum exposure cap (default: 0.40).
        params: Strategy hyperparameter overrides.

    Returns:
        Dict[str, float]: Symbol -> target allocation weight.
    """
    if params is None:
        params = {}

    unit_allocations = compute_residual_fip_allocations(closes, volumes, fundings, params)
    latest_unit_weights = unit_allocations.iloc[-1].to_dict()

    # Canonical CPPI gear (vectorflow.core.cppi); overlays driven by params.
    dynamic_gear = compute_cppi_gear(
        current_equity=current_equity,
        static_floor=static_floor,
        cushion_multiplier=cushion_multiplier,
        gear_cap=gear_cap,
        params=params,
        closes=closes,
    )

    return {sym: float(w * dynamic_gear) for sym, w in latest_unit_weights.items()}


def create_portfolio(
    data: Union[pd.DataFrame, Dict[str, pd.DataFrame]],
    params: Optional[Dict[str, Any]] = None,
    use_intraday_barriers: bool = False,
    hourly_data: Optional[Dict[str, pd.DataFrame]] = None,
    **kwargs: Any,
) -> vbt.Portfolio:
    """
    Instantiate VectorBT Portfolio for Residual Momentum & FIP Multi-Factor Strategy.
    Enforces causal execution lag (.shift(1)), CPPI dynamic gearing, and exchange friction.
    """
    if params is None:
        params = {}

    if hourly_data is None and isinstance(data, dict):
        hourly_data = data

    initial_cash = float(params.get("initial_cash", DEFAULT_PROP_CAPITAL))
    static_floor = float(params.get("static_floor", DEFAULT_STATIC_FLOOR))
    cushion_multiplier = float(params.get("cushion_multiplier", DEFAULT_CPPI_CUSHION_MULTIPLIER))
    gear_cap = float(params.get("gear_cap", DEFAULT_CPPI_GEAR_CAP))
    fee_rate = float(params.get("fee_rate", DEFAULT_SLIGHT_FEE))
    slippage_rate = float(params.get("slippage", DEFAULT_SLIGHT_SLIPPAGE))
    use_funding = bool(params.get("use_funding", True))
    use_cppi = bool(params.get("use_cppi", True))
    timeframe = str(params.get("timeframe", "1D")).upper()

    panels = resample_panels(data, timeframe=timeframe)
    closes, volumes, fundings = panels["close"], panels["volume"], panels["funding"]
    opens = panels["open"]
    unit_allocations = compute_residual_fip_allocations(closes, volumes, fundings, params)

    use_downside_jump_filter = bool(params.get("use_downside_jump_filter", False))
    if use_downside_jump_filter and hourly_data is not None:
        djr_threshold = float(params.get("djr_threshold", DEFAULT_DJR_THRESHOLD))
        djr_min_scale = float(params.get("djr_min_scale", DEFAULT_DJR_MIN_SCALE))
        djr_window = int(params.get("djr_window", DEFAULT_DJR_WINDOW))
        djr_series = compute_downside_jump_ratio(
            hourly_df_dict=hourly_data,
            daily_index=closes.index,
            weights=unit_allocations,
            window_days=djr_window,
        )
        djr_scale = compute_djr_scale(
            djr_series,
            threshold=djr_threshold,
            min_scale=djr_min_scale,
        )
        unit_allocations = unit_allocations.mul(djr_scale, axis=0)

    n_bars, n_assets = closes.shape
    asset_returns = closes.pct_change().fillna(0.0)

    if use_cppi:
        cppi_weights = np.zeros((n_bars, n_assets), dtype=np.float64)
        running_equity = initial_cash
        min_order_notional = float(params.get("min_order_notional", 5.0))  # $5 Bybit min order notional (Rule 8)

        for t in range(n_bars):
            if t > 0:
                # 1. Realize price returns from bar t-1 positions held into bar t
                step_unit_return = float((cppi_weights[t - 1] * asset_returns.iloc[t].values).sum())
                running_equity *= max(1.0 + step_unit_return, 0.0)

                # 2. Settle perpetual funding cash debits/credits directly on equity cushion (Rule 8)
                # Long (w > 0) pays positive funding rate; short receives.
                if use_funding:
                    step_funding_cost = float((cppi_weights[t - 1] * fundings.iloc[t].values).sum()) * running_equity
                    running_equity -= step_funding_cost
                    running_equity = max(running_equity, 1.0)

            # 3. Compute dynamic gear at bar t from updated net-liq equity
            dynamic_gear = compute_cppi_gear(
                current_equity=running_equity,
                static_floor=static_floor,
                cushion_multiplier=cushion_multiplier,
                gear_cap=gear_cap,
                params=params,
                closes=closes.iloc[: t + 1],
            )
            raw_target_weights = unit_allocations.iloc[t].to_numpy(dtype=np.float64) * dynamic_gear

            # 4. Filter sub-notional dust orders below exchange minimum ($5 Bybit limit)
            if min_order_notional > 0 and running_equity > 0:
                min_weight = min_order_notional / running_equity
                raw_target_weights = np.where(np.abs(raw_target_weights) < min_weight, 0.0, raw_target_weights)

            cppi_weights[t] = raw_target_weights

        scaled_allocations = pd.DataFrame(cppi_weights, index=closes.index, columns=closes.columns)
    else:
        gross_scale = float(params.get("gross_exposure_scale", 0.30))
        scaled_allocations = unit_allocations * gross_scale

    # Causal lag: decisions at bar t-1 executed at bar t
    executed_allocations = apply_execution_lag(scaled_allocations, params)

    use_nan_deadband = bool(params.get("use_nan_deadband", False))
    rebalance_tolerance = float(params.get("rebalance_tolerance", DEFAULT_REBALANCE_TOLERANCE))
    if use_nan_deadband:
        executed_allocations = apply_inertia_deadband(
            executed_allocations,
            tolerance=rebalance_tolerance,
            mask_inactive=True,
        )

    # Perpetual funding is a real cost on the DEPLOYED notional, so it is charged
    # through the price series handed to the engine: the reported equity is net of
    # carry, and shorts receive it automatically. Signals above stay on RAW closes.
    execution_closes = funding_adjusted_closes(closes, fundings) if use_funding else closes

    portfolio = vbt.Portfolio.from_orders(
        close=execution_closes,
        price=opens,
        size=executed_allocations,
        size_type="targetpercent",
        fees=fee_rate,
        slippage=slippage_rate,
        freq=timeframe,
        init_cash=initial_cash,
        cash_sharing=True,
        **kwargs,
    )

    # Optional intraday bracket audit / stop-loss simulation on the hourly path.
    # Reuses the shared primitive so residual_fip does not duplicate the bracket block
    # that prop_firm_multi_factor carries.
    if use_intraday_barriers and hourly_data is not None:
        from vectorflow.validation.intraday_brackets import attach_barrier_diagnostics

        attach_barrier_diagnostics(
            portfolio,
            hourly_data,
            params,
            fee_rate=fee_rate,
            slippage_rate=slippage_rate,
            execution_lag_days=int(params.get("execution_lag_bars", 1)),
            signal_weights=unit_allocations,
        )

    return portfolio
