#!/usr/bin/env python3
"""
Daily Multi-Factor Perpetual Dispersion Strategy (DMFD)
======================================================
Quantitative alpha harvesting for crypto perpetual futures:
1. Cross-sectional multi-factor composite:
   - Momentum (5-day + 15-day return composite)
   - Trend distance from 20-day simple moving average
   - Inverted 3-day average perpetual funding rate (harvests negative funding, avoids crowded longs)
   - 10-day volume volatility dispersion
2. Dynamic Factor Weighting with Bayesian Shrunk Information Coefficient (IC)
3. Purged Non-Leakage Meta Confidence Gate (Dub0x3A)
4. Macro regime gate (BTC > 50-day moving average)
5. Optional Causal 3-State Shannon Entropy Tail-Risk Filter (RitOnchain)
6. Inverse-volatility risk parity sizing with friction-reducing tolerance band (8% default)
7. Configured with very slight realistic fees (0.02% maker fee + 0.01% slippage)
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from scipy import stats
import vectorbt as vbt

# Strategy constants (specified in calendar days for economic consistency across timeframes)
DEFAULT_LOOKBACK_FAST_DAYS = 5
DEFAULT_LOOKBACK_SLOW_DAYS = 15
DEFAULT_SMA_TREND_DAYS = 20
DEFAULT_FUNDING_WINDOW_DAYS = 3
DEFAULT_VOLUME_VOL_DAYS = 10
DEFAULT_BTC_REGIME_DAYS = 50
DEFAULT_VOLATILITY_DAYS = 20
DEFAULT_TOP_ASSETS_COUNT = 3
DEFAULT_ALLOCATION_METHOD = "alpha_risk_parity"
DEFAULT_REBALANCE_TOLERANCE = 0.08
DEFAULT_SLIGHT_FEE = 0.0002  # 0.02% (2 bps maker fee)
DEFAULT_SLIGHT_SLIPPAGE = 0.0001  # 0.01% (1 bp slippage)
DEFAULT_INITIAL_CASH = 10000.0
DEFAULT_ANNUAL_DAYS = 365
DEFAULT_TIMEFRAME = "1d"

# Advanced quantitative tuning constants
DEFAULT_IC_LOOKBACK_DAYS = 30
DEFAULT_IC_PRIOR = 0.03
DEFAULT_IC_SHRINKAGE_WEIGHT = 0.30
DEFAULT_IC_FLOOR = 0.005
DEFAULT_CONFIDENCE_THRESHOLD = 0.20
DEFAULT_ENTROPY_THRESHOLD = 0.85
DEFAULT_ENTROPY_SMOOTHING_SPAN = 7
DEFAULT_CRISIS_PROBABILITY_THRESHOLD = 0.40
DEFAULT_REGIME_LOOKBACK_DAYS = 60
DEFAULT_REGIME_VOLATILITY_LOOKBACK = 180
DEFAULT_CRISIS_VOLATILITY_QUANTILE = 0.85
DEFAULT_ASSET_TREND_WINDOW: int = 20
DEFAULT_DISPERSION_WINDOW: int = 30
DEFAULT_DISPERSION_INTENSITY: float = 0.25
DEFAULT_DOWNSIDE_VOLATILITY_FLOOR: float = 0.35

# Static factor weights baseline
WEIGHT_MOMENTUM = 0.30
WEIGHT_TREND_DISTANCE = 0.20
WEIGHT_FUNDING = 0.35
WEIGHT_VOLUME_VOLATILITY = 0.15

TIMEFRAME_BARS_PER_DAY = {
    "1h": 24,
    "2h": 12,
    "4h": 6,
    "8h": 3,
    "12h": 2,
    "1d": 1,
    "1D": 1,
}


def cross_sectional_zscore(dataframe: pd.DataFrame) -> pd.DataFrame:
    """
    Standardize features cross-sectionally across assets for each timestamp.
    """
    row_mean = dataframe.mean(axis=1)
    row_std = dataframe.std(axis=1).replace(0, np.nan)
    return dataframe.sub(row_mean, axis=0).div(row_std, axis=0).fillna(0.0)


def compute_rolling_information_coefficient(
    factor_scores: pd.DataFrame,
    closes: pd.DataFrame,
    window: int = DEFAULT_IC_LOOKBACK_DAYS,
) -> pd.Series:
    """
    Compute strictly causal rolling Spearman rank Information Coefficient (IC).
    Correlates factor values at t-1 with realized returns at t.
    """
    realized_returns = closes.pct_change()
    daily_information_coefficients: List[float] = []
    timestamps = factor_scores.index

    for index in range(1, len(timestamps)):
        current_time = timestamps[index]
        previous_time = timestamps[index - 1]

        factor_values = factor_scores.loc[previous_time].to_numpy()
        return_values = realized_returns.loc[current_time].to_numpy()

        valid_mask = np.isfinite(factor_values) & np.isfinite(return_values)
        if np.sum(valid_mask) >= 2 and np.std(factor_values[valid_mask]) > 0 and np.std(return_values[valid_mask]) > 0:
            correlation, _ = stats.spearmanr(factor_values[valid_mask], return_values[valid_mask])
            daily_information_coefficients.append(float(correlation) if np.isfinite(correlation) else 0.0)
        else:
            daily_information_coefficients.append(0.0)

    ic_series = pd.Series(daily_information_coefficients, index=timestamps[1:])
    rolling_mean_ic = ic_series.rolling(window).mean().reindex(timestamps).fillna(0.0)
    return rolling_mean_ic


def compute_shannon_entropy_filter(
    closes: pd.DataFrame,
    threshold: float = DEFAULT_ENTROPY_THRESHOLD,
    smoothing_span: int = DEFAULT_ENTROPY_SMOOTHING_SPAN,
) -> pd.Series:
    """
    Compute causal 3-state regime model and Shannon entropy uncertainty filter on BTC.
    State 1: Low-Volatility Bull (50d return > 0, 20d vol < rolling median vol)
    State 2: High-Volatility Trending (|50d return| > 0, 20d vol >= rolling median vol)
    State 3: Crisis / Tail Risk (20d return < -1.5*20d vol or 20d vol > rolling 85th percentile)
    """
    btc_column = next((col for col in closes.columns if "btc" in col.lower()), closes.columns[0])
    btc_prices = closes[btc_column]

    return_50d = btc_prices.pct_change(DEFAULT_BTC_REGIME_DAYS)
    return_20d = btc_prices.pct_change(DEFAULT_VOLATILITY_DAYS)
    volatility_20d = btc_prices.pct_change().rolling(DEFAULT_VOLATILITY_DAYS).std()

    rolling_median_vol = volatility_20d.rolling(DEFAULT_REGIME_VOLATILITY_LOOKBACK).median()
    rolling_high_vol = volatility_20d.rolling(DEFAULT_REGIME_VOLATILITY_LOOKBACK).quantile(DEFAULT_CRISIS_VOLATILITY_QUANTILE)

    total_bars = len(btc_prices)
    scale_factor = pd.Series(1.0, index=btc_prices.index)
    window = DEFAULT_REGIME_LOOKBACK_DAYS

    for index in range(window, total_bars):
        window_ret50 = return_50d.iloc[index - window : index]
        window_ret20 = return_20d.iloc[index - window : index]
        window_vol20 = volatility_20d.iloc[index - window : index]
        window_median = rolling_median_vol.iloc[index - window : index]
        window_high = rolling_high_vol.iloc[index - window : index]

        is_crisis = (window_ret20 < -1.5 * window_vol20) | (window_vol20 > window_high)
        is_bull = (window_ret50 > 0) & (window_vol20 < window_median) & (~is_crisis)
        is_highvol = (~is_bull) & (~is_crisis)

        prob_crisis = float(is_crisis.mean())
        prob_bull = float(is_bull.mean())
        prob_highvol = float(is_highvol.mean())

        probabilities = np.array([prob_bull, prob_highvol, prob_crisis], dtype=np.float64) + 1e-6
        probabilities /= probabilities.sum()

        entropy = -np.sum(probabilities * np.log(probabilities))
        normalized_entropy = entropy / np.log(3.0)

        if prob_crisis > DEFAULT_CRISIS_PROBABILITY_THRESHOLD:
            scale_factor.iloc[index] = 0.0
        elif normalized_entropy > threshold:
            scale_factor.iloc[index] = max(0.0, 1.0 - normalized_entropy)
        else:
            scale_factor.iloc[index] = 1.0

    # Smooth scale factor with EMA to prevent high-frequency trade churning
    smoothed_scale_factor = scale_factor.ewm(span=smoothing_span).mean()
    return smoothed_scale_factor


def extract_resampled_series(
    data: Union[Dict[str, pd.DataFrame], pd.DataFrame],
    timeframe: str = DEFAULT_TIMEFRAME,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Extract aligned close, volume, and funding dataframes resampled to target timeframe.
    Handles dictionary of asset DataFrames or pre-aligned DataFrames.
    """
    freq_rule = timeframe.upper() if timeframe.lower() == "1d" else timeframe.lower()

    if isinstance(data, dict):
        closes_dict: Dict[str, pd.Series] = {}
        volumes_dict: Dict[str, pd.Series] = {}
        fundings_dict: Dict[str, pd.Series] = {}

        for asset_name, asset_df in data.items():
            df_copy = asset_df.copy()
            if not isinstance(df_copy.index, pd.DatetimeIndex):
                df_copy.index = pd.to_datetime(df_copy.index, utc=True)

            resampled_close = df_copy["close"].resample(freq_rule).last()
            resampled_volume = df_copy["volume"].resample(freq_rule).sum() if "volume" in df_copy.columns else pd.Series(1.0, index=resampled_close.index)
            resampled_funding = df_copy["funding"].resample(freq_rule).sum() if "funding" in df_copy.columns else pd.Series(0.0, index=resampled_close.index)

            closes_dict[asset_name] = resampled_close
            volumes_dict[asset_name] = resampled_volume
            fundings_dict[asset_name] = resampled_funding

        closes = pd.DataFrame(closes_dict).dropna()
        volumes = pd.DataFrame(volumes_dict).reindex(closes.index).fillna(0.0)
        fundings = pd.DataFrame(fundings_dict).reindex(closes.index).fillna(0.0)
        return closes, volumes, fundings

    elif isinstance(data, pd.DataFrame):
        # A frame with a 'close' column is a single OHLC(V) asset -> resample it the
        # same way as the dict branch. Otherwise the columns are already assets
        # (a pre-aligned wide close panel) and are used as-is.
        if "close" in data.columns:
            frame = data.copy()
            if not isinstance(frame.index, pd.DatetimeIndex):
                frame.index = pd.to_datetime(frame.index, utc=True)

            closes = frame[["close"]].resample(freq_rule).last()
            if "volume" in frame.columns:
                volumes = frame["volume"].resample(freq_rule).sum().to_frame("close")
            else:
                volumes = pd.DataFrame(1.0, index=closes.index, columns=["close"])
            if "funding" in frame.columns:
                fundings = frame["funding"].resample(freq_rule).sum().to_frame("close")
            else:
                fundings = pd.DataFrame(0.0, index=closes.index, columns=["close"])

            volumes = volumes.reindex(closes.index).fillna(0.0)
            fundings = fundings.reindex(closes.index).fillna(0.0)
            return closes, volumes, fundings

        closes = data.copy()
        volumes = pd.DataFrame(1.0, index=closes.index, columns=closes.columns)
        fundings = pd.DataFrame(0.0, index=closes.index, columns=closes.columns)
        return closes, volumes, fundings

    else:
        raise TypeError(f"Unsupported data type: {type(data)}. Must be DataFrame or Dict[str, DataFrame].")


def compute_composite_scores(
    closes: pd.DataFrame,
    volumes: pd.DataFrame,
    fundings: pd.DataFrame,
    lookback_fast: int = DEFAULT_LOOKBACK_FAST_DAYS,
    lookback_slow: int = DEFAULT_LOOKBACK_SLOW_DAYS,
    trend_window: int = DEFAULT_SMA_TREND_DAYS,
    funding_window: int = DEFAULT_FUNDING_WINDOW_DAYS,
    volume_vol_window: int = DEFAULT_VOLUME_VOL_DAYS,
    use_dynamic_ic: bool = False,
    ic_lookback_days: int = DEFAULT_IC_LOOKBACK_DAYS,
) -> pd.DataFrame:
    """
    Compute multi-factor composite scores cross-sectionally for each asset.
    Supports either static factor weights or Bayesian shrunk dynamic IC weights.
    """
    # 1. Multi-horizon momentum factor
    return_fast = closes.pct_change(lookback_fast)
    return_slow = closes.pct_change(lookback_slow)
    momentum_composite = 0.5 * return_fast + 0.5 * return_slow

    # 2. Distance to SMA trend
    moving_average_trend = closes.rolling(trend_window).mean()
    trend_distance = (closes - moving_average_trend) / moving_average_trend.replace(0, np.nan)

    # 3. 3-day inverted perpetual funding rate (rewards negative funding, avoids crowded longs)
    funding_smoothed = -fundings.rolling(funding_window).mean()

    # 4. Volume volatility dispersion
    volume_volatility = volumes.pct_change().rolling(volume_vol_window).std()

    # Standardize factors cross-sectionally
    zscore_momentum = cross_sectional_zscore(momentum_composite)
    zscore_trend = cross_sectional_zscore(trend_distance)
    zscore_funding = cross_sectional_zscore(funding_smoothed)
    zscore_volume_vol = cross_sectional_zscore(volume_volatility)

    if not use_dynamic_ic:
        # Static baseline weighting
        composite_scores = (
            WEIGHT_MOMENTUM * zscore_momentum
            + WEIGHT_TREND_DISTANCE * zscore_trend
            + WEIGHT_FUNDING * zscore_funding
            + WEIGHT_VOLUME_VOLATILITY * zscore_volume_vol
        )
    else:
        # Dynamic Bayesian Shrunk IC Weighting
        ic_momentum_raw = compute_rolling_information_coefficient(zscore_momentum, closes, ic_lookback_days)
        ic_trend_raw = compute_rolling_information_coefficient(zscore_trend, closes, ic_lookback_days)
        ic_funding_raw = compute_rolling_information_coefficient(zscore_funding, closes, ic_lookback_days)
        ic_vol_raw = compute_rolling_information_coefficient(zscore_volume_vol, closes, ic_lookback_days)

        # Apply shrinkage: lambda * IC_rolling + (1 - lambda) * IC_prior, bounded from below
        shrinkage = DEFAULT_IC_SHRINKAGE_WEIGHT
        prior = DEFAULT_IC_PRIOR
        floor = DEFAULT_IC_FLOOR

        ic_momentum_shrunk = (shrinkage * ic_momentum_raw + (1.0 - shrinkage) * prior).clip(lower=floor)
        ic_trend_shrunk = (shrinkage * ic_trend_raw + (1.0 - shrinkage) * prior).clip(lower=floor)
        ic_funding_shrunk = (shrinkage * ic_funding_raw + (1.0 - shrinkage) * prior).clip(lower=floor)
        ic_vol_shrunk = (shrinkage * ic_vol_raw + (1.0 - shrinkage) * prior).clip(lower=floor)

        total_shrunk_ic = ic_momentum_shrunk + ic_trend_shrunk + ic_funding_shrunk + ic_vol_shrunk
        weight_momentum_dyn = ic_momentum_shrunk / total_shrunk_ic
        weight_trend_dyn = ic_trend_shrunk / total_shrunk_ic
        weight_funding_dyn = ic_funding_shrunk / total_shrunk_ic
        weight_vol_dyn = ic_vol_shrunk / total_shrunk_ic

        composite_scores = (
            zscore_momentum.mul(weight_momentum_dyn, axis=0)
            + zscore_trend.mul(weight_trend_dyn, axis=0)
            + zscore_funding.mul(weight_funding_dyn, axis=0)
            + zscore_volume_vol.mul(weight_vol_dyn, axis=0)
        )

    return composite_scores


def compute_target_allocations(
    closes: pd.DataFrame,
    composite_scores: pd.DataFrame,
    top_assets_count: int = DEFAULT_TOP_ASSETS_COUNT,
    volatility_window: int = DEFAULT_VOLATILITY_DAYS,
    btc_regime_window: int = DEFAULT_BTC_REGIME_DAYS,
    bars_per_day: int = 1,
    use_confidence_gate: bool = False,
    min_confidence: float = DEFAULT_CONFIDENCE_THRESHOLD,
    use_entropy_filter: bool = False,
    entropy_threshold: float = DEFAULT_ENTROPY_THRESHOLD,
    allocation_method: str = DEFAULT_ALLOCATION_METHOD,
    use_asset_trend_gate: bool = False,
    asset_trend_window: int = DEFAULT_ASSET_TREND_WINDOW,
    use_dispersion_scaling: bool = False,
    dispersion_window: int = DEFAULT_DISPERSION_WINDOW,
    dispersion_multiplier: float = DEFAULT_DISPERSION_INTENSITY,
) -> pd.DataFrame:
    """
    Determine target portfolio weights using Alpha/Sortino-Weighted Risk Parity or inverse-volatility,
    macro regime gate, individual asset trend gate, optional meta confidence gate, optional Shannon
    entropy filter, and optional cross-sectional dispersion scaling.
    """
    # 1. Identify macro regime: BTC > 50-day SMA
    btc_column = next((col for col in closes.columns if "btc" in col.lower()), closes.columns[0])
    btc_trend_ma = closes[btc_column].rolling(btc_regime_window).mean()
    macro_bull_regime = closes[btc_column] > btc_trend_ma

    # 2. Realized volatility for risk parity sizing (total variance or downside semi-variance)
    is_downside_method = allocation_method in ["sortino_risk_parity", "downside_risk_parity"]
    if is_downside_method:
        downside_returns = closes.pct_change().clip(upper=0.0)
        realized_volatility = (
            downside_returns.rolling(volatility_window).std()
            * np.sqrt(DEFAULT_ANNUAL_DAYS * bars_per_day)
        )
        realized_volatility = realized_volatility.replace(0, np.nan).fillna(DEFAULT_DOWNSIDE_VOLATILITY_FLOOR)
    else:
        realized_volatility = (
            closes.pct_change().rolling(volatility_window).std()
            * np.sqrt(DEFAULT_ANNUAL_DAYS * bars_per_day)
        )
        realized_volatility = realized_volatility.replace(0, np.nan).fillna(0.50)

    # 3. Rank assets cross-sectionally descending (highest composite score = rank 1)
    ranks = composite_scores.rank(axis=1, ascending=False)
    selected_mask = ranks <= top_assets_count

    # 4. Meta Confidence Gate (Dub0x3A): discard weak trades where score < min_confidence
    if use_confidence_gate:
        selected_mask = selected_mask & (composite_scores >= min_confidence)

    # 5. Asset Trend Gate: require individual asset close > EMA to prevent catching falling knives
    if use_asset_trend_gate:
        trend_span_bars = max(2, asset_trend_window * bars_per_day)
        asset_trend_ema = closes.ewm(span=trend_span_bars).mean()
        selected_mask = selected_mask & (closes > asset_trend_ema)

    # 6. Portfolio Allocation
    if allocation_method in ["alpha_risk_parity", "sortino_risk_parity", "downside_risk_parity"]:
        # Risk Parity: weight proportional to excess alpha over variance (total or downside)
        variance = (realized_volatility ** 2).replace(0, np.nan)
        excess_alpha = (composite_scores - min_confidence).clip(lower=0.0) if use_confidence_gate else composite_scores.clip(lower=0.0)
        raw_weights = (excess_alpha / variance).mul(selected_mask.astype(float))
        sum_raw_weights = raw_weights.sum(axis=1).replace(0, np.nan)
        normalized_weights = raw_weights.div(sum_raw_weights, axis=0).fillna(0.0)
    else:
        # Standard inverse volatility weights among selected assets
        raw_weights = selected_mask.astype(float).div(realized_volatility)
        sum_raw_weights = raw_weights.sum(axis=1).replace(0, np.nan)
        normalized_weights = raw_weights.div(sum_raw_weights, axis=0).fillna(0.0)

    # 7. Enforce cash defense when macro regime is bearish
    regime_aligned_weights = normalized_weights.mul(macro_bull_regime, axis=0).fillna(0.0)

    # 8. Optional Shannon Entropy tail risk filter (RitOnchain)
    if use_entropy_filter:
        entropy_scale = compute_shannon_entropy_filter(closes, threshold=entropy_threshold)
        regime_aligned_weights = regime_aligned_weights.mul(entropy_scale, axis=0).fillna(0.0)

    # 9. Optional Cross-Sectional Dispersion Regime Sizing
    if use_dispersion_scaling:
        cross_sectional_dispersion = closes.pct_change().std(axis=1)
        dispersion_bars = max(2, dispersion_window * bars_per_day)
        rolling_dispersion_mean = cross_sectional_dispersion.rolling(dispersion_bars).mean()
        rolling_dispersion_std = cross_sectional_dispersion.rolling(dispersion_bars).std().replace(0, np.nan)
        dispersion_z_score = ((cross_sectional_dispersion - rolling_dispersion_mean) / rolling_dispersion_std).fillna(0.0)
        dispersion_scale = (1.0 + dispersion_multiplier * dispersion_z_score.clip(lower=-1.0, upper=1.0)).fillna(1.0)
        regime_aligned_weights = regime_aligned_weights.mul(dispersion_scale, axis=0).fillna(0.0)

    return regime_aligned_weights



def apply_tolerance_band(
    target_weights: pd.DataFrame,
    tolerance_band: float = DEFAULT_REBALANCE_TOLERANCE,
) -> pd.DataFrame:
    """
    Filter rebalances using a tolerance band buffer to avoid daily friction.
    Only updates portfolio allocation if target weight drifts >= tolerance_band.
    """
    buffered_weights = target_weights.copy()
    current_allocation = np.zeros(target_weights.shape[1], dtype=np.float64)

    for row_index in range(len(target_weights)):
        target_allocation = target_weights.iloc[row_index].to_numpy()
        absolute_drift = np.abs(target_allocation - current_allocation)

        if np.any(absolute_drift >= tolerance_band):
            current_allocation = target_allocation.copy()

        buffered_weights.iloc[row_index] = current_allocation

    return buffered_weights


def create_portfolio(
    data: Union[Dict[str, pd.DataFrame], pd.DataFrame],
    params: Optional[Dict[str, Any]] = None,
    **kwargs: Any,
) -> vbt.Portfolio:
    """
    Build VectorBT Portfolio for Daily Multi-Factor Perpetual Dispersion Strategy.

    Args:
        data: Dict of asset DataFrames or multi-column price DataFrame
        params: Strategy parameters dictionary
        **kwargs: Additional parameters passed to Portfolio.from_orders

    Returns:
        vbt.Portfolio backtest instance
    """
    if params is None:
        params = {}

    # Extract parameters with validated defaults
    timeframe = str(params.get("timeframe", DEFAULT_TIMEFRAME)).lower()
    bars_per_day = TIMEFRAME_BARS_PER_DAY.get(timeframe, 1)

    lookback_fast_days = int(params.get("lookback_fast", DEFAULT_LOOKBACK_FAST_DAYS))
    lookback_slow_days = int(params.get("lookback_slow", DEFAULT_LOOKBACK_SLOW_DAYS))
    trend_window_days = int(params.get("trend_window", DEFAULT_SMA_TREND_DAYS))
    funding_window_days = int(params.get("funding_window", DEFAULT_FUNDING_WINDOW_DAYS))
    volume_vol_window_days = int(params.get("volume_vol_window", DEFAULT_VOLUME_VOL_DAYS))
    volatility_window_days = int(params.get("volatility_window", DEFAULT_VOLATILITY_DAYS))
    btc_regime_window_days = int(params.get("btc_regime_window", DEFAULT_BTC_REGIME_DAYS))
    top_assets_count = int(params.get("top_assets_count", DEFAULT_TOP_ASSETS_COUNT))
    allocation_method = str(params.get("allocation_method", DEFAULT_ALLOCATION_METHOD))
    rebalance_tolerance = float(params.get("rebalance_tolerance", DEFAULT_REBALANCE_TOLERANCE))

    # Advanced validated parameters
    use_dynamic_ic = bool(params.get("use_dynamic_ic", False))
    ic_lookback_days = int(params.get("ic_lookback_days", DEFAULT_IC_LOOKBACK_DAYS))
    use_confidence_gate = bool(params.get("use_confidence_gate", False))
    min_confidence = float(params.get("min_confidence", DEFAULT_CONFIDENCE_THRESHOLD))
    use_entropy_filter = bool(params.get("use_entropy_filter", False))
    entropy_threshold = float(params.get("entropy_threshold", DEFAULT_ENTROPY_THRESHOLD))
    gross_exposure_scale = float(params.get("gross_exposure_scale", 1.0))
    use_asset_trend_gate = bool(params.get("use_asset_trend_gate", False))
    asset_trend_window_days = int(params.get("asset_trend_window", DEFAULT_ASSET_TREND_WINDOW))
    use_dispersion_scaling = bool(params.get("use_dispersion_scaling", False))
    dispersion_window_days = int(params.get("dispersion_window", DEFAULT_DISPERSION_WINDOW))
    dispersion_multiplier = float(params.get("dispersion_multiplier", DEFAULT_DISPERSION_INTENSITY))

    # Convert day parameters to bar counts for target timeframe
    lookback_fast = max(1, lookback_fast_days * bars_per_day)
    lookback_slow = max(2, lookback_slow_days * bars_per_day)
    trend_window = max(2, trend_window_days * bars_per_day)
    funding_window = max(1, funding_window_days * bars_per_day)
    volume_vol_window = max(2, volume_vol_window_days * bars_per_day)
    volatility_window = max(2, volatility_window_days * bars_per_day)
    btc_regime_window = max(2, btc_regime_window_days * bars_per_day)

    # Fee defaults
    fee_rate = float(params.get("fee_rate", DEFAULT_SLIGHT_FEE))
    slippage_rate = float(params.get("slippage", DEFAULT_SLIGHT_SLIPPAGE))
    initial_cash = float(params.get("initial_cash", DEFAULT_INITIAL_CASH))

    # Extract clean resampled series
    closes, volumes, fundings = extract_resampled_series(data, timeframe=timeframe)

    min_required_bars = max(btc_regime_window, lookback_slow, volatility_window, ic_lookback_days) + 1
    if len(closes) < min_required_bars:
        raise ValueError(f"Insufficient history: {len(closes)} bars available, {min_required_bars} required.")

    # 1. Compute composite multi-factor scores (static or dynamic IC)
    composite_scores = compute_composite_scores(
        closes=closes,
        volumes=volumes,
        fundings=fundings,
        lookback_fast=lookback_fast,
        lookback_slow=lookback_slow,
        trend_window=trend_window,
        funding_window=funding_window,
        volume_vol_window=volume_vol_window,
        use_dynamic_ic=use_dynamic_ic,
        ic_lookback_days=ic_lookback_days,
    )

    # 2. Determine target allocations with inverse volatility / risk parity, regime gate, confidence gate & entropy filter
    target_allocations = compute_target_allocations(
        closes=closes,
        composite_scores=composite_scores,
        top_assets_count=top_assets_count,
        volatility_window=volatility_window,
        btc_regime_window=btc_regime_window,
        bars_per_day=bars_per_day,
        use_confidence_gate=use_confidence_gate,
        min_confidence=min_confidence,
        use_entropy_filter=use_entropy_filter,
        entropy_threshold=entropy_threshold,
        allocation_method=allocation_method,
        use_asset_trend_gate=use_asset_trend_gate,
        asset_trend_window=asset_trend_window_days,
        use_dispersion_scaling=use_dispersion_scaling,
        dispersion_window=dispersion_window_days,
        dispersion_multiplier=dispersion_multiplier,
    )


    # 3. Apply tolerance band to avoid friction
    buffered_allocations = apply_tolerance_band(
        target_weights=target_allocations,
        tolerance_band=rebalance_tolerance,
    )
    if gross_exposure_scale != 1.0:
        buffered_allocations = buffered_allocations * gross_exposure_scale

    # 4. Generate VectorBT portfolio from target percent orders
    portfolio = vbt.Portfolio.from_orders(
        close=closes,
        size=buffered_allocations,
        size_type="targetpercent",
        fees=fee_rate,
        slippage=slippage_rate,
        freq=timeframe,
        init_cash=initial_cash,
        cash_sharing=True,
        **kwargs,
    )

    return portfolio
