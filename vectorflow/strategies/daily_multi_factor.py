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

Optional book-sourced upgrade mechanisms (all default OFF; pre-registered test
protocol in misc/dmfd_upgrade_test.py, provenance: Carver Systematic Trading /
Advanced Futures, Kaufman Trading Systems, Carhart 1997, AQR, Bennett Trading
Volatility):
- momentum_spec: "multi_horizon" (1/3/6m + Carhart 12-1 blend) or
  "regression_slope" (Kaufman <=20d log-price OLS slope) instead of legacy 5/15d
- use_funding_slope: fifth factor, 3d mean funding minus 30d mean (change vs level)
- forecast_cap: clip factor z-scores at +/- cap (Carver forecast capping)
- vol_estimator="improved": blended zero-drift EWMA(32d) variance with a
  Kaufman 20% banded re-scaling
- use_correlation_haircut: implied-correlation exposure multiplier
- gate_spec="graded": BTC SMA-ensemble exposure {21,42,63,84,105}d / 5
  instead of the binary SMA50 gate
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from scipy import stats
import vectorbt as vbt

from vectorflow.core.hrp import compute_hrp_weights
from vectorflow.core.indicators import cross_sectional_zscore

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
# vbt.Portfolio.from_orders fills a target at the SAME bar's close. Signals are
# computed from bar t's close, so executed allocations must lag by one bar:
# a target decided on bar t fills at bar t+1's close (causal execution).
DEFAULT_EXECUTION_LAG_BARS = 1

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
DEFAULT_TARGET_VOL: float = 0.15
DEFAULT_MAX_ASSET_WEIGHT: float = 0.30

# Static factor weights baseline
WEIGHT_MOMENTUM = 0.30
WEIGHT_TREND_DISTANCE = 0.20
WEIGHT_FUNDING = 0.35
WEIGHT_VOLUME_VOLATILITY = 0.15

# Book-sourced upgrade constants (pre-registered 2026-09-10, provenance in
# misc/dmfd_upgrade_test.py protocol header; all values fixed, no tuning)
MOMENTUM_HORIZONS_DAYS = (21, 63, 126, 252)   # AQR 1/3/6/12m blend; 252d leg skips recent 21d (Carhart 12-1)
DEFAULT_SLOPE_WINDOW_DAYS = 20                # Kaufman: log-price regression slope, n <= 20d
DEFAULT_FUNDING_SLOPE_SHORT_DAYS = 3          # funding slope = 3d mean minus 30d mean (change, not level)
DEFAULT_FUNDING_SLOPE_LONG_DAYS = 30
WEIGHT_FUNDING_SLOPE = 0.15                   # static weight of the funding-slope factor (others rescaled)
DEFAULT_VOL_EWMA_SPAN_DAYS = 32               # ~ lambda 0.94 zero-drift EWMA variance
DEFAULT_VOL_BLEND_FAST = 0.70                 # 0.7 * EWMA(32d) + 0.3 * long-run blend
DEFAULT_VOL_BAND = 0.20                       # Kaufman banded re-scaling threshold
DEFAULT_CORR_WINDOW_DAYS = 30                 # correlation-haircut estimation window
DEFAULT_GATE_LOOKBACK_DAYS = (21, 42, 63, 84, 105)  # graded SMA-ensemble gate lookbacks

TIMEFRAME_BARS_PER_DAY = {
    "1h": 24,
    "2h": 12,
    "4h": 6,
    "8h": 3,
    "12h": 2,
    "1d": 1,
    "1D": 1,
}


# `cross_sectional_zscore` now lives in vectorflow.core.indicators (single canonical
# definition) and is imported above. It is re-exported here for backwards compatibility
# because existing callers -- including tests/test_daily_multi_factor.py -- import it
# from this module. Verified bit-identical to the previous local copy, including on
# NaN and zero-variance rows.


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
    crisis_probability_threshold: float = DEFAULT_CRISIS_PROBABILITY_THRESHOLD,
) -> pd.Series:
    """
    Compute causal 3-state regime model and Shannon entropy uncertainty filter on BTC.
    State 1: Low-Volatility Bull (50d return > 0, 20d vol < rolling median vol)
    State 2: High-Volatility Trending (|50d return| > 0, 20d vol >= rolling median vol)
    State 3: Crisis / Tail Risk (20d return < -1.5*20d vol or 20d vol > rolling 85th percentile)
    Scale is forced to 0 when the trailing 60-day crisis frequency exceeds
    `crisis_probability_threshold` (doc §2B proposes 0.70; default keeps the
    legacy 0.40).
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

        if prob_crisis > crisis_probability_threshold:
            scale_factor.iloc[index] = 0.0
        elif normalized_entropy > threshold:
            scale_factor.iloc[index] = max(0.0, 1.0 - normalized_entropy)
        else:
            scale_factor.iloc[index] = 1.0

    # Smooth scale factor with EMA to prevent high-frequency trade churning
    smoothed_scale_factor = scale_factor.ewm(span=smoothing_span).mean()
    return smoothed_scale_factor


def compute_crisis_regime_gate(
    closes: pd.DataFrame,
    vol_window: int = DEFAULT_VOLATILITY_DAYS,
    median_window: int = DEFAULT_REGIME_VOLATILITY_LOOKBACK,
    crisis_quantile: float = 0.90,
) -> pd.Series:
    """
    Lightweight causal K=3-lite crisis switch on BTC (doc §2A observables:
    mu_20d, sigma_20d vs trailing 180d median, 90th-percentile crisis rule).

    Crisis at bar t iff the trailing 20d return is worse than -2x the trailing
    20d vol, or the 20d vol exceeds its trailing 180d 90th percentile.
    Returns 1.0 (risk-on) / 0.0 (crisis), shifted one bar so the gate is known
    before the fill it scales. Bars without enough history default to 1.0
    (same posture as the rest of the pipeline during warmup).
    """
    btc_column = next((col for col in closes.columns if "btc" in col.lower()), closes.columns[0])
    btc_prices = closes[btc_column]
    mu_short = btc_prices.pct_change(vol_window)
    sigma_short = btc_prices.pct_change().rolling(vol_window).std()
    rolling_median_vol = sigma_short.rolling(median_window).median()
    rolling_high_vol = sigma_short.rolling(median_window).quantile(crisis_quantile)

    computable = mu_short.notna() & sigma_short.notna() & rolling_median_vol.notna() & rolling_high_vol.notna()
    crisis = computable & ((mu_short < -2.0 * sigma_short) | (sigma_short > rolling_high_vol))
    gate = (~crisis).astype(float)
    gate.name = "crisis_regime_gate"
    return gate.shift(1).fillna(0.0)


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


def rolling_regression_slope(series: pd.Series, window: int) -> pd.Series:
    """
    Causal OLS slope of the series against time over a rolling window.
    Kaufman-style trend intensity: slope of log price, window <= 20 bars so it
    never degenerates into a long-horizon directional trend bet.
    """
    values = series.to_numpy(dtype=float)
    out = np.full(len(values), np.nan)
    if window < 2 or len(values) < window:
        return pd.Series(out, index=series.index)
    x = np.arange(window, dtype=float)
    x_centered = x - x.mean()
    denominator = float(np.sum(x_centered ** 2))
    if denominator <= 0.0:
        return pd.Series(out, index=series.index)
    for i in range(window - 1, len(values)):
        y = values[i - window + 1: i + 1]
        if np.all(np.isfinite(y)):
            out[i] = float(np.sum(x_centered * (y - y.mean())) / denominator)
    return pd.Series(out, index=series.index)


def apply_vol_band(volatility: pd.Series, band: float = DEFAULT_VOL_BAND) -> pd.Series:
    """
    Kaufman banded re-scaling: keep the currently-used volatility until the
    freshly estimated one differs by at least `band` (20%), then adopt it.
    Prevents constant micro re-scaling of positions on noise.
    """
    values = volatility.to_numpy(dtype=float)
    out = np.full(len(values), np.nan)
    used = float("nan")
    for i, value in enumerate(values):
        if not np.isfinite(value):
            out[i] = np.nan
            continue
        if not np.isfinite(used) or abs(value / used - 1.0) >= band:
            used = value
        out[i] = used
    return pd.Series(out, index=volatility.index)


def compute_improved_volatility(closes: pd.DataFrame, bars_per_day: int = 1) -> pd.DataFrame:
    """
    Blended zero-drift volatility estimator (Carver / Kaufman / RiskMetrics):
    sigma^2 = 0.7 * EWMA(r^2, span 32d) + 0.3 * long-run expanding mean(r^2),
    annualized, then banded with a 20% no-update band. Zero-drift: no mean
    subtraction, which can zero out variance during strong trends.
    """
    returns = closes.pct_change()
    span = max(2, int(round(DEFAULT_VOL_EWMA_SPAN_DAYS * bars_per_day)))
    fast_variance = returns.pow(2).ewm(span=span, min_periods=span).mean()
    long_run_variance = returns.pow(2).expanding(min_periods=span).mean()
    blended_variance = DEFAULT_VOL_BLEND_FAST * fast_variance + (1.0 - DEFAULT_VOL_BLEND_FAST) * long_run_variance
    annualization = np.sqrt(DEFAULT_ANNUAL_DAYS * bars_per_day)
    raw_volatility = np.sqrt(blended_variance) * annualization
    banded = raw_volatility.apply(lambda col: apply_vol_band(col, DEFAULT_VOL_BAND))
    return banded.replace(0.0, np.nan).fillna(0.50)


def compute_correlation_haircut(closes: pd.DataFrame, window: int = DEFAULT_CORR_WINDOW_DAYS) -> pd.Series:
    """
    Correlation-regime exposure multiplier (Bennett-inspired, designed here).
    Implied average pairwise correlation from the equal-weight basket variance
    vs the mean member variance (zero-drift, rolling):
        ratio = Var(r_basket) / mean_i Var(r_i) = (1 + (n-1) * rho) / n
        rho_implied = (n * ratio - 1) / (n - 1)
    Multiplier = sqrt((1 - rho_now) / (1 - rho_baseline)) with baseline the
    lagged expanding mean of rho, clipped to [0.25, 1.25]: gross exposure is
    scaled down when correlations converge above their history (crisis
    convergence), slightly up when below.
    """
    returns = closes.pct_change()
    basket_variance = returns.mean(axis=1).pow(2).rolling(window).mean()
    member_variance = returns.pow(2).rolling(window).mean().mean(axis=1)
    n_assets = float(closes.shape[1])
    ratio = basket_variance / member_variance.replace(0.0, np.nan)
    implied_rho = ((n_assets * ratio) - 1.0) / (n_assets - 1.0)
    implied_rho = implied_rho.clip(lower=-1.0 / (n_assets - 1.0), upper=1.0)
    baseline = implied_rho.expanding().mean().shift(1)
    multiplier = np.sqrt((1.0 - implied_rho) / (1.0 - baseline).clip(lower=0.05))
    return multiplier.clip(lower=0.25, upper=1.25).shift(1).fillna(1.0)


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
    momentum_spec: str = "legacy",
    momentum_horizons: Tuple[int, ...] = MOMENTUM_HORIZONS_DAYS,
    slope_window: int = DEFAULT_SLOPE_WINDOW_DAYS,
    use_funding_slope: bool = False,
    funding_slope_short: int = DEFAULT_FUNDING_SLOPE_SHORT_DAYS,
    funding_slope_long: int = DEFAULT_FUNDING_SLOPE_LONG_DAYS,
    forecast_cap: Optional[float] = None,
    disabled_factors: Optional[Tuple[str, ...]] = None,
) -> pd.DataFrame:
    """
    Compute multi-factor composite scores cross-sectionally for each asset.
    Supports either static factor weights or Bayesian shrunk dynamic IC weights.

    momentum_spec:
      - "legacy" (default): 0.5 * r(fast) + 0.5 * r(slow)
      - "multi_horizon": mean of 1/3/6-month returns plus a Carhart 12-1 leg
        (252d return skipping the most recent 21d)
      - "regression_slope": Kaufman OLS slope of log price over slope_window
    use_funding_slope adds a fifth factor (3d mean funding minus 30d mean).
    disabled_factors drops named factors entirely (leave-one-out ablation); with
    static weights the surviving weights are renormalized to preserve gross scale.
    forecast_cap clips each factor z-score to [-cap, +cap] (Carver forecast
    capping; forecast/forward-return linearity flattens beyond |z| ~ 2).
    """
    # 1. Multi-horizon momentum factor
    if momentum_spec == "multi_horizon":
        carhart_leg = closes.shift(momentum_horizons[0]) / closes.shift(momentum_horizons[3]) - 1.0
        momentum_composite = (
            closes.pct_change(momentum_horizons[0])
            + closes.pct_change(momentum_horizons[1])
            + closes.pct_change(momentum_horizons[2])
            + carhart_leg
        ) / 4.0
    elif momentum_spec == "regression_slope":
        log_closes = np.log(closes)
        momentum_composite = log_closes.apply(lambda col: rolling_regression_slope(col, slope_window))
    else:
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
    factors: List[Tuple[str, pd.DataFrame]] = [
        ("momentum", cross_sectional_zscore(momentum_composite)),
        ("trend", cross_sectional_zscore(trend_distance)),
        ("funding", cross_sectional_zscore(funding_smoothed)),
        ("volume_vol", cross_sectional_zscore(volume_volatility)),
    ]
    if use_funding_slope:
        funding_slope = (
            fundings.rolling(funding_slope_short).mean()
            - fundings.rolling(funding_slope_long).mean()
        )
        factors.append(("funding_slope", cross_sectional_zscore(funding_slope)))
    if forecast_cap is not None:
        factors = [(name, z.clip(lower=-forecast_cap, upper=forecast_cap)) for name, z in factors]

    if disabled_factors:
        disabled_set = set(disabled_factors)
        factors = [(name, z) for name, z in factors if name not in disabled_set]
        if not factors:
            return pd.DataFrame(0.0, index=closes.index, columns=closes.columns)

    if not use_dynamic_ic:
        # Static baseline weighting (existing factors keep their relative weights)
        if disabled_factors:
            # Leave-one-out ablation: drop the named factors, renormalizing the
            # surviving static weights so gross exposure scale is preserved.
            _static_weights = {
                "momentum": WEIGHT_MOMENTUM,
                "trend": WEIGHT_TREND_DISTANCE,
                "funding": WEIGHT_FUNDING,
                "volume_vol": WEIGHT_VOLUME_VOLATILITY,
                "funding_slope": WEIGHT_FUNDING_SLOPE,
            }
            _total_weight = sum(_static_weights.get(_name, 0.0) for _name, _ in factors)
            composite_scores = factors[0][1].mul(0.0)
            for _name, _z in factors:
                _weight = _static_weights.get(_name, 0.0)
                if _weight > 0.0 and _total_weight > 0.0:
                    composite_scores = composite_scores + _z.mul(_weight / _total_weight)
        elif use_funding_slope:
            scale = 1.0 - WEIGHT_FUNDING_SLOPE
            composite_scores = (
                WEIGHT_MOMENTUM * scale * factors[0][1]
                + WEIGHT_TREND_DISTANCE * scale * factors[1][1]
                + WEIGHT_FUNDING * scale * factors[2][1]
                + WEIGHT_VOLUME_VOLATILITY * scale * factors[3][1]
                + WEIGHT_FUNDING_SLOPE * factors[4][1]
            )
        else:
            composite_scores = (
                WEIGHT_MOMENTUM * factors[0][1]
                + WEIGHT_TREND_DISTANCE * factors[1][1]
                + WEIGHT_FUNDING * factors[2][1]
                + WEIGHT_VOLUME_VOLATILITY * factors[3][1]
            )
    else:
        # Dynamic Bayesian Shrunk IC Weighting
        shrinkage = DEFAULT_IC_SHRINKAGE_WEIGHT
        prior = DEFAULT_IC_PRIOR
        floor = DEFAULT_IC_FLOOR

        shrunk_ics = [
            (shrinkage * compute_rolling_information_coefficient(z, closes, ic_lookback_days)
             + (1.0 - shrinkage) * prior).clip(lower=floor)
            for _, z in factors
        ]

        total_shrunk_ic = shrunk_ics[0]
        for shrunk_ic in shrunk_ics[1:]:
            total_shrunk_ic = total_shrunk_ic + shrunk_ic

        composite_scores = factors[0][1].mul(shrunk_ics[0] / total_shrunk_ic, axis=0)
        for (_, z), shrunk_ic in zip(factors[1:], shrunk_ics[1:]):
            composite_scores = composite_scores + z.mul(shrunk_ic / total_shrunk_ic, axis=0)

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
    crisis_probability_threshold: float = DEFAULT_CRISIS_PROBABILITY_THRESHOLD,
    allocation_method: str = DEFAULT_ALLOCATION_METHOD,
    use_asset_trend_gate: bool = False,
    asset_trend_window: int = DEFAULT_ASSET_TREND_WINDOW,
    use_dispersion_scaling: bool = False,
    dispersion_window: int = DEFAULT_DISPERSION_WINDOW,
    dispersion_multiplier: float = DEFAULT_DISPERSION_INTENSITY,
    target_vol: float = DEFAULT_TARGET_VOL,
    max_asset_weight: float = DEFAULT_MAX_ASSET_WEIGHT,
    vol_estimator: str = "legacy",
    use_correlation_haircut: bool = False,
    corr_window: int = DEFAULT_CORR_WINDOW_DAYS,
    gate_spec: str = "binary",
    gate_lookbacks: Tuple[int, ...] = DEFAULT_GATE_LOOKBACK_DAYS,
) -> pd.DataFrame:
    """
    Determine target portfolio weights using Alpha/Sortino-Weighted Risk Parity or inverse-volatility,
    macro regime gate, individual asset trend gate, optional meta confidence gate, optional Shannon
    entropy filter, and optional cross-sectional dispersion scaling.

    vol_estimator: "legacy" (rolling std) or "improved" (blended zero-drift EWMA
    with Kaufman 20% band). use_correlation_haircut multiplies gross exposure by
    the implied-correlation regime multiplier. gate_spec: "binary" (BTC > SMA,
    default) or "graded" (fraction of positive BTC SMAs over the ensemble
    lookbacks).
    """
    # 1. Macro regime gate: binary BTC>SMA or graded SMA-ensemble exposure
    btc_column = next((col for col in closes.columns if "btc" in col.lower()), closes.columns[0])
    if gate_spec == "graded":
        positive_trends = [
            (closes[btc_column] > closes[btc_column].rolling(lookback).mean()).astype(float)
            for lookback in gate_lookbacks
        ]
        macro_exposure = positive_trends[0]
        for trend in positive_trends[1:]:
            macro_exposure = macro_exposure + trend
        macro_exposure = macro_exposure / float(len(gate_lookbacks))
    else:
        btc_trend_ma = closes[btc_column].rolling(btc_regime_window).mean()
        macro_exposure = (closes[btc_column] > btc_trend_ma).astype(float)

    # 2. Realized volatility for risk parity sizing (total variance or downside semi-variance)
    is_downside_method = allocation_method in ["sortino_risk_parity", "downside_risk_parity"]
    if is_downside_method:
        downside_returns = closes.pct_change().clip(upper=0.0)
        realized_volatility = (
            downside_returns.rolling(volatility_window).std()
            * np.sqrt(DEFAULT_ANNUAL_DAYS * bars_per_day)
        )
        realized_volatility = realized_volatility.replace(0, np.nan).fillna(DEFAULT_DOWNSIDE_VOLATILITY_FLOOR)
    elif vol_estimator == "improved":
        realized_volatility = compute_improved_volatility(closes, bars_per_day)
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
    if allocation_method == "hrp":
        returns_df = closes.pct_change().fillna(0.0)
        norm_weights_arr = np.zeros(closes.shape, dtype=np.float64)
        for t in range(len(closes)):
            active_cols = closes.columns[selected_mask.iloc[t]].tolist()
            if len(active_cols) == 1:
                norm_weights_arr[t, closes.columns.get_loc(active_cols[0])] = 1.0
            elif len(active_cols) > 1:
                hist_start = max(0, t - volatility_window)
                sub_returns = returns_df.iloc[hist_start:t][active_cols]
                if len(sub_returns) >= 5:
                    w_hrp = compute_hrp_weights(sub_returns, downside_only=True)
                    for col_name, w_val in w_hrp.items():
                        norm_weights_arr[t, closes.columns.get_loc(col_name)] = float(w_val)
                else:
                    for col_name in active_cols:
                        norm_weights_arr[t, closes.columns.get_loc(col_name)] = 1.0 / float(len(active_cols))
        normalized_weights = pd.DataFrame(norm_weights_arr, index=closes.index, columns=closes.columns)
    elif allocation_method in ["alpha_risk_parity", "sortino_risk_parity", "downside_risk_parity"]:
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

    # 7. Enforce cash defense scaled by macro regime exposure
    regime_aligned_weights = normalized_weights.mul(macro_exposure, axis=0).fillna(0.0)

    # 7.5 Optional correlation-regime exposure multiplier
    if use_correlation_haircut:
        correlation_multiplier = compute_correlation_haircut(closes, corr_window)
        regime_aligned_weights = regime_aligned_weights.mul(correlation_multiplier, axis=0).fillna(0.0)

    # 8. Optional Shannon Entropy tail risk filter (RitOnchain)
    if use_entropy_filter:
        entropy_scale = compute_shannon_entropy_filter(
            closes,
            threshold=entropy_threshold,
            crisis_probability_threshold=crisis_probability_threshold,
        )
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

    # 10. Target-vol scaler (ts_momentum.py:87 pattern) + per-asset cap (METHODOLOGY §5.2/§5.4).
    # Causal: realized vol uses only past bars; .shift(1) keeps scale known at decision time
    # (execution_lag shift before from_orders still applies downstream).
    vol_scale = (target_vol / realized_volatility.replace(0, np.nan)).shift(1).fillna(1.0)
    scaled_weights = regime_aligned_weights.mul(vol_scale, axis=0).fillna(0.0)
    capped_weights = scaled_weights.clip(upper=max_asset_weight).fillna(0.0)

    return capped_weights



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
    crisis_probability_threshold = float(params.get("crisis_probability_threshold", DEFAULT_CRISIS_PROBABILITY_THRESHOLD))
    gross_exposure_scale = float(params.get("gross_exposure_scale", 1.0))
    use_asset_trend_gate = bool(params.get("use_asset_trend_gate", False))
    asset_trend_window_days = int(params.get("asset_trend_window", DEFAULT_ASSET_TREND_WINDOW))
    use_dispersion_scaling = bool(params.get("use_dispersion_scaling", False))
    dispersion_window_days = int(params.get("dispersion_window", DEFAULT_DISPERSION_WINDOW))
    dispersion_multiplier = float(params.get("dispersion_multiplier", DEFAULT_DISPERSION_INTENSITY))
    target_vol = float(params.get("target_vol", DEFAULT_TARGET_VOL))
    max_asset_weight = float(params.get("max_asset_weight", DEFAULT_MAX_ASSET_WEIGHT))

    # Book-sourced upgrade parameters (all default to legacy behavior)
    momentum_spec = str(params.get("momentum_spec", "legacy"))
    slope_window_days = int(params.get("slope_window", DEFAULT_SLOPE_WINDOW_DAYS))
    use_funding_slope = bool(params.get("use_funding_slope", False))
    funding_slope_short_days = int(params.get("funding_slope_short", DEFAULT_FUNDING_SLOPE_SHORT_DAYS))
    funding_slope_long_days = int(params.get("funding_slope_long", DEFAULT_FUNDING_SLOPE_LONG_DAYS))
    forecast_cap_raw = params.get("forecast_cap", None)
    forecast_cap = float(forecast_cap_raw) if forecast_cap_raw is not None else None
    vol_estimator = str(params.get("vol_estimator", "legacy"))
    use_correlation_haircut = bool(params.get("use_correlation_haircut", False))
    corr_window_days = int(params.get("corr_window", DEFAULT_CORR_WINDOW_DAYS))
    gate_spec = str(params.get("gate_spec", "binary"))
    gate_lookback_days = tuple(int(w) for w in params.get("gate_lookbacks", DEFAULT_GATE_LOOKBACK_DAYS))

    # Convert day parameters to bar counts for target timeframe
    lookback_fast = max(1, lookback_fast_days * bars_per_day)
    lookback_slow = max(2, lookback_slow_days * bars_per_day)
    trend_window = max(2, trend_window_days * bars_per_day)
    funding_window = max(1, funding_window_days * bars_per_day)
    volume_vol_window = max(2, volume_vol_window_days * bars_per_day)
    volatility_window = max(2, volatility_window_days * bars_per_day)
    btc_regime_window = max(2, btc_regime_window_days * bars_per_day)
    momentum_horizons = tuple(max(1, horizon * bars_per_day) for horizon in MOMENTUM_HORIZONS_DAYS)
    slope_window = max(2, slope_window_days * bars_per_day)
    funding_slope_short = max(1, funding_slope_short_days * bars_per_day)
    funding_slope_long = max(2, funding_slope_long_days * bars_per_day)
    corr_window = max(2, corr_window_days * bars_per_day)
    gate_lookbacks = tuple(max(2, lookback * bars_per_day) for lookback in gate_lookback_days)

    # Fee defaults
    fee_rate = float(params.get("fee_rate", DEFAULT_SLIGHT_FEE))
    slippage_rate = float(params.get("slippage", DEFAULT_SLIGHT_SLIPPAGE))
    initial_cash = float(params.get("initial_cash", DEFAULT_INITIAL_CASH))

    # Extract clean resampled series
    closes, volumes, fundings = extract_resampled_series(data, timeframe=timeframe)

    min_required_bars = max(btc_regime_window, lookback_slow, volatility_window, ic_lookback_days) + 1
    if momentum_spec == "multi_horizon":
        min_required_bars = max(min_required_bars, momentum_horizons[-1] + 1)
    if momentum_spec == "regression_slope":
        min_required_bars = max(min_required_bars, slope_window + 1)
    if use_funding_slope:
        min_required_bars = max(min_required_bars, funding_slope_long + 1)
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
        momentum_spec=momentum_spec,
        momentum_horizons=momentum_horizons,
        slope_window=slope_window,
        use_funding_slope=use_funding_slope,
        funding_slope_short=funding_slope_short,
        funding_slope_long=funding_slope_long,
        forecast_cap=forecast_cap,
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
        crisis_probability_threshold=crisis_probability_threshold,
        allocation_method=allocation_method,
        use_asset_trend_gate=use_asset_trend_gate,
        asset_trend_window=asset_trend_window_days,
        use_dispersion_scaling=use_dispersion_scaling,
        dispersion_window=dispersion_window_days,
        dispersion_multiplier=dispersion_multiplier,
        target_vol=target_vol,
        max_asset_weight=max_asset_weight,
        vol_estimator=vol_estimator,
        use_correlation_haircut=use_correlation_haircut,
        corr_window=corr_window,
        gate_spec=gate_spec,
        gate_lookbacks=gate_lookbacks,
    )


    # 3. Apply tolerance band to avoid friction
    buffered_allocations = apply_tolerance_band(
        target_weights=target_allocations,
        tolerance_band=rebalance_tolerance,
    )
    if gross_exposure_scale != 1.0:
        buffered_allocations = buffered_allocations * gross_exposure_scale

    # 4. Causal execution lag: a target computed from bar t's close can only be
    #    filled at bar t+1's close (from_orders executes on the signal bar).
    execution_lag_bars = int(params.get("execution_lag_bars", DEFAULT_EXECUTION_LAG_BARS))
    executed_allocations = buffered_allocations.shift(execution_lag_bars).fillna(0.0)

    # 5. Generate VectorBT portfolio from target percent orders
    portfolio = vbt.Portfolio.from_orders(
        close=closes,
        size=executed_allocations,
        size_type="targetpercent",
        fees=fee_rate,
        slippage=slippage_rate,
        freq=timeframe,
        init_cash=initial_cash,
        cash_sharing=True,
        **kwargs,
    )

    return portfolio
