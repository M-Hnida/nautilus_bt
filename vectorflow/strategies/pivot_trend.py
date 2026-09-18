#!/usr/bin/env python3
"""
Pivot Trend Strategy (causal port of Pine 'Pivot Trend [ChartPrime]')
=====================================================================
Single-asset intraday trend strategy on Binance USDT-perpetual 15m bars
(developed and validated on BTCUSDT, 2024-09 .. 2026-09).

Mechanism (source indicator, user-supplied Pine v6):
    1. ATR(200) offset bands: pivot candidates are high + ATR*offset and
       low - ATR*offset. A pivot is confirmed only after `right_bars` bars
       have elapsed (Pine ta.pivothigh semantics) — this port replicates
       that confirmation lag exactly, so every band at bar t uses only
       data through bar t (AGENTS.md Rule 3).
    2. Supertrend-style state machine on the confirmed bands:
       trend flips +1 when close crosses the upper band from a downtrend,
       -1 when close crosses the lower band from an uptrend.

Optional overlays (each independently toggleable; provenance in
docs/advanced_quant_research.md section 10):
    - SMA50 macro gate  : BTC daily close > 50d SMA (repo-standard gate)
    - Vol targeting     : 15% annualized target on 30d realized daily vol
    - Efficiency Ratio  : Kaufman ER filter — trade only when
                          ER = |P_t - P_{t-n}| / sum|dP| >= threshold
                          (trend-quality filter for non-trending markets)
    - ATR ratio filter  : vol-expansion gate — trade only when
                          ATR(fast) / ATR(slow) >= threshold; skips regimes
                          where short-memory volatility has collapsed below
                          long-memory volatility (quiet chop)
    - ATR pctile filter : vol-level gate — trade only when current ATR is at
                          or above the `floor` percentile of its trailing
                          window distribution (skips the quietest regimes)
    - Vol-regime gate   : Schmitt trigger on daily realized-vol percentile —
                          enters the quiet state after N consecutive days
                          below the enter percentile, exits after N days above
                          the exit percentile (hysteresis: no bar-level
                          toggling, daily regime persistence)
    - Fractional Kelly  : rolling continuous-Kelly estimate
                          f* = mean(daily strategy returns)/var, applied
                          as a leverage multiplier with a hard cap
                          (Chan: fat tails => fractional; Carver: cap)

Execution realism:
    - Signals computed from bar t's close fill at bar t+1's close
      (DEFAULT_EXECUTION_LAG_BARS = 1).
    - Costs: taker fee + slippage per side on turnover via from_orders.
    - Funding: perpetual funding is embedded through a funding-adjusted
      price series P_adj = P * prod(1 - f_stamp). Because funding accrues
      to shorts what longs pay, returns on P_adj give the correct PnL for
      both directions inside from_orders.
"""

from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import pandas as pd
import vectorbt as vbt

DEFAULT_LEFT_BARS = 20
DEFAULT_RIGHT_BARS = 20
DEFAULT_ATR_WINDOW = 200
DEFAULT_OFFSET = 2.0
DEFAULT_DIRECTION = "long_only"  # "long_only" | "long_short"
DEFAULT_TIMEFRAME = "15m"
DEFAULT_BARS_PER_DAY = 96
DEFAULT_ANNUAL_DAYS = 365
DEFAULT_EXECUTION_LAG_BARS = 1
DEFAULT_FEE = 0.00055
DEFAULT_SLIPPAGE = 0.0001
DEFAULT_INITIAL_CASH = 10000.0

# Overlays (module defaults = pure indicator port; config ships the tested spec)
DEFAULT_USE_SMA50_GATE = False
DEFAULT_REGIME_WINDOW_DAYS = 50
DEFAULT_TARGET_VOL = 0.0
DEFAULT_VOL_WINDOW_DAYS = 30
DEFAULT_MAX_LEVERAGE = 2.0

# Kaufman efficiency-ratio trend filter
DEFAULT_USE_ER_FILTER = False
DEFAULT_ER_WINDOW_BARS = 192
DEFAULT_ER_THRESHOLD = 0.20

# Vol-regime (chop) filters
DEFAULT_USE_ATR_RATIO_FILTER = False
DEFAULT_ATR_RATIO_FAST = 96    # 24h of 15m bars
DEFAULT_ATR_RATIO_SLOW = 480   # 5d of 15m bars
DEFAULT_ATR_RATIO_THRESHOLD = 0.9  # skip when fast ATR >10% below slow ATR (vol collapse = quiet chop)
DEFAULT_USE_ATR_PCTILE_FILTER = False
DEFAULT_ATR_PCTILE_ATR_WINDOW = 96   # ATR length for the pctile filter
DEFAULT_ATR_PCTILE_WINDOW = 2880  # 30d of 15m bars
DEFAULT_ATR_PCTILE_FLOOR = 0.25   # skip the quietest quartile of trailing window

# Schmitt-trigger vol-regime gate (daily cadence, hysteresis)
DEFAULT_USE_VOL_REGIME_GATE = False
DEFAULT_VOL_REGIME_RANK_WINDOW_DAYS = 180  # regime defined vs trailing 6 months
DEFAULT_VOL_REGIME_ENTER_PCT = 0.25  # enter quiet when RV pctile below this...
DEFAULT_VOL_REGIME_ENTER_DAYS = 3    # ...for this many consecutive days
DEFAULT_VOL_REGIME_EXIT_PCT = 0.35   # exit quiet when RV pctile above this...
DEFAULT_VOL_REGIME_EXIT_DAYS = 2     # ...for this many consecutive days

# Fractional Kelly sizing
DEFAULT_USE_KELLY = False
DEFAULT_KELLY_WINDOW_DAYS = 90
DEFAULT_KELLY_FRACTION = 0.5
DEFAULT_KELLY_MAX_LEVERAGE = 2.0

TIMEFRAME_BARS_PER_DAY = {
    "5m": 288,
    "15m": 96,
    "30m": 48,
    "1h": 24,
    "4h": 6,
    "1d": 1,
}

TIMEFRAME_FREQ = {
    "5m": "5min",
    "15m": "15min",
    "30m": "30min",
    "1h": "1h",
    "4h": "4h",
    "1d": "1D",
}


def rma(series: pd.Series, length: int) -> pd.Series:
    """Wilder's smoothing (Pine ta.atr / ta.rma)."""
    return series.ewm(alpha=1.0 / length, adjust=False, min_periods=length).mean()


def confirmed_pivots(src: pd.Series, left: int, right: int, is_high: bool) -> pd.Series:
    """
    Pivot value indexed at the CONFIRMATION bar (pivot bar + right), NaN
    elsewhere. The pivot center (bar t-right) must strictly exceed the
    `left` bars before it and the `right` bars after it. Uses only data
    through bar t — causal by construction.
    """
    center = src.shift(right)
    if is_high:
        left_extreme = src.rolling(left).max().shift(right + 1)
        right_extreme = src.rolling(right).max()
        confirmed = (center > left_extreme) & (center > right_extreme)
    else:
        left_extreme = src.rolling(left).min().shift(right + 1)
        right_extreme = src.rolling(right).min()
        confirmed = (center < left_extreme) & (center < right_extreme)
    return center.where(confirmed)


def compute_trend(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    left_bars: int,
    right_bars: int,
    atr_window: int,
    offset: float,
) -> pd.Series:
    """Full Pivot Trend state machine. Returns +1 / -1 (0 during warmup)."""
    prev_close = close.shift(1)
    true_range = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    atr = rma(true_range, atr_window)

    src_high = high + atr * offset
    src_low = low - atr * offset
    upper = confirmed_pivots(src_high, left_bars, right_bars, is_high=True).ffill()
    lower = confirmed_pivots(src_low, left_bars, right_bars, is_high=False).ffill()

    upper_values = upper.to_numpy(dtype=float)
    lower_values = lower.to_numpy(dtype=float)
    close_values = close.to_numpy(dtype=float)
    n = len(close_values)

    trend = np.zeros(n, dtype=float)
    line = np.full(n, np.nan)
    prev_line = np.nan
    prev_upper = 0.0  # Pine nz(upperBand[1])

    for t in range(n):
        upper_band, lower_band = upper_values[t], lower_values[t]
        if not (np.isfinite(upper_band) and np.isfinite(lower_band)):
            trend[t] = 0.0
            line[t] = np.nan
        else:
            if prev_line == prev_upper:  # line on upper band -> downtrend
                trend[t] = 1.0 if close_values[t] > upper_band else -1.0
            else:  # line on lower band (or warmup) -> uptrend
                trend[t] = -1.0 if close_values[t] < lower_band else 1.0
            line[t] = lower_band if trend[t] == 1.0 else upper_band
        prev_line = line[t]
        prev_upper = upper_band if np.isfinite(upper_band) else 0.0

    return pd.Series(trend, index=close.index)


def compute_efficiency_ratio(close: pd.Series, window: int) -> pd.Series:
    """Kaufman Efficiency Ratio: net displacement / path length, in [0, 1]."""
    displacement = close.diff(window).abs()
    path = close.diff().abs().rolling(window).sum()
    return (displacement / path.replace(0, np.nan)).fillna(0.0)


def _true_range_atr(high: pd.Series, low: pd.Series, close: pd.Series, length: int) -> pd.Series:
    prev_close = close.shift(1)
    true_range = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    return rma(true_range, length)


def compute_atr_ratio_filter(high: pd.Series, low: pd.Series, close: pd.Series,
                             fast: int, slow: int, threshold: float) -> pd.Series:
    """
    Vol-expansion gate: trade only when short-memory ATR is at least
    `threshold` x long-memory ATR. When fast ATR collapses below slow ATR the
    market is quiet chop — the regime where granular pivot trends churn.
    Returns 1.0 (allow) / 0.0 (skip); warmup NaN -> 0 (no trading until known).
    """
    atr_fast = _true_range_atr(high, low, close, fast)
    atr_slow = _true_range_atr(high, low, close, slow)
    ratio = atr_fast / atr_slow.replace(0, np.nan)
    return (ratio >= threshold).astype(float).where(ratio.notna()).fillna(0.0)


def compute_atr_pctile_filter(high: pd.Series, low: pd.Series, close: pd.Series,
                              atr_window: int, rank_window: int, floor: float) -> pd.Series:
    """
    Vol-level gate: trade only when current ATR sits at or above the `floor`
    percentile of its trailing `rank_window` distribution. Skips the quietest
    regimes (small-ATR chop) while keeping normal and expanding vol.
    Returns 1.0 (allow) / 0.0 (skip); warmup NaN -> 0.
    """
    atr = _true_range_atr(high, low, close, atr_window)
    rank = atr.rolling(rank_window).rank(pct=True)
    return (rank >= floor).astype(float).where(rank.notna()).fillna(0.0)


def compute_vol_regime_gate(close: pd.Series, bars_per_day: int, rank_window_days: int,
                            enter_pct: float, enter_days: int,
                            exit_pct: float, exit_days: int) -> pd.Series:
    """
    Schmitt-trigger vol-regime gate at DAILY cadence with hysteresis.

    Daily realized volatility is ranked against its trailing `rank_window_days`
    distribution. The gate enters the "quiet" state (0.0) only after
    `enter_days` consecutive days below the `enter_pct` percentile, and
    returns to active (1.0) only after `exit_days` consecutive days above the
    `exit_pct` percentile. The deadband (exit_pct > enter_pct) plus multi-day
    confirmation prevents the bar-level toggling of a single-threshold gate.

    Causality: day t's gate state is a function of RV through day t-1's close;
    the daily state series is shifted one day before mapping to bars.
    """
    bar_ret = np.log(close).diff()
    daily_rv = (bar_ret ** 2).resample("1D").sum()  # realized variance per day
    pctile = daily_rv.rolling(rank_window_days).rank(pct=True)

    pct = pctile.to_numpy(dtype=float)
    n = len(pct)
    state = np.zeros(n, dtype=float)  # 1.0 = active, 0.0 = quiet
    is_quiet = False
    below_run = 0
    above_run = 0
    for t in range(n):
        if not np.isfinite(pct[t]):
            state[t] = 1.0  # warmup: do not block trading on missing rank
            continue
        below_run = below_run + 1 if pct[t] < enter_pct else 0
        above_run = above_run + 1 if pct[t] > exit_pct else 0
        if not is_quiet and below_run >= enter_days:
            is_quiet = True
        elif is_quiet and above_run >= exit_days:
            is_quiet = False
        state[t] = 0.0 if is_quiet else 1.0

    gate_daily = pd.Series(state, index=pctile.index)
    # day t's bars use day t-1's fully-known state
    causal = gate_daily.shift(1).fillna(1.0)
    return causal.reindex(close.index, method="ffill").fillna(1.0)


def compute_sma50_gate(close: pd.Series, bars_per_day: int, regime_window_days: int) -> pd.Series:
    """Daily close > SMA(regime_window_days) gate, causal at daily granularity."""
    daily_close = close.resample("1D").last()
    sma = daily_close.rolling(regime_window_days).mean()
    # day t's gate uses day t-1's close vs day t-1's SMA (known at day t open)
    gate_daily = (daily_close > sma).astype(float).shift(1).fillna(0.0)
    return gate_daily.reindex(close.index, method="ffill").fillna(0.0)


def compute_vol_scale(close: pd.Series, bars_per_day: int, target_vol: float,
                      vol_window_days: int, max_leverage: float) -> pd.Series:
    """Daily realized-vol targeter, causal at daily granularity."""
    daily_close = close.resample("1D").last()
    daily_ret = daily_close.pct_change()
    realized_vol = (daily_ret.rolling(vol_window_days).std() * np.sqrt(DEFAULT_ANNUAL_DAYS))
    scale_daily = (target_vol / realized_vol).clip(upper=max_leverage).shift(1)
    scale_daily = scale_daily.where(realized_vol.notna().shift(1), 0.0).fillna(0.0)
    return scale_daily.reindex(close.index, method="ffill").fillna(0.0)


def compute_kelly_scale(close: pd.Series, base_weights: pd.Series, bars_per_day: int,
                        window_days: int, fraction: float, max_leverage: float) -> pd.Series:
    """
    Rolling continuous-Kelly leverage multiplier on the pre-Kelly book's
    daily gross returns. Causal: the estimate through day t-1 scales day t.
    f* = mean(r_d)/var(r_d) over the trailing window; applied multiplier is
    fraction * f*, floored at 0, capped at max_leverage.
    """
    bar_ret = close.pct_change().fillna(0.0)
    book_ret = base_weights.shift(1).fillna(0.0) * bar_ret
    daily_book = (1.0 + book_ret).resample("1D").prod() - 1.0
    mean_ = daily_book.rolling(window_days).mean()
    var_ = daily_book.rolling(window_days).var()
    kelly_daily = (fraction * mean_ / var_.replace(0, np.nan)).clip(
        lower=0.0, upper=max_leverage
    ).shift(1).fillna(0.0)
    return kelly_daily.reindex(close.index, method="ffill").fillna(0.0)


def funding_adjusted_price(close: pd.Series, funding: pd.Series) -> pd.Series:
    """
    Price series with funding accrued into it: P_adj = P * prod(1 - f) over
    stamps up to t. Returns on P_adj embed the funding cash flow correctly
    for both long and short positions.
    """
    factor = (1.0 - funding).cumprod()
    return close * factor


def _extract_series(
    data: Union[Dict[str, pd.DataFrame], pd.DataFrame]
) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """Return (high, low, close, funding) of the first (single) asset."""
    if isinstance(data, dict):
        if not data:
            raise ValueError("Empty data dict.")
        frame = next(iter(data.values()))
    else:
        frame = data

    if not isinstance(frame.index, pd.DatetimeIndex):
        frame.index = pd.to_datetime(frame.index, utc=True)
    elif frame.index.tz is None:
        frame.index = frame.index.tz_localize("UTC")
    frame = frame.sort_index()

    close = frame["close"]
    high = frame["high"] if "high" in frame.columns else close
    low = frame["low"] if "low" in frame.columns else close
    if "funding" in frame.columns:
        funding = frame["funding"].fillna(0.0)
    else:
        funding = pd.Series(0.0, index=frame.index)
    return high, low, close, funding


def create_portfolio(
    data: Union[Dict[str, pd.DataFrame], pd.DataFrame],
    params: Optional[Dict[str, Any]] = None,
    **kwargs: Any,
) -> vbt.Portfolio:
    """
    Build the VectorBT Portfolio for the Pivot Trend strategy.

    Args:
        data: single-asset OHLCV(+funding) frame or dict containing one
        params: strategy parameters (see module docstring)
        **kwargs: additional arguments passed to Portfolio.from_orders
    """
    if params is None:
        params = {}

    timeframe = str(params.get("timeframe", DEFAULT_TIMEFRAME))
    bars_per_day = TIMEFRAME_BARS_PER_DAY.get(timeframe, DEFAULT_BARS_PER_DAY)

    left_bars = int(params.get("left_bars", DEFAULT_LEFT_BARS))
    right_bars = int(params.get("right_bars", DEFAULT_RIGHT_BARS))
    atr_window = int(params.get("atr_window", DEFAULT_ATR_WINDOW))  # in bars, not days
    offset = float(params.get("offset", DEFAULT_OFFSET))
    direction = str(params.get("direction", DEFAULT_DIRECTION))

    use_sma50_gate = bool(params.get("use_sma50_gate", DEFAULT_USE_SMA50_GATE))
    regime_window_days = int(params.get("regime_window_days", DEFAULT_REGIME_WINDOW_DAYS))
    target_vol = float(params.get("target_vol", DEFAULT_TARGET_VOL))
    vol_window_days = int(params.get("vol_window_days", DEFAULT_VOL_WINDOW_DAYS))
    max_leverage = float(params.get("max_leverage", DEFAULT_MAX_LEVERAGE))

    use_er_filter = bool(params.get("use_er_filter", DEFAULT_USE_ER_FILTER))
    er_window = int(params.get("er_window", DEFAULT_ER_WINDOW_BARS))
    er_threshold = float(params.get("er_threshold", DEFAULT_ER_THRESHOLD))

    use_atr_ratio_filter = bool(params.get("use_atr_ratio_filter", DEFAULT_USE_ATR_RATIO_FILTER))
    atr_ratio_fast = int(params.get("atr_ratio_fast", DEFAULT_ATR_RATIO_FAST))
    atr_ratio_slow = int(params.get("atr_ratio_slow", DEFAULT_ATR_RATIO_SLOW))
    atr_ratio_threshold = float(params.get("atr_ratio_threshold", DEFAULT_ATR_RATIO_THRESHOLD))
    use_atr_pctile_filter = bool(params.get("use_atr_pctile_filter", DEFAULT_USE_ATR_PCTILE_FILTER))
    atr_pctile_atr_window = int(params.get("atr_pctile_atr_window", DEFAULT_ATR_PCTILE_ATR_WINDOW))
    atr_pctile_window = int(params.get("atr_pctile_window", DEFAULT_ATR_PCTILE_WINDOW))
    atr_pctile_floor = float(params.get("atr_pctile_floor", DEFAULT_ATR_PCTILE_FLOOR))

    use_vol_regime_gate = bool(params.get("use_vol_regime_gate", DEFAULT_USE_VOL_REGIME_GATE))
    vol_regime_rank_window_days = int(params.get("vol_regime_rank_window_days", DEFAULT_VOL_REGIME_RANK_WINDOW_DAYS))
    vol_regime_enter_pct = float(params.get("vol_regime_enter_pct", DEFAULT_VOL_REGIME_ENTER_PCT))
    vol_regime_enter_days = int(params.get("vol_regime_enter_days", DEFAULT_VOL_REGIME_ENTER_DAYS))
    vol_regime_exit_pct = float(params.get("vol_regime_exit_pct", DEFAULT_VOL_REGIME_EXIT_PCT))
    vol_regime_exit_days = int(params.get("vol_regime_exit_days", DEFAULT_VOL_REGIME_EXIT_DAYS))

    use_kelly = bool(params.get("use_kelly", DEFAULT_USE_KELLY))
    kelly_window_days = int(params.get("kelly_window_days", DEFAULT_KELLY_WINDOW_DAYS))
    kelly_fraction = float(params.get("kelly_fraction", DEFAULT_KELLY_FRACTION))
    kelly_max_leverage = float(params.get("kelly_max_leverage", DEFAULT_KELLY_MAX_LEVERAGE))

    execution_lag_bars = int(params.get("execution_lag_bars", DEFAULT_EXECUTION_LAG_BARS))
    fee_rate = float(params.get("fee_rate", DEFAULT_FEE))
    slippage_rate = float(params.get("slippage", DEFAULT_SLIPPAGE))
    initial_cash = float(params.get("initial_cash", DEFAULT_INITIAL_CASH))

    high, low, close, funding = _extract_series(data)

    min_required = max(atr_window, left_bars + right_bars + 2) + 1
    if len(close) < min_required:
        raise ValueError(f"Insufficient history: {len(close)} bars, {min_required} required.")

    # 1. Core Pivot Trend signal (+1/-1/0)
    trend = compute_trend(high, low, close, left_bars, right_bars, atr_window, offset)
    weights = trend.copy()
    if direction == "long_only":
        weights = weights.clip(lower=0.0)

    # 2. SMA50 macro gate
    if use_sma50_gate:
        weights = weights * compute_sma50_gate(close, bars_per_day, regime_window_days)

    # 3. Vol targeting (0 or negative disables)
    if target_vol and target_vol > 0:
        weights = weights * compute_vol_scale(
            close, bars_per_day, target_vol, vol_window_days, max_leverage
        )

    # 4. Kaufman efficiency-ratio trend filter
    if use_er_filter:
        er = compute_efficiency_ratio(close, er_window)
        weights = weights * (er >= er_threshold).astype(float)

    # 5. Vol-regime (chop) filters: skip quiet low-ATR regimes
    if use_atr_ratio_filter:
        weights = weights * compute_atr_ratio_filter(
            high, low, close, atr_ratio_fast, atr_ratio_slow, atr_ratio_threshold
        )
    if use_atr_pctile_filter:
        weights = weights * compute_atr_pctile_filter(
            high, low, close, atr_pctile_atr_window, atr_pctile_window, atr_pctile_floor
        )

    # 5b. Schmitt-trigger vol-regime gate (daily cadence, hysteresis)
    if use_vol_regime_gate:
        weights = weights * compute_vol_regime_gate(
            close, bars_per_day, vol_regime_rank_window_days,
            vol_regime_enter_pct, vol_regime_enter_days,
            vol_regime_exit_pct, vol_regime_exit_days,
        )

    # 6. Fractional Kelly leverage (estimated on the pre-Kelly book)
    if use_kelly:
        kelly_scale = compute_kelly_scale(
            close, weights, bars_per_day, kelly_window_days, kelly_fraction, kelly_max_leverage
        )
        weights = weights * kelly_scale

    weights = weights.clip(lower=-max_leverage, upper=max_leverage).fillna(0.0)

    # 7. Causal execution lag: bar t's signal fills at bar t+1's close
    executed = weights.shift(execution_lag_bars).fillna(0.0)

    # 8. Funding-adjusted price embeds perpetual funding PnL for both sides
    adj_close = funding_adjusted_price(close, funding)

    _kwargs = kwargs.copy()
    _kwargs.pop("freq", None)
    _kwargs.setdefault("fees", fee_rate)
    _kwargs.setdefault("slippage", slippage_rate)

    portfolio = vbt.Portfolio.from_orders(
        close=adj_close,
        size=executed,
        size_type="targetpercent",
        group_by=True,
        cash_sharing=True,
        freq=TIMEFRAME_FREQ.get(timeframe, timeframe),
        init_cash=initial_cash,
        **_kwargs,
    )
    return portfolio
