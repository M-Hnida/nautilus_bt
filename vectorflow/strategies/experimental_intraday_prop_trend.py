"""Experimental intraday prop-firm trend/pullback strategy.

This module is deliberately not registered as a production strategy.  It turns
the research hypothesis from the supplied note into an auditable VectorBT
experiment:

* higher-timeframe trend filter (fast/slow hourly EMAs);
* lower-timeframe pullback trigger (RSI and ATR distance);
* causal relative-volume session filter (same UTC hour, prior observations);
* bracket exits with TP < SL (the proposed low-R:R profile);
* flat-before-day-end exit and one-bar causal execution lag.

All signals are computed on bar ``t`` and filled at bar ``t+1``'s open.  The
portfolio engine receives the bracket arrays so stops are simulated by
``Portfolio.from_signals`` rather than described only in metadata.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np
import pandas as pd
import vectorbt as vbt

from vectorflow.core.data_loader import resample_panels
from vectorflow.strategies.daily_multi_factor import compute_target_allocations
from vectorflow.strategies.residual_fip_multi_factor import compute_residual_fip_scores
from vectorflow.validation.funding_ledger import aggregate_funding_rates, funding_adjusted_closes


DEFAULT_INITIAL_CASH = 25_000.0
DEFAULT_FEE_RATE = 5.5e-4
DEFAULT_SLIPPAGE = 1.0e-4


@dataclass(frozen=True)
class IntradayPropTrendParams:
    """Frozen parameter surface used by the experimental research grid."""

    trend_fast: int = 48
    trend_slow: int = 192
    rsi_window: int = 3
    rsi_long_threshold: float = 25.0
    pullback_ema: int = 12
    pullback_atr: float = 0.25
    trigger_mode: str = "pullback"
    pullback_lookback: int = 6
    breakout_window: int = 3
    atr_window: int = 24
    stop_atr: float = 1.0
    target_atr: float = 0.5
    volume_window: int = 28
    volume_ratio_min: float = 1.0
    session_mode: str = "relative_hour"
    session_hours: int = 8
    session_lookback: int = 14
    max_entries_per_day: int = 1
    allow_shorts: bool = True
    asset_gate_mode: str = "none"
    asset_gate_top_n: int = 4
    position_pct: float = 0.04
    flat_hour_utc: int = 22


@dataclass(frozen=True)
class IntradaySignalBundle:
    """Raw and causally shifted signals plus bracket distances."""

    long_entries: pd.DataFrame
    long_exits: pd.DataFrame
    short_entries: pd.DataFrame
    short_exits: pd.DataFrame
    stop_pct: pd.DataFrame
    target_pct: pd.DataFrame
    diagnostics: Dict[str, pd.DataFrame]


def _coerce_ohlcv(
    data: Mapping[str, pd.DataFrame] | pd.DataFrame,
) -> Tuple[Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame], pd.DataFrame]:
    """Return aligned OHLCV/funding matrices from the repository data shape."""

    if isinstance(data, pd.DataFrame):
        if isinstance(data.columns, pd.MultiIndex):
            frames = {symbol: data[symbol] for symbol in data.columns.get_level_values(0).unique()}
        else:
            frames = {"asset": data}
    else:
        frames = dict(data)

    cleaned: Dict[str, pd.DataFrame] = {}
    for symbol, frame in frames.items():
        required = {"open", "high", "low", "close", "volume"}
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"{symbol} is missing OHLCV columns: {sorted(missing)}")
        item = frame.copy()
        item.index = pd.to_datetime(item.index, utc=True)
        item = item.sort_index()
        if "funding" not in item.columns:
            item["funding"] = 0.0
        cleaned[str(symbol)] = item

    if not cleaned:
        raise ValueError("No OHLCV data supplied")

    common_index = None
    for frame in cleaned.values():
        common_index = frame.index if common_index is None else common_index.intersection(frame.index)
    if common_index is None or len(common_index) == 0:
        raise ValueError("OHLCV inputs have no common timestamps")
    common_index = common_index.sort_values()

    def matrix(column: str) -> pd.DataFrame:
        return pd.concat(
            {symbol: frame.loc[common_index, column].astype(float) for symbol, frame in cleaned.items()},
            axis=1,
        ).sort_index(axis=1)

    return (
        matrix("open"),
        matrix("high"),
        matrix("low"),
        matrix("close"),
        matrix("volume"),
    ), matrix("funding")


def _ema(close: pd.DataFrame, span: int) -> pd.DataFrame:
    return close.ewm(span=span, adjust=False, min_periods=span).mean()


def _rsi(close: pd.DataFrame, window: int) -> pd.DataFrame:
    delta = close.diff()
    gains = delta.clip(lower=0.0)
    losses = -delta.clip(upper=0.0)
    avg_gain = gains.ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()
    avg_loss = losses.ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()
    relative_strength = avg_gain / avg_loss.replace(0.0, np.nan)
    return (100.0 - (100.0 / (1.0 + relative_strength))).fillna(50.0)


def _atr(high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame, window: int) -> pd.DataFrame:
    previous_close = close.shift(1)
    true_range = pd.DataFrame(
        np.maximum.reduce(
            [
                (high - low).to_numpy(),
                (high - previous_close).abs().to_numpy(),
                (low - previous_close).abs().to_numpy(),
            ]
        ),
        index=close.index,
        columns=close.columns,
    )
    return true_range.ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()


def _causal_session_volume_ratio(volume: pd.DataFrame, window: int) -> pd.DataFrame:
    """Compare volume with the prior same-UTC-hour observations only."""

    baseline = pd.DataFrame(index=volume.index, columns=volume.columns, dtype=float)
    hours = pd.Series(volume.index.hour, index=volume.index)
    min_periods = max(5, window // 2)
    for symbol in volume.columns:
        for hour in range(24):
            mask = hours.eq(hour)
            observations = volume.loc[mask, symbol]
            prior_median = observations.shift(1).rolling(window, min_periods=min_periods).median()
            baseline.loc[prior_median.index, symbol] = prior_median.to_numpy()
    return volume / baseline.replace(0.0, np.nan)


def _causal_top_volume_session_gate(
    volume: pd.DataFrame,
    session_hours: int,
    lookback_days: int,
) -> pd.DataFrame:
    """Trade only the session expected to have the most volume.

    For each UTC day and asset, the selected session is the argmax of rolling
    medians built from *prior completed days*.  The current day's session
    volume is never used to choose its own gate.
    """

    if not 1 <= session_hours <= 24 or 24 % session_hours != 0:
        raise ValueError("session_hours must divide 24")
    if lookback_days < 2:
        raise ValueError("session_lookback must be at least 2 days")

    day_keys = pd.Series(volume.index.normalize(), index=volume.index)
    session_keys = pd.Series(volume.index.hour // session_hours, index=volume.index)
    days = pd.DatetimeIndex(day_keys.unique()).sort_values()
    n_sessions = 24 // session_hours
    gate = pd.DataFrame(False, index=volume.index, columns=volume.columns)
    min_periods = max(3, lookback_days // 2)

    for symbol in volume.columns:
        totals = volume[symbol].groupby([day_keys, session_keys]).sum()
        expected = pd.DataFrame(index=days, columns=range(n_sessions), dtype=float)
        for session in range(n_sessions):
            if session in totals.index.get_level_values(1):
                history = totals.xs(session, level=1).reindex(days)
            else:
                history = pd.Series(index=days, dtype=float)
            expected[session] = history.shift(1).rolling(
                lookback_days, min_periods=min_periods
            ).median()
        has_history = expected.notna().any(axis=1)
        selected = expected.fillna(-np.inf).idxmax(axis=1).astype("Int64")
        selected.loc[~has_history] = pd.NA
        selected_for_bar = day_keys.map(selected)
        gate[symbol] = session_keys.eq(selected_for_bar).fillna(False).to_numpy()
    return gate


def _limit_entries_per_day(mask: pd.DataFrame, maximum: int) -> pd.DataFrame:
    """Keep only the first ``maximum`` candidate entries per asset/day."""

    if maximum < 1:
        return pd.DataFrame(False, index=mask.index, columns=mask.columns)
    day_keys = pd.Series(mask.index.normalize(), index=mask.index)
    ordinal = mask.astype(np.int8).groupby(day_keys).cumsum()
    return mask & ordinal.le(maximum)


def _causal_residual_fip_gate(
    data: Mapping[str, pd.DataFrame] | pd.DataFrame,
    hourly_index: pd.DatetimeIndex,
    columns: pd.Index,
    top_n: int,
) -> pd.DataFrame:
    """Map yesterday's daily Residual-FIP allocation to today's hourly bars."""

    if top_n < 1:
        return pd.DataFrame(False, index=hourly_index, columns=columns)
    panels = resample_panels(data, "1D")
    scores = compute_residual_fip_scores(
        panels["close"], panels["volume"], panels["funding"],
        {
            "top_assets_count": top_n,
            "use_correlation_governor": True,
            "use_orthogonal_bear_sleeve": False,
        },
    )
    daily_allocations = compute_target_allocations(
        closes=panels["close"],
        composite_scores=scores,
        top_assets_count=top_n,
        volatility_window=20,
        btc_regime_window=50,
        bars_per_day=1,
        use_confidence_gate=True,
        min_confidence=0.20,
        allocation_method="sortino_risk_parity",
        use_asset_trend_gate=True,
        asset_trend_window=20,
        use_dispersion_scaling=True,
        dispersion_window=30,
        dispersion_multiplier=0.18,
        target_vol=0.15,
        max_asset_weight=0.25,
    )
    # Daily decision at D's close becomes eligible on D+1.  Mapping the
    # shifted daily gate to all hours of D+1 avoids using today's close.
    shifted = daily_allocations.gt(0.0).shift(1).fillna(False)
    hour_days = pd.Series(hourly_index.normalize(), index=hourly_index)
    result = pd.DataFrame(False, index=hourly_index, columns=columns)
    for symbol in columns:
        if symbol in shifted.columns:
            result[symbol] = hour_days.map(shifted[symbol]).fillna(False).to_numpy()
    return result


def build_intraday_prop_signals(
    data: Mapping[str, pd.DataFrame] | pd.DataFrame,
    params: Optional[IntradayPropTrendParams] = None,
) -> IntradaySignalBundle:
    """Build raw indicators and one-bar-lagged trade signals."""

    p = params or IntradayPropTrendParams()
    (opens, highs, lows, closes, volumes), _fundings = _coerce_ohlcv(data)

    fast = _ema(closes, p.trend_fast)
    slow = _ema(closes, p.trend_slow)
    pullback_mean = _ema(closes, p.pullback_ema)
    atr = _atr(highs, lows, closes, p.atr_window)
    rsi = _rsi(closes, p.rsi_window)
    volume_ratio = _causal_session_volume_ratio(volumes, p.volume_window)

    trend_long = fast.gt(slow) & fast.diff().gt(0.0)
    trend_short = fast.lt(slow) & fast.diff().lt(0.0)
    relative_volume_gate = volume_ratio.ge(p.volume_ratio_min)
    if p.session_mode == "relative_hour":
        session_gate = relative_volume_gate
    elif p.session_mode == "top_volume_session":
        session_gate = _causal_top_volume_session_gate(
            volumes, p.session_hours, p.session_lookback
        ) & relative_volume_gate
    else:
        raise ValueError(f"Unsupported session_mode: {p.session_mode!r}")

    if p.asset_gate_mode == "none":
        asset_gate = pd.DataFrame(True, index=closes.index, columns=closes.columns)
    elif p.asset_gate_mode == "residual_fip":
        asset_gate = _causal_residual_fip_gate(
            data, closes.index, closes.columns, p.asset_gate_top_n
        )
    else:
        raise ValueError(f"Unsupported asset_gate_mode: {p.asset_gate_mode!r}")
    pullback_zone_long = rsi.le(p.rsi_long_threshold) & closes.le(
        pullback_mean - (p.pullback_atr * atr)
    )
    pullback_zone_short = rsi.ge(100.0 - p.rsi_long_threshold) & closes.ge(
        pullback_mean + (p.pullback_atr * atr)
    )

    if p.trigger_mode == "pullback_breakout":
        recent_long_pullback = pullback_zone_long.rolling(p.pullback_lookback, min_periods=1).max().shift(1).fillna(False).astype(bool)
        recent_short_pullback = pullback_zone_short.rolling(p.pullback_lookback, min_periods=1).max().shift(1).fillna(False).astype(bool)
        prior_high = closes.shift(1).rolling(p.breakout_window, min_periods=p.breakout_window).max()
        prior_low = closes.shift(1).rolling(p.breakout_window, min_periods=p.breakout_window).min()
        pullback_long = recent_long_pullback & closes.gt(pullback_mean) & closes.gt(prior_high)
        pullback_short = recent_short_pullback & closes.lt(pullback_mean) & closes.lt(prior_low)
    elif p.trigger_mode == "pullback":
        pullback_long = pullback_zone_long
        pullback_short = pullback_zone_short
    else:
        raise ValueError(f"Unsupported trigger_mode: {p.trigger_mode!r}")

    raw_long = trend_long & session_gate & asset_gate & pullback_long
    raw_short = trend_short & session_gate & asset_gate & pullback_short if p.allow_shorts else raw_long & False

    # The attachment says "the highest-volume session", not "any hour whose
    # volume exceeds a rolling threshold".  A single entry budget also prevents
    # stop/target churn from turning a low-R:R idea into a fee strategy.
    candidates = raw_long | raw_short
    allowed = _limit_entries_per_day(candidates, p.max_entries_per_day)
    raw_long = raw_long & allowed
    raw_short = raw_short & allowed

    # A bar at flat_hour is the last decision point: an exit signal at t is
    # filled at t+1 open, which is before the next UTC day is traded.
    flat_bar = pd.DataFrame(
        np.broadcast_to((closes.index.hour == p.flat_hour_utc)[:, None], closes.shape),
        index=closes.index,
        columns=closes.columns,
    )
    tradable_bar = ~flat_bar & ~pd.DataFrame(
        np.broadcast_to((closes.index.hour == (p.flat_hour_utc + 1) % 24)[:, None], closes.shape),
        index=closes.index,
        columns=closes.columns,
    )

    def shifted_bool(frame: pd.DataFrame) -> pd.DataFrame:
        shifted = frame.shift(1)
        if len(shifted):
            shifted.iloc[0, :] = False
        return shifted.astype(bool)

    long_entries = shifted_bool(raw_long & tradable_bar)
    short_entries = shifted_bool(raw_short & tradable_bar)
    end_of_day_exit = shifted_bool(flat_bar)
    long_exits = (end_of_day_exit | short_entries).astype(bool)
    short_exits = (end_of_day_exit | long_entries).astype(bool)

    # Stop/target distances are known at the decision close and carried to the
    # next bar, where the entry executes.  They are fractions of entry price.
    stop_pct = (p.stop_atr * atr / closes).shift(1)
    target_pct = (p.target_atr * atr / closes).shift(1)
    stop_pct = stop_pct.clip(lower=0.0005, upper=0.25).fillna(0.01)
    target_pct = target_pct.clip(lower=0.00025, upper=0.20).fillna(0.005)

    return IntradaySignalBundle(
        long_entries=long_entries,
        long_exits=long_exits,
        short_entries=short_entries,
        short_exits=short_exits,
        stop_pct=stop_pct,
        target_pct=target_pct,
        diagnostics={
            "trend_fast": fast,
            "trend_slow": slow,
            "rsi": rsi,
            "atr": atr,
            "volume_ratio": volume_ratio,
            "session_gate": session_gate.astype(bool),
            "asset_gate": asset_gate.astype(bool),
            "raw_long": raw_long.astype(bool),
            "raw_short": raw_short.astype(bool),
        },
    )


def create_portfolio(
    data: Mapping[str, pd.DataFrame] | pd.DataFrame,
    params: Optional[IntradayPropTrendParams] = None,
    *,
    initial_cash: float = DEFAULT_INITIAL_CASH,
    fee_rate: float = DEFAULT_FEE_RATE,
    slippage: float = DEFAULT_SLIPPAGE,
    use_funding: bool = True,
    **kwargs: Any,
) -> vbt.Portfolio:
    """Create the experimental causal VectorBT portfolio with active brackets."""

    p = params or IntradayPropTrendParams()
    (opens, highs, lows, _closes, _volumes), fundings = _coerce_ohlcv(data)
    signals = build_intraday_prop_signals(data, p)
    closes = _closes
    if use_funding:
        # The source files broadcast one 8-hour settlement rate over eight rows.
        # Collapse each block first; applying the raw column hourly overcharges
        # funding by approximately 8x.
        per_settlement_funding = pd.DataFrame(
            {
                symbol: aggregate_funding_rates(fundings[symbol], "1h")
                for symbol in fundings.columns
            }
        ).reindex(closes.index).fillna(0.0)
        execution_closes = funding_adjusted_closes(closes, per_settlement_funding)
        # Keep order prices and OHLC marks in the same funding-adjusted price
        # space.  Passing adjusted closes together with raw order prices would
        # distort the intratrade mark path and fail to realize funding when a
        # position is closed at the raw next-bar open.
        funding_factor = execution_closes.div(closes.replace(0.0, np.nan)).fillna(1.0)
        execution_opens = opens * funding_factor
        execution_highs = highs * funding_factor
        execution_lows = lows * funding_factor
    else:
        execution_closes = closes
        execution_opens = opens
        execution_highs = highs
        execution_lows = lows

    portfolio = vbt.Portfolio.from_signals(
        close=execution_closes,
        entries=signals.long_entries,
        exits=signals.long_exits,
        short_entries=signals.short_entries,
        short_exits=signals.short_exits,
        size=float(p.position_pct),
        size_type="percent",
        price=execution_opens,
        fees=float(fee_rate),
        slippage=float(slippage),
        open=execution_opens,
        high=execution_highs,
        low=execution_lows,
        sl_stop=signals.stop_pct,
        tp_stop=signals.target_pct,
        stop_entry_price="price",
        upon_opposite_entry="close",
        init_cash=float(initial_cash),
        cash_sharing=True,
        group_by=True,
        freq="1h",
        **kwargs,
    )
    portfolio._experimental_strategy = "intraday_prop_trend_low_rr"  # type: ignore[attr-defined]
    portfolio._experimental_params = p  # type: ignore[attr-defined]
    portfolio._signal_bundle = signals  # type: ignore[attr-defined]
    return portfolio


__all__ = [
    "IntradayPropTrendParams",
    "IntradaySignalBundle",
    "build_intraday_prop_signals",
    "create_portfolio",
]
