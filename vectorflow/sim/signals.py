"""
Signal registry: causal strategy functions shared by both engines.

A signal function takes per-symbol frames indexed by bar OPEN time at execution resolution
(`MarketData.frames()`), the strategy params and the signal timeframe, and returns UNIT
target weights (pre-sizing) indexed by DECISION time = signal-bar close. A row of NaN means
"no decision at this bar" (hold).

Contract: causal, i.e. prefix-invariant. The row for decision time T computed from the full
history must equal the last row computed from the history truncated at T. The Nautilus
strategy relies on this when it recomputes the signal online from its own bar buffer, and
`tests/test_sim_parity.py` asserts it for every registered signal.
"""

from __future__ import annotations

from typing import Any, Callable, Dict

import numpy as np
import pandas as pd

from vectorflow.core.data_loader import resample_panels
from vectorflow.strategies.daily_multi_factor import compute_daily_multi_factor_allocations
from vectorflow.strategies.prop_firm_multi_factor import compute_prop_unit_allocations
from vectorflow.strategies.residual_fip_multi_factor import compute_residual_fip_allocations

SignalFunction = Callable[[Dict[str, pd.DataFrame], Dict[str, Any], str], pd.DataFrame]


def _panels(frames: Dict[str, pd.DataFrame], signal_timeframe: str) -> Dict[str, pd.DataFrame]:
    """Signal-timeframe panels restricted to COMPLETE bars, labelled by open time.

    Listing-aware: an asset is NaN where it is not listed (identical to the intersection on a
    fixed universe, whose frames share one fully-populated index).
    """
    panels = resample_panels(frames, signal_timeframe, align="listed")
    tf = pd.Timedelta(signal_timeframe)
    exec_step = min(f.index.to_series().diff().min() for f in frames.values())
    last_open = max(f.index[-1] for f in frames.values())
    # A signal bar is complete when its last execution bar is present.
    complete = panels["close"].index + tf - exec_step <= last_open
    return {k: v.loc[complete] for k, v in panels.items()}


def _liquid(
    eligible: pd.DataFrame, panels: Dict[str, pd.DataFrame], params: Dict[str, Any], signal_timeframe: str
) -> pd.DataFrame:
    """Restrict `eligible` to the `liquidity_top_n` assets by trailing 30-day quote volume (if set)."""
    top_n = params.get("liquidity_top_n")
    if top_n is None:
        return eligible
    if "quote_volume" not in panels:
        raise ValueError("liquidity_top_n needs quote_volume in the market data")
    window = int(round(30 * pd.Timedelta(days=1) / pd.Timedelta(signal_timeframe)))
    trailing = panels["quote_volume"].rolling(window, min_periods=max(1, window * 2 // 3)).sum()
    return eligible & trailing.where(eligible).rank(axis=1, ascending=False).le(int(top_n))


def _long_short(
    score: pd.DataFrame, eligible: pd.DataFrame, inv_vol: pd.DataFrame, k: int
) -> pd.DataFrame:
    """Dollar-neutral book: long the `k` lowest scores, short the `k` highest, inverse-vol within
    each leg (0.5 gross per leg); flat when either leg cannot be filled."""
    ranked = score.where(eligible)
    long_rank = ranked.rank(axis=1, method="first")
    short_rank = ranked.rank(axis=1, method="first", ascending=False)
    long_raw = inv_vol.where(long_rank.le(k) & eligible, 0.0)
    short_raw = inv_vol.where(short_rank.le(k) & eligible, 0.0)
    long_sum, short_sum = long_raw.fillna(0.0).sum(axis=1), short_raw.fillna(0.0).sum(axis=1)
    ready = (eligible.sum(axis=1) >= 2 * k) & (long_sum > 0.0) & (short_sum > 0.0)
    weights = (long_raw.div(long_sum.replace(0.0, np.nan), axis=0)
               - short_raw.div(short_sum.replace(0.0, np.nan), axis=0)) * 0.5
    return weights.where(ready, 0.0).fillna(0.0)


def _to_decision_time(weights: pd.DataFrame, signal_timeframe: str) -> pd.DataFrame:
    out = weights.copy()
    out.index = out.index + pd.Timedelta(signal_timeframe)
    return out


def prop_firm_multi_factor_signal(
    frames: Dict[str, pd.DataFrame], params: Dict[str, Any], signal_timeframe: str
) -> pd.DataFrame:
    """Unit book of `prop_firm_multi_factor` (scores -> Sortino risk parity -> tolerance band)."""
    panels = _panels(frames, signal_timeframe)
    weights = compute_prop_unit_allocations(panels["close"], panels["volume"], panels["funding"], params)
    return _to_decision_time(weights, signal_timeframe)


def daily_multi_factor_signal(
    frames: Dict[str, pd.DataFrame], params: Dict[str, Any], signal_timeframe: str
) -> pd.DataFrame:
    """Allocations of `daily_multi_factor` (its own gross_exposure_scale applies)."""
    panels = _panels(frames, signal_timeframe)
    weights = compute_daily_multi_factor_allocations(
        panels["close"], panels["volume"], panels["funding"], {**params, "timeframe": signal_timeframe.lower()}
    )
    return _to_decision_time(weights, signal_timeframe)


def residual_fip_multi_factor_signal(
    frames: Dict[str, pd.DataFrame], params: Dict[str, Any], signal_timeframe: str
) -> pd.DataFrame:
    """Unit book of `residual_fip_multi_factor` (includes its own tolerance band)."""
    panels = _panels(frames, signal_timeframe)
    weights = compute_residual_fip_allocations(panels["close"], panels["volume"], panels["funding"], params)
    return _to_decision_time(weights, signal_timeframe)


def ts_trend_signal(
    frames: Dict[str, pd.DataFrame], params: Dict[str, Any], signal_timeframe: str
) -> pd.DataFrame:
    """Time-series trend reference: equal-weight long (or long/short) when fast SMA > slow SMA.

    Deliberately simple and timeframe-agnostic: it is the parity reference and the template
    for new signals.
    """
    closes = _panels(frames, signal_timeframe)["close"]
    fast = closes.rolling(int(params.get("fast_window", 20))).mean()
    slow = closes.rolling(int(params.get("slow_window", 50))).mean()
    direction = np.sign(fast - slow)
    if not bool(params.get("allow_short", False)):
        direction = direction.clip(lower=0.0)
    direction = direction.where(slow.notna(), 0.0)
    weights = direction / closes.shape[1]
    return _to_decision_time(weights, signal_timeframe)


def ts_momentum_vol_signal(
    frames: Dict[str, pd.DataFrame], params: Dict[str, Any], signal_timeframe: str
) -> pd.DataFrame:
    """Multi-horizon time-series momentum, volatility-scaled per asset.

    Hypothesis (Moskowitz, Ooi & Pedersen 2012; crypto TSMOM): an asset's own trailing return
    predicts its next return. Score = mean over lookbacks of sign(trailing return), in [-1, 1];
    each asset is scaled to `target_asset_vol`, so exposure falls automatically when realised
    volatility spikes (the crash-day failure mode). Unit weights sum to <= 1 in absolute value
    when every asset trends at target vol.
    """
    closes = _panels(frames, signal_timeframe)["close"]
    bars_per_year = pd.Timedelta(days=365) / pd.Timedelta(signal_timeframe)
    lookbacks = [int(x) for x in params.get("lookbacks", [20, 60, 120])]
    score = sum(np.sign(closes / closes.shift(lb) - 1.0) for lb in lookbacks) / len(lookbacks)
    if not bool(params.get("allow_short", False)):
        score = score.clip(lower=0.0)
    vol = closes.pct_change().rolling(int(params.get("vol_window", 30))).std() * np.sqrt(bars_per_year)
    scale = (float(params.get("target_asset_vol", 0.5)) / vol).clip(upper=float(params.get("max_vol_scale", 2.0)))
    weights = (score * scale / closes.shape[1]).where(vol.notna() & closes.shift(max(lookbacks)).notna(), 0.0)
    weights = weights.clip(-float(params.get("max_asset_weight", 0.3)), float(params.get("max_asset_weight", 0.3)))
    return _to_decision_time(weights.fillna(0.0), signal_timeframe)


def funding_carry_signal(
    frames: Dict[str, pd.DataFrame], params: Dict[str, Any], signal_timeframe: str
) -> pd.DataFrame:
    """Cross-sectional funding carry, dollar-neutral and inverse-vol weighted per leg.

    Hypothesis: persistently high funding marks crowded leveraged longs that pay carry and
    tend to unwind; low/negative funding marks crowded shorts. Short the highest trailing-funding
    perps, long the lowest.

    Point-in-time: an asset is eligible only while listed and once its funding and vol windows
    are full. `liquidity_top_n` (needs `quote_volume`) restricts each decision to the N most
    liquid assets by trailing 30-day quote volume.

    Options (all off by default; the frozen study model uses none of them):
      weighting="zscore"      Carver-style continuous forecast: clip(-z(funding), -forecast_cap,
                              forecast_cap) over every eligible asset instead of top/bottom
                              `n_per_side`; needs >= 2 * n_per_side eligible assets.
      long_trend_window=W     falling-knife filter: an asset can only be held long while its close
                              is above its W-bar mean (negative funding during a decline is taken
                              as informed selling, not crowding).
      portfolio_vol_target=T  scale the book so its ex-ante annualised volatility (trailing
                              `cov_window`-bar covariance) is T, capped at `max_vol_scale`.
    A day where either leg is empty is flat, so the book never turns net long or short.
    """
    panels = _panels(frames, signal_timeframe)
    closes, fundings = panels["close"], panels["funding"]
    bars_per_year = pd.Timedelta(days=365) / pd.Timedelta(signal_timeframe)
    k = int(params.get("n_per_side", 3))
    carry = fundings.rolling(int(params.get("funding_window", 7))).mean()
    returns = closes.pct_change(fill_method=None)
    vol = returns.rolling(int(params.get("vol_window", 30))).std() * np.sqrt(bars_per_year)
    eligible = _liquid(carry.notna() & vol.notna() & closes.notna(), panels, params, signal_timeframe)
    long_ok = eligible.copy()
    trend_window = params.get("long_trend_window")
    if trend_window is not None:
        long_ok &= closes.gt(closes.rolling(int(trend_window)).mean())

    # Inverse-vol risk weights (`inverse_vol: false` = equal weights, for ablation).
    inv_vol = (1.0 / vol).replace([np.inf, -np.inf], np.nan)
    if not bool(params.get("inverse_vol", True)):
        inv_vol = inv_vol.notna().astype(float).where(inv_vol.notna())

    n_valid = eligible.sum(axis=1)
    if params.get("weighting", "rank") == "zscore":
        pool = carry.where(eligible)
        z = pool.sub(pool.mean(axis=1), axis=0).div(pool.std(axis=1).replace(0.0, np.nan), axis=0)
        cap = float(params.get("forecast_cap", 2.0))
        forecast = (-z).clip(-cap, cap)
        long_raw = forecast.clip(lower=0.0).where(long_ok, 0.0) * inv_vol
        short_raw = (-forecast).clip(lower=0.0).where(eligible, 0.0) * inv_vol
    elif params.get("weighting", "rank") == "rank":
        # Shorts: the top `k` of an ascending rank ("first" tie-break) -- ties are common because
        # many perps sit at the exchange's default funding rate, so the rule is kept verbatim.
        rank = carry.where(eligible).rank(axis=1, method="first")
        long_rank = carry.where(long_ok).rank(axis=1, method="first")
        long_raw = inv_vol.where(long_rank.le(k), 0.0)
        short_raw = inv_vol.where(rank.gt(n_valid.values[:, None] - k) & eligible, 0.0)
    else:
        raise ValueError(f"unknown weighting {params['weighting']!r}")
    long_sum, short_sum = long_raw.fillna(0.0).sum(axis=1), short_raw.fillna(0.0).sum(axis=1)
    long_w = long_raw.div(long_sum.replace(0.0, np.nan), axis=0) * 0.5
    short_w = short_raw.div(short_sum.replace(0.0, np.nan), axis=0) * 0.5
    ready = (n_valid >= 2 * k) & (long_sum > 0.0) & (short_sum > 0.0)
    weights = (long_w - short_w).where(ready, 0.0).fillna(0.0)

    target = params.get("portfolio_vol_target")
    if target is not None:
        window = int(params.get("cov_window", 60))
        max_scale = float(params.get("max_vol_scale", 2.0))
        r = returns.fillna(0.0).to_numpy()
        w = weights.to_numpy()
        scale = np.zeros(len(weights))
        for t in range(window, len(weights)):
            held = np.flatnonzero(w[t] != 0.0)
            if held.size == 0:
                continue
            cov = np.cov(r[t - window + 1: t + 1, held], rowvar=False)
            ex_ante = float(np.sqrt(max(w[t, held] @ np.atleast_2d(cov) @ w[t, held], 0.0) * bars_per_year))
            scale[t] = min(float(target) / ex_ante, max_scale) if ex_ante > 0.0 else 0.0
        weights = weights.mul(scale, axis=0)
    return _to_decision_time(weights, signal_timeframe)


def residual_reversal_signal(
    frames: Dict[str, pd.DataFrame], params: Dict[str, Any], signal_timeframe: str
) -> pd.DataFrame:
    """Short-horizon cross-sectional reversal of BTC-residual returns, dollar-neutral.

    Hypothesis: over a few hours, moves not explained by the market (liquidation cascades,
    one-sided flow in thin books) overshoot and partially revert. Residual = r_i - beta_i * r_BTC
    (beta over `beta_window` bars); the book is long the `n_per_side` biggest residual losers over
    `lookback` bars and short the biggest winners, inverse-vol weighted. BTC itself is not traded.
    """
    panels = _panels(frames, signal_timeframe)
    closes = panels["close"]
    returns = closes.pct_change(fill_method=None)
    bench = str(params.get("benchmark", "BTCUSDT"))
    market = returns[bench]
    window = int(params.get("beta_window", 42))
    beta = returns.rolling(window).cov(market).div(market.rolling(window).var(), axis=0)
    residual = (returns - beta.mul(market, axis=0)).rolling(int(params.get("lookback", 1))).sum()
    vol = returns.rolling(int(params.get("vol_window", 42))).std()
    eligible = _liquid(residual.notna() & vol.notna() & closes.notna(), panels, params, signal_timeframe)
    eligible[bench] = False
    weights = _long_short(residual, eligible, (1.0 / vol).replace([np.inf, -np.inf], np.nan),
                          int(params.get("n_per_side", 5)))
    return _to_decision_time(weights, signal_timeframe)


def funding_timing_signal(
    frames: Dict[str, pd.DataFrame], params: Dict[str, Any], signal_timeframe: str
) -> pd.DataFrame:
    """Pre-settlement funding pressure, dollar-neutral, hourly.

    Hypothesis: holders of the paying side trim before a funding settlement to avoid the charge,
    pushing price against them into the snapshot. In the `pre_hours` hours before each asset's
    next settlement, short the `n_per_side` highest last-settled funding rates and long the lowest;
    flat otherwise. The next settlement = last settlement + that asset's last observed interval
    (4h or 8h), so the schedule is causal. Needs `funding_settle` data and a 1h signal timeframe.
    """
    if pd.Timedelta(signal_timeframe) != pd.Timedelta(hours=1):
        raise ValueError("funding_timing needs signal_timeframe 1h")
    panels = _panels(frames, signal_timeframe)
    closes, settled = panels["close"], panels["funding"]
    stamps = pd.DataFrame(np.where(settled.ne(0.0) & settled.notna(), settled.index.values[:, None], np.datetime64("NaT")),
                          index=settled.index, columns=settled.columns).apply(pd.to_datetime, utc=True)
    last_time = stamps.ffill()
    interval = stamps.apply(lambda col: col.dropna().diff()).reindex(settled.index).ffill()
    last_rate = settled.where(settled.ne(0.0)).ffill()
    # Panels are labelled by bar OPEN time; the decision is taken at the bar's close.
    decision = pd.Series(settled.index + pd.Timedelta(hours=1), index=settled.index)
    hours_to_next = (last_time + interval).sub(decision, axis=0) / pd.Timedelta(hours=1)
    pre = int(params.get("pre_hours", 2))
    # A decision at S-(h) fills one bar later, so exposure covers the last `pre` hours before S.
    in_window = hours_to_next.ge(2) & hours_to_next.le(pre + 1)
    vol = closes.pct_change(fill_method=None).rolling(int(params.get("vol_window", 168))).std()
    eligible = _liquid(in_window & last_rate.notna() & vol.notna() & closes.notna(), panels, params, signal_timeframe)
    weights = _long_short(last_rate, eligible, (1.0 / vol).replace([np.inf, -np.inf], np.nan),
                          int(params.get("n_per_side", 5)))
    return _to_decision_time(weights, signal_timeframe)


def blend_signal(
    frames: Dict[str, pd.DataFrame], params: Dict[str, Any], signal_timeframe: str
) -> pd.DataFrame:
    """Weighted sum of registered signals (sleeves), each on its own sub-universe.

    params: {"components": [{"strategy": name, "weight": w, "params": {...}, "universe": [...]}]}
    A component without `universe` sees every symbol. Missing symbols / decision times count as 0.
    """
    symbols = list(frames)
    total: pd.DataFrame | None = None
    for component in params["components"]:
        universe = component.get("universe") or symbols
        sleeve = compute_signal(
            component["strategy"], {s: frames[s] for s in universe}, component.get("params", {}), signal_timeframe
        )
        sleeve = sleeve.reindex(columns=symbols).fillna(0.0) * float(component["weight"])
        total = sleeve if total is None else total.add(sleeve, fill_value=0.0)
    return total


SIGNALS: Dict[str, SignalFunction] = {
    "daily_multi_factor": daily_multi_factor_signal,
    "prop_firm_multi_factor": prop_firm_multi_factor_signal,
    "residual_fip_multi_factor": residual_fip_multi_factor_signal,
    "ts_trend": ts_trend_signal,
    "ts_momentum_vol": ts_momentum_vol_signal,
    "funding_carry": funding_carry_signal,
    "blend": blend_signal,
    "residual_reversal": residual_reversal_signal,
    "funding_timing": funding_timing_signal,
}


def compute_signal(name: str, frames: Dict[str, pd.DataFrame], params: Dict[str, Any], signal_timeframe: str) -> pd.DataFrame:
    if name not in SIGNALS:
        raise KeyError(f"Unknown signal '{name}'. Registered: {sorted(SIGNALS)}")
    return SIGNALS[name](frames, params, signal_timeframe)


__all__ = ["SIGNALS", "SignalFunction", "compute_signal"]
