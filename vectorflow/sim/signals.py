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
from vectorflow.strategies.adaptive_trend_reversion import compute_adaptive_trend_weights
from vectorflow.strategies.daily_multi_factor import compute_daily_multi_factor_allocations
from vectorflow.strategies.prop_firm_multi_factor import compute_prop_unit_allocations
from vectorflow.strategies.residual_fip_multi_factor import compute_residual_fip_allocations

SignalFunction = Callable[[Dict[str, pd.DataFrame], Dict[str, Any], str], pd.DataFrame]


def _panels(frames: Dict[str, pd.DataFrame], signal_timeframe: str) -> Dict[str, pd.DataFrame]:
    """Signal-timeframe panels restricted to COMPLETE bars, labelled by open time."""
    panels = resample_panels(frames, signal_timeframe)
    tf = pd.Timedelta(signal_timeframe)
    exec_step = min(f.index.to_series().diff().min() for f in frames.values())
    last_open = max(f.index[-1] for f in frames.values())
    # A signal bar is complete when its last execution bar is present.
    complete = panels["close"].index + tf - exec_step <= last_open
    return {k: v.loc[complete] for k, v in panels.items()}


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


def adaptive_trend_reversion_signal(
    frames: Dict[str, pd.DataFrame], params: Dict[str, Any], signal_timeframe: str
) -> pd.DataFrame:
    """Weights of `adaptive_trend_reversion` (its own gross_exposure applies)."""
    panels = _panels(frames, signal_timeframe)
    weights = compute_adaptive_trend_weights(panels["close"], panels["high"], panels["low"], panels["funding"], params)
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


SIGNALS: Dict[str, SignalFunction] = {
    "adaptive_trend_reversion": adaptive_trend_reversion_signal,
    "daily_multi_factor": daily_multi_factor_signal,
    "prop_firm_multi_factor": prop_firm_multi_factor_signal,
    "residual_fip_multi_factor": residual_fip_multi_factor_signal,
    "ts_trend": ts_trend_signal,
}


def compute_signal(name: str, frames: Dict[str, pd.DataFrame], params: Dict[str, Any], signal_timeframe: str) -> pd.DataFrame:
    if name not in SIGNALS:
        raise KeyError(f"Unknown signal '{name}'. Registered: {sorted(SIGNALS)}")
    return SIGNALS[name](frames, params, signal_timeframe)


__all__ = ["SIGNALS", "SignalFunction", "compute_signal"]
