"""
Canonical CPPI (Cushion-Proportional Portfolio Insurance) gear.

Single source of truth for `gear = min(cap, m * cushion / equity)` plus the two
optional overlays (cushion ratchet, realized-vol haircut). Every research strategy
(`vectorflow.strategies.*`) and every Hyperbot execution path (Nautilus strategies,
venue executors) must call this function so the vectorized backtest, the
event-driven Nautilus verification and the live book apply one identical rule.

The arithmetic lives in the Numba kernel `cppi_gear_kernel` so the compiled execution
policy (`vectorflow.sim.policy`) and this Python entry point share one implementation.
The vol-haircut overlay needs a close panel, so its scale factor is computed here and
passed to the kernel.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import pandas as pd
from numba import njit

DEFAULT_STATIC_FLOOR: float = 23500.0
DEFAULT_CUSHION_MULTIPLIER: float = 5.0
DEFAULT_GEAR_CAP: float = 0.40
DEFAULT_TARGET_EQUITY: float = 27500.0
DEFAULT_TERMINAL_TAPER_THRESHOLD_PCT: float = 0.015
DEFAULT_EXPECTED_WIN_RETURN_PCT: float = 0.015
DEFAULT_TERMINAL_GEAR_FLOOR: float = 0.0


def compute_cppi_cushion_ratio(current_equity: float, static_floor: float) -> float:
    """Cushion above the static floor as a fraction of current equity (>= 0)."""
    cushion = max(float(current_equity) - float(static_floor), 0.0)
    return cushion / max(float(current_equity), 1e-12)


def compute_cppi_gear(
    current_equity: float,
    static_floor: float = DEFAULT_STATIC_FLOOR,
    cushion_multiplier: float = DEFAULT_CUSHION_MULTIPLIER,
    gear_cap: float = DEFAULT_GEAR_CAP,
    params: Optional[Dict[str, Any]] = None,
    closes: Optional[pd.DataFrame] = None,
) -> float:
    """
    Dynamic gross exposure gear for the latest bar.

    Base rule: ``gear = min(cushion_multiplier * cushion_ratio, gear_cap)``.

    Optional overlays (OFF by default, enabled through `params`):
      - ``use_cushion_ratchet``: raises the cap by
        ``clip(1 + (cushion_ratio - 0.06) * 7.5, 1, max_ratchet_gear / gear_cap)``.
      - ``use_vol_haircut``: when the trailing cross-sectional mean daily return's
        realized vol over ``vol_haircut_window`` bars exceeds ``vol_haircut_threshold``,
        the cap is scaled by ``threshold / recent_vol``. Requires `closes`.
      - ``use_terminal_taper``: goal-directed terminal deceleration when approaching
        `target_equity` (default $27,500). When remaining required return R_req <=
        `terminal_taper_threshold_pct` (default 0.015), gear is smoothly bounded by
        `g_req = R_req / expected_win_return_pct` down to `terminal_gear_floor` (default 0.0).
        If current_equity >= target_equity, gear immediately locks in at 0.0.
    """
    params = params or {}
    vol_scale = 1.0
    if bool(params.get("use_vol_haircut", False)) and closes is not None:
        vol_threshold = float(params.get("vol_haircut_threshold", 0.010))
        vol_window = int(params.get("vol_haircut_window", 14))
        if len(closes) >= vol_window + 1:
            recent_closes = closes.iloc[-(vol_window + 1):]
            daily_returns = recent_closes.pct_change().dropna()
            recent_vol = float(daily_returns.mean(axis=1).std())
            if recent_vol > vol_threshold:
                vol_scale = min(1.0, vol_threshold / max(recent_vol, 1e-6))

    return float(
        cppi_gear_kernel(
            float(current_equity),
            float(static_floor),
            float(cushion_multiplier),
            float(gear_cap),
            bool(params.get("use_cushion_ratchet", False)),
            float(params.get("max_ratchet_gear", 0.44)),
            vol_scale,
            bool(params.get("use_terminal_taper", False)),
            float(params.get("target_equity", DEFAULT_TARGET_EQUITY)),
            float(params.get("terminal_taper_threshold_pct", DEFAULT_TERMINAL_TAPER_THRESHOLD_PCT)),
            float(params.get("expected_win_return_pct", DEFAULT_EXPECTED_WIN_RETURN_PCT)),
            float(params.get("terminal_gear_floor", DEFAULT_TERMINAL_GEAR_FLOOR)),
        )
    )


@njit(cache=True)
def cppi_gear_kernel(
    equity: float,
    static_floor: float,
    cushion_multiplier: float,
    gear_cap: float,
    use_cushion_ratchet: bool,
    max_ratchet_gear: float,
    vol_scale: float,
    use_terminal_taper: bool,
    target_equity: float,
    taper_threshold_pct: float,
    expected_win_pct: float,
    gear_floor: float,
) -> float:
    """Compiled CPPI gear (see `compute_cppi_gear` for the rule)."""
    cushion_ratio = max(equity - static_floor, 0.0) / max(equity, 1e-12)
    effective_cap = gear_cap
    if use_cushion_ratchet:
        upper = max_ratchet_gear / max(gear_cap, 1e-6)
        ratchet_factor = min(max(1.0 + (cushion_ratio - 0.06) * 7.5, 1.0), upper)
        effective_cap = gear_cap * ratchet_factor
    effective_cap *= vol_scale
    base_gear = min(cushion_multiplier * cushion_ratio, effective_cap)
    if use_terminal_taper:
        if equity >= target_equity:
            return 0.0
        if equity > 0.0 and expected_win_pct > 0.0:
            req_return = (target_equity - equity) / equity
            if 0.0 < req_return <= taper_threshold_pct:
                return min(base_gear, max(gear_floor, req_return / expected_win_pct))
    return base_gear


__all__ = [
    "DEFAULT_STATIC_FLOOR",
    "DEFAULT_CUSHION_MULTIPLIER",
    "DEFAULT_GEAR_CAP",
    "DEFAULT_TARGET_EQUITY",
    "DEFAULT_TERMINAL_TAPER_THRESHOLD_PCT",
    "DEFAULT_EXPECTED_WIN_RETURN_PCT",
    "DEFAULT_TERMINAL_GEAR_FLOOR",
    "compute_cppi_cushion_ratio",
    "compute_cppi_gear",
    "cppi_gear_kernel",
]
