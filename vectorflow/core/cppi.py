"""
Canonical CPPI (Cushion-Proportional Portfolio Insurance) gear.

Single source of truth for `gear = min(cap, m * cushion / equity)` plus the two
optional overlays (cushion ratchet, realized-vol haircut). Every research strategy
(`vectorflow.strategies.*`) and every Hyperbot execution path (Nautilus strategies,
venue executors) must call this function so the vectorized backtest, the
event-driven Nautilus verification and the live book apply one identical rule.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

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
    cushion_ratio = compute_cppi_cushion_ratio(current_equity, static_floor)

    effective_cap = float(gear_cap)
    if bool(params.get("use_cushion_ratchet", False)):
        max_ratchet_gear = float(params.get("max_ratchet_gear", 0.44))
        ratchet_factor = float(
            np.clip(1.0 + (cushion_ratio - 0.06) * 7.5, 1.0, max_ratchet_gear / max(gear_cap, 1e-6))
        )
        effective_cap = gear_cap * ratchet_factor

    if bool(params.get("use_vol_haircut", False)) and closes is not None:
        vol_threshold = float(params.get("vol_haircut_threshold", 0.010))
        vol_window = int(params.get("vol_haircut_window", 14))
        if len(closes) >= vol_window + 1:
            recent_closes = closes.iloc[-(vol_window + 1):]
            daily_returns = recent_closes.pct_change().dropna()
            recent_vol = float(daily_returns.mean(axis=1).std())
            if recent_vol > vol_threshold:
                effective_cap *= min(1.0, vol_threshold / max(recent_vol, 1e-6))

    base_gear = float(min(float(cushion_multiplier) * cushion_ratio, effective_cap))

    if bool(params.get("use_terminal_taper", False)):
        target_equity = float(params.get("target_equity", DEFAULT_TARGET_EQUITY))
        taper_threshold_pct = float(
            params.get("terminal_taper_threshold_pct", DEFAULT_TERMINAL_TAPER_THRESHOLD_PCT)
        )
        expected_win_pct = float(
            params.get("expected_win_return_pct", DEFAULT_EXPECTED_WIN_RETURN_PCT)
        )
        gear_floor = float(params.get("terminal_gear_floor", DEFAULT_TERMINAL_GEAR_FLOOR))

        if current_equity >= target_equity:
            return 0.0

        if current_equity > 0.0 and expected_win_pct > 0.0:
            req_return = (target_equity - current_equity) / current_equity
            if 0.0 < req_return <= taper_threshold_pct:
                req_gear = req_return / expected_win_pct
                tapered_gear = max(gear_floor, req_gear)
                return float(min(base_gear, tapered_gear))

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
]
