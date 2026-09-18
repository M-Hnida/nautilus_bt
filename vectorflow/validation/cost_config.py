"""Prop-firm cost model: single-source fee/slippage loader.

``config/prop_firm_multi_factor.yaml`` is the single source of truth for
``fee_rate`` (0.00055) and ``slippage`` (0.0001). Strategies already pass
these through to ``vbt.Portfolio.from_orders`` -- this module only
re-reads the same keys so friction checks stay consistent.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import yaml

DEFAULT_FEE_RATE = 0.00055
DEFAULT_SLIPPAGE = 0.0001
FRICTION_SHOCK_MULTIPLIER = 2.0  # 2x friction override for stress checks

_CONFIG_CANDIDATES = (
    Path(__file__).resolve().parents[2] / "config" / "prop_firm_multi_factor.yaml",
    Path("config") / "prop_firm_multi_factor.yaml",
)


def load_prop_costs(config_path: str | Path | None = None) -> Tuple[float, float]:
    """Return (fee_rate, slippage) from the canonical yaml."""
    path = (
        Path(config_path)
        if config_path
        else next((p for p in _CONFIG_CANDIDATES if p.exists()), _CONFIG_CANDIDATES[0])
    )
    with open(path, encoding="utf-8") as fh:
        cfg: Dict[str, Any] = yaml.safe_load(fh) or {}
    params = cfg.get("parameters", cfg)
    return float(params.get("fee_rate", DEFAULT_FEE_RATE)), float(
        params.get("slippage", DEFAULT_SLIPPAGE)
    )


def stressed_costs(
    fee_rate: float,
    slippage: float,
    multiplier: float = FRICTION_SHOCK_MULTIPLIER,
) -> Tuple[float, float]:
    """2x friction override example: scale both legs for stress runs."""
    return float(fee_rate * multiplier), float(slippage * multiplier)
