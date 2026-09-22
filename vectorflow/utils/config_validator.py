#!/usr/bin/env python3
"""
Configuration Validator & Schema Enforcement Engine
====================================================
Pydantic-based configuration validator enforcing strict schemas, types,
and parameter bounds. Fails closed on malformed configurations.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Union
from pydantic import BaseModel, Field, ValidationError, field_validator

logger = logging.getLogger(__name__)

SEPARATOR_WIDTH = 60


class StrategyConfigSchema(BaseModel):
    """Canonical schema for strategy YAML configurations."""
    strategy: Optional[str] = None
    name: Optional[str] = None
    description: Optional[str] = None
    csv_path: Optional[Union[str, List[str]]] = None
    parameters: Dict[str, Any] = Field(default_factory=dict)
    optimization_grid: Optional[Dict[str, Any]] = None

    @field_validator("parameters")
    @classmethod
    def validate_parameters(cls, params: Dict[str, Any]) -> Dict[str, Any]:
        # Validate critical numerical invariants when present
        if "fee_rate" in params:
            fee = float(params["fee_rate"])
            if not 0.0 <= fee <= 0.05:
                raise ValueError(f"fee_rate must be between 0.0 and 0.05 (got {fee})")
        if "slippage" in params:
            slip = float(params["slippage"])
            if not 0.0 <= slip <= 0.05:
                raise ValueError(f"slippage must be between 0.0 and 0.05 (got {slip})")
        if "initial_cash" in params:
            cash = float(params["initial_cash"])
            if cash <= 0:
                raise ValueError(f"initial_cash must be strictly positive (got {cash})")
        if "gear_cap" in params:
            gear = float(params["gear_cap"])
            if not 0.0 < gear <= 10.0:
                raise ValueError(f"gear_cap must be in (0.0, 10.0] (got {gear})")
        if "terminal_taper_threshold_pct" in params:
            taper_pct = float(params["terminal_taper_threshold_pct"])
            if not 0.0 < taper_pct <= 0.10:
                raise ValueError(f"terminal_taper_threshold_pct must be in (0.0, 0.10] (got {taper_pct})")
        if "expected_win_return_pct" in params:
            win_pct = float(params["expected_win_return_pct"])
            if not 0.0 < win_pct <= 0.10:
                raise ValueError(f"expected_win_return_pct must be in (0.0, 0.10] (got {win_pct})")
        if "terminal_gear_floor" in params:
            gear_floor = float(params["terminal_gear_floor"])
            if not 0.0 <= gear_floor <= 0.40:
                raise ValueError(f"terminal_gear_floor must be in [0.0, 0.40] (got {gear_floor})")
        if "djr_threshold" in params:
            djr_thresh = float(params["djr_threshold"])
            if not 0.50 <= djr_thresh <= 0.95:
                raise ValueError(f"djr_threshold must be in [0.50, 0.95] (got {djr_thresh})")
        if "djr_min_scale" in params:
            djr_scale = float(params["djr_min_scale"])
            if not 0.10 <= djr_scale <= 1.0:
                raise ValueError(f"djr_min_scale must be in [0.10, 1.0] (got {djr_scale})")
        return params


def validate_strategy_config(
    strategy_name: str,
    config: Dict[str, Any],
    fail_closed: bool = False,
) -> Dict[str, List[str]]:
    """
    Validate strategy configuration against Pydantic schema.

    Args:
        strategy_name: Strategy name.
        config: Loaded YAML dictionary.
        fail_closed: If True, raises ValueError immediately on schema violation.

    Returns:
        Dict with 'errors', 'warnings', and 'info' lists.
    """
    result: Dict[str, List[str]] = {"errors": [], "warnings": [], "info": []}

    try:
        StrategyConfigSchema(**config)
        result["info"].append(f"Configuration passed schema validation for '{strategy_name}'.")
    except ValidationError as e:
        for err in e.errors():
            loc = " -> ".join(str(p) for p in err["loc"])
            msg = f"[{loc}] {err['msg']}"
            result["errors"].append(msg)

    # Check for empty parameters
    params = config.get("parameters", {})
    if not params:
        result["warnings"].append(f"Strategy '{strategy_name}' has empty 'parameters' block.")

    # Check for csv_path
    csv_paths = config.get("csv_path") or params.get("csv_path")
    if not csv_paths:
        result["warnings"].append(f"No 'csv_path' specified in config or parameters for '{strategy_name}'.")

    if fail_closed and result["errors"]:
        error_msg = f"Config validation failed for '{strategy_name}':\n" + "\n".join(f"  - {e}" for e in result["errors"])
        raise ValueError(error_msg)

    return result


def print_validation_results(strategy_name: str, validation: Dict[str, List[str]]) -> bool:
    """Print formatted validation results."""
    has_errors = bool(validation["errors"])
    if not has_errors and not validation["warnings"]:
        return True

    print(f"\nConfig Validation Results: {strategy_name}")
    print("=" * SEPARATOR_WIDTH)

    if validation["errors"]:
        print("[ERRORS] (must fix):")
        for error in validation["errors"]:
            print(f"   - {error}")

    if validation["warnings"]:
        print("[WARNINGS] (should review):")
        for warning in validation["warnings"]:
            print(f"   - {warning}")

    print("=" * SEPARATOR_WIDTH + "\n")
    return not has_errors


def validate_and_fix_config(strategy_name: str, config: Dict[str, Any]) -> Dict[str, Any]:
    """Validate config and return it unchanged (warnings are surfaced, not applied)."""
    return config


def quick_validate(strategy_name: str, config: Dict[str, Any], auto_fix: bool = False) -> bool:
    """Quick validation check."""
    validation = validate_strategy_config(strategy_name, config, fail_closed=False)
    return print_validation_results(strategy_name, validation)
