#!/usr/bin/env python3
"""
Strategy Execution Contracts & Interoperability Manifest
=========================================================
Formal contract defining the boundary between VectorFlow research models
and Hyperbot / live execution engines (NautilusTrader / Bybit / cTrader / MT5).

Decouples live event-driven nodes from research script internals.
"""

from __future__ import annotations

from typing import Any, Dict, List
from pydantic import BaseModel, Field, field_validator


class ParameterBound(BaseModel):
    """Parameter definition with allowable operational bounds."""
    name: str
    default_value: float
    min_value: float
    max_value: float

    @field_validator("max_value")
    @classmethod
    def validate_bounds(cls, v: float, info: Any) -> float:
        min_v = info.data.get("min_value")
        if min_v is not None and v < min_v:
            raise ValueError(f"max_value ({v}) cannot be less than min_value ({min_v})")
        return v


class RiskLimitsContract(BaseModel):
    """Standardized prop firm and strategy risk barriers."""
    initial_capital: float = Field(default=25000.0, gt=0.0)
    static_floor: float = Field(default=23500.0, gt=0.0)
    static_barrier_pct: float = Field(default=0.06, ge=0.0, le=1.0)
    daily_loss_limit_pct: float = Field(default=0.03, ge=0.0, le=1.0)
    target_profit_pct: float = Field(default=0.10, gt=0.0)
    gear_cap: float = Field(default=0.40, gt=0.0, le=5.0)
    cushion_multiplier: float = Field(default=5.0, gt=0.0)
    rebalance_tolerance: float = Field(default=0.05, ge=0.0, le=0.50)


class TargetAllocation(BaseModel):
    """
    Execution-ready output consumed by Hyperbot execution nodes.
    Timestamped portfolio weights and risk states.
    """
    timestamp: str
    target_weights: Dict[str, float]
    gross_exposure: float = Field(ge=0.0)
    dynamic_gear: float = Field(ge=0.0)
    cushion_dollars: float = Field(ge=0.0)
    regime_state: str = Field(default="neutral")
    is_cash_defensive: bool = Field(default=False)

    @field_validator("gross_exposure")
    @classmethod
    def validate_gross_exposure(cls, v: float, info: Any) -> float:
        weights = info.data.get("target_weights", {})
        expected_gross = sum(abs(w) for w in weights.values())
        if abs(v - expected_gross) > 1e-4:
            raise ValueError(f"gross_exposure {v} does not match sum of absolute weights {expected_gross}")
        return v


class StrategyExecutionManifest(BaseModel):
    """
    Canonical Strategy Manifest.
    Every quantitative strategy exposes this manifest to advertise its
    required inputs, rebalance frequency, and execution contract.
    """
    strategy_name: str
    version: str = "1.0.0"
    timeframe: str = "1h"
    rebalance_cadence: str = "1d"
    required_features: List[str] = Field(default_factory=lambda: ["close", "volume", "funding_rate"])
    instruments: List[str]
    risk_limits: RiskLimitsContract = Field(default_factory=RiskLimitsContract)
    parameters: Dict[str, Any] = Field(default_factory=dict)
    execution_lag_bars: int = Field(default=1, ge=1)
