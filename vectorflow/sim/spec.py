"""
Run specification: one declarative object that fully determines a backtest.

Both engines -- the research simulator (`vectorflow.sim.simulator`) and the NautilusTrader
harness (`hyperbot.backtest.target_weight_harness`) -- consume the SAME `RunSpec`, so a
difference in their outputs can only come from the engines, never from two configurations
drifting apart.

A run is: a causal signal (unit target weights per signal bar) + an execution model
(timeframes, delay, costs, funding, lot constraints) + a sizing rule (fixed gross scale or
CPPI) + an optional deadband + optional prop-firm rules (daily loss, static/trailing floor,
profit target, pre-emptive breaker). Omitting `prop` gives a plain (non-challenge) backtest.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

import pandas as pd
import yaml
from pydantic import BaseModel, Field, model_validator

from vectorflow.core.paths import CONFIG_DIRECTORY


class ExecutionSpec(BaseModel):
    """How target weights become fills."""

    # Resolution of the bars that drive marks, fills, funding and the breaker. Must be a
    # multiple of the data resolution (1h files); coarser values are resampled.
    exec_timeframe: str = "1h"
    # Bar size the signal is computed on. A decision is taken at every signal-bar close.
    signal_timeframe: str = "1D"
    # Execution bars between the decision (signal-bar close) and the fill. Fills happen at
    # the close of the execution bar `delay` bars after the decision. 0 fills at the very
    # close the signal was computed from: UNREALISTIC (SAME-BAR LOOKAHEAD BIAS).
    execution_delay_bars: int = Field(default=1, ge=0)
    # Costs are charged on traded notional, identically in both engines: Nautilus books the
    # sum as the instrument taker fee, the simulator as a proportional cost. Fill prices are
    # the raw bar prices in both.
    fee_rate: float = Field(default=0.00055, ge=0.0)
    slippage_rate: float = Field(default=0.0001, ge=0.0)
    use_funding: bool = True
    venue: str = "BYBIT"
    # Per-symbol lot constraints: YAML under config/venues/ (see scripts/fetch_venue_specs.py).
    # Symbols absent from the file fall back to a derived step and are flagged in results.
    venue_specs_file: Optional[str] = "venues/bybit_linear.yaml"
    min_notional: float = Field(default=5.0, ge=0.0)
    max_leverage: float = Field(default=10.0, gt=0.0)

    @property
    def cost_rate(self) -> float:
        return float(self.fee_rate + self.slippage_rate)

    @property
    def is_same_bar(self) -> bool:
        return self.execution_delay_bars == 0


class SizingSpec(BaseModel):
    """Unit weights -> deployed weights."""

    mode: Literal["fixed", "cppi"] = "fixed"
    # fixed: deployed = unit * gross_scale
    gross_scale: float = Field(default=1.0, ge=0.0)
    # cppi: deployed = unit * min(cap, m * (E - floor) / E) via vectorflow.core.cppi
    cushion_multiplier: float = Field(default=5.0, gt=0.0)
    gear_cap: float = Field(default=0.40, gt=0.0)
    # CPPI floor as a fraction below initial capital. Defaults to the prop static floor.
    floor_pct: Optional[float] = Field(default=None, ge=0.0, lt=1.0)
    # Extra overlays forwarded to compute_cppi_gear (use_cushion_ratchet, use_terminal_taper).
    cppi_params: Dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _no_panel_overlays(self) -> "SizingSpec":
        # The vol-haircut overlay needs the signal close panel, which the execution policy
        # does not see. Refuse it rather than silently ignoring it.
        if self.cppi_params.get("use_vol_haircut"):
            raise ValueError("use_vol_haircut is not supported by the execution policy")
        return self


class DeadbandSpec(BaseModel):
    """Skip rebalances whose weight change is too small to be worth the cost."""

    mode: Literal["none", "l1", "per_asset"] = "none"
    threshold: float = Field(default=0.0, ge=0.0)


class PropRulesSpec(BaseModel):
    """Prop-firm challenge rules. All percentages are fractions of initial capital unless noted."""

    name: str = "custom"
    max_loss_pct: float = Field(default=0.10, gt=0.0, lt=1.0)
    max_loss_type: Literal["static", "trailing"] = "static"
    # Daily loss: equity may not fall below sod_reference * (1 - daily_loss_pct).
    daily_loss_pct: float = Field(default=0.05, gt=0.0, lt=1.0)
    # What the start-of-day reference is: marked equity, realised balance, or the higher.
    daily_loss_basis: Literal["equity", "balance", "max"] = "equity"
    daily_reset_tz: str = "UTC"
    daily_reset_hour: int = Field(default=0, ge=0, le=23)
    # Pre-emptive breaker: flatten and stop for the day at sod * (1 - breaker_pct).
    # Evaluated at every execution-bar close. None disables it.
    breaker_pct: Optional[float] = Field(default=None, gt=0.0, lt=1.0)
    profit_target_pct: Optional[float] = Field(default=0.10, gt=0.0)
    halt_on_target: bool = True
    # Barrier verdicts use the pessimistic intrabar equity (every open position at its
    # adverse bar extreme simultaneously) or the close mark.
    barrier_marking: Literal["intrabar_worst", "close"] = "intrabar_worst"

    @model_validator(mode="after")
    def _breaker_inside_limit(self) -> "PropRulesSpec":
        if self.breaker_pct is not None and self.breaker_pct >= self.daily_loss_pct:
            raise ValueError("breaker_pct must be tighter than daily_loss_pct")
        return self


class RunSpec(BaseModel):
    """Everything that determines a backtest in both engines."""

    name: str
    strategy: str                                   # key in vectorflow.sim.signals.SIGNALS
    params: Dict[str, Any] = Field(default_factory=dict)
    universe: List[str]
    initial_cash: float = Field(default=25_000.0, gt=0.0)
    start: Optional[str] = None                     # first bar trading is allowed (UTC)
    end: Optional[str] = None                       # last bar loaded (UTC, inclusive)
    # History loaded before `start` so indicators are warm. The signal is computed on the
    # same loaded window by both engines.
    warmup_days: int = Field(default=180, ge=0)
    # Sub-folder of data/ holding the `{SYMBOL}_1h_futures_with_funding.csv` files (None = data/).
    data_source: Optional[str] = None
    # "intersection": trade only bars where every symbol exists (fixed universe).
    # "listed": point-in-time universe -- each symbol is tradable between its first and last bar,
    # forced out on its last bar when its data ends early (delisting). Signals must tolerate NaN.
    alignment: Literal["intersection", "listed"] = "intersection"
    execution: ExecutionSpec = Field(default_factory=ExecutionSpec)
    sizing: SizingSpec = Field(default_factory=SizingSpec)
    deadband: DeadbandSpec = Field(default_factory=DeadbandSpec)
    prop: Optional[PropRulesSpec] = None

    @model_validator(mode="after")
    def _cppi_needs_floor(self) -> "RunSpec":
        if self.sizing.mode == "cppi" and self.sizing.floor_pct is None and self.prop is None:
            raise ValueError("cppi sizing needs sizing.floor_pct or a prop.max_loss_pct")
        return self

    @property
    def cppi_floor(self) -> float:
        pct = self.sizing.floor_pct
        if pct is None and self.prop is not None:
            pct = self.prop.max_loss_pct
        return float(self.initial_cash * (1.0 - float(pct or 0.0)))

    @property
    def trade_start(self) -> Optional[pd.Timestamp]:
        return _utc(self.start) if self.start else None

    @property
    def data_start(self) -> Optional[pd.Timestamp]:
        if not self.start:
            return None
        return _utc(self.start) - pd.Timedelta(days=self.warmup_days)

    @property
    def data_end(self) -> Optional[pd.Timestamp]:
        return _utc(self.end) if self.end else None

    def with_overrides(self, **updates: Any) -> "RunSpec":
        """Copy with top-level fields replaced (nested models are re-validated)."""
        return RunSpec.model_validate({**self.model_dump(), **updates})


def _utc(value: str) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    return ts.tz_localize("UTC") if ts.tz is None else ts.tz_convert("UTC")


def load_run_spec(name_or_path: str) -> RunSpec:
    """Load `config/runs/<name>.yaml` or an explicit YAML path."""
    path = Path(name_or_path)
    if not path.suffix:
        path = CONFIG_DIRECTORY / "runs" / f"{name_or_path}.yaml"
    with open(path, "r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    raw.setdefault("name", path.stem)
    return RunSpec.model_validate(raw)


__all__ = [
    "DeadbandSpec",
    "ExecutionSpec",
    "PropRulesSpec",
    "RunSpec",
    "SizingSpec",
    "load_run_spec",
]
