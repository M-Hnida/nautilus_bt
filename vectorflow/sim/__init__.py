"""Exact research engine: one RunSpec, one market panel, one execution policy for both engines."""

from vectorflow.sim.market import MarketData, load_market
from vectorflow.sim.policy import ExecutionPolicy
from vectorflow.sim.signals import SIGNALS, compute_signal
from vectorflow.sim.simulator import EngineResult, run_simulation, run_vectorbt_screen
from vectorflow.sim.spec import RunSpec, load_run_spec

__all__ = [
    "SIGNALS",
    "EngineResult",
    "ExecutionPolicy",
    "MarketData",
    "RunSpec",
    "compute_signal",
    "load_market",
    "load_run_spec",
    "run_simulation",
    "run_vectorbt_screen",
]
