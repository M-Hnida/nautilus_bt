"""
Rolling-start challenge evaluation on the exact research engine.

A single backtest is one challenge attempt starting on one date. This starts a fresh attempt
every `every_days` across the history and runs each through `run_simulation` until the
policy passes it, fails it, or the data ends (undecided). Every attempt uses the real
historical path, the full execution policy (sizing, breaker, intrabar barriers) and the same
precomputed causal signal -- nothing is resampled, so the outcome rates are empirical
frequencies over overlapping windows, not independent probabilities.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd

from vectorflow.sim.market import MarketData
from vectorflow.sim.simulator import run_simulation
from vectorflow.sim.spec import RunSpec


def evaluate_challenge_starts(
    spec: RunSpec,
    market: MarketData,
    weights: pd.DataFrame,
    every_days: int = 7,
) -> pd.DataFrame:
    """One row per attempt: start, status, reason, days to decision, return at decision."""
    if spec.prop is None:
        raise ValueError("challenge evaluation needs prop rules")
    first = spec.trade_start or market.close_time[0]
    starts = pd.date_range(first, market.close_time[-1], freq=f"{int(every_days)}D")
    # Re-feed enough bars before each start that the latest pre-start decision is pending.
    lead = int(pd.Timedelta(spec.execution.signal_timeframe) / market.exec_timeframe) + spec.execution.execution_delay_bars + 1
    prop = spec.prop.model_copy(update={"halt_on_target": True})

    rows: List[Dict[str, Any]] = []
    for start in starts:
        attempt = spec.with_overrides(start=start.isoformat(), prop=prop.model_dump())
        i0 = max(0, int(market.close_time.searchsorted(start)) - lead)
        result = run_simulation(attempt, market.slice(i0), weights, stop_when_terminated=True)
        verdict = result.summary["prop"]
        decided_at = verdict["pass_ts"] if verdict["status"] == "passed" else verdict["fail_ts"]
        end = pd.Timestamp(decided_at) if decided_at else result.records.index[-1]
        rows.append(
            {
                "start": start,
                "status": verdict["status"] if verdict["status"] != "active" else "undecided",
                "reason": verdict["fail_reason"],
                "days": (end - start) / pd.Timedelta(days=1),
                "return": result.summary["total_return"],
                "breakers": result.summary["breaker_triggers"],
            }
        )
    return pd.DataFrame(rows)


def summarize_challenges(attempts: pd.DataFrame) -> Dict[str, Any]:
    n = len(attempts)
    passed = attempts[attempts["status"] == "passed"]
    failed = attempts[attempts["status"] == "failed"]
    decided = len(passed) + len(failed)
    fail_days = (failed["start"] + pd.to_timedelta(failed["days"], unit="D")).dt.normalize()
    return {
        "attempts": n,
        "pass_rate": len(passed) / n if n else 0.0,
        "fail_rate": len(failed) / n if n else 0.0,
        "undecided_rate": 1.0 - decided / n if n else 0.0,
        "pass_rate_of_decided": len(passed) / decided if decided else float("nan"),
        "fail_reasons": failed["reason"].value_counts().to_dict(),
        "median_days_to_pass": float(passed["days"].median()) if len(passed) else float("nan"),
        "p75_days_to_pass": float(np.percentile(passed["days"], 75)) if len(passed) else float("nan"),
        "median_days_to_fail": float(failed["days"].median()) if len(failed) else float("nan"),
        # Overlapping attempts share market events: count the distinct days that caused failures.
        "distinct_fail_days": int(fail_days.nunique()),
        "top_fail_days": {str(d.date()): int(c) for d, c in fail_days.value_counts().head(5).items()},
    }


__all__ = ["evaluate_challenge_starts", "summarize_challenges"]
