#!/usr/bin/env python3
"""
Prop Firm Composite Model-Selection Score (Q_prop)
=================================================
Quantitative model selection specifically engineered for prop firm evaluation
challenges (e.g., Propr Classic 1-Step, FTMO, Apex, HyroTrader).

Unlike general hedge fund scoring, prop firm challenges are path-dependent
double-barrier knock-out options:
1. Target Barrier: Equity must reach +target_profit (e.g. +10%) to pass.
2. Knock-Out Barrier 1 (Static): Equity must never drop by >= dd_max (e.g. -6.0%).
3. Knock-Out Barrier 2 (Daily): Intraday/daily loss from 00:00 UTC must never breach daily_max (e.g. -3.0%).
4. Consistency Rule: No single day should account for >= 50% of total target profit.

The Prop Score formula:
    Q_prop = PassProb^0.30 * Headroom_DD^0.25 * Headroom_Daily^0.20 * Speed^0.15 * Consistency^0.10

Components:
-----------
- PassProb: Probability of reaching profit target before any barrier breach (via block bootstrap).
- Headroom_DD: 1.0 - (|MaxDD| / DD_max). Headroom to the static liquidation floor.
- Headroom_Daily: 1.0 - (|WorstDay| / Daily_max). Headroom to the daily loss circuit breaker.
- Speed: min(1.0, benchmark_days / median_days_to_pass). Velocity of capital scaling.
- Consistency: 1.0 - (max_daily_gain / target_profit). Guard against single-day lottery spikes.

Hard constraints:
-----------------
|MaxDD| < DD_max AND |WorstDay| < Daily_max AND PassProb >= Min_PassProb AND Consistency >= 0.50
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence
import numpy as np
import pandas as pd

EPSILON: float = 1e-6

DEFAULT_TARGET_PROFIT: float = 0.10     # +10% target to pass
DEFAULT_DD_MAX: float = 0.06            # -6.0% static drawdown floor
DEFAULT_DAILY_MAX: float = 0.03         # -3.0% daily loss limit
DEFAULT_MIN_PASS_PROB: float = 0.50     # Minimum 50% bootstrap pass rate
DEFAULT_BENCHMARK_DAYS: int = 60        # Benchmark passing horizon in days

PROP_EXPONENTS: Dict[str, float] = {
    "pass_prob": 0.30,
    "dd_headroom": 0.25,
    "daily_headroom": 0.20,
    "speed": 0.15,
    "consistency": 0.10,
}

PROP_COMPONENT_KEYS: Sequence[str] = tuple(PROP_EXPONENTS.keys())


def _coerce_prop_candidate(candidate: Dict[str, Any]) -> Dict[str, float]:
    """Narrow candidate dict to required prop firm evaluation metrics."""
    required = ["pass_prob", "max_dd", "worst_day", "median_days", "max_daily_gain"]
    missing = [k for k in required if k not in candidate]
    if missing:
        raise ValueError(f"Candidate missing prop metrics: {missing}")
    
    return {
        "pass_prob": float(candidate["pass_prob"]),
        "max_dd": abs(float(candidate["max_dd"])),
        "worst_day": abs(float(candidate["worst_day"])),
        "median_days": float(candidate["median_days"]),
        "max_daily_gain": float(candidate["max_daily_gain"]),
    }


def _check_prop_constraints(
    metrics: Dict[str, float],
    target_profit: float,
    dd_max: float,
    daily_max: float,
    min_pass_prob: float,
) -> List[str]:
    """Return names of failed prop firm constraints."""
    failed: List[str] = []
    if metrics["max_dd"] >= dd_max:
        failed.append("static_drawdown_breached")
    if metrics["worst_day"] >= daily_max:
        failed.append("daily_loss_limit_breached")
    if metrics["pass_prob"] < min_pass_prob:
        failed.append("insufficient_pass_probability")
    if metrics["max_daily_gain"] >= (0.50 * target_profit):
        failed.append("consistency_rule_violated")
    return failed


def compute_prop_score(
    candidates: Sequence[Dict[str, Any]],
    target_profit: float = DEFAULT_TARGET_PROFIT,
    dd_max: float = DEFAULT_DD_MAX,
    daily_max: float = DEFAULT_DAILY_MAX,
    min_pass_prob: float = DEFAULT_MIN_PASS_PROB,
    benchmark_days: int = DEFAULT_BENCHMARK_DAYS,
) -> List[Dict[str, Any]]:
    """
    Rank candidate strategies by Q_prop score, highest first.

    Each candidate dict carries:
    - key: str
    - pass_prob: float [0, 1]
    - max_dd: float (absolute max drawdown fraction, e.g. 0.042)
    - worst_day: float (absolute worst daily loss fraction, e.g. 0.015)
    - median_days: float (median days to reach target_profit in passing paths)
    - max_daily_gain: float (highest single day gain fraction, e.g. 0.02)
    """
    if not candidates:
        return []

    keys = [c.get("key", f"candidate_{i}") for i, c in enumerate(candidates)]
    raw_candidates = [_coerce_prop_candidate(c) for c in candidates]

    scored_entries: List[Dict[str, Any]] = []

    for idx, c in enumerate(raw_candidates):
        # 1. Headroom calculations
        dd_headroom = max(EPSILON, 1.0 - (c["max_dd"] / dd_max)) if c["max_dd"] < dd_max else EPSILON
        daily_headroom = max(EPSILON, 1.0 - (c["worst_day"] / daily_max)) if c["worst_day"] < daily_max else EPSILON

        # 2. Pass probability
        pass_prob = max(EPSILON, min(1.0, c["pass_prob"]))

        # 3. Speed factor
        if c["median_days"] > 0:
            speed = max(EPSILON, min(1.0, float(benchmark_days) / float(c["median_days"])))
        else:
            speed = EPSILON

        # 4. Consistency factor (penalizes single-day lottery spikes)
        consistency = max(EPSILON, 1.0 - (c["max_daily_gain"] / target_profit))

        # Cobb-Douglas geometric product
        q_prop = (
            (pass_prob ** PROP_EXPONENTS["pass_prob"])
            * (dd_headroom ** PROP_EXPONENTS["dd_headroom"])
            * (daily_headroom ** PROP_EXPONENTS["daily_headroom"])
            * (speed ** PROP_EXPONENTS["speed"])
            * (consistency ** PROP_EXPONENTS["consistency"])
        )

        failed = _check_prop_constraints(c, target_profit, dd_max, daily_max, min_pass_prob)

        scored_entries.append({
            "key": keys[idx],
            "q_prop": float(q_prop) if not failed else float(q_prop * 0.01),  # severe penalty on failure
            "passed": len(failed) == 0,
            "failed_constraints": failed,
            "components": {
                "pass_prob": c["pass_prob"],
                "dd_headroom": float(dd_headroom),
                "daily_headroom": float(daily_headroom),
                "speed": float(speed),
                "consistency": float(consistency),
            },
            "raw_metrics": {
                "max_dd": c["max_dd"],
                "worst_day": c["worst_day"],
                "median_days": c["median_days"],
                "max_daily_gain": c["max_daily_gain"],
            }
        })

    scored_entries.sort(key=lambda x: (x["passed"], x["q_prop"]), reverse=True)
    return scored_entries


def evaluate_daily_returns_for_prop(
    daily_returns: pd.Series,
    target_profit: float = DEFAULT_TARGET_PROFIT,
    dd_max: float = DEFAULT_DD_MAX,
    daily_max: float = DEFAULT_DAILY_MAX,
    n_simulations: int = 500,
    horizon_days: int = 180,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Run Politis & Romano stationary block bootstrap to compute empirical prop metrics.
    """
    clean_r = daily_returns.dropna().to_numpy()
    n_days = len(clean_r)
    if n_days < 30:
        raise ValueError(f"Insufficient history: {n_days} days available, 30 required.")

    # Historical metrics
    cum = np.cumprod(1.0 + clean_r)
    peaks = np.maximum.accumulate(cum)
    drawdowns = (cum - peaks) / peaks
    max_dd = abs(float(np.min(drawdowns)))
    worst_day = abs(float(np.min(clean_r)))
    max_daily_gain = float(np.max(clean_r))

    # Stationary block bootstrap for pass probability and median days
    rng = np.random.default_rng(seed)
    mean_block_length = max(5.0, min(float(n_days) / 10.0, 20.0))
    p_geom = 1.0 / mean_block_length

    passed_count = 0
    days_to_pass_list: List[int] = []

    for _ in range(n_simulations):
        # Generate block bootstrap path
        path_rets = np.empty(horizon_days, dtype=np.float64)
        current_idx = rng.integers(0, n_days)
        for t in range(horizon_days):
            if rng.random() < p_geom:
                current_idx = rng.integers(0, n_days)
            path_rets[t] = clean_r[current_idx]
            current_idx = (current_idx + 1) % n_days

        # Trace equity path under static drawdown and daily loss limit
        equity = 1.0
        passed = False
        breached = False

        for step, r in enumerate(path_rets, 1):
            if abs(r) >= daily_max and r < 0:
                breached = True
                break
            equity *= (1.0 + r)
            if (equity - 1.0) <= -dd_max:
                breached = True
                break
            if (equity - 1.0) >= target_profit:
                passed = True
                days_to_pass_list.append(step)
                break

        if passed and not breached:
            passed_count += 1

    pass_prob = passed_count / max(n_simulations, 1)
    median_days = float(np.median(days_to_pass_list)) if days_to_pass_list else float(horizon_days * 2)

    return {
        "pass_prob": pass_prob,
        "max_dd": max_dd,
        "worst_day": worst_day,
        "median_days": median_days,
        "max_daily_gain": max_daily_gain,
    }
