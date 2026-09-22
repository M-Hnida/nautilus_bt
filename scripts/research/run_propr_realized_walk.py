#!/usr/bin/env python3
"""
Propr Classic 1-Step: Realized-History Walk of the CPPI Deployment Rule
=======================================================================
The bootstrap (scripts/run_propr_cppi.py) prices the cushion-proportional
gear across 2000 resampled paths. This script audits the SAME rule on the
ONE realized 1094-day history (2023-09-09 -> 2026-09-06) of the 10-asset
book, with no resampling:

* barrier first-passage verdict -- both Propr equity limits (6% static
  floor, 3% daily loss) as absorbing barriers on the hourly path, ties are
  breaches -- via dynamic_gear_barrier_outcomes on the chronological day
  sequence;
* full-history equity walk with the actual per-day gears
  (dynamic_gear_walk): final equity, close-based and mark-based MaxDD,
  worst start-of-day draw against the 3% daily-loss limit, first day the
  close crosses +10%, gear statistics, and the gear held on the worst
  realized unit day;
* the CONSTANT initial gear (0.30) on the same realized hourly path, to
  isolate exactly what the cushion-proportional ramp buys on identical
  marks.

Context: the daily-bar runner (scripts/run_prop_firm_strategy.py
--ruleset propr --config propr_classic_1step) models only the constant
initial gear 0.30 on DAILY bars and reports MaxDD -7.38% (FAIL vs the 6%
floor) -- that is a constant-gear artifact of the proxy, not the
deployment rule. This script is the hourly-path audit of the rule the
config's `cppi:` block actually specifies.

Output goes to stdout through the standard logging module. Set
`reporting.save_artifacts: true` in config/propr_classic_1step.yaml to also
persist the JSON stats and the full run log under artifacts/.

Run: python scripts/research/run_propr_realized_walk.py
"""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from vectorflow.core.config_manager import load_strategy_config
from vectorflow.core.data_loader import load_universe as _load_universe
from vectorflow.core.paths import get_artifact_path
from vectorflow.core.reporting import artefacts_enabled, setup_logger
from vectorflow.validation.intraday_brackets import (
    bootstrap_barrier_outcomes,
    build_hourly_ohlc,
    build_signal_weights,
    dynamic_gear_barrier_outcomes,
    dynamic_gear_walk,
    simulate_bracket_execution,
)

log = logging.getLogger("ProprRealizedWalk")

# =====================================================================
# Constants (identical to scripts/run_propr_cppi.py)
# =====================================================================
DEFAULT_SYMBOLS: List[str] = [
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "DOGEUSDT", "AVAXUSDT",
    "NEARUSDT", "LINKUSDT", "BNBUSDT", "ADAUSDT", "APTUSDT",
]

PROPR_CAPITAL: float = 25000.0
PROPR_TARGET: float = 0.10
PROPR_STATIC_BARRIER: float = 0.06
PROPR_DAILY_LOSS: float = 0.03

TAKER_FEE: float = 0.00055
SLIPPAGE: float = 0.0001

CUSHION_MULTIPLIER: float = 5.0   # config/propr_classic_1step.yaml cppi block
GEAR_CAP: float = 0.40
CONSTANT_COMPARISON: float = 0.30  # the CPPI INITIAL gear, held constant

WIDTH: int = 92
MONTHS_PER_DAY: float = 30.4375


def rule(char: str = "=") -> None:
    log.info(char * WIDTH)


def section(title: str) -> None:
    log.info("")
    rule()
    log.info(f"  {title}")
    rule()


def load_universe(symbols: List[str] = DEFAULT_SYMBOLS) -> Dict[str, pd.DataFrame]:
    """Thin wrapper over the shared loader (see vectorflow.core.data_loader)."""
    return _load_universe(symbols)


def months(days: float) -> float:
    return days / MONTHS_PER_DAY


def walk_stats(
    closes: np.ndarray,
    marks: np.ndarray,
    opens: np.ndarray,
) -> Dict[str, Any]:
    """Close/mark drawdowns, worst start-of-day draw, first +10% close."""
    close_peak = np.maximum.accumulate(closes)
    close_maxdd = float((closes / close_peak - 1.0).min())
    flat = np.concatenate(([float(opens[0])], marks.ravel()))
    flat_peak = np.maximum.accumulate(flat)
    mark_maxdd = float((flat / flat_peak - 1.0).min())
    worst_sod = float((marks.min(axis=1) / opens - 1.0).min())
    crossed = closes >= 1.0 + PROPR_TARGET
    first_target = int(np.argmax(crossed)) + 1 if crossed.any() else None
    return {
        "final_equity": float(closes[-1]),
        "max_drawdown_daily_closes": close_maxdd,
        "max_drawdown_hourly_marks": mark_maxdd,
        "worst_start_of_day_draw": worst_sod,
        "first_close_above_target_day": first_target,
        "first_close_above_target_months": None if first_target is None else months(first_target),
        "min_mark": float(flat.min()),
    }


def log_stats(label: str, stats: Dict[str, Any]) -> None:
    first = stats["first_close_above_target_day"]
    log.info(f"  {label}")
    log.info(f"    final equity:                 {stats['final_equity']:.4f}  "
             f"(${stats['final_equity'] * PROPR_CAPITAL:,.0f} on $25,000)")
    log.info(f"    MaxDD (daily closes):         {stats['max_drawdown_daily_closes']:.2%}")
    log.info(f"    MaxDD (hourly marks):         {stats['max_drawdown_hourly_marks']:.2%}")
    log.info(f"    worst start-of-day draw:      {stats['worst_start_of_day_draw']:.2%}"
             f"   (daily-loss limit -{PROPR_DAILY_LOSS:.0%})")
    if first is not None:
        log.info(f"    first close >= +10%:          day {first} ({months(first):.1f} mo)")
    else:
        log.info("    first close >= +10%:          never within the sample")
    log.info(f"    lowest hourly mark:           {stats['min_mark']:.4f}  "
             f"(static floor {1.0 - PROPR_STATIC_BARRIER:.2f})")


# =====================================================================
# Main
# =====================================================================
def main() -> None:
    started = time.time()
    config = load_strategy_config("propr_classic_1step")
    setup_logger(
        "ProprRealizedWalk",
        get_artifact_path("propr_classic_1step_realized_walk.log.txt") if artefacts_enabled(config) else None,
    )
    params = config.get("parameters", {})
    save_artifacts = artefacts_enabled(config)

    report: Dict[str, Any] = {
        "ruleset": "Propr Classic 1-Step (propr.xyz/rules v1.0.5)",
        "cushion_multiplier": CUSHION_MULTIPLIER,
        "gear_cap": GEAR_CAP,
        "constant_comparison_gear": CONSTANT_COMPARISON,
        "resampling": "none -- the single realized history",
    }

    section("0. SETUP -- the realized history, no resampling")
    data = load_universe()
    ohlc, symbols, hour_index = build_hourly_ohlc(data)
    signal_weights = build_signal_weights(data, params)
    simulation = simulate_bracket_execution(
        ohlc, symbols, hour_index, signal_weights,
        stop_loss_pct=None, trailing_take_profit_pct=None,
        fee_rate=TAKER_FEE, slippage=SLIPPAGE,
        cascade_range_threshold=None,
    )
    n_days = simulation.n_days
    unit_paths = simulation.unit_intraday_paths
    day_indices = np.arange(n_days)
    realized_paths = day_indices[None, :]
    worst_unit_day = float(unit_paths.min(axis=1).min())
    worst_unit_day_idx = int(np.argmin(unit_paths.min(axis=1)))
    worst_unit_day_date = str(simulation.day_index[worst_unit_day_idx].date())

    log.info(f"  symbols: {len(symbols)}   hourly bars: {len(hour_index):,}   days: {n_days:,}")
    log.info(f"  window: {simulation.day_index[0].date()} -> {simulation.day_index[-1].date()}")
    log.info(f"  worst realized unit day: {worst_unit_day:.2%} ({worst_unit_day_date})")
    log.info(f"  CPPI rule: g_d = min({CUSHION_MULTIPLIER:.0f} * (E_d - {1.0 - PROPR_STATIC_BARRIER:.2f}) / E_d, {GEAR_CAP:.2f})")

    # ------------------------------------------------------------------
    section("1. CPPI BARRIER FIRST-PASSAGE VERDICT (realized path)")
    cppi_verdict = dynamic_gear_barrier_outcomes(
        simulation, realized_paths,
        cushion_multiplier=CUSHION_MULTIPLIER, gear_cap=GEAR_CAP,
        target_profit_pct=PROPR_TARGET,
        barrier_drawdown_pct=PROPR_STATIC_BARRIER,
        is_static_drawdown=True,
        horizon_days=n_days,
        daily_loss_limit_pct=PROPR_DAILY_LOSS,
    )
    timeline = cppi_verdict["pass_timeline_days"]
    verdict = "PASS" if cppi_verdict["pass_probability"] >= 0.5 else (
        "RUIN (daily loss)" if cppi_verdict["ruin_by_daily_loss_probability"] >= 0.5
        else "RUIN (drawdown)" if cppi_verdict["ruin_probability"] >= 0.5
        else "UNDECIDED within the sample"
    )
    pass_day: Optional[int] = int(timeline["median"]) if cppi_verdict["pass_probability"] >= 0.5 else None
    log.info(f"  verdict on the realized path: {verdict}")
    if pass_day is not None:
        log.info(f"  barrier pass day:              {pass_day}  ({months(pass_day):.1f} mo)")
    report["cppi_barrier_verdict"] = cppi_verdict

    # ------------------------------------------------------------------
    section("2. FULL-HISTORY CPPI WALK (the actual per-day gears)")
    gears, opens = dynamic_gear_walk(
        simulation, day_indices,
        cushion_multiplier=CUSHION_MULTIPLIER, gear_cap=GEAR_CAP,
        barrier_drawdown_pct=PROPR_STATIC_BARRIER,
        is_static_drawdown=True,
    )
    factors = 1.0 + gears[:, None] * unit_paths
    marks = opens[:, None] * factors
    closes = opens * (1.0 + gears * unit_paths[:, -1])

    cppi_stats = walk_stats(closes, marks, opens)
    # Challenge-leg drawdown only: the account stops at the barrier verdict.
    if pass_day is not None:
        leg_closes = closes[:pass_day]
        leg_marks = marks[:pass_day]
        cppi_stats["challenge_leg_max_drawdown_closes"] = float(
            (leg_closes / np.maximum.accumulate(leg_closes) - 1.0).min()
        )
        leg_flat = np.concatenate(([float(opens[0])], leg_marks.ravel()))
        cppi_stats["challenge_leg_max_drawdown_marks"] = float(
            (leg_flat / np.maximum.accumulate(leg_flat) - 1.0).min()
        )
    log_stats("CPPI m=5 cap=0.40, realized 1094-day walk", cppi_stats)
    if "challenge_leg_max_drawdown_closes" in cppi_stats:
        log.info(f"    challenge-leg MaxDD (closes): {cppi_stats['challenge_leg_max_drawdown_closes']:.2%}"
                 f"   (up to the pass day {pass_day})")
        log.info(f"    challenge-leg MaxDD (marks):  {cppi_stats['challenge_leg_max_drawdown_marks']:.2%}")

    at_cap = int((gears >= GEAR_CAP - 1e-12).sum())
    log.info("")
    log.info(f"    gear: initial {gears[0]:.3f}  mean {gears.mean():.3f}  "
             f"min {gears.min():.3f}  max {gears.max():.3f}  "
             f"days at cap {at_cap}/{n_days}")
    log.info(f"    gear on the worst unit day ({worst_unit_day_date}): "
             f"{gears[worst_unit_day_idx]:.3f}  ->  realized day "
             f"{float(factors[worst_unit_day_idx].min()) - 1.0:.2%}")
    report["cppi_walk"] = {
        **cppi_stats,
        "gear_initial": float(gears[0]),
        "gear_mean": float(gears.mean()),
        "gear_min": float(gears.min()),
        "gear_max": float(gears.max()),
        "days_at_cap": at_cap,
        "gear_on_worst_unit_day": float(gears[worst_unit_day_idx]),
    }

    # ------------------------------------------------------------------
    section("3. CONSTANT INITIAL GEAR 0.30 ON THE SAME REALIZED PATH")
    constant_verdict = bootstrap_barrier_outcomes(
        simulation, realized_paths, CONSTANT_COMPARISON,
        target_profit_pct=PROPR_TARGET,
        barrier_drawdown_pct=PROPR_STATIC_BARRIER,
        is_static_drawdown=True,
        horizon_days=n_days,
        measure="intraday",
        daily_loss_limit_pct=PROPR_DAILY_LOSS,
    )
    c_timeline = constant_verdict["pass_timeline_days"]
    c_verdict = "PASS" if constant_verdict["pass_probability"] >= 0.5 else (
        "RUIN (daily loss)" if constant_verdict["ruin_by_daily_loss_probability"] >= 0.5
        else "RUIN (drawdown)" if constant_verdict["ruin_probability"] >= 0.5
        else "UNDECIDED within the sample"
    )
    log.info(f"  verdict on the realized path: {c_verdict}")
    if constant_verdict["pass_probability"] >= 0.5:
        c_day = int(c_timeline["median"])
        log.info(f"  barrier pass day:              {c_day}  ({months(c_day):.1f} mo)")

    c_equity = 1.0
    c_closes = np.empty(n_days)
    c_marks = np.empty((n_days, unit_paths.shape[1]))
    c_opens = np.empty(n_days)
    for d in range(n_days):
        day_factors = 1.0 + CONSTANT_COMPARISON * unit_paths[d]
        c_opens[d] = c_equity
        c_marks[d] = c_equity * day_factors
        c_equity *= float(day_factors[-1])
        c_closes[d] = c_equity
    constant_stats = walk_stats(c_closes, c_marks, c_opens)
    log_stats(f"constant g={CONSTANT_COMPARISON:.2f}, same marks", constant_stats)
    report["constant_gear"] = {
        "barrier": constant_verdict,
        **constant_stats,
    }

    # ------------------------------------------------------------------
    section("4. ARTEFACTS")
    if save_artifacts:
        payload_path = get_artifact_path("propr_classic_1step_realized_walk.json")
        payload_path.write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
        log.info(f"  wrote {payload_path}")
    else:
        log.info("  reporting.save_artifacts is false -- JSON stats not persisted")
    log.info("")
    log.info(f"  total runtime {time.time() - started:.1f}s")
    rule()


if __name__ == "__main__":
    main()
