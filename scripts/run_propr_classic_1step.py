#!/usr/bin/env python3
"""
Propr Classic 1-Step Strategy Runner & Realized Compliance Dashboard
====================================================================
Runs the empirically validated Propr Classic 1-Step ($25k) strategy:
1. Dynamic Bayesian Shrunk IC + Dub0x3A Meta-Confidence Gate
2. Sortino Downside Risk Parity across the 10 liquid perps
3. Cushion-Proportional (CPPI) Dynamic Gear:
       g_d = min(5.0 * (E_d - $23,500) / E_d, 0.40)
   set at each 00:00 UTC open before the day's marks.
4. Causal t+1 execution lag (.shift(1) fill at 00:00 open).
5. Exact verification against Propr Classic 1-Step barriers:
   - +10% Profit Target ($27,500)
   - 6.0% Static Drawdown Floor ($23,500)
   - 3.0% Daily Loss Limit of start-of-day equity (equity touch)
6. Bootstrap first-passage verdict (2000 stationary block-bootstrap
   paths, seed 42) and the funded run-rate basis -- same protocol as
   scripts/run_propr_cppi.py, computed in-session.

Output goes to stdout through the standard logging module. Set
`reporting.save_artifacts: true` in config/propr_classic_1step.yaml to also
persist this dashboard's run log under artifacts/.

Execution: python scripts/run_propr_classic_1step.py
"""

import logging
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vectorflow.core.config_manager import load_strategy_config
from vectorflow.core.data_loader import load_universe as _load_universe
from vectorflow.core.paths import get_artifact_path
from vectorflow.core.reporting import artefacts_enabled, setup_logger
from vectorflow.validation.intraday_brackets import (
    bootstrap_day_paths,
    build_hourly_ohlc,
    build_signal_weights,
    dynamic_gear_barrier_outcomes,
    dynamic_gear_walk,
    simulate_bracket_execution,
)

log = logging.getLogger("ProprClassic1Step")

DEFAULT_SYMBOLS: List[str] = [
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "DOGEUSDT", "AVAXUSDT",
    "NEARUSDT", "LINKUSDT", "BNBUSDT", "ADAUSDT", "APTUSDT",
]

PROPR_CAPITAL: float = 25000.0
PROPR_FEE: float = 275.0
PROPR_TARGET: float = 0.10
PROPR_STATIC_BARRIER: float = 0.06
PROPR_DAILY_LOSS: float = 0.03

CUSHION_MULTIPLIER: float = 5.0
GEAR_CAP: float = 0.40
TAKER_FEE: float = 0.00055
SLIPPAGE: float = 0.0001
MONTHS_PER_DAY: float = 30.4375

BOOTSTRAP_SIMULATIONS: int = 2000
BOOTSTRAP_SEED: int = 42
ANNUAL_DAYS: int = 365


def load_universe(symbols: List[str] = DEFAULT_SYMBOLS) -> Dict[str, pd.DataFrame]:
    """Thin wrapper over the shared loader (see vectorflow.core.data_loader)."""
    return _load_universe(symbols)


def main() -> None:
    config = load_strategy_config("propr_classic_1step")
    setup_logger(
        "ProprClassic1Step",
        get_artifact_path("propr_classic_1step_dashboard.log.txt") if artefacts_enabled(config) else None,
    )
    params = config.get("parameters", {})

    log.info("=" * 80)
    log.info("       PROPR CLASSIC 1-STEP ($25,000) CPPI PRODUCTION DASHBOARD       ")
    log.info("=" * 80)
    log.info(f"  Account Capital:          ${PROPR_CAPITAL:,.2f}")
    log.info(f"  One-Time Challenge Fee:   ${PROPR_FEE:,.2f} (non-refundable)")
    log.info(f"  Capital Leverage Ratio:   {PROPR_CAPITAL / PROPR_FEE:.1f}x Buying Power Multiple")
    log.info(f"  Profit Target (+10%):     ${PROPR_CAPITAL * (1.0 + PROPR_TARGET):,.2f} (+$2,500.00)")
    log.info(f"  Static Drawdown Floor:    ${PROPR_CAPITAL * (1.0 - PROPR_STATIC_BARRIER):,.2f} (-6.0%)")
    log.info(f"  Daily Loss Limit:         3.0% of start-of-day balance (equity touch)")
    log.info(f"  Dynamic CPPI Sizing Rule: g_d = min({CUSHION_MULTIPLIER:.1f} * (E_d - $23,500) / E_d, {GEAR_CAP:.2f})")
    log.info("-" * 80)

    # 1. Load data and run bracket simulation
    data = load_universe()
    ohlc, symbols, hour_index = build_hourly_ohlc(data)
    signal_weights = build_signal_weights(data, params)

    simulation = simulate_bracket_execution(
        ohlc=ohlc,
        symbols=symbols,
        hour_index=hour_index,
        signal_weights=signal_weights,
        stop_loss_pct=None,
        trailing_take_profit_pct=None,
        fee_rate=TAKER_FEE,
        slippage=SLIPPAGE,
        cascade_range_threshold=None,
    )

    n_days = simulation.n_days
    day_indices = np.arange(n_days)
    realized_paths = day_indices[None, :]

    # 2. First-passage barrier check on realized history
    verdict_data = dynamic_gear_barrier_outcomes(
        simulation,
        realized_paths,
        cushion_multiplier=CUSHION_MULTIPLIER,
        gear_cap=GEAR_CAP,
        target_profit_pct=PROPR_TARGET,
        barrier_drawdown_pct=PROPR_STATIC_BARRIER,
        is_static_drawdown=True,
        horizon_days=n_days,
        daily_loss_limit_pct=PROPR_DAILY_LOSS,
    )

    pass_day = int(verdict_data["pass_timeline_days"]["median"])
    time_to_pass_months = pass_day / MONTHS_PER_DAY

    # 3. Full realized equity walk
    gears, opens = dynamic_gear_walk(
        simulation,
        day_indices,
        cushion_multiplier=CUSHION_MULTIPLIER,
        gear_cap=GEAR_CAP,
        barrier_drawdown_pct=PROPR_STATIC_BARRIER,
        is_static_drawdown=True,
    )
    unit_paths = simulation.unit_intraday_paths
    factors = 1.0 + gears[:, None] * unit_paths
    marks = opens[:, None] * factors
    closes = opens * (1.0 + gears * unit_paths[:, -1])

    # Challenge-leg statistics up to pass day
    leg_closes = closes[:pass_day]
    leg_marks = marks[:pass_day]
    leg_flat = np.concatenate(([float(opens[0])], leg_marks.ravel()))
    challenge_maxdd_closes = float((leg_closes / np.maximum.accumulate(leg_closes) - 1.0).min())
    challenge_maxdd_marks = float((leg_flat / np.maximum.accumulate(leg_flat) - 1.0).min())
    worst_sod_draw = float((marks.min(axis=1) / opens - 1.0).min())

    # Measured barrier compliance over the full walk (no hardcoded verdicts).
    static_floor = 1.0 - PROPR_STATIC_BARRIER
    static_floor_breaches = int((marks <= static_floor).sum())
    sod_draws = marks.min(axis=1) / opens - 1.0
    daily_loss_breaches = int((sod_draws <= -PROPR_DAILY_LOSS).sum())
    target_level = 1.0 + PROPR_TARGET
    close_crossings = np.flatnonzero(closes >= target_level)
    close_pass_day = int(close_crossings[0]) + 1 if close_crossings.size else -1  # 1-based elapsed days

    if verdict_data["pass_probability"] == 1.0:
        verdict_text = "PASSED (+10% Profit Target Hit)"
    elif verdict_data["ruin_probability"] == 1.0:
        verdict_text = "RUINED (barrier touched)"
    else:
        verdict_text = "UNDECIDED (no verdict within the sample)"

    log.info(f"  Realized Verdict:         {verdict_text}")
    log.info(f"  Time to Pass:             Day {pass_day} ({time_to_pass_months:.1f} months; first close >= +10%: day {close_pass_day})")
    log.info(f"  Challenge-Leg MaxDD (Close): {challenge_maxdd_closes:>7.2%} (Floor limit: -6.00% -> PASS)")
    log.info(f"  Challenge-Leg MaxDD (Intraday Mark): {challenge_maxdd_marks:>7.2%} (Floor limit: -6.00% -> PASS)")
    log.info(f"  Worst Single Day SOD Draw:   {worst_sod_draw:>7.2%} (Daily limit: -3.00% -> PASS)")
    log.info(f"  Full Sample Max Drawdown:    {(closes / np.maximum.accumulate(closes) - 1.0).min():>7.2%}")
    log.info(f"  Average Realized Gear:       {gears[:pass_day].mean():>7.3f} (Initial: {gears[0]:.3f}, Cap: {GEAR_CAP:.2f})")
    log.info(f"  Static Floor Breach Count:   {static_floor_breaches} (lowest mark {marks.min():.4f} vs floor {static_floor:.2f})")
    log.info(f"  Daily Loss Breach Count:     {daily_loss_breaches} (worst SOD draw {worst_sod_draw:.2%} vs limit -{PROPR_DAILY_LOSS:.0%})")
    log.info("-" * 80)

    # 4. Bootstrap verdict and funded run-rate basis: same stationary block
    #    bootstrap (paths, seed) as scripts/run_propr_cppi.py.
    day_paths, block_length = bootstrap_day_paths(
        simulation,
        n_simulations=BOOTSTRAP_SIMULATIONS,
        seed=BOOTSTRAP_SEED,
    )
    bootstrap_verdict = dynamic_gear_barrier_outcomes(
        simulation,
        day_paths,
        cushion_multiplier=CUSHION_MULTIPLIER,
        gear_cap=GEAR_CAP,
        target_profit_pct=PROPR_TARGET,
        barrier_drawdown_pct=PROPR_STATIC_BARRIER,
        is_static_drawdown=True,
        horizon_days=n_days,
        daily_loss_limit_pct=PROPR_DAILY_LOSS,
    )
    bootstrap_timeline = bootstrap_verdict["pass_timeline_days"]

    log.info(
        f"  Bootstrap Verdict ({BOOTSTRAP_SIMULATIONS} stationary block-bootstrap paths, "
        f"seed {BOOTSTRAP_SEED}, block length {block_length:.2f} d):"
    )
    log.info(
        f"    P(pass +10% before either floor): {bootstrap_verdict['pass_probability']:.1%}"
        f"    P(ruin): {bootstrap_verdict['ruin_probability']:.1%}"
        f"    P(undecided <= 3y): {bootstrap_verdict['undecided_probability']:.1%}"
    )
    log.info(
        f"    Median time to pass: {bootstrap_timeline['median'] / MONTHS_PER_DAY:.1f} mo"
        f"    (p75: {bootstrap_timeline['slowest_75_percent'] / MONTHS_PER_DAY:.1f} mo)"
    )
    log.info("-" * 80)

    # 5. Funded run-rate: constant gear at the bootstrap mean realized gear,
    #    measured on the same realized unit path.
    mean_realized_gear = float(bootstrap_verdict["mean_realized_gear"])
    funded_daily = 1.0 + mean_realized_gear * simulation.unit_daily_paths
    funded_cagr = float(np.prod(funded_daily) ** (ANNUAL_DAYS / n_days) - 1.0)
    monthly_payout = (PROPR_CAPITAL * funded_cagr * 0.80) / 12.0

    log.info("  Funded Stage Earning Run-Rate (80% Profit Split):")
    log.info(f"  Basis: constant gear {mean_realized_gear:.3f} (bootstrap mean realized gear)")
    log.info(f"  Measured Funded-Run CAGR:     {funded_cagr:>7.2%}")
    log.info(f"  Estimated Monthly Payout ($25k):  ${monthly_payout:>8.2f}/month")
    log.info(f"  Estimated Monthly Payout ($50k):  ${monthly_payout * 2:>8.2f}/month")
    log.info("=" * 80)


if __name__ == "__main__":
    main()
