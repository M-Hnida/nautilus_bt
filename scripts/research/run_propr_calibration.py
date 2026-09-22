#!/usr/bin/env python3
"""
Propr Classic 1-Step ($25k) Survival Calibration
================================================
Calibrates the production Daily Multi-Factor Perpetual Dispersion book (the
`prop_firm_multi_factor` signal pipeline) against the EXACT Propr Classic
1-Step rule set (https://www.propr.xyz/rules, v1.0.5):

* Account:            $25,000, one-time non-refundable fee $275.
* Profit target:      +10% of starting balance, on EQUITY (floating P&L
                      counts), automatic pass the moment equity touches it.
* Max drawdown:       6% STATIC floor at $23,500 -- set once at account
                      creation, never trails, breach on touch.
* Max daily loss:     3% of the start-of-day BALANCE, recalculated every
                      00:00 UTC, breached the moment EQUITY touches the
                      floor (open P&L included).
* No time limit, no minimum trading days, no consistency rule, bots allowed.
* Venue: Hyperliquid perpetuals (BTC/ETH/SOL 10x leverage cap, other crypto
  2x); standard Hyperliquid fees and funding count against equity.

Method
------
1. The production daily signal pipeline is rebuilt verbatim at *unit* gross
   scale and walked on the hourly bars with the causal t+1 lag (signal from
   day D-1 close -> rebalance at day D 00:00 open), 5 bp of friction per
   traded notional. Architecture A0 (no intraday brackets): the bracket sweep
   in `scripts/research/run_survival_calibration.py` already showed no bracket
   configuration buys a higher survival exposure, so no bracket protection
   is claimed here.
2. The equity path is exactly linear in the gross exposure scale g, so every
   gear is a closed-form rebuild of one simulation.
3. Both Propr equity limits are modeled as absorbing barriers on the
   stationary block bootstrap (Politis & Romano 1994, Politis & White 2004
   block length) paths: the static 6% floor AND the 3% daily-loss floor
   (`daily_loss_limit_pct`, measured on the hourly path against the 00:00
   open baseline -- the book is rebalanced at that open, so marked equity
   equals the balance there).
4. The frontier of P(pass) / P(ruin) / pass timeline is swept over g, the
   pass-maximizing gear is refined on a fine grid, and two stresses are run
   at that gear: a half-edge drift shock (50% of the realized mean daily
   return removed, volatility untouched) and a 2x friction shock (10 bp per
   traded notional).

Venue / cost caveats (documented, not hidden)
---------------------------------------------
* The calibration universe is the 10-asset Binance USDT-perp sample
  (2023-09-09 -> 2026-09-06, 1094 days). The Hyperliquid files on disk cover
  at most ~7 months, far too short to calibrate. Perps are cross-venue
  arbitraged, so Binance hourly OHLC is used as the price-path proxy.
* Funding cash flows are excluded from the hourly path. The measured funding
  tilt of this strategy was +1.27% of capital over 3 years (positive), so
  excluding it is the conservative side.
* 5 bp per traded notional (4 bp taker + 1 bp slippage) is charged on every
  rebalance -- conservative against Hyperliquid's base-tier 4.5 bp taker
  with 1.5 bp post-only maker fills available.
* The bootstrap horizon is capped at the 1094-day sample, so P(pass) below
  is "pass within ~3 years". Propr has no time limit; undecided paths are
  neither passes nor failures, and their accounts keep trading.

Run: python scripts/research/run_propr_calibration.py
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from vectorflow.core.config_manager import load_strategy_config
from vectorflow.core.data_loader import load_universe as _load_universe
from vectorflow.core.paths import get_plot_path
from vectorflow.validation.intraday_brackets import (
    ANNUAL_DAYS,
    analytic_days_to_target,
    bootstrap_barrier_outcomes,
    bootstrap_day_paths,
    build_hourly_ohlc,
    build_signal_weights,
    daily_loss_gate_report,
    maxdd_distribution,
    performance_at,
    simulate_bracket_execution,
    solve_survival_exposure,
)

# =====================================================================
# Constants
# =====================================================================
DEFAULT_SYMBOLS: List[str] = [
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "DOGEUSDT", "AVAXUSDT",
    "NEARUSDT", "LINKUSDT", "BNBUSDT", "ADAUSDT", "APTUSDT",
]

# Propr Classic 1-Step, $25,000 account (rules v1.0.5, 2026-07-27)
PROPR_CAPITAL: float = 25000.0
PROPR_FEE: float = 275.0
PROPR_TARGET: float = 0.10          # +10% on equity -> $27,500
PROPR_STATIC_BARRIER: float = 0.06  # static floor at $23,500, never moves
PROPR_DAILY_LOSS: float = 0.03      # 3% of start-of-day balance, equity touch
PROPR_PROFIT_SPLIT: float = 0.80

BOOTSTRAP_SIMULATIONS: int = 2000
BOOTSTRAP_SEED: int = 42
TAKER_FEE: float = 0.00055
SLIPPAGE: float = 0.0001
STRESS_FEE: float = 0.0008          # friction shock: 2x taker fee
STRESS_SLIPPAGE: float = 0.0002     # friction shock: 2x slippage
EDGE_STRESS_FACTOR: float = 0.50    # drift shock: keep 50% of the realized edge

EXPOSURE_GRID: np.ndarray = np.array(
    [0.05, 0.08, 0.10, 0.115, 0.123, 0.14, 0.16, 0.18, 0.20, 0.24, 0.28, 0.32, 0.36, 0.40, 0.45]
)
FINE_GRID_STEP: float = 0.005
FINE_GRID_RADIUS: float = 0.05

WIDTH: int = 92
MONTHS_PER_DAY: float = 30.4375


def rule(char: str = "=") -> None:
    print(char * WIDTH)


def section(title: str) -> None:
    print()
    rule()
    print(f"  {title}")
    rule()


# =====================================================================
# Data
# =====================================================================
def load_universe(symbols: List[str] = DEFAULT_SYMBOLS) -> Dict[str, pd.DataFrame]:
    """Thin wrapper over the shared loader (see vectorflow.core.data_loader)."""
    return _load_universe(symbols)


# =====================================================================
# Frontier machinery
# =====================================================================
def propr_barrier_outcomes(simulation: Any, day_paths: np.ndarray, gross: float) -> Dict[str, Any]:
    """Propr Classic 1-Step knock-out statistics: both equity limits active."""
    return bootstrap_barrier_outcomes(
        simulation, day_paths, gross,
        target_profit_pct=PROPR_TARGET,
        barrier_drawdown_pct=PROPR_STATIC_BARRIER,
        is_static_drawdown=True,
        horizon_days=simulation.n_days,
        measure="intraday",
        daily_loss_limit_pct=PROPR_DAILY_LOSS,
    )


def frontier_row(simulation: Any, day_paths: np.ndarray, gross: float) -> Dict[str, Any]:
    """One row of the Propr frontier: barrier MC + performance + realized gates."""
    outcome = propr_barrier_outcomes(simulation, day_paths, gross)
    performance = performance_at(simulation, gross, PROPR_CAPITAL)
    drawdowns = maxdd_distribution(simulation, day_paths, gross, measure="intraday")
    gate = daily_loss_gate_report(simulation, gross, PROPR_DAILY_LOSS)
    timeline = outcome["pass_timeline_days"]
    return {
        "gross_exposure_scale": float(gross),
        "annualized_return": performance["annualized_return"],
        "sharpe_ratio": performance["sharpe_ratio"],
        "max_drawdown_intraday": performance["max_drawdown_intraday"],
        "worst_intraday_day": performance["worst_intraday_day"],
        "realized_daily_loss_breach_days": gate["n_breach_days"],
        "var_99_max_dd_peak_based": float(np.percentile(-drawdowns, 99.0)),
        "prob_peak_maxdd_ge_barrier": float(np.mean(-drawdowns >= PROPR_STATIC_BARRIER)),
        "pass_probability": outcome["pass_probability"],
        "ruin_probability": outcome["ruin_probability"],
        "ruin_by_daily_loss_probability": outcome["ruin_by_daily_loss_probability"],
        "ruin_by_max_drawdown_probability": outcome["ruin_by_max_drawdown_probability"],
        "undecided_probability": outcome["undecided_probability"],
        "pass_days_median": timeline["median"],
        "pass_days_p25": timeline["fastest_25_percent"],
        "pass_days_p75": timeline["slowest_75_percent"],
    }


def print_frontier(rows: List[Dict[str, Any]], n_days: int) -> None:
    print(
        f"  {'g':>6}{'CAGR':>8}{'Sharpe':>8}{'MaxDD':>8}{'wrstDay':>9}"
        f"{'P(pass)':>9}{'P(ruin)':>9}{'ruinDL':>8}{'ruinDD':>8}{'undec':>7}"
        f"{'med mo':>8}{'p75 mo':>8}"
    )
    print("  " + "-" * (WIDTH - 4))
    for row in rows:
        print(
            f"  {row['gross_exposure_scale']:>6.3f}"
            f"{row['annualized_return']:>8.2%}"
            f"{row['sharpe_ratio']:>8.3f}"
            f"{row['max_drawdown_intraday']:>8.2%}"
            f"{row['worst_intraday_day']:>9.2%}"
            f"{row['pass_probability']:>9.1%}"
            f"{row['ruin_probability']:>9.1%}"
            f"{row['ruin_by_daily_loss_probability']:>8.1%}"
            f"{row['ruin_by_max_drawdown_probability']:>8.1%}"
            f"{row['undecided_probability']:>7.1%}"
            f"{row['pass_days_median'] / MONTHS_PER_DAY:>8.1f}"
            f"{row['pass_days_p75'] / MONTHS_PER_DAY:>8.1f}"
        )
    print()
    print(f"  All figures on the ${PROPR_CAPITAL:,.0f} account, {BOOTSTRAP_SIMULATIONS} block-bootstrap")
    print(f"  paths, horizon = the full {n_days}-day sample (~3y). 'ruinDL' = ruin via the")
    print("  3% daily-loss floor, 'ruinDD' = ruin via the 6% static floor, 'undec' = no verdict")
    print("  within the horizon (NOT a failure -- Propr has no time limit).")


# =====================================================================
# Main
# =====================================================================
def main() -> None:
    started = time.time()
    report: Dict[str, Any] = {
        "ruleset": "Propr Classic 1-Step (propr.xyz/rules v1.0.5)",
        "capital": PROPR_CAPITAL,
        "fee": PROPR_FEE,
        "target_profit_pct": PROPR_TARGET,
        "static_drawdown_barrier": PROPR_STATIC_BARRIER,
        "daily_loss_limit": PROPR_DAILY_LOSS,
        "profit_split": PROPR_PROFIT_SPLIT,
        "bootstrap_simulations": BOOTSTRAP_SIMULATIONS,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "cost_rate": TAKER_FEE + SLIPPAGE,
    }

    # ------------------------------------------------------------------
    section("0. RULE MAPPING -- WHAT IS ACTUALLY SIMULATED")
    print("  Propr rule                          Model element")
    print("  " + "-" * (WIDTH - 4))
    print("  +10% target on equity (touch)       first hour equity >= 1.10 on the hourly path")
    print("  6% static floor $23,500 (touch)     absorbing barrier equity <= 0.94, hourly path")
    print("  3% daily loss from SOD balance       absorbing barrier min_t(1 + g*u[d,t]) <= 0.97")
    print("                                       (00:00 open baseline; the book rebalances there,")
    print("                                       so marked equity = balance at that instant)")
    print("  breach = permanent, no resets       absorbing: path stops at first touch")
    print("  no time limit / min days            horizon capped at the 1094-day bootstrap sample;")
    print("                                       'undecided' paths keep trading, not failures")
    print("  Hyperliquid fees + funding          5 bp per traded notional, every rebalance;")
    print("                                       funding EXCLUDED (measured tilt +1.27%/3y, positive)")
    print("  venue                               Binance USDT-perp hourly OHLC as price proxy;")
    print("                                       on-disk Hyperliquid files cover <= 7 months")
    print("  execution                           signal D-1 close -> rebalance D 00:00 open (causal)")

    # ------------------------------------------------------------------
    section("1. UNIVERSE, SIGNALS, HOURLY PATH AND BOOTSTRAP")
    data = load_universe()
    ohlc, symbols, hour_index = build_hourly_ohlc(data)
    params = load_strategy_config("prop_firm_multi_factor").get("parameters", {})
    signal_weights = build_signal_weights(data, params)

    simulation = simulate_bracket_execution(
        ohlc, symbols, hour_index, signal_weights,
        stop_loss_pct=None, trailing_take_profit_pct=None,
        fee_rate=TAKER_FEE, slippage=SLIPPAGE,
        cascade_range_threshold=None,
    )
    n_days = simulation.n_days
    day_paths, block_length = bootstrap_day_paths(
        simulation, n_simulations=BOOTSTRAP_SIMULATIONS, seed=BOOTSTRAP_SEED,
    )
    mean_unit_daily = float(np.mean(simulation.unit_daily_paths))

    print(f"  symbols:            {len(symbols)}")
    print(f"  hourly bars:        {len(hour_index):,}  ({hour_index[0]} -> {hour_index[-1]})")
    print(f"  trading days:       {n_days:,}  ({n_days / ANNUAL_DAYS:.2f} years)")
    print(f"  signal weights:     mean gross |w| at unit scale "
          f"{signal_weights.abs().sum(axis=1).mean():.3f}")
    print(f"  mean daily return at g=1: {mean_unit_daily:.5%}  (CAGR at g: "
          f"{((1.0 + 0.115 * mean_unit_daily) ** ANNUAL_DAYS - 1.0):.2%} at g=0.115)")
    print(f"  stationary block bootstrap: {BOOTSTRAP_SIMULATIONS} paths, "
          f"Politis-White block length {block_length:.2f} days")

    # ------------------------------------------------------------------
    section("2. THE 3% DAILY-LOSS FLOOR -- DETERMINISTIC HAZARD")
    unit_day_min = simulation.unit_intraday_paths.min(axis=1)
    worst_order = np.argsort(unit_day_min)
    print("  The block bootstrap resamples REALIZED days, so it cannot synthesize a")
    print("  single day worse than the realized worst. The daily-loss breach test is")
    print("  therefore deterministic per day: day j breaches iff g * min_t u[j,t] <= -3%.")
    print()
    print("  worst realized unit-scale intraday days (draw from the 00:00 open):")
    print(f"    {'date':<24}{'unit draw':>12}{'g that touches -3%':>22}")
    print("    " + "-" * 58)
    for idx in worst_order[:5]:
        print(f"    {str(simulation.day_index[idx].date()):<24}"
              f"{unit_day_min[idx]:>12.2%}"
              f"{PROPR_DAILY_LOSS / abs(unit_day_min[idx]):>22.4f}")
    g_zero_daily = PROPR_DAILY_LOSS / abs(unit_day_min.min())
    print()
    print("  Largest g with ZERO possible daily-loss breach in any bootstrap path:")
    print(f"      g <= {g_zero_daily:.4f}")
    report["daily_loss_deterministic_bound"] = {
        "worst_unit_intraday_day": float(unit_day_min.min()),
        "worst_unit_intraday_day_date": str(simulation.day_index[int(worst_order[0])].date()),
        "gross_exposure_with_zero_daily_breach": float(g_zero_daily),
        "top5_unit_days": [
            {
                "date": str(simulation.day_index[int(idx)].date()),
                "unit_intraday_draw": float(unit_day_min[idx]),
                "g_touching_3pct": float(PROPR_DAILY_LOSS / abs(unit_day_min[idx])),
            }
            for idx in worst_order[:5]
        ],
    }

    # ------------------------------------------------------------------
    section("3. PROPR FRONTIER -- P(pass +10% before touching either floor)")
    rows = [frontier_row(simulation, day_paths, float(g)) for g in EXPOSURE_GRID]
    print_frontier(rows, n_days)
    report["frontier"] = rows

    production_row = next(r for r in rows if abs(r["gross_exposure_scale"] - 0.115) < 1e-9)

    # ------------------------------------------------------------------
    section("4. PASS-MAXIMIZING GEAR (FINE GRID) AND STRESSES")
    coarse_best = float(EXPOSURE_GRID[int(np.argmax([r["pass_probability"] for r in rows]))])
    fine_lo = max(FINE_GRID_STEP, coarse_best - FINE_GRID_RADIUS)
    fine_hi = min(0.60, coarse_best + FINE_GRID_RADIUS)
    fine_grid = np.round(np.arange(fine_lo, fine_hi + 1e-9, FINE_GRID_STEP), 4)
    fine_rows = [frontier_row(simulation, day_paths, float(g)) for g in fine_grid]
    g_opt = float(fine_grid[int(np.argmax([r["pass_probability"] for r in fine_rows]))])
    g_opt_row = next(r for r in fine_rows if r["gross_exposure_scale"] == g_opt)
    print(f"  Coarse-grid argmax g = {coarse_best:.3f}; refined on the "
          f"[{fine_lo:.3f}, {fine_hi:.3f}] grid at {FINE_GRID_STEP} steps:")
    print()
    print_frontier(fine_rows, n_days)
    print()
    print(f"  g_opt = {g_opt:.4f}:  P(pass) {g_opt_row['pass_probability']:.1%}   "
          f"P(ruin) {g_opt_row['ruin_probability']:.1%}   "
          f"(daily {g_opt_row['ruin_by_daily_loss_probability']:.1%} / static "
          f"{g_opt_row['ruin_by_max_drawdown_probability']:.1%})   "
          f"median {g_opt_row['pass_days_median']:.0f} d "
          f"({g_opt_row['pass_days_median'] / MONTHS_PER_DAY:.1f} mo)")
    report["optimal_gear"] = {
        "coarse_argmax": coarse_best,
        "gross_exposure_scale": g_opt,
        **g_opt_row,
    }

    g_95 = next((r["gross_exposure_scale"] for r in fine_rows if r["pass_probability"] >= 0.95), None)
    g_90 = next((r["gross_exposure_scale"] for r in fine_rows if r["pass_probability"] >= 0.90), None)
    print()
    if g_95 is not None:
        r95 = next(r for r in fine_rows if r["gross_exposure_scale"] == g_95)
        print(f"  Smallest fine-grid gear with P(pass) >= 95%: g = {g_95:.3f} "
              f"(P(ruin) {r95['ruin_probability']:.1%}, median "
              f"{r95['pass_days_median'] / MONTHS_PER_DAY:.1f} mo)")
    else:
        print("  No fine-grid gear reaches P(pass) >= 95% within the 3y horizon.")
    if g_90 is not None:
        r90 = next(r for r in fine_rows if r["gross_exposure_scale"] == g_90)
        print(f"  Smallest fine-grid gear with P(pass) >= 90%: g = {g_90:.3f} "
              f"(P(ruin) {r90['ruin_probability']:.1%}, median "
              f"{r90['pass_days_median'] / MONTHS_PER_DAY:.1f} mo)")
    report["gear_at_pass_probability"] = {"p95": g_95, "p90": g_90}

    # Half-edge drift stress: remove EDGE_STRESS_FACTOR of the realized mean
    # daily return from every hourly mark; volatility and clustering intact.
    degraded = replace(
        simulation,
        unit_intraday_paths=simulation.unit_intraday_paths
        - EDGE_STRESS_FACTOR * mean_unit_daily,
    )
    # 2x friction stress: re-simulate the book at doubled cost rate.
    stressed = simulate_bracket_execution(
        ohlc, symbols, hour_index, signal_weights,
        stop_loss_pct=None, trailing_take_profit_pct=None,
        fee_rate=STRESS_FEE, slippage=STRESS_SLIPPAGE,
        cascade_range_threshold=None,
    )

    # Peak-based survival reference (conservative for a static floor: it
    # measures drawdown from the running peak, not from the starting balance).
    survival = solve_survival_exposure(
        simulation, var_limit=PROPR_STATIC_BARRIER,
        day_paths=day_paths, measure="intraday", tolerance=1e-5,
    )
    survival_g = float(survival["gross_exposure_scale"])
    survival_row = frontier_row(simulation, day_paths, survival_g)
    print()
    print(f"  Reference -- peak-based VaR99(MaxDD) < {PROPR_STATIC_BARRIER:.0%} criterion "
          f"(the HyroTrader-style yardstick;")
    print("  conservative here because the Propr floor is static, not trailing):")
    print(f"    g* = {survival_g:.5f}   VaR99 = {survival['var_99_max_dd']:.4%}   "
          f"[{survival['reason']}]")
    print(f"    at that g: P(pass) {survival_row['pass_probability']:.1%}   "
          f"P(ruin) {survival_row['ruin_probability']:.1%}   "
          f"median {survival_row['pass_days_median'] / MONTHS_PER_DAY:.1f} mo")
    report["peak_based_survival_reference"] = {
        "solution": survival,
        "frontier_row": survival_row,
    }

    # Stress the candidate gears, not just the argmax: the base frontier is
    # flat across [0.19, 0.26] (MC noise dominates), so the decision between
    # them has to be made on the stressed numbers.
    candidates = sorted({
        round(0.115, 5),
        round(survival_g, 5),
        round(g_opt, 5),
        round(max(0.05, g_opt - 0.025), 5),
        round(min(0.45, g_opt + 0.025), 5),
    })
    stress_rows: List[Dict[str, Any]] = []
    print()
    print(f"  Stress table over candidate gears (all {BOOTSTRAP_SIMULATIONS} bootstrap paths):")
    print(f"  Stress A = half-edge drift shock (mean daily return cut "
          f"{1.0 - EDGE_STRESS_FACTOR:.0%}, volatility untouched; the METHODOLOGY")
    print("             OOS degradation yardstick is Sharpe_OOS/Sharpe_IS >= 0.60 -- this is harsher).")
    print("  Stress B = 2x friction (10 bp per traded notional).")
    print()
    print(f"    {'g':>7} | {'base P(pass)':>12} {'P(ruin)':>8} {'med mo':>7} | "
          f"{'A P(pass)':>10} {'P(ruin)':>8} {'med mo':>7} | {'B P(pass)':>10} {'P(ruin)':>8}")
    print("    " + "-" * 88)
    for gear in candidates:
        base_row = frontier_row(simulation, day_paths, gear)
        degraded_row = frontier_row(degraded, day_paths, gear)
        stressed_row = frontier_row(stressed, day_paths, gear)
        stress_rows.append({
            "gross_exposure_scale": gear,
            "base": base_row,
            "half_edge": degraded_row,
            "double_friction": stressed_row,
        })
        print(
            f"    {gear:>7.4f} | "
            f"{base_row['pass_probability']:>12.1%} {base_row['ruin_probability']:>8.1%} "
            f"{base_row['pass_days_median'] / MONTHS_PER_DAY:>7.1f} | "
            f"{degraded_row['pass_probability']:>10.1%} {degraded_row['ruin_probability']:>8.1%} "
            f"{degraded_row['pass_days_median'] / MONTHS_PER_DAY:>7.1f} | "
            f"{stressed_row['pass_probability']:>10.1%} {stressed_row['ruin_probability']:>8.1%}"
        )
    report["stress_table"] = stress_rows

    # ------------------------------------------------------------------
    section("5. EXPECTED VALUE AT g_opt -- FEES, TIMELINE, FUNDED RUN-RATE")
    p_pass = g_opt_row["pass_probability"]
    expected_attempts = 1.0 / p_pass if p_pass > 0 else float("inf")
    median_days = g_opt_row["pass_days_median"]
    annual_gross = PROPR_CAPITAL * g_opt_row["annualized_return"]
    annual_payout = annual_gross * PROPR_PROFIT_SPLIT
    analytic = analytic_days_to_target(simulation, g_opt, PROPR_TARGET)
    hazard_days = int(np.sum(g_opt * unit_day_min <= -PROPR_DAILY_LOSS))
    per_day_hazard = hazard_days / n_days

    print(f"  P(pass within ~3y) at g_opt:        {p_pass:.1%}")
    print(f"  Expected attempts to first pass:    {expected_attempts:.2f}")
    print(f"  Expected evaluation fees:           ${expected_attempts * PROPR_FEE:,.0f}")
    print(f"  Median days per attempt:            {median_days:.0f} ({median_days / MONTHS_PER_DAY:.1f} mo)")
    print(f"  Expected calendar time to funded:   ~{expected_attempts * median_days / MONTHS_PER_DAY:.0f} mo "
          f"(attempts assumed independent; back-to-back attempts share")
    print("                                       market regimes, so treat as an approximation)")
    print()
    print(f"  Realized daily-loss hazard at g_opt: {hazard_days} of {n_days} realized days touch the")
    print(f"    3% floor ({per_day_hazard:.3%} per day; expected touches over the median")
    print(f"    {median_days:.0f}-day window = {per_day_hazard * median_days:.2f})")
    print()
    print(f"  Once funded (same gear, no target):  CAGR {g_opt_row['annualized_return']:.2%}")
    print(f"    gross ${annual_gross:,.0f}/yr -> trader ${annual_payout:,.0f}/yr "
          f"(${annual_payout / 12:,.0f}/mo after the {PROPR_PROFIT_SPLIT:.0%} split)")
    print(f"    drift-only reference: +10% in {analytic['days_to_target']:.0f} d "
          f"({analytic['months_to_target']:.1f} mo); the bootstrap median first-passage")
    print("    sits below it because the distribution is right-skewed")
    g_opt_stress = next(r for r in stress_rows if r["gross_exposure_scale"] == round(g_opt, 5))
    stressed_pass = g_opt_stress["half_edge"]["pass_probability"]
    stressed_median_days = g_opt_stress["half_edge"]["pass_days_median"]
    print()
    print(f"  Under the half-edge stress at g_opt: P(pass) {stressed_pass:.1%} -> expected")
    print(f"    attempts {1.0 / stressed_pass:.2f}, fees ${PROPR_FEE / stressed_pass:,.0f}, "
          f"~{stressed_median_days / MONTHS_PER_DAY / stressed_pass:.0f} months to funded.")
    report["expected_value_at_optimal_gear"] = {
        "pass_probability": p_pass,
        "expected_attempts": expected_attempts,
        "expected_fees": expected_attempts * PROPR_FEE,
        "median_days_per_attempt": median_days,
        "expected_months_to_funded": expected_attempts * median_days / MONTHS_PER_DAY,
        "daily_loss_hazard_days": hazard_days,
        "daily_loss_hazard_per_day": per_day_hazard,
        "funded_annual_gross": annual_gross,
        "funded_annual_payout": annual_payout,
    }
    report["production_gear_reference"] = production_row

    # ------------------------------------------------------------------
    section("6. ARTEFACTS")
    payload_path = get_plot_path("propr_classic_1step_calibration.json")
    payload_path.write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    print(f"  wrote {payload_path}")
    print()
    print(f"  total runtime {time.time() - started:.1f}s")
    rule()


if __name__ == "__main__":
    main()
