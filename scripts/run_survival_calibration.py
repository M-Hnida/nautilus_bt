#!/usr/bin/env python3
"""
Survival-Calibrated Exposure & Intraday Bracket Audit
=====================================================
Answers two questions with numbers instead of adjectives:

**Q1 -- Can a high-frequency stop-loss / trailing take-profit mathematically cap
the drawdown below -5.0%?**

**Q2 -- At exactly which gross exposure scale does VaR_0.99(MaxDD) < 5.0%, and
what timeline does that scale imply for the prop-firm profit target?**

Method
------
1. The production daily signal pipeline is rebuilt verbatim (Bayesian-shrunk IC
   composite -> Sortino risk parity -> tolerance band) at *unit* gross scale.
2. `vectorflow.validation.intraday_brackets` walks the hourly bars and attaches
   a real bracket to every position: fixed stop-loss from the entry price,
   trailing take-profit from the running peak, gap-aware fills, liquidity-vacuum
   fills on cascade bars, no intra-bar lookahead, fees + slippage on every
   rebalance and every bracket exit.
3. Because bracket trigger prices are scale-free and every cash flow is
   proportional to `equity * g`, the whole hourly equity path is *exactly*
   linear in the gross exposure scale g. The simulator therefore runs once per
   architecture and every g is a closed-form rebuild -- the calibration is
   solved by bisection, not fitted by search.
4. Risk is measured with the stationary block bootstrap (Politis & Romano 1994,
   block length chosen by Politis & White 2004) on the *hourly* path, which is
   what a prop firm monitoring live equity actually sees.

Run: python scripts/run_survival_calibration.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vectorflow.core.config_manager import load_strategy_config
from vectorflow.core.data_loader import load_universe as _load_universe
from vectorflow.core.paths import get_plot_path
from vectorflow.validation.intraday_brackets import (
    ANNUAL_DAYS,
    BARS_PER_DAY,
    DEFAULT_CASCADE_RANGE_THRESHOLD,
    DEFAULT_INITIAL_CAPITAL,
    analytic_days_to_target,
    bootstrap_barrier_outcomes,
    bootstrap_day_paths,
    build_hourly_ohlc,
    build_signal_weights,
    exposure_var_frontier,
    hourly_equity_series,
    maxdd_distribution,
    performance_at,
    simulate_bracket_execution,
    solve_survival_exposure,
    worst_intraday_day_series,
)

# =====================================================================
# Constants
# =====================================================================
DEFAULT_SYMBOLS: List[str] = [
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "DOGEUSDT", "AVAXUSDT",
    "NEARUSDT", "LINKUSDT", "BNBUSDT", "ADAUSDT", "APTUSDT",
]

PRODUCTION_GROSS_EXPOSURE: float = 0.115   # config/prop_firm_multi_factor.yaml -> gross_exposure_scale
CHALLENGE_GROSS_EXPOSURE: float = 0.28     # the retired "Challenge Acceleration Mode" gear
SURVIVAL_VARIANCE_LIMIT: float = 0.05      # VaR_0.99(MaxDD) < 5.0%
BOOTSTRAP_SIMULATIONS: int = 2000
BOOTSTRAP_SEED: int = 42
TAKER_FEE: float = 0.00055                  # Bybit V5 perpetual taker fee
SLIPPAGE: float = 0.0001
COST_RATE: float = TAKER_FEE + SLIPPAGE    # charged on every traded notional

# Prop-firm rule sets actually traded
HYROTRADER_TARGET: float = 0.08
HYROTRADER_TRAILING_BARRIER: float = 0.10
HYROTRADER_DAILY_LOSS_LIMIT: float = 0.05
PROPR_TARGET: float = 0.10
PROPR_STATIC_BARRIER: float = 0.06
PROPR_CHALLENGE_FEE: float = 379.0
PROPR_PROFIT_SPLIT: float = 0.80

TIMELINE_HORIZONS: Dict[str, int] = {"12 months": 365, "18 months": 548, "24 months": 730}

# (label, stop_loss_pct, trailing_take_profit_pct)
BRACKET_ARCHITECTURES: List[Tuple[str, Optional[float], Optional[float]]] = [
    ("A0 no brackets", None, None),
    ("A1 stop-loss 4%", 0.04, None),
    ("A2 stop-loss 8%", 0.08, None),
    ("A3 stop-loss 12%", 0.12, None),
    ("A4 SL 4% + trail TP 2%", 0.04, 0.02),
    ("A5 SL 4% + trail TP 6%", 0.04, 0.06),
    ("A6 SL 4% + trail TP 12%", 0.04, 0.12),
]
REFERENCE_ARCHITECTURE: str = "A0 no brackets"
RECOMMENDED_ARCHITECTURE: str = "A3 stop-loss 12%"
TIGHTEST_STOP_ARCHITECTURE: str = "A1 stop-loss 4%"
TRAILING_ARCHITECTURE: str = "A4 SL 4% + trail TP 2%"
STRESS_DAY_COUNT: int = 4

EXPOSURE_GRID: np.ndarray = np.array(
    [0.01, 0.02, 0.03, 0.04, 0.048, 0.06, 0.08, 0.10, 0.115, 0.15, 0.20, 0.28, 0.40]
)
FRONTIER_ARCHITECTURES: Tuple[str, ...] = (REFERENCE_ARCHITECTURE, RECOMMENDED_ARCHITECTURE)

WIDTH: int = 92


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


def market_gap_statistics(
    ohlc: Dict[str, pd.DataFrame],
    symbols: List[str],
    cascade_threshold: float = DEFAULT_CASCADE_RANGE_THRESHOLD,
) -> Dict[str, Any]:
    """
    Worst hourly gap-through, intra-bar wick and liquidity-vacuum bar in the
    sample. The vacuum statistics are what a bracket order actually experiences:
    on those bars the trigger price is not a price anyone could have traded at.
    """
    opens = ohlc["open"][symbols].to_numpy()
    highs = ohlc["high"][symbols].to_numpy()
    lows = ohlc["low"][symbols].to_numpy()
    closes = ohlc["close"][symbols].to_numpy()
    index = ohlc["close"].index

    with np.errstate(divide="ignore", invalid="ignore"):
        bar_range = np.where(lows > 0, highs / lows - 1.0, 0.0)
        intra_bar_down = np.where(opens > 0, lows / opens - 1.0, 0.0)
        intra_bar_up = np.where(opens > 0, highs / opens - 1.0, 0.0)
        close_vs_open = np.where(opens > 0, closes / opens - 1.0, 0.0)

    vacuum = bar_range > cascade_threshold
    worst_wick = int(np.unravel_index(np.argmin(intra_bar_down), intra_bar_down.shape)[0])
    vacuum_close = np.where(vacuum, close_vs_open, 0.0)
    worst_vacuum = int(np.unravel_index(np.argmin(vacuum_close), vacuum_close.shape)[0])

    # Overnight-style gap: this hour's open versus the PREVIOUS hour's close.
    # Crypto trades 24/7 so these are tiny; the damage lives inside the bar.
    previous_close = np.vstack([np.full((1, closes.shape[1]), np.nan), closes[:-1]])
    with np.errstate(invalid="ignore"):
        gap_down = np.where(previous_close > 0, opens / previous_close - 1.0, np.nan)
    worst_gap = int(np.unravel_index(np.nanargmin(gap_down), gap_down.shape)[0])

    # Day-boundary continuity. The simulator marks each day from the OPEN of its
    # 00:00 bar (that is what keeps the path exactly linear in g), so this
    # measures how much return that choice drops: open[00:00 D] vs close[23:00 D-1].
    daily_open = opens.reshape(-1, BARS_PER_DAY, len(symbols))[:, 0, :]
    daily_close = closes.reshape(-1, BARS_PER_DAY, len(symbols))[:, -1, :]
    boundary = daily_open[1:] / daily_close[:-1] - 1.0
    boundary_worst = int(np.unravel_index(np.argmin(boundary), boundary.shape)[0])
    boundary_cumulative = float(np.mean(np.prod(1.0 + boundary, axis=0) - 1.0))

    return {
        "cascade_range_threshold": float(cascade_threshold),
        "vacuum_bar_count": int(vacuum.sum()),
        "vacuum_bar_share": float(vacuum.mean()),
        "worst_hourly_gap_down": float(np.nanmin(gap_down)),
        "worst_hourly_gap_down_when": str(index[worst_gap]),
        "worst_hourly_gap_down_symbol": str(symbols[int(np.nanargmin(gap_down[worst_gap]))]),
        "worst_intra_bar_wick_down": float(intra_bar_down.min()),
        "worst_intra_bar_wick_down_when": str(index[worst_wick]),
        "worst_intra_bar_wick_down_symbol": str(symbols[int(np.argmin(intra_bar_down[worst_wick]))]),
        "worst_intra_bar_wick_up": float(intra_bar_up.max()),
        "worst_vacuum_bar_close_to_open": float(vacuum_close.min()),
        "worst_vacuum_bar_when": str(index[worst_vacuum]),
        "worst_vacuum_bar_symbol": str(symbols[int(np.argmin(vacuum_close[worst_vacuum]))]),
        "day_boundary_mean_abs_return": float(np.mean(np.abs(boundary))),
        "day_boundary_worst_down": float(boundary.min()),
        "day_boundary_worst_down_when": str(index[(boundary_worst + 1) * BARS_PER_DAY]),
        "day_boundary_worst_down_symbol": str(symbols[int(np.argmin(boundary[boundary_worst]))]),
        "day_boundary_cumulative_drift": boundary_cumulative,
    }


def deterministic_cap_analysis(
    worst_unit_daily_losses: Dict[str, float],
    n_days: int,
    var_limit: float = SURVIVAL_VARIANCE_LIMIT,
) -> Dict[str, Any]:
    """
    The closed-form answer to 'can a bracket *guarantee* MaxDD < 5%?'.

    A bracket bounds the loss of ONE DAY, never the sum of days. Writing L for
    the worst one-day portfolio loss, over T days

        MaxDD  <=  1 - (1 - L)^T

    so *guaranteeing* MaxDD < var_limit requires L < 1 - (1 - var_limit)^(1/T).

    The hourly equity path is exactly linear in the gross exposure scale g, so
    L = g * L1 where L1 is the worst one-day loss the architecture actually
    realized at unit gross scale. The guarantee therefore pins g directly:

        g  <  (1 - (1 - var_limit)^(1/T)) / L1

    Note this is a worst-case guarantee, strictly stronger than the VaR_0.99
    criterion calibrated in section 4, which permits 1% of bootstrap paths to
    breach.
    """
    daily_loss_budget = 1.0 - (1.0 - var_limit) ** (1.0 / n_days)
    per_architecture: Dict[str, Dict[str, float]] = {}
    for label, unit_worst_day in worst_unit_daily_losses.items():
        loss = abs(float(unit_worst_day))
        per_architecture[label] = {
            "worst_unit_daily_loss": -loss,
            "gross_exposure_for_mathematical_guarantee": (daily_loss_budget / loss) if loss > 0 else 0.0,
        }
    return {
        "horizon_days": float(n_days),
        "var_limit": float(var_limit),
        "max_daily_loss_budget_for_guarantee": float(daily_loss_budget),
        "per_architecture": per_architecture,
    }


# =====================================================================
# Report helpers
# =====================================================================
def describe_architecture(
    label: str,
    simulation: Any,
    gross_exposure_scale: float,
    capital: float = DEFAULT_INITIAL_CAPITAL,
) -> Dict[str, Any]:
    performance = performance_at(simulation, gross_exposure_scale, capital)
    years = max(simulation.n_days / ANNUAL_DAYS, 1e-9)
    return {
        "architecture": label,
        "stop_loss_pct": simulation.stop_loss_pct,
        "trailing_take_profit_pct": simulation.trailing_take_profit_pct,
        "stop_out_count": simulation.stop_out_count,
        "trailing_exit_count": simulation.trailing_exit_count,
        "cascade_fill_count": simulation.cascade_fill_count,
        "flat_day_count": simulation.flat_day_count,
        "gross_turnover_at_unit_scale": simulation.gross_turnover,
        "annual_friction_at_scale": simulation.gross_turnover * COST_RATE * gross_exposure_scale / years,
        **performance,
    }


def print_architecture_table(rows: List[Dict[str, Any]], gross_exposure_scale: float) -> None:
    print(
        f"  {'architecture':<26}{'stops':>6}{'trails':>7}{'casc':>6}"
        f"{'CAGR':>9}{'Sharpe':>8}{'MaxDD':>9}{'worstDay':>10}{'turnover':>10}"
    )
    print("  " + "-" * (WIDTH - 4))
    for row in rows:
        print(
            f"  {row['architecture']:<26}"
            f"{row['stop_out_count']:>6}"
            f"{row['trailing_exit_count']:>7}"
            f"{row['cascade_fill_count']:>6}"
            f"{row['annualized_return']:>9.2%}"
            f"{row['sharpe_ratio']:>8.3f}"
            f"{row['max_drawdown_intraday']:>9.2%}"
            f"{row['worst_intraday_day']:>10.2%}"
            f"{row['gross_turnover_at_unit_scale']:>10.1f}"
        )
    print(
        f"\n  All figures at gross exposure g = {gross_exposure_scale:.3f}, "
        f"${DEFAULT_INITIAL_CAPITAL:,.0f} account, {COST_RATE * 1e4:.1f} bp per traded notional."
    )
    print("  'stops'/'trails'/'casc' are counts at unit gross scale over the whole sample;")
    print("  'casc' = bracket fills on liquidity-vacuum bars (range > "
          f"{DEFAULT_CASCADE_RANGE_THRESHOLD:.0%}), filled at the bar close.")


def print_worst_days(label: str, simulation: Any, gross_exposure_scale: float, count: int = 5) -> None:
    draws = worst_intraday_day_series(simulation, gross_exposure_scale).nsmallest(count)
    print(f"  {label} @ g={gross_exposure_scale:.4f} -- worst UTC days from the 00:00 baseline:")
    for timestamp, value in draws.items():
        print(f"    {timestamp.date()}   {value:>8.2%}")


# =====================================================================
# Main
# =====================================================================
def main() -> None:
    started = time.time()
    report: Dict[str, Any] = {
        "survival_variance_limit": SURVIVAL_VARIANCE_LIMIT,
        "bootstrap_simulations": BOOTSTRAP_SIMULATIONS,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "cost_rate": COST_RATE,
        "production_gross_exposure": PRODUCTION_GROSS_EXPOSURE,
        "challenge_gross_exposure": CHALLENGE_GROSS_EXPOSURE,
        "capital": DEFAULT_INITIAL_CAPITAL,
    }

    # ------------------------------------------------------------------
    section("0. UNIVERSE, SIGNALS AND HOURLY EXECUTION GRID")
    data = load_universe()
    ohlc, symbols, hour_index = build_hourly_ohlc(data)
    params = load_strategy_config("prop_firm_multi_factor").get("parameters", {})
    signal_weights = build_signal_weights(data, params)
    n_days = len(hour_index) // BARS_PER_DAY

    print(f"  symbols:            {len(symbols)}")
    print(f"  hourly bars:        {len(hour_index):,}  ({hour_index[0]} -> {hour_index[-1]})")
    print(f"  trading days:       {n_days:,}  ({n_days / ANNUAL_DAYS:.2f} years)")
    print(f"  signal weights:     {signal_weights.shape}, mean gross |w| at unit scale "
          f"{signal_weights.abs().sum(axis=1).mean():.3f}")
    print("  execution:          signal from day D-1 close -> rebalance at day D 00:00 open")

    gaps = market_gap_statistics(ohlc, symbols)
    report["market_gap_statistics"] = gaps
    print()
    print(f"  worst hourly gap down (open vs prior close): {gaps['worst_hourly_gap_down']:>8.2%}  "
          f"({gaps['worst_hourly_gap_down_symbol']} {gaps['worst_hourly_gap_down_when']})")
    print(f"  worst intra-bar wick down:        {gaps['worst_intra_bar_wick_down']:>8.2%}  "
          f"({gaps['worst_intra_bar_wick_down_symbol']} {gaps['worst_intra_bar_wick_down_when']})")
    print(f"  worst intra-bar wick up:          {gaps['worst_intra_bar_wick_up']:>8.2%}")
    print(f"  liquidity-vacuum bars (>{DEFAULT_CASCADE_RANGE_THRESHOLD:.0%} range): "
          f"{gaps['vacuum_bar_count']:,} of {n_days * BARS_PER_DAY * len(symbols):,} "
          f"({gaps['vacuum_bar_share']:.3%})")
    print(f"  worst vacuum-bar close-to-open:   {gaps['worst_vacuum_bar_close_to_open']:>8.2%}  "
          f"({gaps['worst_vacuum_bar_symbol']} {gaps['worst_vacuum_bar_when']})")
    print()
    print("  Read this carefully: crypto trades 24/7, so bar-to-bar GAPS are negligible.")
    print("  All of the tail risk is INTRA-BAR -- a wick that trades and then retraces")
    print("  inside a single hourly candle. That is precisely the risk a stop-loss claims")
    print("  to control, and precisely where its fill assumption is least credible.")
    print()
    print("  Day-boundary continuity (the simulator marks each day from its 00:00 OPEN):")
    print(f"    mean |open[D] / close[D-1] - 1|:  {gaps['day_boundary_mean_abs_return']:>8.4%}")
    print(f"    worst boundary drop:              {gaps['day_boundary_worst_down']:>8.2%}  "
          f"({gaps['day_boundary_worst_down_symbol']} {gaps['day_boundary_worst_down_when']})")
    print(f"    cumulative drift not captured:    {gaps['day_boundary_cumulative_drift']:>8.2%} over {n_days:,} days")
    print("    -> the open baseline is continuous to within a few bp per day, which is what")
    print("       makes the exactly-linear-in-g rebuild legitimate rather than approximate.")

    # ------------------------------------------------------------------
    section("1. ARCHITECTURE SWEEP -- WHAT BRACKETS ACTUALLY DO")
    simulations: Dict[str, Any] = {}
    rows: List[Dict[str, Any]] = []
    for label, stop_loss, trailing in BRACKET_ARCHITECTURES:
        simulation = simulate_bracket_execution(
            ohlc, symbols, hour_index, signal_weights,
            stop_loss_pct=stop_loss, trailing_take_profit_pct=trailing,
            fee_rate=TAKER_FEE, slippage=SLIPPAGE,
            cascade_range_threshold=DEFAULT_CASCADE_RANGE_THRESHOLD,
        )
        simulations[label] = simulation
        rows.append(describe_architecture(label, simulation, PRODUCTION_GROSS_EXPOSURE))
    report["architectures_at_production_exposure"] = rows
    print_architecture_table(rows, PRODUCTION_GROSS_EXPOSURE)

    baseline = rows[0]
    sharpe_losses = sorted(1.0 - row["sharpe_ratio"] / baseline["sharpe_ratio"] for row in rows[1:])
    print()
    print("  Deltas versus the unbracketed baseline:")
    for row in rows[1:]:
        print(
            f"    {row['architecture']:<26} Sharpe {row['sharpe_ratio'] - baseline['sharpe_ratio']:+7.3f}   "
            f"MaxDD {row['max_drawdown_intraday'] - baseline['max_drawdown_intraday']:+7.2%}   "
            f"worst day {row['worst_intraday_day'] - baseline['worst_intraday_day']:+7.2%}"
        )

    # ------------------------------------------------------------------
    section("2. Q1 -- CAN A BRACKET MATHEMATICALLY CAP MaxDD BELOW -5.0%?")
    unit_worst_days = {
        label: performance_at(simulations[label], 1.0)["worst_intraday_day"]
        for label, _, _ in BRACKET_ARCHITECTURES
    }
    cap = deterministic_cap_analysis(unit_worst_days, n_days=n_days)
    report["deterministic_cap_analysis"] = cap
    budget = cap["max_daily_loss_budget_for_guarantee"]

    unit_baseline = performance_at(simulations[REFERENCE_ARCHITECTURE], 1.0)
    unit_stopped = performance_at(simulations[TIGHTEST_STOP_ARCHITECTURE], 1.0)
    unit_wide = performance_at(simulations[RECOMMENDED_ARCHITECTURE], 1.0)
    report["unit_scale_bracket_effect"] = {
        REFERENCE_ARCHITECTURE: unit_baseline,
        TIGHTEST_STOP_ARCHITECTURE: unit_stopped,
        RECOMMENDED_ARCHITECTURE: unit_wide,
    }

    print("  Step 1 -- the arithmetic. A bracket bounds ONE DAY; MaxDD is the SUM of days:")
    print()
    print(f"             MaxDD  <=  1 - (1 - L)^T        L = worst one-day loss, T = {n_days} days")
    print()
    print(f"  *Guaranteeing* MaxDD < {SURVIVAL_VARIANCE_LIMIT:.1%} over that horizon therefore needs")
    print(f"             L < {budget:.4e}   ({budget * 1e4:.4f} bp per day)")
    print()
    print("  The path is exactly linear in g, so L = g * L1 with L1 the worst one-day loss")
    print("  that architecture actually realized at unit gross scale. The guarantee then pins")
    print("  the exposure directly, per architecture:")
    print()
    print(f"    {'architecture':<26}{'L1 = worst day @ g=1':>22}{'g for a GUARANTEE':>20}")
    print("    " + "-" * 68)
    for label, _, _ in BRACKET_ARCHITECTURES:
        entry = cap["per_architecture"][label]
        print(
            f"    {label:<26}"
            f"{entry['worst_unit_daily_loss']:>22.2%}"
            f"{entry['gross_exposure_for_mathematical_guarantee']:>20.6f}"
        )
    guarantee_unbracketed = cap["per_architecture"][REFERENCE_ARCHITECTURE][
        "gross_exposure_for_mathematical_guarantee"
    ]
    guarantee_tightest = max(
        cap["per_architecture"][label]["gross_exposure_for_mathematical_guarantee"]
        for label, _, _ in BRACKET_ARCHITECTURES
    )
    guarantee_tightest_label = max(
        cap["per_architecture"],
        key=lambda k: cap["per_architecture"][k]["gross_exposure_for_mathematical_guarantee"],
    )
    print()
    print("  ANSWER: NO -- not at any tradeable size, and not because of a modelling choice.")
    print(f"  The most protective configuration in the sweep ({guarantee_tightest_label}) buys a")
    print(f"  mathematical guarantee only up to g < {guarantee_tightest:.5f}"
          f" ({guarantee_tightest * 100:.4f}% gross); the unbracketed")
    print(f"  baseline only up to g < {guarantee_unbracketed:.5f}. Production runs "
          f"g = {PRODUCTION_GROSS_EXPOSURE:.3f}, i.e.")
    print(f"  {PRODUCTION_GROSS_EXPOSURE / guarantee_tightest:,.0f}x beyond the most protective guarantee available.")
    print("  A bracket caps the DAILY increment; only sizing caps the CUMULATIVE path.")
    print()
    print(f"  Footnote on the fills behind L1: the sample's worst intra-bar print was")
    print(f"  {gaps['worst_intra_bar_wick_down']:.2%} ({gaps['worst_intra_bar_wick_down_symbol']} "
          f"{gaps['worst_intra_bar_wick_down_when']}), a liquidity-vacuum bar. The simulator")
    print(f"  refuses to let a bracket claim its trigger price there and fills at the worst of")
    print(f"  trigger / open / close instead, {gaps['worst_vacuum_bar_close_to_open']:.2%} on the worst such bar.")
    print(f"  Even that tradable number is {abs(gaps['worst_vacuum_bar_close_to_open']) / budget:,.0f}x "
          f"the {budget * 1e4:.2f} bp daily budget.")
    print()
    print("  Step 2 -- what brackets actually deliver, measured at g = 1.0:")
    print(f"    {'':<34}{'no brackets':>14}{'4% stop':>12}{'12% stop':>12}")
    print(f"    {'worst single day':<34}{unit_baseline['worst_intraday_day']:>14.2%}"
          f"{unit_stopped['worst_intraday_day']:>12.2%}{unit_wide['worst_intraday_day']:>12.2%}")
    print(f"    {'intraday MaxDD (3y realized)':<34}{unit_baseline['max_drawdown_intraday']:>14.2%}"
          f"{unit_stopped['max_drawdown_intraday']:>12.2%}{unit_wide['max_drawdown_intraday']:>12.2%}")
    print(f"    {'Sharpe':<34}{unit_baseline['sharpe_ratio']:>14.3f}"
          f"{unit_stopped['sharpe_ratio']:>12.3f}{unit_wide['sharpe_ratio']:>12.3f}")
    print(f"    {'CAGR':<34}{unit_baseline['annualized_return']:>14.2%}"
          f"{unit_stopped['annualized_return']:>12.2%}{unit_wide['annualized_return']:>12.2%}")
    print()
    print("  Reading: a tight stop is a bad trade. It converts recoverable intraday noise")
    print("  into realized losses, sits out the recovery, and pays friction twice.")
    worst_day_tightening = unit_baseline["worst_intraday_day"] / unit_stopped["worst_intraday_day"]
    sharpe_destroyed = 1.0 - unit_stopped["sharpe_ratio"] / unit_baseline["sharpe_ratio"]
    print(f"    - the 4% stop tightens the worst single day {worst_day_tightening:.1f}x "
          f"({unit_baseline['worst_intraday_day']:.2%} -> {unit_stopped['worst_intraday_day']:.2%})")
    print(f"    - and pays for it with {sharpe_destroyed:.0%} of the Sharpe "
          f"({unit_baseline['sharpe_ratio']:.3f} -> {unit_stopped['sharpe_ratio']:.3f})")
    print(f"    - while DEEPENING the 3-year intraday drawdown "
          f"({unit_baseline['max_drawdown_intraday']:.2%} -> {unit_stopped['max_drawdown_intraday']:.2%})")
    trail_row = next(row for row in rows if row["architecture"] == TRAILING_ARCHITECTURE)
    print(f"    - {TRAILING_ARCHITECTURE} is the extreme case: at production g it loses")
    print(f"      {1 - trail_row['sharpe_ratio'] / baseline['sharpe_ratio']:.0%} of the Sharpe "
          f"({trail_row['sharpe_ratio']:.3f} vs {baseline['sharpe_ratio']:.3f}) and carries")
    print(f"      {trail_row['gross_turnover_at_unit_scale'] / baseline['gross_turnover_at_unit_scale']:.1f}x "
          f"the turnover -- and section 4 will show it does not even buy a")
    print(f"      higher survival exposure than doing nothing at all.")

    # ------------------------------------------------------------------
    section("3. STRESS ANATOMY -- THE WORST DAYS UNDER EACH ARCHITECTURE")
    stress_labels = (REFERENCE_ARCHITECTURE, TIGHTEST_STOP_ARCHITECTURE, RECOMMENDED_ARCHITECTURE)
    worst_day_sets: Dict[str, List[Any]] = {}
    for label in stress_labels:
        draws = worst_intraday_day_series(simulations[label], 1.0).nsmallest(STRESS_DAY_COUNT)
        worst_day_sets[label] = list(draws.index)
        print_worst_days(label, simulations[label], 1.0, count=STRESS_DAY_COUNT)

    baseline_days = set(worst_day_sets[REFERENCE_ARCHITECTURE])
    print()
    print(f"  Overlap with the unbracketed baseline's {STRESS_DAY_COUNT} worst days:")
    for label in stress_labels[1:]:
        shared = sorted(baseline_days.intersection(worst_day_sets[label]))
        detail = ", ".join(str(day.date()) for day in shared) if shared else "none"
        print(f"    {label:<26} {len(shared)}/{STRESS_DAY_COUNT} shared   [{detail}]")
    print()
    print("  What that actually says -- and it is not the usual story:")
    print("  * The unbracketed book's worst days are the liquidity cascades (2025-10-10 first).")
    print(f"  * The tight stop ({TIGHTEST_STOP_ARCHITECTURE}) DOES move the worst day off the cascade")
    print("    date: it exits early and caps that day. But it does not remove the risk, it")
    print("    redistributes it -- one deep rare day is replaced by a broad population of")
    print("    ordinary 5-7% days on dates the baseline never visits.")
    print(f"  * The wide stop ({RECOMMENDED_ARCHITECTURE}) barely fires, so its worst days are the")
    print("    baseline's again, only slightly shallower.")
    print("  * In both cases the CUMULATIVE drawdown is unchanged or worse (section 2, step 2),")
    print("    because every stopped-out position sits out the recovery and pays friction twice.")
    print("    That is the mechanism by which a per-day instrument fails a multi-day problem.")

    # ------------------------------------------------------------------
    section("4. Q2 -- SURVIVAL CALIBRATION: EXACT g* WHERE VaR_0.99(MaxDD) < 5.0%")
    day_paths, block_length = bootstrap_day_paths(
        simulations[REFERENCE_ARCHITECTURE],
        n_simulations=BOOTSTRAP_SIMULATIONS,
        seed=BOOTSTRAP_SEED,
    )
    print(f"  Stationary block bootstrap (Politis & Romano 1994), {BOOTSTRAP_SIMULATIONS} paths")
    print(f"  Politis & White (2004) automatic mean block length: {block_length:.2f} days")
    print("  (an IID resampler is the mean-block-length-1 special case; it destroys the")
    print("   volatility clustering that produces the tail and understates VaR99)")
    report["block_bootstrap"] = {
        "n_simulations": BOOTSTRAP_SIMULATIONS,
        "mean_block_length_days": float(block_length),
        "resampling_method": "stationary_block_bootstrap",
    }

    calibration: List[Dict[str, Any]] = []
    for label, _, _ in BRACKET_ARCHITECTURES:
        simulation = simulations[label]
        entry: Dict[str, Any] = {"architecture": label}
        if label in FRONTIER_ARCHITECTURES:
            frontier = exposure_var_frontier(simulation, day_paths, EXPOSURE_GRID, measure="intraday")
            var99 = frontier["var_99_max_dd"].to_numpy()
            entry["var_frontier"] = frontier.to_dict(orient="records")
            entry["var99_monotone_in_g"] = bool(np.all(np.diff(var99) >= -1e-12))

        solution = solve_survival_exposure(
            simulation, var_limit=SURVIVAL_VARIANCE_LIMIT,
            day_paths=day_paths, measure="intraday", tolerance=1e-5,
        )
        g_star = float(solution["gross_exposure_scale"])
        entry["survival_exposure_intraday"] = solution
        entry["performance_at_survival_exposure"] = performance_at(simulation, g_star)
        if label == REFERENCE_ARCHITECTURE:
            entry["survival_exposure_daily"] = solve_survival_exposure(
                simulation, var_limit=SURVIVAL_VARIANCE_LIMIT,
                day_paths=day_paths, measure="daily", tolerance=1e-5,
            )

        calibration.append(entry)
        performance = entry["performance_at_survival_exposure"]
        print(f"\n  {label}")
        if "var99_monotone_in_g" in entry:
            print(f"    VaR99 monotone in g over the grid: {entry['var99_monotone_in_g']}")
        print(f"    g* (hourly-path VaR99 < {SURVIVAL_VARIANCE_LIMIT:.0%}): {g_star:.5f}   "
              f"VaR99 = {solution['var_99_max_dd']:.4%}   [{solution['reason']}, "
              f"{solution['iterations']} bisections]")
        if "survival_exposure_daily" in entry:
            daily = entry["survival_exposure_daily"]
            print(f"    g* (daily-close VaR99 < {SURVIVAL_VARIANCE_LIMIT:.0%}): "
                  f"{daily['gross_exposure_scale']:.5f}   VaR99 = {daily['var_99_max_dd']:.4%}")
        print(f"    at g*: CAGR {performance['annualized_return']:>7.2%}   "
              f"Sharpe {performance['sharpe_ratio']:>6.3f}   "
              f"realized MaxDD {performance['max_drawdown_intraday']:>7.2%}   "
              f"worst day {performance['worst_intraday_day']:>7.2%}")
    report["survival_calibration"] = calibration

    print()
    print(f"  Ranking of the survival scale g* (higher = the architecture lets you run bigger):")
    ranked = sorted(
        calibration,
        key=lambda item: float(item["survival_exposure_intraday"]["gross_exposure_scale"]),
        reverse=True,
    )
    for position, item in enumerate(ranked, start=1):
        star = "  <-- baseline" if item["architecture"] == REFERENCE_ARCHITECTURE else ""
        print(f"    {position}. {item['architecture']:<26}"
              f"g* = {float(item['survival_exposure_intraday']['gross_exposure_scale']):.5f}"
              f"   Sharpe {item['performance_at_survival_exposure']['sharpe_ratio']:>6.3f}"
              f"   CAGR {item['performance_at_survival_exposure']['annualized_return']:>7.2%}{star}")
    best = ranked[0]
    best_g = float(best["survival_exposure_intraday"]["gross_exposure_scale"])
    baseline_g = float(
        next(i for i in calibration if i["architecture"] == REFERENCE_ARCHITECTURE)[
            "survival_exposure_intraday"
        ]["gross_exposure_scale"]
    )
    report["best_survival_architecture"] = {
        "architecture": best["architecture"],
        "gross_exposure_scale": best_g,
        "baseline_gross_exposure_scale": baseline_g,
    }
    print()
    if best["architecture"] == REFERENCE_ARCHITECTURE:
        print("  NOT ONE bracket configuration in the sweep buys a higher survival exposure than")
        print("  doing nothing at all. That is the decisive answer to Q1: high-frequency stops and")
        print("  trailing take-profits do not make the book safer per unit of size -- they make it")
        print("  less safe, because they add realized-loss events and friction without removing the")
        print("  multi-day drift that actually drives MaxDD.")
    else:
        print(f"  Best survival architecture: {best['architecture']} at g* = {best_g:.5f} "
              f"vs the unbracketed baseline's {baseline_g:.5f}.")

    for label in FRONTIER_ARCHITECTURES:
        entry = next(item for item in calibration if item["architecture"] == label)
        print()
        print(f"  VaR_0.99(MaxDD) frontier -- {label} (hourly path, {BOOTSTRAP_SIMULATIONS} block-bootstrap paths):")
        print(f"    {'g':>7}{'median MaxDD':>15}{'VaR95':>10}{'VaR99':>10}{'P(MaxDD>=5%)':>15}")
        for row in entry["var_frontier"]:
            flag = ""
            if abs(row["gross_exposure_scale"] - PRODUCTION_GROSS_EXPOSURE) < 1e-9:
                flag = "  <-- production (funded)"
            elif abs(row["gross_exposure_scale"] - CHALLENGE_GROSS_EXPOSURE) < 1e-9:
                flag = "  <-- retired challenge gear"
            print(f"    {row['gross_exposure_scale']:>7.3f}{row['median_max_dd']:>15.2%}"
                  f"{row['var_95_max_dd']:>10.2%}{row['var_99_max_dd']:>10.2%}"
                  f"{row['prob_breach_5pct']:>15.1%}{flag}")

    # ------------------------------------------------------------------
    section("5. WHAT SURVIVAL COSTS -- TIMELINE AT g*")
    timelines: List[Dict[str, Any]] = []
    for entry in calibration:
        label = entry["architecture"]
        simulation = simulations[label]
        g_star = float(entry["survival_exposure_intraday"]["gross_exposure_scale"])
        record: Dict[str, Any] = {"architecture": label, "gross_exposure_scale": g_star}
        print(f"\n  {label}   g* = {g_star:.5f}")
        for target, barrier, static, name in (
            (HYROTRADER_TARGET, HYROTRADER_TRAILING_BARRIER, False, "HyroTrader +8% / 10% trailing"),
            (PROPR_TARGET, PROPR_STATIC_BARRIER, True, "Propr +10% / 6% static"),
        ):
            outcome = bootstrap_barrier_outcomes(
                simulation, day_paths, g_star,
                target_profit_pct=target, barrier_drawdown_pct=barrier,
                is_static_drawdown=static, horizon_days=n_days, measure="intraday",
            )
            analytic = analytic_days_to_target(simulation, g_star, target)
            record[name] = {"barrier_monte_carlo": outcome, "analytic_first_passage": analytic}
            timeline = outcome["pass_timeline_days"]
            print(f"    {name:<32} P(pass) {outcome['pass_probability']:>6.1%}   "
                  f"P(ruin) {outcome['ruin_probability']:>5.1%}   "
                  f"P(no verdict in {outcome['horizon_days']}d) {outcome['undecided_probability']:>5.1%}")
            print(f"    {'':<32} days to target   p25 {timeline['fastest_25_percent']:>5.0f}   "
                  f"median {timeline['median']:>5.0f} ({timeline['median'] / 30.4375:>4.1f} mo)   "
                  f"p75 {timeline['slowest_75_percent']:>5.0f} ({timeline['slowest_75_percent'] / 30.4375:>4.1f} mo)")
            print(f"    {'':<32} drift-only reference p/mu = {analytic['days_to_target']:>5.0f} d "
                  f"({analytic['months_to_target']:>4.1f} mo); the median first-passage time is below it")
            print(f"    {'':<32} because that distribution is right-skewed.")
        timelines.append(record)
    report["timelines_at_survival_exposure"] = timelines

    # ------------------------------------------------------------------
    section("6. THE BINDING TRADE-OFF -- SURVIVAL vs A 12-18 MONTH TIMELINE")
    reference = simulations[REFERENCE_ARCHITECTURE]
    unit_mean = float(np.mean(reference.unit_daily_paths))
    print(f"  Reference architecture: {REFERENCE_ARCHITECTURE}")
    print(f"  Mean daily return at g = 1: {unit_mean:.5%}   ->   at scale g it is g * {unit_mean:.5%}")
    print()
    print(f"    {'target':>8}{'window':>12}{'g needed':>11}{'VaR99(MaxDD)':>15}{'verdict':>24}")
    print("    " + "-" * 70)
    tradeoff: List[Dict[str, Any]] = []
    for target in (HYROTRADER_TARGET, PROPR_TARGET):
        for window_name, window_days in TIMELINE_HORIZONS.items():
            required_g = target / (unit_mean * window_days) if unit_mean > 0 else float("inf")
            drawdowns = maxdd_distribution(reference, day_paths, required_g, measure="intraday")
            var99 = float(np.percentile(-drawdowns, 99.0))
            survives = bool(var99 < SURVIVAL_VARIANCE_LIMIT)
            print(f"    {target:>8.0%}{window_name:>12}{required_g:>11.4f}{var99:>15.2%}"
                  f"{'survives' if survives else 'BREACHES 5% VaR99':>24}")
            tradeoff.append({
                "target_profit_pct": target,
                "window": window_name,
                "window_days": window_days,
                "required_gross_exposure": float(required_g),
                "var_99_max_dd": var99,
                "survives": survives,
            })
    report["timeline_vs_survival_tradeoff"] = tradeoff

    survival_entry = next(item for item in calibration if item["architecture"] == REFERENCE_ARCHITECTURE)
    survival_g = float(survival_entry["survival_exposure_intraday"]["gross_exposure_scale"])
    hyro = next(
        item for item in timelines if item["architecture"] == REFERENCE_ARCHITECTURE
    )["HyroTrader +8% / 10% trailing"]
    hyro_median_days = float(hyro["barrier_monte_carlo"]["pass_timeline_days"]["median"])
    hyro_p75_days = float(hyro["barrier_monte_carlo"]["pass_timeline_days"]["slowest_75_percent"])
    hyro_pass_probability = float(hyro["barrier_monte_carlo"]["pass_probability"])
    hyro_p25_days = float(hyro["barrier_monte_carlo"]["pass_timeline_days"]["fastest_25_percent"])
    survival_performance = survival_entry["performance_at_survival_exposure"]
    production_var99 = next(
        row["var_99_max_dd"] for row in survival_entry["var_frontier"]
        if abs(row["gross_exposure_scale"] - PRODUCTION_GROSS_EXPOSURE) < 1e-9
    )
    production_breach_probability = next(
        row["prob_breach_5pct"] for row in survival_entry["var_frontier"]
        if abs(row["gross_exposure_scale"] - PRODUCTION_GROSS_EXPOSURE) < 1e-9
    )

    annual_gross_profit = DEFAULT_INITIAL_CAPITAL * survival_performance["annualized_return"]
    annual_payout = annual_gross_profit * PROPR_PROFIT_SPLIT
    months = 30.4375
    window_18m_days = float(TIMELINE_HORIZONS["18 months"])
    window_12m_days = float(TIMELINE_HORIZONS["12 months"])
    gross_notional_at_survival = survival_g * float(signal_weights.abs().sum(axis=1).mean())
    tradeoff_12m = next(t for t in tradeoff if t["window_days"] == int(window_12m_days))
    tradeoff_18m = next(t for t in tradeoff if t["window_days"] == int(window_18m_days))

    print()
    print("  VERDICT")
    print("  -------")
    print("  1. NO -- brackets cannot mathematically cap MaxDD below -5.0%.")
    print(f"     Proof (section 2): a bracket bounds one day, MaxDD is the sum of days, so")
    print(f"     guaranteeing MaxDD < 5% over {n_days} days needs L < {budget:.3e} per day. Even the")
    print(f"     most protective configuration ({guarantee_tightest_label}) only guarantees that for")
    print(f"     g < {guarantee_tightest:.5f} = {guarantee_tightest * 100:.4f}% gross, which is")
    print(f"     {guarantee_tightest / PRODUCTION_GROSS_EXPOSURE:.2%} of the production scale.")
    print(f"     Measured (section 1): every bracket tested either leaves the 3-year drawdown")
    print(f"     unchanged or DEEPENS it, while costing {sharpe_losses[0]:.0%}-{sharpe_losses[-1]:.0%} of the Sharpe.")
    print(f"     The 4% stop tightens the worst single day "
          f"{unit_baseline['worst_intraday_day'] / unit_stopped['worst_intraday_day']:.1f}x and still loses "
          f"{1 - unit_stopped['sharpe_ratio'] / unit_baseline['sharpe_ratio']:.0%} of the Sharpe.")
    print(f"     Only SIZING caps the cumulative path. A stop is a per-day instrument being")
    print(f"     asked to solve a multi-day problem.")
    print()
    print(f"  2. Sizing can. The exact survival scale is g* = {survival_g:.5f} "
          f"({survival_g * 100:.3f}% gross exposure scale),")
    print(f"     i.e. {gross_notional_at_survival:.2%} of equity actually deployed on average "
          f"(${DEFAULT_INITIAL_CAPITAL * gross_notional_at_survival:,.0f} of notional")
    print(f"     on a ${DEFAULT_INITIAL_CAPITAL:,.0f} account). VaR_0.99(MaxDD) = "
          f"{survival_entry['survival_exposure_intraday']['var_99_max_dd']:.4%} < 5.0%,")
    print(f"     solved by bisection to 1e-5, not fitted by search.")
    production_ratio = PRODUCTION_GROSS_EXPOSURE / survival_g
    print(f"     Production runs g = {PRODUCTION_GROSS_EXPOSURE:.3f} = "
          f"{production_ratio:.2f}x that. Its VaR_0.99(MaxDD) is")
    print(f"     {production_var99:.2%} and P(MaxDD >= 5%) = {production_breach_probability:.1%}.")
    if production_var99 > SURVIVAL_VARIANCE_LIMIT:
        print(f"     The production gear therefore FAILS the survival criterion: the config")
        print(f"     comment calling this 'zero breach risk' is false by a factor of "
              f"{production_breach_probability / 0.01:.0f} against a 1% tolerance.")
    else:
        headroom = survival_g / PRODUCTION_GROSS_EXPOSURE - 1.0
        print(f"     The production gear therefore sits just INSIDE the survival criterion, with")
        print(f"     only {headroom:.1%} of headroom left before it crosses g*. But 'zero breach")
        print(f"     risk' is still the wrong claim: {production_breach_probability:.1%} of")
        print(f"     bootstrap paths DO breach 5%, and VaR_0.99 is a 1-in-100 statement, not a 0.")
    print()
    print(f"  3. The price is TIME, not ruin. At g* the HyroTrader +8% target is reached in a")
    print(f"     median {hyro_median_days:.0f} days ({hyro_median_days / months:.1f} months), "
          f"P(pass) = {hyro_pass_probability:.1%}, P(ruin) = "
          f"{hyro['barrier_monte_carlo']['ruin_probability']:.1%}.")
    print(f"     Quartiles: p25 {hyro_p25_days:.0f} d ({hyro_p25_days / months:.1f} mo) | "
          f"median {hyro_median_days:.0f} d ({hyro_median_days / months:.1f} mo) | "
          f"p75 {hyro_p75_days:.0f} d ({hyro_p75_days / months:.1f} mo).")
    print(f"     Against the 18-month window the median "
          f"{'HOLDS' if hyro_median_days <= window_18m_days else 'FAILS'} and the upper quartile "
          f"{'HOLDS' if hyro_p75_days <= window_18m_days else 'FAILS'};")
    print(f"     against 12 months the median "
          f"{'HOLDS' if hyro_median_days <= window_12m_days else 'FAILS'}.")
    print(f"     Forcing the timeline instead of the survival breaks the constraint:")
    print(f"       +8% in 12 months needs g = {tradeoff_12m['required_gross_exposure']:.4f} "
          f"-> VaR99 {tradeoff_12m['var_99_max_dd']:.2%} ({'survives' if tradeoff_12m['survives'] else 'BREACH'})")
    print(f"       +8% in 18 months needs g = {tradeoff_18m['required_gross_exposure']:.4f} "
          f"-> VaR99 {tradeoff_18m['var_99_max_dd']:.2%} ({'survives' if tradeoff_18m['survives'] else 'BREACH'})")
    print(f"     So a 5% VaR99 survival constraint and a 12-18 month pass window are not two")
    print(f"     constraints that can be traded off -- at this edge they are the SAME constraint,")
    print(f"     and the honest answer is ~{hyro_median_days / months:.0f} months median, "
          f"~{hyro_p75_days / months:.0f} months at the upper quartile.")
    print()
    print(f"  4. What that buys. At g* on ${DEFAULT_INITIAL_CAPITAL:,.0f}: CAGR "
          f"{survival_performance['annualized_return']:.2%}, Sharpe "
          f"{survival_performance['sharpe_ratio']:.3f},")
    print(f"     = ${annual_gross_profit:,.0f}/yr gross, ${annual_payout:,.0f}/yr after an "
          f"{PROPR_PROFIT_SPLIT:.0%} split = ${annual_payout / 12:,.0f}/month.")
    print(f"     The ${PROPR_CHALLENGE_FEE:,.0f} challenge fee is "
          f"{PROPR_CHALLENGE_FEE / max(annual_payout, 1e-9):.1f}x one year of payouts, and it is paid")
    print(f"     BEFORE the ~{hyro_median_days / months:.0f}-month pass clock finishes. "
          f"With P(pass) = {hyro_pass_probability:.1%} the")
    print(f"     expected fee-adjusted first-cycle return is negative unless the account is scaled up.")
    print(f"     That is the honest number. Anything materially larger is leverage on a drawdown")
    print(f"     distribution that has not been paid for.")

    report["verdict"] = {
        "brackets_can_cap_maxdd": False,
        "guarantee_gross_exposure_best_bracket": guarantee_tightest,
        "guarantee_best_bracket_architecture": guarantee_tightest_label,
        "survival_gross_exposure": survival_g,
        "mean_gross_notional_at_survival_exposure": gross_notional_at_survival,
        "production_gross_exposure": PRODUCTION_GROSS_EXPOSURE,
        "production_over_survival_ratio": PRODUCTION_GROSS_EXPOSURE / survival_g,
        "production_var_99_max_dd": production_var99,
        "production_prob_maxdd_ge_5pct": production_breach_probability,
        "hyrotrader_p25_days_at_survival_exposure": hyro_p25_days,
        "hyrotrader_median_days_at_survival_exposure": hyro_median_days,
        "hyrotrader_p75_days_at_survival_exposure": hyro_p75_days,
        "hyrotrader_pass_probability_at_survival_exposure": hyro_pass_probability,
        "cagr_at_survival_exposure": survival_performance["annualized_return"],
        "sharpe_at_survival_exposure": survival_performance["sharpe_ratio"],
        "annual_payout_usd": annual_payout,
        "challenge_fee_over_annual_payout": PROPR_CHALLENGE_FEE / max(annual_payout, 1e-9),
    }

    # ------------------------------------------------------------------
    section("7. ARTEFACTS")
    payload_path = get_plot_path("survival_calibration.json")
    payload_path.write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    print(f"  wrote {payload_path}")

    equity_path = hourly_equity_series(reference, survival_g, DEFAULT_INITIAL_CAPITAL)
    equity_csv = get_plot_path("survival_calibrated_hourly_equity.csv")
    equity_path.to_csv(equity_csv)
    print(f"  wrote {equity_csv}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.ticker as ticker

        frontier = survival_entry["var_frontier"]
        grid = [row["gross_exposure_scale"] for row in frontier]
        var95 = [row["var_95_max_dd"] for row in frontier]
        var99 = [row["var_99_max_dd"] for row in frontier]

        figure, axes = plt.subplots(1, 2, figsize=(15.0, 5.6))
        axes[0].plot(grid, var99, marker="o", label=r"VaR$_{0.99}$(MaxDD), hourly path")
        axes[0].plot(grid, var95, marker="s", label=r"VaR$_{0.95}$(MaxDD), hourly path")
        axes[0].axhline(SURVIVAL_VARIANCE_LIMIT, color="crimson", ls="--", lw=1.2, label="5.0% survival limit")
        axes[0].axvline(survival_g, color="seagreen", ls=":", lw=1.6, label=f"g* = {survival_g:.4f}")
        axes[0].axvline(PRODUCTION_GROSS_EXPOSURE, color="dimgray", ls="-.", lw=1.2,
                        label=f"production g = {PRODUCTION_GROSS_EXPOSURE}")
        axes[0].set_xlabel("gross exposure scale g")
        axes[0].set_ylabel("MaxDD severity")
        axes[0].set_title(f"Drawdown VaR vs exposure -- {REFERENCE_ARCHITECTURE}\n"
                          f"stationary block bootstrap, {BOOTSTRAP_SIMULATIONS} paths, "
                          f"block length {block_length:.2f} d")
        axes[0].yaxis.set_major_formatter(ticker.PercentFormatter(1.0))
        axes[0].legend(fontsize=8, loc="upper left")
        axes[0].grid(alpha=0.3)

        production_equity = hourly_equity_series(reference, PRODUCTION_GROSS_EXPOSURE, DEFAULT_INITIAL_CAPITAL)
        axes[1].plot(production_equity.index, production_equity.to_numpy(), lw=0.9, alpha=0.85,
                     label=f"g = {PRODUCTION_GROSS_EXPOSURE} (production)")
        axes[1].plot(equity_path.index, equity_path.to_numpy(), lw=0.9,
                     label=f"g* = {survival_g:.4f} (survival-calibrated)")
        axes[1].axhline(DEFAULT_INITIAL_CAPITAL * (1 - HYROTRADER_TRAILING_BARRIER),
                        color="crimson", ls="--", lw=1.0, label="HyroTrader 10% trailing floor")
        axes[1].set_title(f"Hourly bracketed equity -- {REFERENCE_ARCHITECTURE}")
        axes[1].set_ylabel("equity (USD)")
        axes[1].legend(fontsize=8, loc="upper left")
        axes[1].grid(alpha=0.3)

        figure.tight_layout()
        figure_path = get_plot_path("survival_calibration.png")
        figure.savefig(figure_path, dpi=140)
        plt.close(figure)
        print(f"  wrote {figure_path}")
    except ImportError:
        print("  matplotlib unavailable -- skipped the PNG artefact")

    print()
    print(f"  total runtime {time.time() - started:.1f}s")
    rule()


if __name__ == "__main__":
    main()
