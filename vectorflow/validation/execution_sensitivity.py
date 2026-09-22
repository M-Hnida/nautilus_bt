#!/usr/bin/env python3
"""
Execution Sensitivity & Latency Robustness Engine
=================================================
Evaluates:
1. Fill Latency & Execution Delay: Measures alpha decay across additional execution lags (0, 1, 2, 4, 8 bars).
2. Friction & Slippage Breakeven Curve: Sweeps transaction costs (0.5x to 3.0x) to determine
   breakeven fee tolerance.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from vectorflow.utils.stats import annualized_sharpe, max_drawdown

DEFAULT_DELAY_BARS: Tuple[int, ...] = (0, 1, 2, 4, 8)
DEFAULT_FRICTION_MULTIPLIERS: Tuple[float, ...] = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
DEFAULT_BASE_FEE_RATE: float = 0.00055
DEFAULT_BASE_SLIPPAGE: float = 0.00010
DEFAULT_PERIODS_PER_YEAR: float = 365.25
# Realistic operational delay budget for the robustness verdict: a missed bar plus one
# extra bar of exchange/API outage. Larger delays are still swept and reported, but a
# daily-rebalanced book is not expected to survive an 8-bar stall as a *requirement*.
DEFAULT_ROBUSTNESS_HORIZON_BARS: int = 2
DEFAULT_LATENCY_DECAY_THRESHOLD: float = 0.70


def sharpe_standard_error(
    period_returns: np.ndarray,
    periods_per_year: float = DEFAULT_PERIODS_PER_YEAR,
) -> float:
    """
    Annualised standard error of the Sharpe ratio estimator under non-normal returns
    (Mertens 2002; Lo 2002 is the special case skew=0, kurt=3):

        SE(SR_p) = sqrt((1 - g3*SR_p + (g4 - 1)/4 * SR_p^2) / T)

    computed in *per-period* units, then annualised by sqrt(periods_per_year). Returns
    NaN when fewer than 3 observations are available. The formula assumes IID returns:
    under autocorrelation / volatility clustering the true SE is LARGER, so any
    "noise-dominated" verdict derived from it is, if anything, understated. Excess kurtosis is converted to raw
    kurtosis (g4 = excess + 3) as the formula requires.
    """
    r = np.asarray(period_returns, dtype=np.float64)
    r = r[np.isfinite(r)]
    n = len(r)
    if n < 3:
        return float("nan")
    sd = float(np.std(r, ddof=1))
    if sd <= 0.0:
        return float("nan")
    sr_p = float(np.mean(r)) / sd
    z = (r - np.mean(r)) / sd
    g3 = float(np.mean(z**3))
    g4 = float(np.mean(z**4))  # raw kurtosis (normal = 3)
    var_p = (1.0 - g3 * sr_p + (g4 - 1.0) / 4.0 * sr_p**2) / n
    if not np.isfinite(var_p) or var_p <= 0.0:
        return float("nan")
    return float(np.sqrt(var_p) * np.sqrt(periods_per_year))


def evaluate_execution_delay(
    portfolio_factory: Callable[[Any, Dict[str, Any]], Any],
    data: Any,
    base_parameters: Dict[str, Any],
    delays: Tuple[int, ...] = DEFAULT_DELAY_BARS,
    robustness_horizon_bars: int = DEFAULT_ROBUSTNESS_HORIZON_BARS,
    decay_threshold: float = DEFAULT_LATENCY_DECAY_THRESHOLD,
    periods_per_year: float = DEFAULT_PERIODS_PER_YEAR,
) -> Dict[str, Any]:
    """
    Evaluates alpha decay as execution delay increases.
    Tests whether the strategy relies on unrealistic instantaneous execution.

    Realism contract:
    - The robustness verdict is taken on the WORST Sharpe over every swept delay within
      `robustness_horizon_bars` (default: +2 bars), not on the single +1-bar point. A
      two-point ratio can land on a lucky draw of a noisy surface.
    - The annualised standard error of the baseline Sharpe (Mertens/Lo) is reported, and
      the full-grid Sharpe spread is expressed in SE units. When that spread is below
      2 SE the gate is `INCONCLUSIVE_NOISE_DOMINATED`: the sample cannot distinguish the
      swept lags, so `is_latency_robust=True` only means "no evidence of fragility", not
      a certified property. `is_monotonic_decay=False` flags a surface where slower
      execution *improves* results -- a symptom of lag-dependent, fragile timing.
    """
    delay_metrics: List[Dict[str, Any]] = []
    baseline_returns: Optional[np.ndarray] = None

    for delay in delays:
        params = dict(base_parameters)
        # Add delay to base execution_lag_bars
        current_lag = int(params.get("execution_lag_bars", 1))
        params["execution_lag_bars"] = current_lag + delay

        portfolio = portfolio_factory(data, params)
        equity = portfolio.value()
        if isinstance(equity, pd.DataFrame):
            equity = equity.sum(axis=1)

        daily_r = equity.pct_change().dropna()
        if baseline_returns is None:
            baseline_returns = daily_r.to_numpy(dtype=np.float64)
        sharpe = annualized_sharpe(daily_r, periods_per_year, ddof=1)
        total_ret = float((1.0 + daily_r).prod() - 1.0)

        max_dd = max_drawdown((1.0 + daily_r).cumprod())

        delay_metrics.append({
            "additional_delay_bars": int(delay),
            "total_lag_bars": int(params["execution_lag_bars"]),
            "sharpe_ratio": sharpe,
            "total_return": total_ret,
            "max_drawdown": max_dd,
        })

    baseline_sharpe = delay_metrics[0]["sharpe_ratio"]
    one_bar_sharpe = delay_metrics[1]["sharpe_ratio"] if len(delay_metrics) > 1 else baseline_sharpe
    latency_decay_ratio = one_bar_sharpe / max(baseline_sharpe, 1e-9)

    # Worst case within the realistic operational horizon (baseline point excluded).
    horizon_points = [
        m for m in delay_metrics
        if 0 < m["additional_delay_bars"] <= int(robustness_horizon_bars)
    ]
    if not horizon_points:
        horizon_points = delay_metrics[1:] or delay_metrics[:1]
    worst = min(horizon_points, key=lambda m: m["sharpe_ratio"])
    worst_case_sharpe = float(worst["sharpe_ratio"])
    worst_case_decay_ratio = worst_case_sharpe / max(baseline_sharpe, 1e-9)
    is_latency_robust = bool(
        worst_case_sharpe >= float(decay_threshold) * baseline_sharpe and worst_case_sharpe > 0.0
    )

    # Sampling-noise context: is the whole sweep even distinguishable from one number?
    se = sharpe_standard_error(
        baseline_returns if baseline_returns is not None else np.array([]), periods_per_year
    )
    all_sharpes = [m["sharpe_ratio"] for m in delay_metrics]
    grid_spread = float(max(all_sharpes) - min(all_sharpes))
    grid_spread_in_se = float(grid_spread / se) if np.isfinite(se) and se > 0 else float("nan")
    grid_min_sharpe = float(min(all_sharpes))
    is_monotonic_decay = bool(
        all(all_sharpes[i] >= all_sharpes[i + 1] - 1e-12 for i in range(len(all_sharpes) - 1))
    )
    # Fail closed when the strategy ignores `execution_lag_bars` (e.g. a hard-coded
    # `.shift(1)`): every swept lag then reproduces the identical equity path and a
    # ratio of exactly 1.0 would certify a test that never ran.
    all_returns_identical = bool(
        len(delay_metrics) > 1
        and all(
            abs(m["total_return"] - delay_metrics[0]["total_return"]) < 1e-12
            and abs(m["sharpe_ratio"] - delay_metrics[0]["sharpe_ratio"]) < 1e-12
            for m in delay_metrics[1:]
        )
    )
    if all_returns_identical:
        evidence_quality = "LAG_PARAMETER_NOT_HONORED"
        is_latency_robust = False
    elif not np.isfinite(grid_spread_in_se):
        evidence_quality = "UNKNOWN_SE"
    elif grid_spread_in_se < 2.0:
        evidence_quality = "INCONCLUSIVE_NOISE_DOMINATED"
    else:
        evidence_quality = "DISCRIMINATING"

    return {
        "baseline_sharpe": baseline_sharpe,
        "one_bar_delay_sharpe": one_bar_sharpe,
        "latency_decay_ratio": float(latency_decay_ratio),
        "robustness_horizon_bars": int(robustness_horizon_bars),
        "decay_threshold": float(decay_threshold),
        "worst_case_additional_delay_bars": int(worst["additional_delay_bars"]),
        "worst_case_sharpe": worst_case_sharpe,
        "worst_case_decay_ratio": float(worst_case_decay_ratio),
        "is_latency_robust": is_latency_robust,
        "baseline_sharpe_standard_error": float(se),
        "grid_min_sharpe": grid_min_sharpe,
        "grid_sharpe_spread": grid_spread,
        "grid_sharpe_spread_in_se": grid_spread_in_se,
        "is_monotonic_decay": is_monotonic_decay,
        "lag_parameter_honored": not all_returns_identical,
        "evidence_quality": evidence_quality,
        "delay_sweep": delay_metrics,
    }


def evaluate_friction_sensitivity(
    daily_returns: pd.Series,
    annual_turnover: float = 12.0,  # e.g. 12x account turnover per year
    multipliers: Tuple[float, ...] = DEFAULT_FRICTION_MULTIPLIERS,
    base_fee_rate: float = DEFAULT_BASE_FEE_RATE,
    base_slippage: float = DEFAULT_BASE_SLIPPAGE,
    returns_include_base_costs: bool = False,
) -> Dict[str, Any]:
    """
    Evaluates strategy resilience under increasing exchange transaction costs.
    Calculates the breakeven cost multiplier where strategy CAGR becomes zero.

    ``daily_returns`` are assumed gross by default. For a portfolio equity curve
    produced by VectorBT with fees and slippage already applied, set
    ``returns_include_base_costs=True`` so the 1.0x point is the observed net
    baseline and only the incremental cost above 1.0x is charged.
    """
    clean_r = daily_returns.dropna().to_numpy(dtype=np.float64)
    n_days = len(clean_r)
    years = max(n_days / 365.25, 1e-6)

    base_cost_per_trade = base_fee_rate + base_slippage
    # Daily cost drag based on turnover
    daily_turnover = annual_turnover / 365.25

    sweep_results: List[Dict[str, Any]] = []

    for mult in multipliers:
        cost_rate = base_cost_per_trade * mult
        if returns_include_base_costs:
            daily_drag = daily_turnover * base_cost_per_trade * (mult - 1.0)
            net_r = clean_r - daily_drag
        else:
            daily_drag = daily_turnover * cost_rate
            net_r = clean_r - daily_drag
        cum_eq = np.cumprod(1.0 + net_r)
        total_ret = float(cum_eq[-1] - 1.0)
        cagr = float((1.0 + total_ret) ** (1.0 / years) - 1.0) if total_ret > -1.0 else -1.0
        sharpe = annualized_sharpe(net_r, ddof=0)

        sweep_results.append({
            "multiplier": float(mult),
            "effective_cost_bps": float(cost_rate * 10000.0),
            "net_sharpe": sharpe,
            "net_cagr": cagr,
            "net_total_return": total_ret,
        })

    # Find breakeven multiplier where CAGR crosses zero.
    # Only interpolate when the grid actually brackets the crossing. If the strategy
    # stays profitable at the most expensive tested multiplier, the breakeven is
    # UNMEASURED (`None`, `breakeven_reached=False`) -- never extrapolate a sentinel.
    mults = [res["multiplier"] for res in sweep_results]
    cagrs = [res["net_cagr"] for res in sweep_results]

    breakeven_mult: Optional[float] = None
    breakeven_reached = False
    for i in range(len(cagrs) - 1):
        if cagrs[i] >= 0.0 and cagrs[i + 1] < 0.0:
            # Linear interpolation between the last profitable and first unprofitable step
            frac = cagrs[i] / (cagrs[i] - cagrs[i + 1])
            breakeven_mult = mults[i] + frac * (mults[i + 1] - mults[i])
            breakeven_reached = True
            break
    if not breakeven_reached and cagrs[0] < 0.0:
        # Already unprofitable at the cheapest tested cost: the breakeven lies at or
        # below the grid floor, clamped to 0.0 as an explicit conservative bound.
        breakeven_mult = 0.0
        breakeven_reached = True

    # Cost survival is decided directly from the curve at exactly 2.0x, so it stays
    # correct whether or not the breakeven itself was bracketed by the grid.
    two_x = next((res for res in sweep_results if abs(res["multiplier"] - 2.0) < 1e-9), None)
    survives_2x = bool(two_x["net_cagr"] > 0.0) if two_x is not None else bool(cagrs[-1] > 0.0)

    return {
        "base_cost_bps": float(base_cost_per_trade * 10000.0),
        "annual_turnover": float(annual_turnover),
        "returns_include_base_costs": bool(returns_include_base_costs),
        "breakeven_multiplier": None if breakeven_mult is None else float(breakeven_mult),
        "breakeven_cost_bps": (
            None if breakeven_mult is None else float(breakeven_mult * base_cost_per_trade * 10000.0)
        ),
        "breakeven_reached": bool(breakeven_reached),
        "survives_2x_costs": survives_2x,
        "friction_curve": sweep_results,
    }
