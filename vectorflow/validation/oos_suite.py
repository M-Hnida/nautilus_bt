#!/usr/bin/env python3
"""
Engine-Agnostic Walk-Forward / Monte Carlo / OOS Validation Suite
=================================================================
One reusable layer for out-of-sample analysis that does NOT care which backtest
engine produced the numbers. Feed it a daily return (or equity) series from
VectorBT, from the NautilusTrader event-driven engine, or from live fills, and
you get the same analysis:

1. `run_oos_split`        - chronological IS/OOS split with degradation ratios.
2. `walk_forward_select`  - rolling walk-forward model selection over an
                            arbitrary set of candidate return series, with
                            strictly train-only selection and non-overlapping
                            test windows (METHODOLOGY.md Rule 1.4 wants >= 10).
3. `monte_carlo_analysis` - stationary block-bootstrap (Politis & Romano 1994)
                            with Politis & White (2004) automatic block length,
                            plus prop-firm knock-out barrier ruin modelling.
4. `run_validation_suite` - all of the above behind a single call.

Statistical provenance: the bootstrap and barrier simulations are NOT
reimplemented here. They delegate to the repo's already-audited primitives in
`vectorflow.validation.quant_validator`, so the numbers remain comparable with
every existing artifact. The only extra computation is the explicit percentile
fan used for plotting, which draws from the same
`stationary_block_resample`.

Conventions:
- Returns are simple daily returns. Annualization uses 365 calendar days for
  crypto (24/7 markets), matching the rest of the repo.
- Metrics are reported in plain dicts so results serialize straight to JSON.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from vectorflow.validation.quant_validator import (
    PROP_DAILY_LOSS_DEFAULT,
    PROP_STATIC_BARRIER_DEFAULT,
    PROP_TARGET_DEFAULT,
    estimate_optimal_block_length,
    run_bootstrap_monte_carlo,
    run_prop_barrier_monte_carlo,
    stationary_block_resample,
)

ANNUALIZATION_DAYS: float = 365.0
DEFAULT_OOS_FRACTION: float = 0.40
DEFAULT_MC_SIMULATIONS: int = 2000
DEFAULT_MC_HORIZON_DAYS: int = 365
DEFAULT_IMPROVEMENT_SHARPE: float = 0.05
DEFAULT_IMPROVEMENT_DRAWDOWN: float = 0.03


# =====================================================================
# Adapters: turn any engine's output into a daily return series
# =====================================================================
def _to_series(value: Any) -> pd.Series:
    """Coerce a DataFrame (multi-column) or Series into a single equity series."""
    if isinstance(value, pd.DataFrame):
        value = value.sum(axis=1)
    if not isinstance(value, pd.Series):
        value = pd.Series(value)
    return value.astype(float)


def daily_returns_from_equity(equity: Any) -> pd.Series:
    """Daily simple returns from an equity curve (VectorBT value() or Nautilus totals)."""
    series = _to_series(equity).dropna()
    return series.pct_change().fillna(0.0).rename("returns")


def daily_returns_from_weights(asset_returns: pd.DataFrame, weights: pd.DataFrame) -> pd.Series:
    """
    Net daily returns from target weights and asset returns.

    Weights MUST already be shifted by the caller if execution lag is required;
    this helper applies no lag of its own so the causal convention stays explicit
    at the call site rather than hidden here.
    """
    aligned = weights.reindex(columns=asset_returns.columns).fillna(0.0)
    return (aligned * asset_returns.reindex(aligned.index)).sum(axis=1).rename("returns")


# =====================================================================
# Metrics
# =====================================================================
def annualized_return(daily_returns: pd.Series) -> float:
    r = daily_returns.dropna()
    if r.empty:
        return 0.0
    growth = float((1.0 + r).prod())
    years = len(r) / ANNUALIZATION_DAYS
    if years <= 0 or growth <= 0:
        return 0.0
    return growth ** (1.0 / years) - 1.0


def sharpe_ratio(daily_returns: pd.Series) -> float:
    r = daily_returns.dropna()
    if len(r) < 2:
        return 0.0
    std = float(r.std())
    if not np.isfinite(std) or std <= 0:
        return 0.0
    return float(r.mean() / std * np.sqrt(ANNUALIZATION_DAYS))


def sortino_ratio(daily_returns: pd.Series) -> float:
    r = daily_returns.dropna()
    if len(r) < 2:
        return 0.0
    downside = r[r < 0]
    if downside.empty:
        return 0.0
    dd = float(np.sqrt((downside ** 2).mean()))
    if dd <= 0:
        return 0.0
    return float(r.mean() / dd * np.sqrt(ANNUALIZATION_DAYS))


def max_drawdown(daily_returns: pd.Series) -> float:
    """Peak-to-trough max drawdown, returned as a NEGATIVE number."""
    r = daily_returns.dropna()
    if r.empty:
        return 0.0
    curve = (1.0 + r).cumprod()
    return float((curve / curve.cummax() - 1.0).min())


def calmar_ratio(daily_returns: pd.Series) -> float:
    dd = abs(max_drawdown(daily_returns))
    if dd <= 0:
        return 0.0
    return annualized_return(daily_returns) / dd


def performance_metrics(daily_returns: pd.Series) -> Dict[str, float]:
    r = daily_returns.dropna()
    if r.empty:
        return {
            "n_days": 0, "total_return": 0.0, "annualized_return": 0.0,
            "annualized_volatility": 0.0, "sharpe_ratio": 0.0, "sortino_ratio": 0.0,
            "max_drawdown": 0.0, "calmar_ratio": 0.0, "win_rate": 0.0,
            "worst_day": 0.0, "best_day": 0.0,
        }
    return {
        "n_days": int(len(r)),
        "total_return": float((1.0 + r).prod() - 1.0),
        "annualized_return": annualized_return(r),
        "annualized_volatility": float(r.std() * np.sqrt(ANNUALIZATION_DAYS)),
        "sharpe_ratio": sharpe_ratio(r),
        "sortino_ratio": sortino_ratio(r),
        "max_drawdown": max_drawdown(r),
        "calmar_ratio": calmar_ratio(r),
        "win_rate": float((r > 0).mean()),
        "worst_day": float(r.min()),
        "best_day": float(r.max()),
    }


# =====================================================================
# 1. Chronological OOS split
# =====================================================================
def run_oos_split(
    daily_returns: pd.Series,
    oos_fraction: float = DEFAULT_OOS_FRACTION,
) -> Dict[str, Any]:
    """
    Split returns chronologically into IS/OOS and measure degradation.

    Degradation ratio = OOS Sharpe / IS Sharpe. A ratio well below 1.0 is the
    signature of an overfit in-sample result; a negative ratio means the edge
    inverted. The ratio is only meaningful when the IS Sharpe is positive.
    """
    if not 0.0 < oos_fraction < 1.0:
        raise ValueError(f"oos_fraction must be in (0, 1), got {oos_fraction}.")

    r = daily_returns.dropna()
    if len(r) < 10:
        raise ValueError(f"Insufficient history for an OOS split: {len(r)} observations.")

    split = int(len(r) * (1.0 - oos_fraction))
    is_returns, oos_returns = r.iloc[:split], r.iloc[split:]
    is_metrics, oos_metrics = performance_metrics(is_returns), performance_metrics(oos_returns)

    is_sharpe = is_metrics["sharpe_ratio"]
    degradation = float(oos_metrics["sharpe_ratio"] / is_sharpe) if is_sharpe > 0 else float("nan")

    return {
        "oos_fraction": oos_fraction,
        "split_date": str(r.index[split]) if isinstance(r.index, pd.DatetimeIndex) else split,
        "in_sample": is_metrics,
        "out_of_sample": oos_metrics,
        "sharpe_degradation_ratio": degradation,
        "in_sample_period": [
            str(r.index[0]) if isinstance(r.index, pd.DatetimeIndex) else 0,
            str(r.index[split - 1]) if isinstance(r.index, pd.DatetimeIndex) else split - 1,
        ],
        "out_of_sample_period": [
            str(r.index[split]) if isinstance(r.index, pd.DatetimeIndex) else split,
            str(r.index[-1]) if isinstance(r.index, pd.DatetimeIndex) else len(r) - 1,
        ],
    }


# =====================================================================
# 2. Walk-forward model selection (engine-agnostic)
# =====================================================================
@dataclass
class WalkForwardConfig:
    """Rolling walk-forward window geometry, in daily bars."""

    train_days: int = 365
    test_days: int = 60
    step_days: Optional[int] = None
    min_folds: int = 10
    train_metric: str = "sharpe_ratio"

    def __post_init__(self) -> None:
        if self.step_days is None:
            self.step_days = self.test_days

    def fold_bounds(self, n: int) -> List[tuple]:
        bounds, start = [], 0
        while start + self.train_days + self.test_days <= n:
            bounds.append((start, start + self.train_days, start + self.train_days + self.test_days))
            start += int(self.step_days)
        return bounds


def _default_selector(train_metric: str) -> Callable[[Mapping[str, pd.Series]], str]:
    """Pick the candidate with the best train-window metric; ties go to the first name."""

    def select(train_slice: Mapping[str, pd.Series]) -> str:
        scores = {name: performance_metrics(s)[train_metric] for name, s in train_slice.items()}
        return max(scores, key=lambda k: (round(scores[k], 4), -list(scores).index(k)))

    return select


def walk_forward_select(
    candidate_returns: Mapping[str, pd.Series],
    config: Optional[WalkForwardConfig] = None,
    baseline: Optional[str] = None,
    selector: Optional[Callable[[Mapping[str, pd.Series]], str]] = None,
) -> Dict[str, Any]:
    """
    Walk-forward model selection, strictly causal.

    For each fold the candidate is chosen using ONLY the preceding train window;
    the chosen candidate's returns are then recorded on the immediately following,
    NON-OVERLAPPING test window. `baseline` (defaults to the first candidate) is
    evaluated on the identical test windows so the comparison is apples-to-apples.

    The returned stitched curve is a model-SELECTION evaluation, not a single
    tradable equity path: it assumes flat capital at each test-window boundary.
    Both a compounded and a mean-per-window return are reported for that reason.
    """
    if not candidate_returns:
        raise ValueError("candidate_returns must contain at least one series.")

    cfg = config or WalkForwardConfig()
    names = list(candidate_returns)
    baseline = baseline or names[0]
    if baseline not in candidate_returns:
        raise ValueError(f"baseline '{baseline}' is not one of the candidates: {names}")

    index = None
    for s in candidate_returns.values():
        index = s.index if index is None else index.intersection(s.index)
    if index is None or len(index) == 0:
        raise ValueError("Candidate series share no common index.")
    aligned = {k: v.reindex(index).fillna(0.0) for k, v in candidate_returns.items()}

    bounds = cfg.fold_bounds(len(index))
    if not bounds:
        raise ValueError(
            f"No walk-forward folds fit: {len(index)} bars with train={cfg.train_days}, "
            f"test={cfg.test_days}."
        )
    select = selector or _default_selector(cfg.train_metric)

    folds: List[Dict[str, Any]] = []
    selected_parts: List[pd.Series] = []
    baseline_parts: List[pd.Series] = []
    test_spans: List[tuple] = []

    for i, (tr_start, tr_end, te_end) in enumerate(bounds):
        train_slice = {k: v.iloc[tr_start:tr_end] for k, v in aligned.items()}
        chosen = select(train_slice)
        sel = aligned[chosen].iloc[tr_end:te_end]
        base = aligned[baseline].iloc[tr_end:te_end]
        selected_parts.append(sel)
        baseline_parts.append(base)
        test_spans.append((tr_end, te_end))
        folds.append({
            "fold": i + 1,
            "train_start": str(index[tr_start]), "train_end": str(index[tr_end - 1]),
            "test_start": str(index[tr_end]), "test_end": str(index[te_end - 1]),
            "selected": chosen,
            "train_metric": performance_metrics(train_slice[chosen])[cfg.train_metric],
            "selected_test_return": float((1.0 + sel).prod() - 1.0),
            "baseline_test_return": float((1.0 + base).prod() - 1.0),
            "selected_test_sharpe": sharpe_ratio(sel),
            "baseline_test_sharpe": sharpe_ratio(base),
        })

    selected_curve = pd.concat(selected_parts)
    baseline_curve = pd.concat(baseline_parts)

    def _stitched(r: pd.Series, label: str) -> Dict[str, Any]:
        windows = [
            float((1.0 + r.iloc[a:b]).prod() - 1.0)
            for a, b in ((i, i + cfg.test_days) for i in range(0, len(r) - cfg.test_days + 1, cfg.test_days))
        ]
        m = performance_metrics(r)
        m["label"] = label
        m["mean_window_return"] = float(np.mean(windows)) if windows else 0.0
        return m

    selected_summary = _stitched(selected_curve, "walk_forward_selected")
    baseline_summary = _stitched(baseline_curve, f"always_{baseline}")

    d_sharpe = selected_summary["sharpe_ratio"] - baseline_summary["sharpe_ratio"]
    d_dd = selected_summary["max_drawdown"] - baseline_summary["max_drawdown"]  # positive == improved
    wins = sum(1 for f in folds if f["selected_test_return"] > f["baseline_test_return"])
    improved = (d_sharpe > DEFAULT_IMPROVEMENT_SHARPE) or (
        d_dd > DEFAULT_IMPROVEMENT_DRAWDOWN and d_sharpe >= -DEFAULT_IMPROVEMENT_SHARPE
    )

    selection_counts: Dict[str, int] = {}
    for f in folds:
        selection_counts[f["selected"]] = selection_counts.get(f["selected"], 0) + 1

    # Fixed policies over the concatenated test windows (diagnostic only: the
    # winner of this table is selected ON the evaluation set, so it is NOT
    # validated evidence and must not be treated as such).
    mask = np.zeros(len(index), dtype=bool)
    for a, b in test_spans:
        mask[a:b] = True
    fixed_policies = {
        name: performance_metrics(s.iloc[mask]) for name, s in aligned.items()
    }

    return {
        "config": {
            "train_days": cfg.train_days, "test_days": cfg.test_days,
            "step_days": cfg.step_days, "train_metric": cfg.train_metric,
            "n_folds": len(folds), "baseline": baseline,
        },
        "rule_1_4_satisfied": len(folds) >= cfg.min_folds,
        "folds": folds,
        "selection_frequency": selection_counts,
        "walk_forward": selected_summary,
        "baseline_policy": baseline_summary,
        "delta_sharpe": float(d_sharpe),
        "delta_max_drawdown": float(d_dd),
        "folds_beating_baseline": int(wins),
        "verdict": (
            "WALK-FORWARD SELECTION BEATS BASELINE" if improved
            else "NO RELIABLE IMPROVEMENT OVER BASELINE"
        ),
        "fixed_policies_oos": fixed_policies,
        "stitched_index": [str(t) for t in selected_curve.index],
        "stitched_selected": [float(x) for x in selected_curve.to_numpy()],
        "stitched_baseline": [float(x) for x in baseline_curve.to_numpy()],
    }


# =====================================================================
# 3. Monte Carlo (block bootstrap + prop barrier)
# =====================================================================
def _histogram(values: np.ndarray, bins: int = 30) -> Dict[str, List[float]]:
    """Compact histogram for plotting/serialization (edges + counts)."""
    counts, edges = np.histogram(np.asarray(values, dtype=float), bins=bins)
    return {"edges": [float(e) for e in edges], "counts": [int(c) for c in counts]}


def monte_carlo_analysis(
    daily_returns: pd.Series,
    n_simulations: int = DEFAULT_MC_SIMULATIONS,
    horizon_days: int = DEFAULT_MC_HORIZON_DAYS,
    seed: int = 42,
    target_profit_pct: float = PROP_TARGET_DEFAULT,
    barrier_drawdown_pct: float = PROP_STATIC_BARRIER_DEFAULT,
    is_static_drawdown: bool = True,
    daily_loss_limit_pct: float = PROP_DAILY_LOSS_DEFAULT,
) -> Dict[str, Any]:
    """
    Stationary block-bootstrap Monte Carlo plus prop-firm barrier ruin model.

    Summary statistics delegate to the repo's audited
    `run_bootstrap_monte_carlo` / `run_prop_barrier_monte_carlo`. The percentile
    fan returned here is built from the same `stationary_block_resample` and is
    intended for plotting, not as a substitute for those summaries.
    """
    r = daily_returns.dropna()
    if len(r) < 30:
        raise ValueError(f"Insufficient history for Monte Carlo: {len(r)} observations.")

    block_length = estimate_optimal_block_length(r.to_numpy(dtype=float))

    bootstrap = run_bootstrap_monte_carlo(
        daily_returns=r, n_simulations=n_simulations, seed=seed, mean_block_length=block_length
    )
    barrier = run_prop_barrier_monte_carlo(
        daily_returns=r, target_profit_pct=target_profit_pct,
        barrier_drawdown_pct=barrier_drawdown_pct, is_static_drawdown=is_static_drawdown,
        n_simulations=n_simulations, horizon_days=horizon_days, seed=seed,
        mean_block_length=block_length,
    )

    # Percentile fan for plotting, drawn from the validated resampler.
    rng = np.random.default_rng(seed)
    empirical = r.to_numpy(dtype=float)
    paths = np.empty((n_simulations, horizon_days), dtype=float)
    for i in range(n_simulations):
        paths[i] = stationary_block_resample(empirical, horizon_days, block_length, rng)
    equity_paths = np.cumprod(1.0 + paths, axis=1)
    bands = {
        str(q): [float(x) for x in np.percentile(equity_paths, q, axis=0)]
        for q in (5, 25, 50, 75, 95)
    }

    # Terminal drawdown distribution (peak-to-trough on each simulated path).
    peaks = np.maximum.accumulate(equity_paths, axis=1)
    dd = ((equity_paths - peaks) / peaks).min(axis=1)

    # Simulated Sharpe distribution, for plotting alongside the audited summary.
    path_means = paths.mean(axis=1)
    path_stds = paths.std(axis=1)
    sim_sharpes = np.divide(
        path_means, path_stds, out=np.zeros_like(path_means), where=path_stds > 0
    ) * np.sqrt(ANNUALIZATION_DAYS)

    return {
        "mean_block_length_days": block_length,
        "n_simulations": n_simulations,
        "horizon_days": horizon_days,
        "seed": seed,
        "bootstrap": bootstrap,
        "prop_barrier": barrier,
        "daily_loss_limit_pct": daily_loss_limit_pct,
        "equity_fan_percentiles": bands,
        "terminal_drawdown": {
            "median": float(np.median(dd)),
            "var_95": float(np.percentile(dd, 5.0)),
            "var_99": float(np.percentile(dd, 1.0)),
        },
        "terminal_drawdown_histogram": _histogram(dd),
        "simulated_sharpe_histogram": _histogram(sim_sharpes),
    }


# =====================================================================
# 4. One-call suite
# =====================================================================
def run_validation_suite(
    daily_returns: pd.Series,
    label: str = "strategy",
    oos_fraction: float = DEFAULT_OOS_FRACTION,
    n_simulations: int = DEFAULT_MC_SIMULATIONS,
    horizon_days: int = DEFAULT_MC_HORIZON_DAYS,
    seed: int = 42,
    engine: str = "unknown",
) -> Dict[str, Any]:
    """Run OOS degradation + block-bootstrap Monte Carlo + prop barrier ruin in one call."""
    r = daily_returns.dropna()
    return {
        "label": label,
        "engine": engine,
        "full_sample": performance_metrics(r),
        "oos_split": run_oos_split(r, oos_fraction=oos_fraction),
        "monte_carlo": monte_carlo_analysis(
            r, n_simulations=n_simulations, horizon_days=horizon_days, seed=seed
        ),
        "index": [str(t) for t in r.index],
        "returns": [float(x) for x in r.to_numpy()],
    }
