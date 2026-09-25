"""
Walk-forward model selection over candidate return streams (engine-agnostic).

Feed it daily returns of several candidates -- a parameter grid from a vectorbt exploration,
exact-engine runs of neighbouring settings, or Nautilus runs. For each fold the candidate is
chosen on the train window ONLY and recorded on the following non-overlapping test window; a
fixed baseline is evaluated on the same windows. Metrics come from vectorbt's returns accessor
(365-day year), so they match every other report in the repo.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional

import numpy as np
import pandas as pd
import vectorbt as vbt  # noqa: F401  (registers the .vbt accessor)

DEFAULT_IMPROVEMENT_SHARPE: float = 0.05
DEFAULT_IMPROVEMENT_DRAWDOWN: float = 0.03


def performance_metrics(daily_returns: pd.Series) -> Dict[str, float]:
    """Return metrics from vectorbt; `max_drawdown` is NEGATIVE (peak-to-trough)."""
    r = daily_returns.dropna()
    if len(r) < 2:
        return {"n_days": int(len(r)), "total_return": 0.0, "annualized_return": 0.0, "sharpe_ratio": 0.0,
                "sortino_ratio": 0.0, "max_drawdown": 0.0, "calmar_ratio": 0.0}
    acc = r.vbt.returns(freq="1D", year_freq="365 days")
    return {
        "n_days": int(len(r)),
        "total_return": float(acc.total()),
        "annualized_return": float(acc.annualized()),
        "sharpe_ratio": float(np.nan_to_num(acc.sharpe_ratio())),
        "sortino_ratio": float(np.nan_to_num(acc.sortino_ratio())),
        "max_drawdown": float(acc.max_drawdown()),
        "calmar_ratio": float(np.nan_to_num(acc.calmar_ratio())),
    }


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
    """Walk-forward model selection, strictly causal (see module docstring).

    The stitched curve is a model-SELECTION evaluation, not one tradable equity path: capital is
    flat at each test-window boundary. Walk-forward efficiency = test Sharpe of the selected
    candidates / their train Sharpe.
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
        raise ValueError(f"No walk-forward folds fit: {len(index)} bars with train={cfg.train_days}, test={cfg.test_days}.")
    select = selector or _default_selector(cfg.train_metric)

    folds: List[Dict[str, Any]] = []
    selected_parts, baseline_parts, test_spans = [], [], []
    for i, (tr_start, tr_end, te_end) in enumerate(bounds):
        train_slice = {k: v.iloc[tr_start:tr_end] for k, v in aligned.items()}
        chosen = select(train_slice)
        sel, base = aligned[chosen].iloc[tr_end:te_end], aligned[baseline].iloc[tr_end:te_end]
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
            "selected_test_sharpe": performance_metrics(sel)["sharpe_ratio"],
            "baseline_test_sharpe": performance_metrics(base)["sharpe_ratio"],
        })

    selected_curve, baseline_curve = pd.concat(selected_parts), pd.concat(baseline_parts)
    selected_summary = {**performance_metrics(selected_curve), "label": "walk_forward_selected"}
    baseline_summary = {**performance_metrics(baseline_curve), "label": f"always_{baseline}"}
    d_sharpe = selected_summary["sharpe_ratio"] - baseline_summary["sharpe_ratio"]
    d_dd = selected_summary["max_drawdown"] - baseline_summary["max_drawdown"]  # positive == improved
    improved = (d_sharpe > DEFAULT_IMPROVEMENT_SHARPE) or (
        d_dd > DEFAULT_IMPROVEMENT_DRAWDOWN and d_sharpe >= -DEFAULT_IMPROVEMENT_SHARPE
    )
    selection_counts: Dict[str, int] = {}
    for f in folds:
        selection_counts[f["selected"]] = selection_counts.get(f["selected"], 0) + 1
    train_sharpe = float(np.mean([f["train_metric"] for f in folds])) if cfg.train_metric == "sharpe_ratio" else float("nan")
    test_sharpe = float(np.mean([f["selected_test_sharpe"] for f in folds]))
    return {
        "config": {"train_days": cfg.train_days, "test_days": cfg.test_days, "step_days": cfg.step_days,
                   "train_metric": cfg.train_metric, "n_folds": len(folds), "baseline": baseline},
        "enough_folds": len(folds) >= cfg.min_folds,
        "folds": folds,
        "selection_frequency": selection_counts,
        "walk_forward": selected_summary,
        "baseline_policy": baseline_summary,
        "walk_forward_efficiency": test_sharpe / train_sharpe if train_sharpe > 0 else float("nan"),
        "delta_sharpe": float(d_sharpe),
        "delta_max_drawdown": float(d_dd),
        "folds_beating_baseline": int(sum(f["selected_test_return"] > f["baseline_test_return"] for f in folds)),
        "verdict": "WALK-FORWARD SELECTION BEATS BASELINE" if improved else "NO RELIABLE IMPROVEMENT OVER BASELINE",
        "stitched_index": [str(t) for t in selected_curve.index],
        "stitched_selected": [float(x) for x in selected_curve.to_numpy()],
        "stitched_baseline": [float(x) for x in baseline_curve.to_numpy()],
    }


__all__ = ["WalkForwardConfig", "performance_metrics", "walk_forward_select"]
