#!/usr/bin/env python3
"""
Plots for the Engine-Agnostic Validation Suite
==============================================
Renders the dicts produced by `vectorflow.validation.oos_suite` in BOTH formats:

- Interactive HTML via Plotly (`plotly_dark`, matching `vectorflow.visualization.plotters`)
- Static PNG via Matplotlib (`Agg`), matching `scripts/generate_all_indicators_plot.py`

Scope note: `plotters.py` already has `_plot_single_asset_walkforward`,
`_plot_multi_asset_walkforward` and `plot_path_mc_results`, but those consume the
older `walk_forward.run_walkforward_analysis` / `path_randomization` result shapes
and emit HTML only. These functions consume the `oos_suite` shapes and emit both
formats. Nothing in `plotters.py` is replaced or modified.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

PLOTLY_TEMPLATE = "plotly_dark"
ACCENT = "#00d1ff"
ACCENT_ALT = "#ff6b6b"
MUTED = "#8a94a6"


def _ensure_parent(path: Union[str, Path]) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _save(fig_plotly: go.Figure, fig_mpl: plt.Figure, html_path: Any, png_path: Any) -> Dict[str, str]:
    """Persist both figure variants and close the matplotlib one."""
    written: Dict[str, str] = {}
    if html_path is not None:
        p = _ensure_parent(html_path)
        fig_plotly.write_html(str(p))
        written["html"] = str(p)
    if png_path is not None:
        p = _ensure_parent(png_path)
        fig_mpl.savefig(str(p), dpi=140, bbox_inches="tight", facecolor=fig_mpl.get_facecolor())
        written["png"] = str(p)
    plt.close(fig_mpl)
    return written


def _equity_from_returns(returns: np.ndarray) -> np.ndarray:
    return np.cumprod(1.0 + np.asarray(returns, dtype=float))


# =====================================================================
# Validation suite: OOS degradation + Monte Carlo + prop barrier
# =====================================================================
def plot_validation_suite(
    suite: Dict[str, Any],
    html_path: Optional[Union[str, Path]] = None,
    png_path: Optional[Union[str, Path]] = None,
) -> Dict[str, str]:
    """
    2x2 panel: equity with IS/OOS split, Monte Carlo equity fan, simulated
    terminal drawdown distribution, and prop-barrier outcome probabilities.
    """
    label = suite.get("label", "strategy")
    engine = suite.get("engine", "unknown")
    returns = np.asarray(suite.get("returns", []), dtype=float)
    index = suite.get("index", list(range(len(returns))))
    equity = _equity_from_returns(returns) * 100.0

    oos = suite["oos_split"]
    mc = suite["monte_carlo"]
    barrier = mc["prop_barrier"]
    fan = mc["equity_fan_percentiles"]
    dd_hist = mc["terminal_drawdown_histogram"]

    split_date = oos["split_date"]
    split_i = index.index(split_date) if split_date in index else int(len(index) * 0.6)

    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=(
            "Equity (index = 100) with IS/OOS split",
            f"Monte Carlo equity fan, {mc['horizon_days']}d "
            f"({mc['n_simulations']} paths, E[block]={mc['mean_block_length_days']:.1f}d)",
            "Simulated terminal max drawdown",
            "Prop barrier outcomes",
        ),
    )

    fig.add_trace(
        go.Scatter(x=index, y=equity, mode="lines", name="realized",
                   line=dict(color=ACCENT, width=2)),
        row=1, col=1,
    )
    if 0 < split_i < len(index):
        fig.add_vline(x=index[split_i], line_dash="dash", line_color=MUTED, row=1, col=1)

    horizon_x = list(range(1, mc["horizon_days"] + 1))
    for q, colour in (("5", MUTED), ("25", ACCENT_ALT), ("50", ACCENT), ("75", ACCENT_ALT), ("95", MUTED)):
        if q in fan:
            fig.add_trace(
                go.Scatter(x=horizon_x, y=fan[q], mode="lines", name=f"p{q}",
                           line=dict(color=colour, width=1.5 if q in ("5", "95") else 2)),
                row=1, col=2,
            )

    dd_edges = np.asarray(dd_hist["edges"], dtype=float) * 100.0
    fig.add_trace(
        go.Bar(x=(dd_edges[:-1] + dd_edges[1:]) / 2.0, y=dd_hist["counts"],
               name="paths", marker_color=ACCENT_ALT),
        row=2, col=1,
    )
    for value, text in (
        (mc["terminal_drawdown"]["median"] * 100.0, "median"),
        (mc["terminal_drawdown"]["var_95"] * 100.0, "VaR95"),
        (mc["terminal_drawdown"]["var_99"] * 100.0, "VaR99"),
    ):
        fig.add_vline(x=value, line_dash="dot", line_color=ACCENT,
                      annotation_text=text, row=2, col=1)

    fig.add_trace(
        go.Bar(
            x=["pass", "ruin", "undecided"],
            y=[barrier["pass_probability"], barrier["ruin_probability"], barrier["undecided_probability"]],
            marker_color=[ACCENT, ACCENT_ALT, MUTED], name="probability",
        ),
        row=2, col=2,
    )

    fig.update_layout(
        template=PLOTLY_TEMPLATE, height=900,
        title=f"Validation Suite: {label} (engine={engine})<br>"
              f"<sub>OOS Sharpe degradation ratio "
              f"{oos['sharpe_degradation_ratio']:.2f} | P(pass)={barrier['pass_probability']:.1%}"
              f" | P(ruin)={barrier['ruin_probability']:.1%}</sub>",
        showlegend=True,
    )
    fig.update_xaxes(title_text="date", row=1, col=1)
    fig.update_yaxes(title_text="index", row=1, col=1)
    fig.update_xaxes(title_text="simulated day", row=1, col=2)
    fig.update_yaxes(title_text="equity (index)", row=1, col=2)
    fig.update_xaxes(title_text="max drawdown (%)", row=2, col=1)
    fig.update_yaxes(title_text="paths", row=2, col=1)
    fig.update_yaxes(title_text="probability", row=2, col=2)

    mfig, axes = plt.subplots(2, 2, figsize=(14, 9))
    mfig.suptitle(f"Validation Suite: {label} (engine={engine})", fontsize=13)

    ax = axes[0, 0]
    x = pd_dates(index) if _looks_like_dates(index) else np.arange(len(index))
    ax.plot(x, equity, color=ACCENT, lw=1.8)
    if 0 < split_i < len(index):
        ax.axvline(x[split_i], ls="--", color=MUTED)
        ax.text(x[split_i], ax.get_ylim()[1], " OOS start", color=MUTED, va="top", fontsize=8)
    ax.set_title("Equity (index = 100) with IS/OOS split")
    ax.grid(alpha=0.25)

    ax = axes[0, 1]
    for q, colour in (("5", MUTED), ("25", ACCENT_ALT), ("50", ACCENT), ("75", ACCENT_ALT), ("95", MUTED)):
        if q in fan:
            ax.plot(horizon_x, fan[q], color=colour, lw=1.4, label=f"p{q}")
    ax.set_title(f"Monte Carlo equity fan ({mc['horizon_days']}d)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    ax = axes[1, 0]
    ax.bar((dd_edges[:-1] + dd_edges[1:]) / 2.0, dd_hist["counts"],
           width=np.diff(dd_edges)[0] * 0.9, color=ACCENT_ALT)
    for value in (mc["terminal_drawdown"]["median"] * 100.0,
                  mc["terminal_drawdown"]["var_95"] * 100.0,
                  mc["terminal_drawdown"]["var_99"] * 100.0):
        ax.axvline(value, ls=":", color=ACCENT)
    ax.set_title("Simulated terminal max drawdown (%)")
    ax.grid(alpha=0.25)

    ax = axes[1, 1]
    probs = [barrier["pass_probability"], barrier["ruin_probability"], barrier["undecided_probability"]]
    ax.bar(["pass", "ruin", "undecided"], probs, color=[ACCENT, ACCENT_ALT, MUTED])
    for i, p in enumerate(probs):
        ax.text(i, p, f"{p:.1%}", ha="center", va="bottom", fontsize=9)
    ax.set_title("Prop barrier outcomes")
    ax.grid(alpha=0.25)

    mfig.tight_layout()
    return _save(fig, mfig, html_path, png_path)


# =====================================================================
# Walk-forward selection
# =====================================================================
def plot_walk_forward_selection(
    wf: Dict[str, Any],
    html_path: Optional[Union[str, Path]] = None,
    png_path: Optional[Union[str, Path]] = None,
) -> Dict[str, str]:
    """
    2x2 panel: per-fold selected vs baseline test return, train vs test Sharpe,
    stitched walk-forward equity against the baseline policy, and selection frequency.
    """
    folds = wf["folds"]
    cfg = wf["config"]
    fold_labels = [f"F{f['fold']}" for f in folds]
    sel_ret = [f["selected_test_return"] * 100.0 for f in folds]
    base_ret = [f["baseline_test_return"] * 100.0 for f in folds]
    train_metric = [f["train_metric"] for f in folds]
    test_sharpe = [f["selected_test_sharpe"] for f in folds]
    freq = wf["selection_frequency"]

    stitched_sel = _equity_from_returns(np.asarray(wf["stitched_selected"], dtype=float)) * 100.0
    stitched_base = _equity_from_returns(np.asarray(wf["stitched_baseline"], dtype=float)) * 100.0

    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=(
            "Per-fold test return: selected vs baseline",
            "Train metric vs selected test Sharpe",
            "Stitched walk-forward equity (test windows only)",
            "Selection frequency",
        ),
    )
    fig.add_trace(go.Bar(x=fold_labels, y=sel_ret, name="WF selected", marker_color=ACCENT), row=1, col=1)
    fig.add_trace(go.Bar(x=fold_labels, y=base_ret, name="baseline", marker_color=MUTED), row=1, col=1)

    fig.add_trace(
        go.Scatter(x=train_metric, y=test_sharpe, mode="markers+text", text=fold_labels,
                   textposition="top center", marker=dict(color=ACCENT, size=9), name="folds"),
        row=1, col=2,
    )
    fig.add_hline(y=0.0, line_dash="dash", line_color=MUTED, row=1, col=2)

    fig.add_trace(go.Scatter(y=stitched_sel, mode="lines", name="WF selected",
                             line=dict(color=ACCENT, width=2)), row=2, col=1)
    fig.add_trace(go.Scatter(y=stitched_base, mode="lines", name="baseline",
                             line=dict(color=MUTED, width=2)), row=2, col=1)

    fig.add_trace(
        go.Bar(x=list(freq.keys()), y=list(freq.values()), marker_color=ACCENT, name="picks"),
        row=2, col=2,
    )

    fig.update_layout(
        template=PLOTLY_TEMPLATE, height=900,
        title=f"Walk-Forward Selection ({cfg['n_folds']} folds, "
              f"train={cfg['train_days']}d, test={cfg['test_days']}d)<br>"
              f"<sub>{wf['verdict']} | dSharpe={wf['delta_sharpe']:+.3f} | "
              f"folds beating baseline {wf['folds_beating_baseline']}/{cfg['n_folds']}</sub>",
    )
    fig.update_xaxes(title_text="fold", row=1, col=1)
    fig.update_yaxes(title_text="return (%)", row=1, col=1)
    fig.update_xaxes(title_text=f"train {cfg['train_metric']}", row=1, col=2)
    fig.update_yaxes(title_text="test Sharpe", row=1, col=2)
    fig.update_yaxes(title_text="index", row=2, col=1)
    fig.update_xaxes(title_text="candidate", row=2, col=2, tickangle=-30)

    mfig, axes = plt.subplots(2, 2, figsize=(14, 9))
    mfig.suptitle(f"Walk-Forward Selection ({cfg['n_folds']} folds)", fontsize=13)

    ax = axes[0, 0]
    pos = np.arange(len(folds))
    ax.bar(pos - 0.2, sel_ret, width=0.4, color=ACCENT, label="WF selected")
    ax.bar(pos + 0.2, base_ret, width=0.4, color=MUTED, label="baseline")
    ax.set_xticks(pos)
    ax.set_xticklabels(fold_labels)
    ax.set_title("Per-fold test return (%)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    ax = axes[0, 1]
    ax.scatter(train_metric, test_sharpe, color=ACCENT)
    for t, s, lb in zip(train_metric, test_sharpe, fold_labels):
        ax.annotate(lb, (t, s), fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.axhline(0.0, ls="--", color=MUTED)
    ax.set_xlabel(f"train {cfg['train_metric']}")
    ax.set_ylabel("test Sharpe")
    ax.set_title("Train metric vs selected test Sharpe")
    ax.grid(alpha=0.25)

    ax = axes[1, 0]
    ax.plot(stitched_sel, color=ACCENT, lw=1.8, label="WF selected")
    ax.plot(stitched_base, color=MUTED, lw=1.8, label="baseline")
    ax.set_title("Stitched walk-forward equity (index = 100)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    ax = axes[1, 1]
    ax.bar(range(len(freq)), list(freq.values()), color=ACCENT)
    ax.set_xticks(range(len(freq)))
    ax.set_xticklabels(list(freq.keys()), rotation=30, ha="right", fontsize=7)
    ax.set_title("Selection frequency")
    ax.grid(alpha=0.25)

    mfig.tight_layout()
    return _save(fig, mfig, html_path, png_path)


def _looks_like_dates(values) -> bool:
    if not values:
        return False
    head = str(values[0])
    return len(head) >= 10 and head[4] == "-"


def pd_dates(values):
    import pandas as pd

    return pd.to_datetime(list(values))
