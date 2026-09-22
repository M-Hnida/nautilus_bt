#!/usr/bin/env python3
"""
Walk-Forward Factor Selection & Universe Breadth Study
======================================================
Replaces the single 60/40 in-sample/out-of-sample split (ONE test period,
which METHODOLOGY.md Rule 1.4 requires to be >= 10) with a rolling walk-forward
model-selection study, and additionally compares FIXED policies over the
out-of-sample test windows only.

Method (strictly causal):
1. Each candidate configuration is run once through the REAL strategy engine
   (`vectorflow.strategies` registry -> create_portfolio), including the
   .shift(execution_lag_bars) causal lag, CPPI gearing, fees and slippage.
   This yields one net daily return series per candidate.
2. For each fold, `select` is chosen using ONLY the preceding train window
   (Sharpe on train). The selected candidate's returns are recorded on the
   immediately-following, NON-OVERLAPPING test window.
3. Test windows are concatenated into a stitched walk-forward curve.

Two distinct questions are answered:
  A. Walk-forward SELECTION: can trailing factor performance be used to pick a
     factor set that beats always using the baseline? (This is the honest test
     of "can we re-weight factors in real time?")
  B. FIXED policies: over the concatenated test windows only, does any single
     fixed factor set dominate the baseline out-of-sample?
     NOTE: picking a winner from B is itself a selection made ON the evaluation
     set, so B is reported as a diagnostic, not as validated evidence.

Universe note: `extract_resampled_series` builds the close panel with
`.dropna()`, so any asset with a shorter history truncates the WHOLE panel.
The `expanded` universe below therefore contains only the 26 symbols with full
2023-09 coverage; TIAUSDT / ORDIUSDT / WIFUSDT are excluded for that reason.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vectorflow.backtest.data import load_universe_data
from vectorflow.core.config_manager import load_strategy_config
from vectorflow.core.paths import get_artifact_path
from vectorflow.strategies import get_strategy

STRATEGY_NAME = "residual_fip_multi_factor"
TRAIN_DAYS = 365
TEST_DAYS = 60
STEP_DAYS = TEST_DAYS  # non-overlapping test windows
TRADING_DAYS = 365

# Full-history symbols only (>= 2023-09-09), see module docstring.
EXPANDED_SYMBOLS = [
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "DOGEUSDT", "AVAXUSDT", "NEARUSDT",
    "LINKUSDT", "BNBUSDT", "ADAUSDT", "APTUSDT", "AAVEUSDT", "ARBUSDT",
    "ATOMUSDT", "BCHUSDT", "DOTUSDT", "FILUSDT", "INJUSDT", "LDOUSDT",
    "LTCUSDT", "OPUSDT", "RUNEUSDT", "SEIUSDT", "SUIUSDT", "TRXUSDT",
    "UNIUSDT", "XRPUSDT",
]

CANDIDATES: Dict[str, dict] = {
    "baseline (all 4)": {},
    "drop funding": {"disabled_factors": ("funding",)},
    "drop momentum": {"disabled_factors": ("momentum",)},
    "drop trend": {"disabled_factors": ("trend",)},
    "drop momentum+trend": {"disabled_factors": ("momentum", "trend")},
    "drop funding+momentum+trend": {"disabled_factors": ("momentum", "trend", "funding")},
    "drop volume_vol": {"disabled_factors": ("volume_vol",)},
    "drop momentum+trend+volume_vol": {"disabled_factors": ("momentum", "trend", "volume_vol")},
}


def sharpe(returns: pd.Series) -> float:
    if len(returns) < 2:
        return 0.0
    std = returns.std()
    if not np.isfinite(std) or std <= 0:
        return 0.0
    return float(returns.mean() / std * np.sqrt(TRADING_DAYS))


def max_dd(returns: pd.Series) -> float:
    if returns.empty:
        return 0.0
    curve = (1.0 + returns).cumprod()
    return float((curve / curve.cummax() - 1.0).min())


def run_candidates(engine, data, base_params: dict) -> Dict[str, pd.Series]:
    series: Dict[str, pd.Series] = {}
    for label, override in CANDIDATES.items():
        params = dict(base_params)
        params.update(override)
        portfolio = engine(data, params)
        value = portfolio.value()
        if isinstance(value, pd.DataFrame):
            value = value.sum(axis=1)
        series[label] = value.pct_change().fillna(0.0)
        print(f"  ran {label:<32} bars={len(value)}  final={value.iloc[-1]:,.2f}")
    return series


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--universe", choices=["config", "expanded"], default="config")
    args = parser.parse_args()

    cfg = load_strategy_config(STRATEGY_NAME) or {}
    base_params = dict(cfg.get("parameters", {}))

    if args.universe == "expanded":
        cfg = dict(cfg)
        cfg["csv_path"] = [f"{s}_1h_futures_with_funding.csv" for s in EXPANDED_SYMBOLS]
        base_params["universe"] = list(EXPANDED_SYMBOLS)

    n_assets = len(cfg.get("csv_path", []))
    print(f"Config: {STRATEGY_NAME}  universe={args.universe} ({n_assets} assets)  "
          f"timeframe={base_params.get('timeframe')}  exec_lag={base_params.get('execution_lag_bars')}")

    data = load_universe_data(STRATEGY_NAME, time_range=None, config=cfg)
    engine = get_strategy(STRATEGY_NAME)

    print("\nRunning candidate configurations through the real engine (cached data):")
    cand_rets = run_candidates(engine, data, base_params)

    index = None
    for s in cand_rets.values():
        index = s.index if index is None else index.intersection(s.index)
    cand_rets = {k: v.reindex(index).fillna(0.0) for k, v in cand_rets.items()}
    n = len(index)
    print(f"\nAligned index: {n} daily bars  {index[0].date()} -> {index[-1].date()}")

    baseline_label = "baseline (all 4)"
    folds: List[dict] = []
    wf_parts, base_parts = [], []
    test_spans: List[tuple] = []

    start = 0
    while start + TRAIN_DAYS + TEST_DAYS <= n:
        tr = slice(start, start + TRAIN_DAYS)
        te = slice(start + TRAIN_DAYS, start + TRAIN_DAYS + TEST_DAYS)
        train_scores = {label: sharpe(r.iloc[tr]) for label, r in cand_rets.items()}
        best = max(
            train_scores,
            key=lambda k: (round(train_scores[k], 4), -len(CANDIDATES[k].get("disabled_factors", ()))),
        )
        sel, base = cand_rets[best].iloc[te], cand_rets[baseline_label].iloc[te]
        wf_parts.append(sel)
        base_parts.append(base)
        test_spans.append((start + TRAIN_DAYS, start + TRAIN_DAYS + TEST_DAYS))
        folds.append({
            "fold": len(folds) + 1,
            "train": f"{index[tr][0].date()}->{index[tr][-1].date()}",
            "test": f"{index[te][0].date()}->{index[te][-1].date()}",
            "selected": best,
            "train_sharpe": round(train_scores[best], 3),
            "wf_test_ret": round(float((1.0 + sel).prod() - 1.0), 4),
            "base_test_ret": round(float((1.0 + base).prod() - 1.0), 4),
        })
        start += STEP_DAYS

    wf, base = pd.concat(wf_parts), pd.concat(base_parts)

    print("\n" + "=" * 112)
    print("A. WALK-FORWARD SELECTION (train 365d -> test 60d, non-overlapping)")
    print("=" * 112)
    print(pd.DataFrame(folds).to_string(index=False))

    n_folds = len(folds)
    print(f"\nIndependent test periods: {n_folds}  (METHODOLOGY.md Rule 1.4 requires >= 10): "
          f"{'PASS' if n_folds >= 10 else 'FAIL'}")

    def summarise(r: pd.Series, label: str) -> dict:
        per_window = [(1.0 + r.iloc[i:i + TEST_DAYS]).prod() - 1.0
                      for i in range(0, len(r) - TEST_DAYS + 1, TEST_DAYS)]
        return {
            "label": label,
            "compounded_ret": float((1.0 + r).prod() - 1.0),
            "mean_window_ret": float(np.mean(per_window)) if per_window else 0.0,
            "sharpe": sharpe(r),
            "max_dd": max_dd(r),
        }

    wf_s, base_s = summarise(wf, "walk-forward selected"), summarise(base, "always baseline")
    for s in (wf_s, base_s):
        print(f"  {s['label']:<22} compounded={s['compounded_ret']:+8.2%}  "
              f"mean_window={s['mean_window_ret']:+7.2%}  sharpe={s['sharpe']:6.3f}  maxDD={s['max_dd']:+7.2%}")
    d_sharpe = wf_s["sharpe"] - base_s["sharpe"]
    d_dd = wf_s["max_dd"] - base_s["max_dd"]  # positive == drawdown improved
    wins = sum(1 for f in folds if f["wf_test_ret"] > f["base_test_ret"])
    beats = (d_sharpe > 0.05) or (d_dd > 0.03 and d_sharpe >= -0.05)
    verdict = "WALK-FORWARD SELECTION BEATS FIXED BASELINE" if beats else "NO RELIABLE IMPROVEMENT OVER FIXED BASELINE"
    print(f"\n  dSharpe={d_sharpe:+.3f}  dMaxDD={d_dd:+.2%}pp  folds beating baseline: {wins}/{n_folds}")
    print(f"  VERDICT: {verdict}")

    # B. Fixed policies over the concatenated test windows only.
    mask = np.zeros(n, dtype=bool)
    for a, b in test_spans:
        mask[a:b] = True
    print("\n" + "=" * 112)
    print("B. FIXED POLICIES, OUT-OF-SAMPLE TEST WINDOWS ONLY (diagnostic; winner is selected ON the eval set)")
    print("=" * 112)
    fixed = {}
    for label, r in cand_rets.items():
        sub = r.iloc[mask]
        fixed[label] = summarise(sub, label)
    for label, s in sorted(fixed.items(), key=lambda kv: -kv[1]["sharpe"]):
        mark = "  <-- baseline" if label == baseline_label else ""
        print(f"  {label:<32} ret={s['compounded_ret']:+8.2%}  sharpe={s['sharpe']:6.3f}  maxDD={s['max_dd']:+7.2%}{mark}")

    freq: Dict[str, int] = {}
    for f in folds:
        freq[f["selected"]] = freq.get(f["selected"], 0) + 1
    print("\n  Selection frequency:")
    for label, count in sorted(freq.items(), key=lambda kv: -kv[1]):
        print(f"    {label:<34} {count}/{n_folds}")

    out = {
        "strategy": STRATEGY_NAME,
        "universe": args.universe,
        "n_assets": n_assets,
        "train_days": TRAIN_DAYS,
        "test_days": TEST_DAYS,
        "n_folds": n_folds,
        "rule_1_4_satisfied": n_folds >= 10,
        "folds": folds,
        "selection_frequency": freq,
        "walk_forward": wf_s,
        "always_baseline": base_s,
        "d_sharpe": d_sharpe,
        "d_max_dd": d_dd,
        "selection_verdict": verdict,
        "fixed_policies_oos": fixed,
    }
    path = get_artifact_path(f"walkforward_factor_selection_{args.universe}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        json.dump(out, fh, indent=2, default=str)
    print(f"\nArtifact written to {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
