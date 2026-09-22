#!/usr/bin/env python3
"""Phase-0 factor-IC measurement on the PRODUCTION 10-asset universe.

Resolves the conflict between docs/advanced_quant_research.md §1 (3-asset
BTC/ETH/SOL, sigma~0.72) and docs/QUANTITATIVE_AUDIT_REPORT.md §3.1 (10-asset,
sigma~0.33, momentum/trend sign flips) by measuring forward cross-sectional
Spearman IC directly from the production data path.

Method (no reinvented math):
- Universe read from config/propr_classic_1step.yaml (never hardcoded twice).
- Daily panels via vectorflow.strategies.daily_multi_factor.
  extract_resampled_series(data, timeframe="1D") — the strategy's own resample.
- Factor expressions mirrored EXACTLY from compute_composite_scores
  (legacy momentum blend, SMA trend distance, inverted funding mean,
  volume-volatility dispersion) with the PRODUCTION windows from the same
  yaml (3/14/30/3/14), standardized with the imported
  cross_sectional_zscore.
- IC at day t = Spearman(factor(t), return t->t+1), i.e. forward returns via
  shift(-1). This is the correct measurement direction for an IC study, but
  it must NEVER be used to size a position at t (the sizing path uses
  factor(t-1) vs return(t), i.e. strictly causal settled data).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from vectorflow.core.config_manager import load_strategy_config
from vectorflow.core.data_loader import load_symbol as _load_symbol
from vectorflow.core.paths import get_artifact_path
from vectorflow.strategies.daily_multi_factor import (
    cross_sectional_zscore,
    extract_resampled_series,
)

# Documented sets under reconciliation (mean IC, std, t).
DOC_3ASSET = {
    "momentum": {"mean": 0.0098, "std": 0.7209, "t": 0.44},
    "trend": {"mean": 0.0191, "std": 0.7207, "t": 0.87},
    "funding": {"mean": 0.0079, "std": 0.7150, "t": 0.35},
    "volume_vol": {"mean": 0.0400, "std": 0.7242, "t": 1.81},
}
DOC_10ASSET = {
    "momentum": {"mean": -0.0087, "std": 0.3341, "t": -0.86},
    "trend": {"mean": -0.0037, "std": 0.3325, "t": -0.37},
    "funding": {"mean": 0.0297, "std": 0.3298, "t": 2.98},
    "volume_vol": {"mean": 0.0331, "std": 0.3364, "t": 3.25},
}


def build_factor_panels(closes, fundings, volumes, p):
    """Raw factor panels using compute_composite_scores' exact expressions."""
    lf, ls, tw = int(p["lookback_fast"]), int(p["lookback_slow"]), int(p["trend_window"])
    fw, vw = int(p["funding_window"]), int(p["volume_vol_window"])
    momentum = 0.5 * closes.pct_change(lf) + 0.5 * closes.pct_change(ls)
    sma = closes.rolling(tw).mean()
    trend = (closes - sma) / sma.replace(0, np.nan)
    funding = -fundings.rolling(fw).mean()
    volume_vol = volumes.pct_change().rolling(vw).std()
    return {
        "momentum": cross_sectional_zscore(momentum),
        "trend": cross_sectional_zscore(trend),
        "funding": cross_sectional_zscore(funding),
        "volume_vol": cross_sectional_zscore(volume_vol),
    }


def spearman_ic_series(factor: pd.DataFrame, fwd_returns: pd.DataFrame) -> pd.Series:
    """Cross-sectional Spearman IC per day; NaN where undefined (warmup)."""
    out = {}
    for ts in factor.index:
        f = factor.loc[ts].to_numpy(dtype=float)
        r = fwd_returns.loc[ts].to_numpy(dtype=float)
        mask = np.isfinite(f) & np.isfinite(r)
        if mask.sum() >= 3 and np.std(f[mask]) > 0 and np.std(r[mask]) > 0:
            rho, _ = stats.spearmanr(f[mask], r[mask])
            out[ts] = float(rho) if np.isfinite(rho) else np.nan
        else:
            out[ts] = np.nan
    return pd.Series(out).dropna()


def describe(ic: pd.Series) -> dict:
    n = len(ic)
    mean, std = float(ic.mean()), float(ic.std(ddof=1))
    t = mean / std * np.sqrt(n) if std > 0 else 0.0
    return {
        "n": n,
        "mean": mean,
        "std": std,
        "ir": mean / std if std > 0 else 0.0,
        "t": t,
        "p": float(2 * stats.t.sf(abs(t), n - 1)) if n > 1 else 1.0,
        "noise_signal": std / abs(mean) if mean != 0 else float("inf"),
        "lag1_autocorr": float(ic.autocorr(lag=1)) if n > 2 else float("nan"),
    }


def main() -> int:
    config = load_strategy_config("propr_classic_1step")
    params = config.get("parameters", {})
    universe = list(params["universe"])
    print(f"Universe ({len(universe)}): {universe}")

    data = {}
    for sym in universe:
        df = _load_symbol(sym)
        data[sym] = df

    closes, volumes, fundings = extract_resampled_series(data, timeframe="1D")
    print(f"Daily bars: {len(closes)} from {closes.index[0].date()} to {closes.index[-1].date()}")
    print(f"Factor windows (production): fast={params['lookback_fast']} slow={params['lookback_slow']} "
          f"trend={params['trend_window']} funding={params['funding_window']} vol={params['volume_vol_window']}")

    panels = build_factor_panels(closes, fundings, volumes, params)
    fwd = closes.pct_change().shift(-1)  # forward return t->t+1; measurement only, never for sizing
    ics = {name: spearman_ic_series(z, fwd) for name, z in panels.items()}

    idx = ics["momentum"].index
    cut = idx[int(len(idx) * 0.7)]
    oos_start = idx[idx > cut][0]
    windows = {
        "FULL": (idx[0], idx[-1]),
        "IS_70": (idx[0], cut),
        "OOS_30": (oos_start, idx[-1]),
    }
    print(f"IS boundary: <= {cut.date()} | OOS boundary: > {cut.date()}")

    ret = closes.pct_change()
    results: dict = {"windows": {}, "provenance": {
        "universe": universe,
        "windows_cfg": {k: params[k] for k in
                        ("lookback_fast", "lookback_slow", "trend_window", "funding_window", "volume_vol_window")},
        "n_daily_bars": len(closes),
        "date_range": [str(closes.index[0].date()), str(closes.index[-1].date())],
    }}
    for wname, (d0, d1) in windows.items():
        sub_rets = ret.loc[d0:d1]
        corr = sub_rets.corr().to_numpy(dtype=float)
        iu = np.triu_indices(len(universe), k=1)
        rho = float(np.nanmean(corr[iu]))
        n = len(universe)
        breadth = n / (1 + (n - 1) * rho) if rho > -1 / (n - 1) else float("nan")
        wres = {"dates": [str(d0.date()), str(d1.date())], "n_ic_days": 0,
                "factors": {}, "mean_pairwise_rho": rho, "effective_breadth": breadth}
        print(f"\n=== {wname} [{d0.date()} -> {d1.date()}]  rho={rho:+.4f}  N_eff={breadth:.2f} ===")
        print(f"{'factor':<12}{'mean':>9}{'std':>8}{'IR':>8}{'t':>8}{'p':>8}{'N/S':>8}{'lag1':>8}")
        for name, series in ics.items():
            part = series.loc[d0:d1]
            d = describe(part)
            wres["factors"][name] = d
            wres["n_ic_days"] = d["n"]
            print(f"{name:<12}{d['mean']:+.4f}{d['std']:8.4f}{d['ir']:+8.4f}"
                  f"{d['t']:+8.2f}{d['p']:8.3f}{d['noise_signal']:8.1f}{d['lag1_autocorr']:+8.3f}")
        results["windows"][wname] = wres

    print("\n=== RECONCILIATION (FULL-window measured vs documented) ===")
    print(f"{'factor':<12}{'measured':>9}{'doc3':>8}{'doc10':>8}{'agree?':>28}")
    full = results["windows"]["FULL"]["factors"]
    verdicts = {}
    for name in ("momentum", "trend", "funding", "volume_vol"):
        m = full[name]
        d3, d10 = DOC_3ASSET[name], DOC_10ASSET[name]
        agree3 = abs(m["mean"] - d3["mean"]) < 0.005 and abs(m["std"] - d3["std"]) < 0.05
        agree10 = abs(m["mean"] - d10["mean"]) < 0.005 and abs(m["std"] - d10["std"]) < 0.05
        verdict = ("10-asset" if agree10 else "") + ("+" if agree10 and agree3 else "") + ("3-asset" if agree3 else "")
        verdicts[name] = verdict or "NEITHER"
        print(f"{name:<12}{m['mean']:+.4f}{d3['mean']:+8.4f}{d10['mean']:+8.4f}{verdicts[name]:>28}")
    results["reconciliation"] = {
        "doc_3asset": DOC_3ASSET, "doc_10asset": DOC_10ASSET,
        "measured_full": {k: {"mean": v["mean"], "std": v["std"], "t": v["t"]}
                          for k, v in full.items()},
        "verdicts": verdicts,
    }
    sigmas = [full[k]["std"] for k in full]
    print(f"\nMeasured sigma per factor: {[f'{s:.4f}' for s in sigmas]} "
          f"-> {'~0.33 (10-asset regime)' if np.mean(sigmas) < 0.5 else '~0.72 (3-asset regime)'}")

    out_path = get_artifact_path("factor_ic_production.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nArtifact written to {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
