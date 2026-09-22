#!/usr/bin/env python3
"""PRE-REGISTERED falsification run: intraday liquidation-flush mean reversion.

Single-shot experiment. Grid = 4 configs, selected on IS only (highest IS
net Sharpe). ONE OOS touch of the selected config. No re-tuning.
Barriers follow intraday_brackets.py conventions: 6% static floor off $25k
($23,500); 3% daily loss as an equity touch from the 00:00 UTC SOD baseline.
"""
# ruff: noqa: F841
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from vectorflow.core.data_loader import load_symbol as _load_symbol
from vectorflow.validation.quant_validator import (
    estimate_optimal_block_length,
    stationary_block_resample,
)
from vectorflow.validation.prop_score import compute_prop_score
from vectorflow.strategies.liquidation_flush_reversion import (
    GRID,
    FlushConfig,
    compute_flush_signal,
    run_book,
)

SYMBOLS = ("BTCUSDT", "ETHUSDT")
CAPITAL = 25000.0
STATIC_FLOOR = 23500.0
FLOOR_FRAC = STATIC_FLOOR / CAPITAL          # 0.94
DAILY_LIMIT = 0.03
TARGET = 0.10
IS_FRAC = 0.70
N_BOOT = 2000
BOOT_SEED = 42


def load_aligned() -> dict:
    data = {}
    for s in SYMBOLS:
        df = _load_symbol(s)
        data[s] = df.sort_index()
    common = data[SYMBOLS[0]].index.intersection(data[SYMBOLS[1]].index)
    return {s: data[s].loc[common] for s in SYMBOLS}


def split_days(index: pd.DatetimeIndex):
    days = index.floor("1D").unique()
    cut = days[int(len(days) * IS_FRAC)]
    return days, cut


def day_frames(equity: pd.Series, days) -> pd.DataFrame:
    """Per-day open/close/min/max ratios vs the 00:00 UTC SOD baseline."""
    eq = equity.dropna()
    recs = []
    for d in days:
        seg = eq[eq.index.floor("1D") == d]
        if len(seg) == 0:
            continue
        sod = float(seg.iloc[0])
        recs.append({
            "day": d,
            "sod": sod,
            "close_ratio": float(seg.iloc[-1] / sod),
            "min_ratio": float(seg.min() / sod),   # equity-TOUCH worst
            "max_ratio": float(seg.max() / sod),
        })
    return pd.DataFrame(recs).set_index("day")


def summarize_touch(equity: pd.Series, days) -> dict:
    """Hourly-touch convention metrics on a $25k-scaled hourly path."""
    dfr = day_frames(equity / equity.iloc[0] * CAPITAL, days)
    eq = equity / equity.iloc[0]
    peak = np.maximum.accumulate(eq.to_numpy())
    max_dd = float(np.min(eq.to_numpy() / peak - 1.0))
    worst_day = float(np.min(dfr["min_ratio"].to_numpy() - 1.0))
    close_rets = dfr["close_ratio"].to_numpy() - 1.0
    return {
        "max_dd": max_dd,
        "worst_day": worst_day,
        "max_daily_gain_close": float(np.max(close_rets)),
        "n_days": len(dfr),
        "dfr": dfr,
    }


def summarize_close(equity: pd.Series, days) -> dict:
    dfr = day_frames(equity / equity.iloc[0] * CAPITAL, days)
    closes = dfr["close_ratio"].to_numpy()
    cum = np.cumprod(closes)  # close-to-close equity indexed to start
    peak = np.maximum.accumulate(cum)
    mu, sd = float(np.mean(closes - 1.0)), float(np.std(closes - 1.0, ddof=1))
    return {
        "max_dd": float(np.min(cum / peak - 1.0)),
        "worst_day": float(np.min(closes - 1.0)),
        "sharpe_ann": float(mu / sd * np.sqrt(365.0)) if sd > 0 else 0.0,
        "net_ret": float(cum[-1] - 1.0),
        "ev_per_day": float(mu),
    }


def bootstrap_barriers(dfr: pd.DataFrame) -> dict:
    """Stationary day-block bootstrap with HOURLY-touch barrier checks."""
    close_rets = dfr["close_ratio"].to_numpy() - 1.0
    bl = estimate_optimal_block_length(close_rets)
    n = len(dfr)
    mins = dfr["min_ratio"].to_numpy()
    maxs = dfr["max_ratio"].to_numpy()
    closes = dfr["close_ratio"].to_numpy()
    rng = np.random.default_rng(BOOT_SEED)
    idx_paths = np.stack(
        [stationary_block_resample(np.arange(n, dtype=float), n, bl, rng).astype(int) % n
         for _ in range(N_BOOT)]
    )
    passed = ruin = 0
    pass_days = []
    for path in idx_paths:
        eq = 1.0
        done = False
        for k, j in enumerate(path, 1):
            day_open = eq
            if day_open * mins[j] < FLOOR_FRAC or mins[j] - 1.0 <= -DAILY_LIMIT:
                ruin += 1
                done = True
                break
            eq = day_open * closes[j]
            if eq < FLOOR_FRAC:
                ruin += 1
                done = True
                break
            if day_open * maxs[j] >= 1.0 + TARGET or eq >= 1.0 + TARGET:
                passed += 1
                pass_days.append(k)
                done = True
                break
        # undecided paths: neither pass nor ruin within horizon
    pass_prob = passed / N_BOOT
    ruin_prob = ruin / N_BOOT
    median_days = float(np.median(pass_days)) if pass_days else float("inf")
    return {
        "pass_prob": pass_prob, "ruin_prob": ruin_prob,
        "median_days": median_days, "block_len": float(bl),
    }


def main() -> None:
    data = load_aligned()
    days, cut = split_days(data[SYMBOLS[0]].index)
    is_days = days[days < cut]
    oos_days = days[days >= cut]
    print(f"universe={list(SYMBOLS)} days={len(days)} IS={len(is_days)} OOS={len(oos_days)} split={cut.date()}")
    print(f"trial count: {len(GRID)} configs (pre-declared; no OOS tuning)")

    # ---- IS grid (4 configs) ----
    is_rows = []
    for cfg in GRID:
        n_sig = sum(int(compute_flush_signal(data[s].loc[data[s].index.floor('1D').isin(is_days)], cfg).sum())
                    for s in SYMBOLS)
        eq, trades = run_book({s: data[s].loc[data[s].index.floor("1D").isin(is_days)] for s in SYMBOLS}, cfg)
        n_tr = sum(len(v) for v in trades.values())
        t = summarize_touch(eq, is_days)
        c = summarize_close(eq, is_days)
        is_rows.append({"cfg": cfg, "signals": n_sig, "trades": n_tr,
                        "net": c["net_ret"], "sharpe": c["sharpe_ann"],
                        "maxdd_touch": t["max_dd"], "worst_touch": t["worst_day"]})
        print(f"IS cfg M={cfg.volume_mult:.1f} dthr={cfg.downmove_thresh:.3f}: "
              f"signals={n_sig} trades={n_tr} net={c['net_ret']:+.3%} "
              f"sharpe={c['sharpe_ann']:+.3f} maxDD_touch={t['max_dd']:.3%} worst_touch={t['worst_day']:.3%}")

    tradable = [r for r in is_rows if r["trades"] > 0 and np.isfinite(r["sharpe"])]
    if not tradable:
        print("VERDICT: KILL (no data) -- zero tradeable configs on IS; spec unsupported, not forced.")
        return
    best = max(tradable, key=lambda r: r["sharpe"])
    cfg: FlushConfig = best["cfg"]
    print(f"IS-selected config: M={cfg.volume_mult:.1f} dthr={cfg.downmove_thresh:.3f} "
          f"(highest IS Sharpe {best['sharpe']:+.3f})")

    # ---- ONE OOS touch ----
    oos_data = {s: data[s].loc[data[s].index.floor("1D").isin(oos_days)] for s in SYMBOLS}
    eq, trades = run_book(oos_data, cfg)
    n_tr = sum(len(v) for v in trades.values())
    t = summarize_touch(eq, oos_days)
    c = summarize_close(eq, oos_days)
    dfr = t["dfr"]
    boot = bootstrap_barriers(dfr)
    scored = compute_prop_score([{
        "key": "liq_flush", "pass_prob": boot["pass_prob"],
        "max_dd": abs(t["max_dd"]), "worst_day": abs(t["worst_day"]),
        "median_days": boot["median_days"] if np.isfinite(boot["median_days"]) else 1e9,
        "max_daily_gain": t["max_daily_gain_close"],
    }])[0]

    print(f"\nOOS trades={n_tr} (BTC={len(trades['BTCUSDT'])} ETH={len(trades['ETHUSDT'])})")
    print(f"OOS hourly-TOUCH : worst_day={t['worst_day']:.3%} maxDD={t['max_dd']:.3%}")
    print(f"OOS close-to-close: worst_day={c['worst_day']:.3%} maxDD={c['max_dd']:.3%} "
          f"net={c['net_ret']:+.3%} EV/day={c['ev_per_day']:+.5f} Sharpe(diag)={c['sharpe_ann']:+.3f}")
    print(f"bootstrap (stationary, bl={boot['block_len']:.2f}d, {N_BOOT} paths, seed {BOOT_SEED}): "
          f"P(pass)={boot['pass_prob']:.1%} P(ruin)={boot['ruin_prob']:.1%} "
          f"median_days={'inf' if not np.isfinite(boot['median_days']) else f'{boot['median_days']:.0f}'}")
    print(f"Q_prop={scored['q_prop']:.4f} passed={scored['passed']} failed={scored['failed_constraints']}")
    deg = c["sharpe_ann"] / best["sharpe"] if best["sharpe"] != 0 else float("nan")
    print(f"IS->OOS Sharpe degradation ratio: {deg:+.3f} (IS {best['sharpe']:+.3f} -> OOS {c['sharpe_ann']:+.3f})")

    kills = []
    if t["worst_day"] <= -DAILY_LIMIT or t["max_dd"] <= -(1.0 - FLOOR_FRAC):
        kills.append("barrier breach (worst_day<=-3% or maxDD<=-6%)")
    if boot["pass_prob"] < 0.50:
        kills.append(f"P(pass)={boot['pass_prob']:.1%} < 50%")
    if not (c["net_ret"] > 0 and c["sharpe_ann"] > 0):
        kills.append(f"non-positive OOS EV (net={c['net_ret']:+.3%}, Sharpe={c['sharpe_ann']:+.3f})")
    if not np.isfinite(boot["median_days"]) or boot["median_days"] > 180:
        kills.append("median days to +10% > 180 at survival (unit-gear) sizing")
    print("VERDICT: " + ("KILL -- " + "; ".join(kills) if kills else "PASS -- all kill criteria survived"))
    print("causal check: entry series = signal.shift(1) (see run_sleeve); fills at bar t+1 open, never same-bar.")


if __name__ == "__main__":
    main()
