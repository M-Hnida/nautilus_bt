#!/usr/bin/env python3
"""PRE-REGISTERED carry-dispersion falsification run (single shot).

Winner selected on IS only (unit-book net Sharpe). ONE OOS touch.
Barriers as absorbing intraday touches on the hourly path (Propr Classic
1-Step: $23,500 static floor, -3% daily equity-touch off 00:00 UTC SOD,
+10% target). Bootstrap: 2000-path Politis-Romano stationary blocks,
seed 42.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from vectorflow.core.data_loader import load_symbol as _load_symbol
from vectorflow.validation.funding_ledger import apply_funding
from vectorflow.validation.intraday_brackets import (
    build_hourly_ohlc,
    simulate_bracket_execution,
)
from vectorflow.validation.prop_score import compute_prop_score
from vectorflow.validation.quant_validator import (
    estimate_optimal_block_length,
    stationary_block_resample,
)
from vectorflow.strategies.carry_dispersion import (
    ASSETS,
    FEE_RATE,
    FUNDING_MARK_HOURS,
    GEAR,
    GRID,
    SLIPPAGE,
    CarryConfig,
    build_carry_weights,
    daily_funding_frame,
    top_bottom_quintiles,
)

CAPITAL = 25000.0
FLOOR_FRAC = 23500.0 / CAPITAL
DAILY_LIMIT = 0.03
TARGET = 0.10
IS_END = "2025-03-31"
OOS_START = "2025-04-01"
OOS_END = "2026-09-06"
N_BOOT = 2000
BOOT_SEED = 42
COST_RATE = FEE_RATE + SLIPPAGE

oos_touches = 0


def load_inner() -> dict:
    data = {}
    for sym in ASSETS:
        key = f"{sym}USDT"
        df = _load_symbol(key)
        data[key] = df.sort_index()
    common = None
    for df in data.values():
        common = df.index if common is None else common.intersection(df.index)
    common = common[common >= pd.Timestamp("2023-09-09", tz="UTC")]
    return {k: v.loc[common] for k, v in data.items()}


def geared_hourly_path(sim, w_exec: pd.DataFrame, fund_marks: pd.DataFrame,
                       day_index: pd.DatetimeIndex):
    """Gear-0.30 hourly equity (start=1.0) with costs via unit linearity + funding steps.

    Price/cost path reuses the simulator's unit-scale linearity
    (equity_g = G[d]*(1+g*u[d,h]), fees embedded in unit day factors).
    Funding uses the funding_ledger (apply_funding) on executed weights and
    is distributed across the day's 8h marks pro-rata to mark rates.
    """
    g = GEAR
    n = sim.n_days
    E = sim.day_open_equities
    f_day = np.empty(n)
    f_day[:-1] = E[1:] / np.maximum(E[:-1], 1e-12)
    f_day[-1] = 1.0 + sim.unit_intraday_paths[-1, -1]
    G = np.empty(n + 1)
    G[0] = 1.0
    for d in range(n):
        G[d + 1] = G[d] * (1.0 + g * (f_day[d] - 1.0))
    hourly = np.empty(n * 24)
    for d in range(n):
        hourly[d * 24:(d + 1) * 24] = G[d] * (1.0 + g * sim.unit_intraday_paths[d])
    hour_index = sim.hour_index

    # Funding ledger call (daily, executed weights at gear scale).
    alloc = (w_exec * g).reindex(day_index).fillna(0.0)
    fund_ret, _, fund_summary = apply_funding(alloc, fund_marks)

    # Distribute each day's ledger funding across its 8h marks.
    path = hourly.copy()
    # apply_funding returns a tz-naive index; match days accordingly.
    fund_ret.index = pd.DatetimeIndex(pd.to_datetime(fund_ret.index, utc=True))
    for di, d in enumerate(day_index):
        fr = float(fund_ret.reindex([d]).fillna(0.0).iloc[0]) if len(fund_ret) else 0.0
        if fr == 0.0:
            continue
        day_rates = {}
        for h in FUNDING_MARK_HOURS:
            ts = d + pd.Timedelta(hours=h)
            if ts in fund_marks_hourly.index:
                day_rates[h] = float(fund_marks_hourly.loc[ts].mean())
        tot = sum(day_rates.values())
        if tot == 0.0:
            path[di * 24:(di + 1) * 24] -= G[di] * fr / 24.0  # flat fallback
            continue
        cum = 0.0
        for h in sorted(day_rates):
            cum += day_rates[h] / tot
            lo = di * 24 + (h if h > 0 else 0)
            if h == 0:
                path[di * 24:(di + 1) * 24] -= G[di] * fr * (day_rates[0] / tot)
            else:
                path[lo:(di + 1) * 24] -= G[di] * fr * (day_rates[h] / tot)
    equity = pd.Series(path, index=hour_index, name="equity_frac")
    return equity, fund_summary


def day_segments(equity: pd.Series, days) -> pd.DataFrame:
    recs = []
    for d in days:
        seg = equity[equity.index.floor("1D") == d]
        if len(seg) == 0:
            continue
        sod = float(seg.iloc[0])
        recs.append({"day": d, "close": float(seg.iloc[-1] / sod),
                     "min": float(seg.min() / sod), "max": float(seg.max() / sod)})
    return pd.DataFrame(recs).set_index("day")


def touch_metrics(equity: pd.Series, days) -> dict:
    dfr = day_segments(equity, days)
    # Hourly-path MaxDD must be measured on the PERIOD slice only, not the
    # full-history series the caller passes in.
    lo, hi = days[0], days[-1] + pd.Timedelta(days=1)
    sub = equity[(equity.index >= lo) & (equity.index < hi)]
    eq = (sub / sub.iloc[0]).to_numpy()
    peak = np.maximum.accumulate(eq)
    closes = dfr["close"].to_numpy()
    cum = np.cumprod(closes)
    cpeak = np.maximum.accumulate(cum)
    mu, sd = float(np.mean(closes - 1.0)), float(np.std(closes - 1.0, ddof=1))
    return {"dfr": dfr,
            "max_dd_touch": float(np.min(eq / peak - 1.0)),
            "worst_touch": float(np.min(dfr["min"].to_numpy() - 1.0)),
            "max_dd_close": float(np.min(cum / cpeak - 1.0)),
            "worst_close": float(np.min(closes - 1.0)),
            "net": float(cum[-1] - 1.0),
            "ev_day": float(mu),
            "sharpe": float(mu / sd * np.sqrt(365.0)) if sd > 0 else 0.0,
            "max_gain": float(np.max(closes - 1.0))}


def bootstrap(dfr: pd.DataFrame, horizon: int | None = None) -> dict:
    n = len(dfr)
    H = horizon or n
    bl = estimate_optimal_block_length((dfr["close"].to_numpy() - 1.0))
    mins, maxs, closes = (dfr["min"].to_numpy(), dfr["max"].to_numpy(),
                          dfr["close"].to_numpy())
    rng = np.random.default_rng(BOOT_SEED)
    idx = np.arange(n, dtype=float)
    passed = ruin = 0
    pass_days = []
    for _ in range(N_BOOT):
        path = stationary_block_resample(idx, H, bl, rng).astype(int) % n
        eq = 1.0
        for k, j in enumerate(path, 1):
            if eq * mins[j] < FLOOR_FRAC or mins[j] - 1.0 <= -DAILY_LIMIT:
                ruin += 1
                break
            eq *= closes[j]
            if eq < FLOOR_FRAC:
                ruin += 1
                break
            if eq >= 1.0 + TARGET or (eq / closes[j]) * maxs[j] >= 1.0 + TARGET:
                passed += 1
                pass_days.append(k)
                break
    return {"pass_prob": passed / N_BOOT, "ruin_prob": ruin / N_BOOT,
            "median_days": float(np.median(pass_days)) if pass_days else float("inf"),
            "block_len": float(bl)}


def persistence(funding_daily: pd.DataFrame, days, label: str) -> dict:
    sub = funding_daily.loc[funding_daily.index.isin(days)].dropna(how="all")
    xs = sub.std(axis=1).dropna().to_numpy()
    ar1 = float(np.corrcoef(xs[:-1], xs[1:])[0, 1]) if len(xs) > 2 else float("nan")
    top, bot = top_bottom_quintiles(sub)
    def persist(m: pd.DataFrame) -> float:
        a, b = m.iloc[:-1].to_numpy(bool), m.iloc[1:].to_numpy(bool)
        return float((a & b).sum() / max(a.sum(), 1))
    chance = 5.0 / len(sub.columns)
    out = {"ar1": ar1, "top_persist": persist(top), "bot_persist": persist(bot),
           "chance": chance}
    print(f"persistence {label}: xs-stdev AR(1)={ar1:+.3f} top-quint={out['top_persist']:.3f} "
          f"bot-quint={out['bot_persist']:.3f} (chance={chance:.3f})")
    return out


fund_marks_hourly: pd.DataFrame = pd.DataFrame()


def main() -> None:
    global fund_marks_hourly, oos_touches
    data = load_inner()
    ohlc, symbols, hour_index = build_hourly_ohlc(data)
    day_index = hour_index.normalize().unique()
    day_index = day_index[(day_index >= pd.Timestamp("2023-09-09", tz="UTC"))]
    ohlc = {k: v.reindex(hour_index) for k, v in ohlc.items()}
    # hourly 8h-mark funding frame (for intraday distribution)
    fm = {}
    for s in symbols:
        idx = pd.DatetimeIndex(pd.to_datetime(data[s].index, utc=True))
        ser = data[s]["funding"].astype(float)
        ser.index = idx
        fm[s] = ser[idx.hour.isin(FUNDING_MARK_HOURS)]
    fund_marks_hourly = pd.DataFrame(fm).sort_index()
    fund_daily = daily_funding_frame(data).reindex(day_index).ffill()

    is_days = day_index[day_index <= pd.Timestamp(IS_END, tz="UTC")]
    oos_days = day_index[(day_index >= pd.Timestamp(OOS_START, tz="UTC"))
                         & (day_index <= pd.Timestamp(OOS_END, tz="UTC"))]
    print(f"assets=26 days={len(day_index)} IS={len(is_days)} OOS={len(oos_days)}")
    print(f"trial count: {len(GRID)} configs (pre-declared; OOS touched once, after selection)")

    fund_marks = fund_daily  # daily sums of 8h marks -> ledger-safe (no 8x)
    is_rows = []
    sims = {}
    for cfg in GRID:
        weights = build_carry_weights(fund_daily, day_index, cfg)
        sim = simulate_bracket_execution(
            ohlc=ohlc, symbols=symbols, hour_index=hour_index,
            signal_weights=weights, stop_loss_pct=None,
            trailing_take_profit_pct=None, fee_rate=FEE_RATE,
            slippage=SLIPPAGE, execution_lag_days=1,
            cascade_range_threshold=None)
        # CAUSALITY: simulator applies .shift(execution_lag_days) to the
        # weight frame -- signal-day weights fill at the NEXT day's open.
        w_exec = weights.reindex(columns=symbols).fillna(0.0).shift(1).fillna(0.0)
        sims[cfg] = (sim, w_exec)
        eq, _ = geared_hourly_path(sim, w_exec, fund_marks, day_index)
        m = touch_metrics(eq, is_days)
        to = float((w_exec.loc[w_exec.index.isin(is_days)].diff().abs().sum(axis=1)).sum())
        is_rows.append({"cfg": cfg, "m": m, "turnover": to})
        print(f"IS lb={cfg.lookback_days}d legs={cfg.legs}/{cfg.legs} hold={cfg.hold_days}d: "
              f"net={m['net']:+.3%} sharpe={m['sharpe']:+.3f} worst_touch={m['worst_touch']:.3%} "
              f"maxDD_touch={m['max_dd_touch']:.3%} turnover={to:.2f}")

    best = max(is_rows, key=lambda r: r["m"]["sharpe"])
    cfg: CarryConfig = best["cfg"]
    print(f"IS winner: lb={cfg.lookback_days}d legs={cfg.legs}/{cfg.legs} hold={cfg.hold_days}d "
          f"(Sharpe {best['m']['sharpe']:+.3f})")

    # ---- ONE OOS touch ----
    oos_touches += 1
    sim, w_exec = sims[cfg]
    eq, fund_summary = geared_hourly_path(sim, w_exec, fund_marks, day_index)
    m = touch_metrics(eq, oos_days)
    dfr = m["dfr"]
    boot = bootstrap(dfr)
    scored = compute_prop_score([{
        "key": "carry_disp", "pass_prob": boot["pass_prob"],
        "max_dd": abs(m["max_dd_touch"]), "worst_day": abs(m["worst_touch"]),
        "median_days": boot["median_days"] if np.isfinite(boot["median_days"]) else 1e9,
        "max_daily_gain": m["max_gain"]}])[0]
    print(f"\nOOS trades proxy: turnover={float(w_exec.loc[w_exec.index.isin(oos_days)].diff().abs().sum(axis=1).sum()):.2f} (unit-gross)")
    print(f"OOS hourly-TOUCH : worst={m['worst_touch']:.3%} maxDD={m['max_dd_touch']:.3%}")
    print(f"OOS close-to-close: worst={m['worst_close']:.3%} maxDD={m['max_dd_close']:.3%} "
          f"net={m['net']:+.3%} EV/d={m['ev_day']:+.5f} Sharpe={m['sharpe']:+.3f}")
    print(f"funding ledger (OOS): total={fund_summary['total_funding_pnl']:+.4f} "
          f"ann_drag={fund_summary['annualized_funding_drag']:+.4f}")
    print(f"bootstrap (bl={boot['block_len']:.2f}d, {N_BOOT} paths, seed {BOOT_SEED}): "
          f"P(pass)={boot['pass_prob']:.1%} P(ruin)={boot['ruin_prob']:.1%} "
          f"median={'inf' if not np.isfinite(boot['median_days']) else f'{boot['median_days']:.0f}d'}")
    print(f"Q_prop={scored['q_prop']:.4f} passed={scored['passed']} failed={scored['failed_constraints']}")

    # ---- persistence (separate from returns) ----
    p_is = persistence(fund_daily, is_days, "IS ")
    p_oos = persistence(fund_daily, oos_days, "OOS")

    # ---- stresses on the winner (OOS segments) ----
    closes = dfr["close"].to_numpy()
    mean_r = float(np.mean(closes - 1.0))
    dfr_half = dfr.copy()
    dfr_half["close"] = dfr["close"] - mean_r / 2.0
    dfr_half["min"] = dfr["min"] - mean_r / 2.0
    dfr_half["max"] = dfr["max"] - mean_r / 2.0
    b_half = bootstrap(dfr_half)
    print(f"half-edge stress (mean halved, vol untouched): "
          f"P(pass)={b_half['pass_prob']:.1%} P(ruin)={b_half['ruin_prob']:.1%}")
    to_d = w_exec.reindex(dfr.index).diff().abs().sum(axis=1).fillna(0.0).to_numpy()
    extra = to_d * COST_RATE * GEAR
    dfr_f2 = dfr.copy()
    dfr_f2["close"] = dfr["close"] - extra
    dfr_f2["min"] = dfr["min"] - extra
    b_f2 = bootstrap(dfr_f2)
    print(f"2x-friction stress: P(pass)={b_f2['pass_prob']:.1%} P(ruin)={b_f2['ruin_prob']:.1%}")

    is_sh, oos_sh = best["m"]["sharpe"], m["sharpe"]
    print(f"IS->OOS Sharpe: {is_sh:+.3f} -> {oos_sh:+.3f} "
          f"(degradation {(oos_sh - is_sh):+.3f}, stability {(oos_sh / is_sh if is_sh else float('nan')):+.3f})")

    kills = []
    if not (m["net"] > 0 and m["sharpe"] > 0):
        kills.append(f"(i) OOS net={m['net']:+.3%}/Sharpe={m['sharpe']:+.3f} <= 0")
    if m["worst_touch"] <= -DAILY_LIMIT or m["max_dd_touch"] <= -(1.0 - FLOOR_FRAC):
        kills.append("(ii) touch barrier breach at gear 0.30")
    if boot["pass_prob"] < 0.50 or boot["ruin_prob"] > 0.05:
        kills.append(f"(iii) P(pass)={boot['pass_prob']:.1%}/P(ruin)={boot['ruin_prob']:.1%}")
    if not (oos_sh > 0):
        kills.append("(iv) OOS sign <= 0 (Sharpe degradation fatal)")
    if not (p_oos["ar1"] > 0 and p_oos["top_persist"] > p_oos["chance"]
            and p_oos["bot_persist"] > p_oos["chance"]):
        kills.append("(v) dispersion-persistence check fails on OOS")
    verdict = "KILL -- " + "; ".join(kills) if kills else "PASS -- all kill criteria survived"
    print(f"VERDICT: {verdict}")
    print(f"OOS touches: {oos_touches} (must be 1)")

    art = Path("artifacts/carry_dispersion_falsification.json")
    art.write_text(json.dumps({
        "trial_count": len(GRID), "oos_touches": oos_touches,
        "winner": {"lookback_days": cfg.lookback_days, "legs": cfg.legs,
                   "hold_days": cfg.hold_days},
        "is_table": [{"lb": r["cfg"].lookback_days, "legs": r["cfg"].legs,
                      "hold": r["cfg"].hold_days, "net": r["m"]["net"],
                      "sharpe": r["m"]["sharpe"], "worst_touch": r["m"]["worst_touch"],
                      "maxdd_touch": r["m"]["max_dd_touch"]} for r in is_rows],
        "oos": {"net": m["net"], "sharpe": m["sharpe"],
                "worst_touch": m["worst_touch"], "maxdd_touch": m["max_dd_touch"],
                "worst_close": m["worst_close"], "maxdd_close": m["max_dd_close"]},
        "bootstrap": boot, "q_prop": scored["q_prop"],
        "q_passed": scored["passed"], "q_failed": scored["failed_constraints"],
        "persistence_is": p_is, "persistence_oos": p_oos,
        "half_edge": b_half, "friction_2x": b_f2,
        "funding_summary": fund_summary, "verdict": verdict,
    }, indent=2, default=float))
    Path("artifacts/carry_dispersion_falsification.log.txt").write_text(
        f"carry-dispersion falsification  winner lb={cfg.lookback_days}d legs={cfg.legs} "
        f"hold={cfg.hold_days}d  OOS net={m['net']:+.4f} Sharpe={m['sharpe']:+.3f}  {verdict}\n")
    print(f"artifact persisted: {art}")


if __name__ == "__main__":
    main()
