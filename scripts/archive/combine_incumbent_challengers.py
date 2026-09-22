#!/usr/bin/env python3
"""Incumbent + challengers combination test (PRE-REGISTERED).

Thesis: a mediocre-standalone but UNCORRELATED sleeve can improve the
combined prop-objective book (Sharpe_combined = Sharpe_sleeve x sqrt(N)).

PRE-REGISTERED RULE (fixed before touching OOS; printed at runtime):
  sleeves      : incumbent (propr_classic_1step, 10 assets, m=5/cap=0.40
                 pipeline weights) + carry-dispersion IS winner
                 (lb1d/2L2S/hold5d) + slow-momentum IS winner (63d DN3/3 5d)
                 + sized-carry static book (correlation only; excluded from
                 combos to avoid double-counting carry exposure)
  sleeve vols  : 40d rolling realized vol of unit-gross daily NET returns,
                 averaged over IS only
  sleeve wts   : STATIC inverse-vol, renormalized to unit gross
  combined ops : weighted sum -> per-asset clip +/-0.25 -> top-4 by |w|,
                 rescale to gross 1.0 -> BTC close>SMA50 gate (else flat)
                 -> 6% tolerance band -> .shift(1) next-open fill
  costs        : 5.5bp taker + 1bp slip (INCUMBENT convention, control and
                 combos alike). NO funding ledger (incumbent convention;
                 carry's positive funding is uncounted upside -- disclosed).
  CPPI         : m=5, cap=0.40 UNCHANGED (no recalibration -- that is fitting)
  combos       : control / +carry / +slowmom / +both (3 combination trials)
  control gate : full-sample control must reproduce ~97.5% pass / 0.0% ruin
                 or the comparison is invalid and we stop.
  veto         : NET-NEGATIVE -- higher Sharpe but wider worst unit day is a
                 REJECT. Delta worst-day reported, not just delta Sharpe.
"""
# ruff: noqa: F841
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from vectorflow.core.config_manager import load_strategy_config
from vectorflow.core.data_loader import load_symbol as _load_symbol
from vectorflow.strategies.daily_multi_factor import apply_tolerance_band
from vectorflow.validation.intraday_brackets import (
    bootstrap_day_paths,
    build_hourly_ohlc,
    build_signal_weights,
    dynamic_gear_barrier_outcomes,
    dynamic_gear_walk,
    simulate_bracket_execution,
)
from vectorflow.validation.prop_score import compute_prop_score
from vectorflow.strategies.carry_dispersion import (
    ASSETS, CarryConfig, build_carry_weights, daily_funding_frame,
)
from vectorflow.strategies.slow_momentum_26 import (
    SlowMomConfig, build_slow_momentum_weights,
)

# ---- pre-registered constants ----
VOL_WINDOW = 40
BAND = 0.06
CAP = 0.25
TOPN = 4
BTC_SMA = 50
FEE, SLIP = 0.00055, 0.0001
COST = FEE + SLIP
M, GEAR_CAP = 5.0, 0.40
TARGET, STATIC, DAILY = 0.10, 0.06, 0.03
N_BOOT, SEED = 2000, 42
IS_END = "2025-03-31"
OOS_START = "2025-04-01"
CONTROL_PASS, CONTROL_RUIN = 0.9775, 0.0  # known m=5/cap=0.40 figures

oos_touches = 0


def load26():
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


def main() -> None:
    global oos_touches
    print("PRE-REGISTERED RULE: 40d IS inv-vol (static), unit-gross renorm, "
          "clip 0.25, top-4, BTC>SMA50 gate, 6% band, shift(1), costs "
          "5.5bp+1bp, NO funding, CPPI m=5/cap=0.40 UNCHANGED. "
          "3 combination trials. Control gate: 97.75%/0.0% full-sample.")
    data = load26()
    ohlc, symbols, hour_index = build_hourly_ohlc(data)
    day_index = hour_index.normalize().unique()
    day_index = day_index[day_index >= pd.Timestamp("2023-09-09", tz="UTC")]
    n = len(day_index)
    is_mask = day_index <= pd.Timestamp(IS_END, tz="UTC")
    oos_mask = day_index >= pd.Timestamp(OOS_START, tz="UTC")

    params = load_strategy_config("propr_classic_1step").get("parameters", {})
    data10 = {k: data[k] for k in
              [f"{s}USDT" for s in ("BTC", "ETH", "SOL", "DOGE", "AVAX",
                                    "NEAR", "LINK", "BNB", "ADA", "APT")]}
    w_inc = build_signal_weights(data10, params).reindex(day_index).fillna(0.0)
    w_inc = w_inc.reindex(columns=symbols, fill_value=0.0)
    fund_daily = daily_funding_frame(data).reindex(day_index).ffill()
    w_carry = build_carry_weights(fund_daily, day_index, CarryConfig(1, 2, 5))
    w_carry = w_carry.reindex(columns=symbols, fill_value=0.0)
    closes_h = pd.DataFrame({s: data[s]["close"] for s in symbols}).sort_index()
    dclose = closes_h.groupby(closes_h.index.floor("1D")).last()
    dclose.index = pd.DatetimeIndex(pd.to_datetime(dclose.index, utc=True))
    w_slow = build_slow_momentum_weights(dclose.reindex(day_index).ffill(),
                                         day_index, SlowMomConfig(63, False, 5))
    w_slow = w_slow.reindex(columns=symbols, fill_value=0.0)
    sized = json.load(open("artifacts/carry_sized_book.json"))["weights"]
    w_sized = pd.DataFrame(0.0, index=day_index, columns=symbols)
    for k, v in sized.items():
        if k in w_sized.columns:
            w_sized[k] = float(v)

    sleeves = {"incumbent": w_inc, "carry": w_carry, "slowmom": w_slow,
               "sized_carry": w_sized}
    # Unit-gross daily NET returns per sleeve (executed = shifted).
    ret = dclose.reindex(day_index).ffill().pct_change().fillna(0.0)
    ret = ret.reindex(columns=symbols, fill_value=0.0)
    net = {}
    for name, w in sleeves.items():
        we = w.shift(1).fillna(0.0)
        px = (we.to_numpy() * ret.to_numpy()).sum(axis=1)
        to = np.abs(np.diff(we.to_numpy(), axis=0, prepend=0)).sum(axis=1)
        net[name] = pd.Series(px - to * COST, index=day_index)

    # ---- 1. correlation matrix ----
    panel = pd.DataFrame(net)
    print("\n== Pearson corr of daily NET (unit gross) ==")
    for label, mask in (("IS ", is_mask), ("OOS", oos_mask)):
        c = panel.loc[mask].corr()
        print(f"{label}: inc-carry={c.loc['incumbent','carry']:+.3f} "
              f"inc-slow={c.loc['incumbent','slowmom']:+.3f} "
              f"inc-sized={c.loc['incumbent','sized_carry']:+.3f} "
              f"carry-slow={c.loc['carry','slowmom']:+.3f}")
        worst = panel.loc[mask, "incumbent"].nsmallest(max(10, int(mask.sum() * 0.1))).index
        cw = panel.loc[mask].loc[worst].corr()
        print(f"{label} worst-decile days: inc-carry={cw.loc['incumbent','carry']:+.3f} "
              f"inc-slow={cw.loc['incumbent','slowmom']:+.3f} "
              f"inc-sized={cw.loc['incumbent','sized_carry']:+.3f} "
              f"carry-slow={cw.loc['carry','slowmom']:+.3f}")
    for a, b in (("incumbent", "carry"), ("incumbent", "slowmom")):
        for label, mask in (("IS", is_mask), ("OOS", oos_mask)):
            if abs(panel.loc[mask, a].corr(panel.loc[mask, b])) >= 0.5:
                print(f"NOTE: {a}-{b} {label} corr >= 0.5: no diversification to harvest.")
    c_is = panel.loc[is_mask].corr()

    # ---- 2. static inv-vol weights from IS 40d vols ----
    vols = {k: panel[k].loc[is_mask].rolling(VOL_WINDOW).std().mean()
            for k in ("incumbent", "carry", "slowmom")}
    inv = {k: 1.0 / v for k, v in vols.items()}
    tot = sum(inv.values())
    a = {k: v / tot for k, v in inv.items()}
    print(f"\nIS 40d vols: { {k: round(float(v), 5) for k, v in vols.items()} }")
    print(f"STATIC inv-vol weights: { {k: round(float(v), 3) for k, v in a.items()} }")

    btc = dclose["BTCUSDT"].reindex(day_index).ffill()
    gate = (btc > btc.rolling(BTC_SMA, min_periods=1).mean()).reindex(day_index).fillna(False)

    def pipeline(blend: pd.DataFrame) -> pd.DataFrame:
        w = blend.copy()
        w = w.clip(-CAP, CAP)
        keep = w.abs().rank(axis=1, ascending=False).le(TOPN)
        w = w.where(keep, 0.0)
        gross = w.abs().sum(axis=1).replace(0.0, np.nan)
        w = w.div(gross, axis=0).fillna(0.0)
        w = w.mul(gate.astype(float), axis=0)
        return apply_tolerance_band(w, tolerance_band=BAND)

    books = {
        # Control = incumbent pipeline output UNCHANGED (its own cap/top-N/
        # gates live inside compute_target_allocations; re-pipelining it
        # would distort the control). Pipeline ops apply to COMBOS only.
        "control": w_inc,
        "+carry": pipeline(a["incumbent"] * w_inc + a["carry"] * w_carry),
        "+slowmom": pipeline(a["incumbent"] * w_inc + a["slowmom"] * w_slow),
    }
    # +both: renormalize the three inv-vol weights over the used subset
    sub = {k: inv[k] for k in ("incumbent", "carry", "slowmom")}
    st = sum(sub.values())
    books["+both"] = pipeline(sum(inv[k] / st * sleeves[k] for k in sub))

    sims = {}
    for name, w in books.items():
        sims[name] = simulate_bracket_execution(
            ohlc=ohlc, symbols=symbols, hour_index=hour_index,
            signal_weights=w, stop_loss_pct=None,
            trailing_take_profit_pct=None, fee_rate=FEE, slippage=SLIP,
            execution_lag_days=1, cascade_range_threshold=None)

    def slice_sim(sim, mask):
        idx = np.flatnonzero(np.asarray(mask))
        return replace(sim,
                       unit_intraday_paths=sim.unit_intraday_paths[idx],
                       day_index=sim.day_index[idx],
                       hour_index=hour_index[idx[0] * 24:(idx[-1] + 1) * 24],
                       day_open_equities=sim.day_open_equities[idx])

    def evaluate(sim, mask, horizon):
        s = slice_sim(sim, mask)
        paths, bl = bootstrap_day_paths(s, n_simulations=N_BOOT, seed=SEED)
        out = dynamic_gear_barrier_outcomes(
            s, paths, cushion_multiplier=M, gear_cap=GEAR_CAP,
            target_profit_pct=TARGET, barrier_drawdown_pct=STATIC,
            is_static_drawdown=True, horizon_days=horizon,
            daily_loss_limit_pct=DAILY)
        # realized CPPI walk -> touch metrics + worst unit day
        gears, opens = dynamic_gear_walk(s, np.arange(s.n_days), M, GEAR_CAP)
        grid = np.concatenate([ (opens[d] * (1 + gears[d] * s.unit_intraday_paths[d])).ravel()
                                for d in range(s.n_days)])
        peak = np.maximum.accumulate(grid)
        worst_unit = float(s.unit_intraday_paths.min(axis=1).min())
        day_min, day_close, day_max, prev = [], [], [], 1.0
        h = grid.reshape(s.n_days, 24)
        for d in range(s.n_days):
            sod = h[d, 0]
            day_min.append(h[d].min() / sod - 1.0)
            day_close.append(h[d, -1] / sod - 1.0)
            day_max.append(h[d].max() / sod - 1.0)
        dc = np.array(day_close)
        cum = np.cumprod(1 + dc)
        mu, sd = float(np.mean(dc)), float(np.std(dc, ddof=1))
        out.update({
            "touch_maxdd": float(np.min(grid / peak - 1.0)),
            "worst_touch_day": float(np.min(day_min)),
            "worst_unit_day": worst_unit,
            "max_daily_gain": float(np.max(dc)),
            "sharpe": float(mu / sd * np.sqrt(365)) if sd > 0 else 0.0,
            "net": float(cum[-1] - 1.0),
            "block_len": float(bl),
        })
        return out

    # ---- control gate on FULL sample ----
    full_mask = pd.Series(True, index=day_index)
    ctrl_full = evaluate(sims["control"], full_mask, n)
    print(f"\nCONTROL full-sample: P(pass)={ctrl_full['pass_probability']:.2%} "
          f"P(ruin)={ctrl_full['ruin_probability']:.2%} "
          f"median={ctrl_full['pass_timeline_days']['median']:.0f}d "
          f"(known: {CONTROL_PASS:.2%}/{CONTROL_RUIN:.2%})")
    if not (abs(ctrl_full["pass_probability"] - CONTROL_PASS) < 0.03
            and ctrl_full["ruin_probability"] < 0.02):
        print("CONTROL FAILED TO REPRODUCE -- comparison invalid. STOP.")
        return

    # ---- 3. IS/OOS per-book (ONE OOS touch) ----
    oos_touches += 1
    rows = {}
    for label, mask in (("IS", is_mask), ("OOS", oos_mask)):
        rows[label] = {}
        hz = int(mask.sum())
        for name, sim in sims.items():
            ev = evaluate(sim, mask, hz)
            med = ev["pass_timeline_days"]["median"]
            q = compute_prop_score([{
                "key": name, "pass_prob": ev["pass_probability"],
                "max_dd": abs(ev["touch_maxdd"]),
                "worst_day": abs(ev["worst_touch_day"]),
                "median_days": float(med) if np.isfinite(med) else 1e9,
                "max_daily_gain": ev["max_daily_gain"]}])[0]
            rows[label][name] = {**ev, "q_prop": q["q_prop"],
                                 "q_passed": q["passed"],
                                 "q_failed": q["failed_constraints"]}
    print("\n== BOOK | corr-to-inc | P(pass) | P(ruin) | touchMaxDD | median | Q_prop ==")
    for label in ("IS", "OOS"):
        cc = panel.loc[is_mask if label == "IS" else oos_mask].corr()
        for name in ("control", "+carry", "+slowmom", "+both"):
            r = rows[label][name]
            med = r["pass_timeline_days"]["median"]
            corr = "-" if name == "control" else \
                f"{cc.loc['incumbent', {'+carry':'carry','+slowmom':'slowmom','+both':'carry'}[name]]:+.3f}"
            print(f"{label} {name:9s} corr={corr:>6s} "
                  f"P(pass)={r['pass_probability']:.1%} P(ruin)={r['ruin_probability']:.1%} "
                  f"MaxDD={r['touch_maxdd']:.3%} med={'inf' if not np.isfinite(med) else f'{med:.0f}d'} "
                  f"Q={r['q_prop']:.4f}")
    dw = {k: rows["OOS"][k]["worst_touch_day"] - rows["OOS"]["control"]["worst_touch_day"]
          for k in ("+carry", "+slowmom", "+both")}
    du = {k: rows["OOS"][k]["worst_unit_day"] - rows["OOS"]["control"]["worst_unit_day"]
          for k in ("+carry", "+slowmom", "+both")}
    print("NET-NEGATIVE veto (OOS Delta worst-touch-day vs control): "
          + " ".join(f"{k}={v:+.3%}" for k, v in dw.items()))
    print("OOS Delta worst unit day vs control: "
          + " ".join(f"{k}={v:+.3%}" for k, v in du.items()))
    better = [k for k in ("+carry", "+slowmom", "+both")
              if rows["OOS"][k]["q_prop"] > rows["OOS"]["control"]["q_prop"]
              and dw[k] >= 0 and rows["OOS"][k]["ruin_probability"]
              <= rows["OOS"]["control"]["ruin_probability"]]
    verdict = ("ADD -- " + ",".join(better) + " improve Q_prop without widening the tail"
               if better else "NO-ADD -- no combination improves the prop objective "
               "(Q_prop, tail veto, or ruin)")
    print(f"VERDICT: {verdict}")
    print(f"OOS touches: {oos_touches} (must be 1); combination trials: 3; "
          f"CPPI NOT recalibrated (m=5/cap=0.40 throughout)")

    Path("artifacts/combination_test.json").write_text(json.dumps({
        "rule": {"vol_window": VOL_WINDOW, "band": BAND, "cap": CAP,
                 "topn": TOPN, "btc_sma": BTC_SMA, "fee": FEE, "slip": SLIP,
                 "funding": False, "cppi": {"m": M, "cap": GEAR_CAP},
                 "weights": {k: float(v) for k, v in a.items()}},
        "corr_IS": c_is.round(4).to_dict(),
        "corr_OOS": panel.loc[oos_mask].corr().round(4).to_dict(),
        "control_full": {"pass": ctrl_full["pass_probability"],
                         "ruin": ctrl_full["ruin_probability"]},
        "rows": {lab: {nm: {"pass": r["pass_probability"], "ruin": r["ruin_probability"],
                            "maxdd": r["touch_maxdd"], "worst": r["worst_touch_day"],
                            "median": r["pass_timeline_days"]["median"],
                            "sharpe": r["sharpe"], "net": r["net"],
                            "q": r["q_prop"]} for nm, r in books_.items()}
                 for lab, books_ in rows.items()},
        "delta_worst_day": dw, "delta_worst_unit": du,
        "oos_touches": oos_touches, "trials": 3, "verdict": verdict,
    }, indent=2, default=float))
    print("artifact: artifacts/combination_test.json")


if __name__ == "__main__":
    main()
