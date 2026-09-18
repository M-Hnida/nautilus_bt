#!/usr/bin/env python3
"""PRE-REGISTERED spot-perp basis falsification run (single shot).

Winner selected on IS only (unit-book net Sharpe). ONE OOS touch.
Barriers as absorbing intraday touches on the hourly path (Propr Classic
1-Step: $23,500 static floor, -3% daily equity-touch off 00:00 UTC SOD,
+10% target). Bootstrap: 2000-path Politis-Romano stationary blocks,
seed 42. See vectorflow/strategies/spot_perp_basis.py for the frozen spec
(grid of 6, legs=3, costs, gear 0.30) and the VENUE CAVEAT (perp-only
Propr cannot place the spot leg — research-valid, not Propr-executable).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from vectorflow.core.data_loader import load_symbol as _load_symbol
from vectorflow.core.paths import get_data_path  # noqa: E402
from vectorflow.validation.funding_ledger import compute_funding_pnl  # noqa: E402
from vectorflow.validation.intraday_brackets import (  # noqa: E402
    build_hourly_ohlc,
    simulate_bracket_execution,
)
from vectorflow.validation.prop_score import compute_prop_score  # noqa: E402
from vectorflow.strategies.spot_perp_basis import (  # noqa: E402
    ASSETS,
    FEE_RATE,
    GEAR,
    GRID,
    SLIPPAGE,
    BasisConfig,
    build_basis_weights,
    daily_basis_frame,
)
from vectorflow.strategies.carry_dispersion import (  # noqa: E402
    FUNDING_MARK_HOURS,
)

import run_carry_dispersion_falsification as fals  # noqa: E402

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
VENUE_CAVEAT = ("perp-only Propr/Hyperliquid cannot place the spot leg; "
                "research-valid but NOT Propr-executable (HyroTrader spot+perp only)")

oos_touches = 0


def load_both() -> tuple:
    perp, spot = {}, {}
    for sym in ASSETS:
        key = f"{sym}USDT"
        perp[key] = _load_symbol(key)
        sdf = pd.read_csv(get_data_path(f"{key}_1h_spot.csv"), index_col=0, parse_dates=True)
        sdf.index = pd.to_datetime(sdf.index, utc=True)
        spot[key] = sdf.sort_index()
    common = None
    for df in list(perp.values()) + list(spot.values()):
        common = df.index if common is None else common.intersection(df.index)
    common = common[common >= pd.Timestamp("2023-09-09", tz="UTC")]
    perp = {k: v.loc[common] for k, v in perp.items()}
    spot = {k: v.loc[common] for k, v in spot.items()}
    return perp, spot


def main() -> None:
    global oos_touches
    perp, spot = load_both()
    ohlc, symbols, hour_index = build_hourly_ohlc(perp)
    day_index = hour_index.normalize().unique()
    day_index = day_index[day_index >= pd.Timestamp("2023-09-09", tz="UTC")]
    # Aligned daily closes, keyed by bare asset (perp leg) for the sim.
    ren = {f"{s}USDT": s for s in ASSETS}
    perp_daily = pd.DataFrame({ren[k]: perp[k]["close"].resample("1D").last()
                               for k in perp}).reindex(day_index).ffill()
    spot_daily = pd.DataFrame({ren[k]: spot[k]["close"].resample("1D").last()
                               for k in spot}).reindex(day_index).ffill()
    basis = daily_basis_frame(spot_daily, perp_daily)
    fund_marks = pd.DataFrame(
        {f"{s}USDT": perp[f"{s}USDT"]["funding"] for s in ASSETS}
    ).resample("1D").sum().reindex(day_index).ffill()

    # Hourly 8h-mark funding (for the shared geared path's intraday split).
    fm = {}
    for s in symbols:
        idx = pd.DatetimeIndex(pd.to_datetime(perp[s].index, utc=True))
        ser = perp[s]["funding"].astype(float)
        ser.index = idx
        fm[s] = ser[idx.hour.isin(FUNDING_MARK_HOURS)]
    fals.fund_marks_hourly = pd.DataFrame(fm).sort_index()

    is_days = day_index[day_index <= pd.Timestamp(IS_END, tz="UTC")]
    oos_days = day_index[(day_index >= pd.Timestamp(OOS_START, tz="UTC"))
                         & (day_index <= pd.Timestamp(OOS_END, tz="UTC"))]
    print(f"assets=10 days={len(day_index)} IS={len(is_days)} OOS={len(oos_days)}")
    print(f"trial count: {len(GRID)} configs (pre-declared; OOS touched once, after selection)")

    # Funding sign check: short-perp allocation must RECEIVE positive funding.
    chk_alloc = pd.DataFrame({"BTCUSDT": [-0.25]}, index=[is_days[30]])
    chk_fund = pd.DataFrame({"BTCUSDT": [0.0002]}, index=[is_days[30]])
    chk_pnl, _ = compute_funding_pnl(chk_alloc, chk_fund)
    assert float(chk_pnl.iloc[0]) > 0, "funding sign wrong: short must receive"
    print(f"funding sign OK: short -0.25 @ +0.0002 funding -> pnl {float(chk_pnl.iloc[0]):+.6f} (>0, received)")

    is_rows = []
    sims = {}
    for cfg in GRID:
        wp_sig, ws_sig = build_basis_weights(basis, day_index, cfg)
        # Sim symbols are "{SYM}USDT"; map bare-asset frames onto them.
        inv = {s: f"{s}USDT" for s in ASSETS}
        wp = wp_sig.rename(columns=inv).reindex(columns=symbols).fillna(0.0)
        ws = ws_sig.rename(columns=inv)
        sim = simulate_bracket_execution(
            ohlc=ohlc, symbols=symbols, hour_index=hour_index,
            signal_weights=wp, stop_loss_pct=None,
            trailing_take_profit_pct=None, fee_rate=FEE_RATE,
            slippage=SLIPPAGE, execution_lag_days=1,
            cascade_range_threshold=None)
        w_exec_p = wp.shift(1).fillna(0.0)
        w_exec_s = ws.shift(1).fillna(0.0)
        assert fals.GEAR == GEAR == 0.30
        eq_perp, _ = fals.geared_hourly_path(sim, w_exec_p, fund_marks, day_index)
        # Spot leg: linear accrual of the daily step + cost step at the open.
        spot_ret = spot_daily.pct_change().fillna(0.0)
        path = eq_perp.to_numpy(dtype=float).copy()
        to_s = w_exec_s.diff().abs().sum(axis=1).fillna(w_exec_s.abs().sum(axis=1))
        for di, d in enumerate(day_index):
            wrow = w_exec_s.loc[d].to_numpy(float)
            step = GEAR * float((wrow * spot_ret.loc[d].reindex(ws.columns).fillna(0.0)
                                 .to_numpy(float)).sum())
            cost = GEAR * float(to_s.loc[d]) * COST_RATE
            lo = di * 24
            path[lo] -= cost
            path[lo:lo + 24] += (np.arange(1, 25) / 24.0) * step
        eq = pd.Series(path, index=eq_perp.index, name="equity_frac")
        sims[cfg] = (eq, w_exec_p, w_exec_s)
        m = fals.touch_metrics(eq, is_days)
        to_p = float(w_exec_p.loc[w_exec_p.index.isin(is_days)].diff().abs().sum(axis=1).sum())
        to_s_is = float(w_exec_s.loc[w_exec_s.index.isin(is_days)].diff().abs().sum(axis=1).sum())
        drag = (to_p + to_s_is) * COST_RATE * GEAR
        is_rows.append({"cfg": cfg, "m": m, "drag": drag,
                        "gross": m["net"] + drag})
        print(f"IS {cfg.construction:>6} sig={cfg.entry_sigma:.1f} hold={cfg.hold_days:>2}d: "
              f"net={m['net']:+.3%} sharpe={m['sharpe']:+.3f} worst_touch={m['worst_touch']:.3%} "
              f"maxDD_touch={m['max_dd_touch']:.3%} drag={drag:+.4f} (2-leg turnover={to_p + to_s_is:.1f})")

    best = max(is_rows, key=lambda r: r["m"]["sharpe"])
    cfg: BasisConfig = best["cfg"]
    print(f"IS winner: {cfg.construction} sig={cfg.entry_sigma} hold={cfg.hold_days}d "
          f"(Sharpe {best['m']['sharpe']:+.3f})")

    # ---- ONE OOS touch ----
    oos_touches += 1
    assert oos_touches == 1, "more than one OOS touch"
    eq, w_exec_p, w_exec_s = sims[cfg]
    m = fals.touch_metrics(eq, oos_days)
    dfr = m["dfr"]
    boot = fals.bootstrap(dfr)
    scored = compute_prop_score([{
        "key": "basis", "pass_prob": boot["pass_prob"],
        "max_dd": abs(m["max_dd_touch"]), "worst_day": abs(m["worst_touch"]),
        "median_days": boot["median_days"] if np.isfinite(boot["median_days"]) else 1e9,
        "max_daily_gain": m["max_gain"]}])[0]
    print(f"\nOOS hourly-TOUCH : worst={m['worst_touch']:.3%} maxDD={m['max_dd_touch']:.3%}")
    print(f"OOS close-to-close: worst={m['worst_close']:.3%} maxDD={m['max_dd_close']:.3%} "
          f"net={m['net']:+.3%} EV/d={m['ev_day']:+.5f} Sharpe={m['sharpe']:+.3f}")
    print(f"bootstrap (bl={boot['block_len']:.2f}d, {N_BOOT} paths, seed {BOOT_SEED}): "
          f"P(pass)={boot['pass_prob']:.1%} P(ruin)={boot['ruin_prob']:.1%} "
          f"median={'inf' if not np.isfinite(boot['median_days']) else f'{boot['median_days']:.0f}d'}")
    print(f"Q_prop={scored['q_prop']:.4f} passed={scored['passed']} failed={scored['failed_constraints']}")

    # Double-leg cost drag on OOS (the expected killer, made visible).
    to_p = float(w_exec_p.loc[w_exec_p.index.isin(oos_days)].diff().abs().sum(axis=1).sum())
    to_s_oos = float(w_exec_s.loc[w_exec_s.index.isin(oos_days)].diff().abs().sum(axis=1).sum())
    drag_oos = (to_p + to_s_oos) * COST_RATE * GEAR
    gross_oos = m["net"] + drag_oos
    share = f"{drag_oos / gross_oos:.1%} of positive gross" if gross_oos > 0 else "gross <= 0 (drag adds to the loss)"
    print(f"OOS 2-leg cost drag: {drag_oos:+.4f} vs gross {gross_oos:+.4f} ({share}; "
          f"perp_turn={to_p:.1f} spot_turn={to_s_oos:.1f})")

    # ---- stresses on the winner (OOS segments) ----
    closes = dfr["close"].to_numpy()
    mean_r = float(np.mean(closes - 1.0))
    dfr_half = dfr.copy()
    dfr_half["close"] = dfr["close"] - mean_r / 2.0
    dfr_half["min"] = dfr["min"] - mean_r / 2.0
    dfr_half["max"] = dfr["max"] - mean_r / 2.0
    b_half = fals.bootstrap(dfr_half)
    print(f"half-edge stress: P(pass)={b_half['pass_prob']:.1%} P(ruin)={b_half['ruin_prob']:.1%}")
    to_d = (w_exec_p.reindex(dfr.index).diff().abs().sum(axis=1).fillna(0.0).to_numpy()
            + w_exec_s.reindex(dfr.index).diff().abs().sum(axis=1).fillna(0.0).to_numpy())
    extra = to_d * COST_RATE * GEAR
    dfr_f2 = dfr.copy()
    dfr_f2["close"] = dfr["close"] - extra
    dfr_f2["min"] = dfr["min"] - extra
    b_f2 = fals.bootstrap(dfr_f2)
    print(f"2x-friction stress: P(pass)={b_f2['pass_prob']:.1%} P(ruin)={b_f2['ruin_prob']:.1%}")

    is_sh, oos_sh = best["m"]["sharpe"], m["sharpe"]
    print(f"IS->OOS Sharpe: {is_sh:+.3f} -> {oos_sh:+.3f} (degradation {(oos_sh - is_sh):+.3f})")

    kills = []
    if not (m["net"] > 0 and m["sharpe"] > 0):
        kills.append(f"(i) OOS net={m['net']:+.3%}/Sharpe={m['sharpe']:+.3f} <= 0")
    if m["worst_touch"] <= -DAILY_LIMIT or m["max_dd_touch"] <= -(1.0 - FLOOR_FRAC):
        kills.append("(ii) touch barrier breach at gear 0.30")
    if boot["pass_prob"] < 0.50 or boot["ruin_prob"] > 0.05:
        kills.append(f"(iii) P(pass)={boot['pass_prob']:.1%}/P(ruin)={boot['ruin_prob']:.1%}")
    if not (oos_sh > 0):
        kills.append("(iv) OOS sign <= 0 (Sharpe degradation fatal)")
    verdict = "KILL -- " + "; ".join(kills) if kills else "PASS -- all kill criteria survived"
    print(f"VERDICT: {verdict}")
    print(f"OOS touches: {oos_touches} (must be 1)")

    art = Path("artifacts/spot_perp_basis_falsification.json")
    art.write_text(json.dumps({
        "venue_caveat": VENUE_CAVEAT,
        "trial_count": len(GRID), "oos_touches": oos_touches,
        "winner": {"construction": cfg.construction, "entry_sigma": cfg.entry_sigma,
                   "hold_days": cfg.hold_days},
        "is_table": [{"cfg": f"{r['cfg'].construction}/{r['cfg'].entry_sigma}/{r['cfg'].hold_days}",
                      "net": r["m"]["net"], "sharpe": r["m"]["sharpe"],
                      "worst_touch": r["m"]["worst_touch"], "maxdd_touch": r["m"]["max_dd_touch"],
                      "cost_drag": r["drag"], "gross": r["gross"]} for r in is_rows],
        "oos": {"net": m["net"], "sharpe": m["sharpe"], "worst_touch": m["worst_touch"],
                "maxdd_touch": m["max_dd_touch"], "worst_close": m["worst_close"],
                "maxdd_close": m["max_dd_close"], "cost_drag": drag_oos},
        "bootstrap": boot, "q_prop": scored["q_prop"],
        "q_passed": scored["passed"], "q_failed": scored["failed_constraints"],
        "half_edge": b_half, "friction_2x": b_f2,
        "is_sharpe": is_sh, "oos_sharpe": oos_sh, "verdict": verdict,
    }, indent=2, default=float))
    print(f"artifact persisted: {art}")


if __name__ == "__main__":
    main()
