#!/usr/bin/env python3
"""Step A(c): constrained scenario sizing for the carry-dispersion book.

Converts A(a) NO-GO-on-dependence + A(b) HEAVY into sized weights. ONE trial
family, IS-only fit, ONE OOS touch, fixed gear 0.30, no CPPI, no re-tuning.

Formulation (scenario approach, NOT naive MVO):
  max_w  mu(w) = mean IS daily NET return at unit gross (price + funding
                 ledger - amortized entry cost), scenarios = K=2000
                 stationary-block-resampled IS joint day-vectors (seed 123)
  s.t.   gross(w)=1, sum(w)=0, |w_i|<=0.25, <=4 longs / <=4 shorts nonzero,
         TAIL: ES99_EVT(w) <= 0.05 (unit), where ES99_EVT(w) = 0.0744 *
         sigma(w)/sigma_win (A(b) fitted ES99 scaled by book concentration;
         0.05 unit = 1.5% at gear 0.30, half the 3% daily barrier).
Solved with scipy.optimize.minimize/SLSQP on a u-v split (52 smooth vars);
cardinality via pre-registered sparsify-to-4/4 + re-verification.
Costs (7.5bp+1bp) and funding are INSIDE the objective (net). Static weights
(constant targets; entry turnover amortized over IS) run through the
IDENTICAL hourly runner at OOS touch.
"""
# ruff: noqa: E702
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from vectorflow.core.data_loader import load_symbol as _load_symbol  # noqa: E402
from vectorflow.validation.funding_ledger import compute_funding_pnl  # noqa: E402
from vectorflow.validation.intraday_brackets import build_hourly_ohlc  # noqa: E402
from vectorflow.validation.prop_score import compute_prop_score  # noqa: E402
from vectorflow.validation.quant_validator import (  # noqa: E402
    estimate_optimal_block_length,
    stationary_block_resample,
)
from vectorflow.strategies.carry_dispersion import (  # noqa: E402
    ASSETS,
    FEE_RATE,
    FUNDING_MARK_HOURS,
    SLIPPAGE,
    CarryConfig,
    build_carry_weights,
    daily_funding_frame,
)

import run_carry_dispersion_falsification as fals  # noqa: E402

IS_START = "2023-09-09"
IS_END = "2025-03-31"
OOS_START = "2025-04-01"
OOS_END = "2026-09-06"
K_SCEN = 2000
SCEN_SEED = 123
ES99_WIN_UNIT = 0.07442019408156107  # A(b) artifact, g=1
ES_BUDGET_UNIT = 0.05  # -> 1.5% at gear 0.30 (half the 3% daily barrier)
BOX = 0.25
MAX_LEGS = 4
COST_RATE = FEE_RATE + SLIPPAGE
N_BOOT, BOOT_SEED = 2000, 42

oos_touches = 0


def load_all():
    data = {}
    for sym in ASSETS:
        key = f"{sym}USDT"
        df = _load_symbol(key)
        data[key] = df.sort_index()
    common = None
    for df in data.values():
        common = df.index if common is None else common.intersection(df.index)
    common = common[common >= pd.Timestamp(IS_START, tz="UTC")]
    data = {k: v.loc[common] for k, v in data.items()}
    # Daily closes panel on the runner's day grid.
    ohlc, symbols, hour_index = build_hourly_ohlc(data)
    day_index = hour_index.normalize().unique()
    day_index = day_index[day_index >= pd.Timestamp(IS_START, tz="UTC")]
    closes = pd.DataFrame({s: data[s]["close"].resample("1D").last()
                           for s in data}).reindex(day_index).ffill()
    fund_daily = daily_funding_frame(data).reindex(day_index).ffill()
    cols = [c for c in closes.columns]
    return data, ohlc, symbols, hour_index, day_index, closes[cols], fund_daily


def main() -> int:
    global oos_touches
    data, ohlc, symbols, hour_index, day_index, closes, fund_daily = load_all()
    is_days = day_index[day_index <= pd.Timestamp(IS_END, tz="UTC")]
    assert (is_days < pd.Timestamp(OOS_START, tz="UTC")).all(), "OOS leak in IS fit"
    assets = list(closes.columns)
    m = len(assets)
    print(f"IS fit days: {len(is_days)} (OOS untouched so far)")

    # IS joint panels (executed-lag irrelevant for static w except day 1; stated).
    price = closes.loc[is_days].pct_change().fillna(0.0)
    fund = fund_daily.loc[is_days].reindex(columns=assets).fillna(0.0)
    # Winner unit book for the concentration scale (same construction as A(b)).
    wcfg = CarryConfig(lookback_days=1, legs=2, hold_days=5)
    w_win_dyn = build_carry_weights(fund_daily, day_index, wcfg)
    w_exec_win = w_win_dyn.reindex(columns=symbols).fillna(0.0).shift(1).fillna(0.0)
    r_win = (w_exec_win.loc[is_days].to_numpy(float)
             * price.reindex(columns=symbols).fillna(0.0).loc[is_days].to_numpy(float)).sum(axis=1)
    f_win, _ = compute_funding_pnl(w_exec_win.loc[is_days], fund_daily.loc[is_days])
    r_win = r_win + f_win.fillna(0.0).to_numpy(float)
    sigma_win = float(np.std(r_win, ddof=1))
    print(f"winner IS unit net: mean={np.mean(r_win):+.6f}/d sigma={sigma_win:.6f}")

    # Scenarios: K block-resampled IS joint day-vectors (price+funding net).
    bl = estimate_optimal_block_length(price.to_numpy().ravel())
    rng = np.random.default_rng(SCEN_SEED)
    n_is = len(is_days)
    paths = stationary_block_resample(np.arange(n_is, dtype=float), K_SCEN, bl, rng).astype(int) % n_is
    P = price.to_numpy(float)          # (n_is, m) price returns
    F = fund.to_numpy(float)           # (n_is, m) daily funding sums
    # Net scenario return for w: mean_k[ sum_i w_i*(P[k,i] - F[k,i]) ] - entry amort.
    Pm = P[paths]                      # (K_SCEN, m)
    Fm = F[paths]
    entry_amort = COST_RATE / n_is     # one-time unit-gross entry spread over IS

    Sigma = np.cov(P - F, rowvar=False)  # analytical book vol for the ES cap

    def mu(w):
        return float(np.mean((Pm - Fm) @ w)) - entry_amort

    def sigma(w):
        return float(np.sqrt(max(w @ Sigma @ w, 0.0)))

    def es99(w):
        return ES99_WIN_UNIT * sigma(w) / sigma_win

    # SLSQP on u-v split (smooth): min -mu s.t. gross=1, neutral=0, ES<=budget.
    def unpack(x):
        u, v = x[:m], x[m:]
        return u - v

    cons = [
        {"type": "eq", "fun": lambda x: float(np.sum(x) - 1.0)},
        {"type": "eq", "fun": lambda x: float(np.sum(unpack(x)))},
        {"type": "ineq", "fun": lambda x: float(ES_BUDGET_UNIT - es99(unpack(x)))},
    ]
    x0 = np.full(2 * m, 1.0 / (2 * m))
    res = minimize(lambda x: -mu(unpack(x)), x0, method="SLSQP",
                   bounds=[(0.0, BOX)] * (2 * m), constraints=cons,
                   options={"maxiter": 2000, "ftol": 1e-12})
    print(f"SLSQP success={res.success} msg={res.message} iters={res.nit}")
    if not res.success:
        print("VERDICT: FAIL -- optimizer did not converge (edge unshapable by this method).")
        Path("artifacts/carry_sized_book.json").write_text(json.dumps(
            {"verdict": "FAIL", "reason": f"SLSQP: {res.message}"}, indent=2))
        return 0
    w_raw = unpack(res.x)

    # Pre-registered sparsify: keep top-4 |w| longs + top-4 shorts, rescale sides to 0.5.
    w = np.zeros(m)
    # split kept by sign
    pos = [i for i in np.argsort(-w_raw) if w_raw[i] > 0][:MAX_LEGS]
    neg = [i for i in np.argsort(w_raw) if w_raw[i] < 0][:MAX_LEGS]
    if np.sum(w_raw[pos]) > 0:
        w[pos] = w_raw[pos] * (0.5 / np.sum(w_raw[pos]))
    if np.sum(-w_raw[neg]) > 0:
        w[neg] = w_raw[neg] * (0.5 / np.sum(-w_raw[neg]))
    w[np.abs(w) < 1e-9] = 0.0
    nL = int(np.sum(w > 0)); nS = int(np.sum(w < 0))
    feas = {"gross": float(np.sum(np.abs(w))), "net": float(np.sum(w)),
            "box": float(np.max(np.abs(w))), "nL": nL, "nS": nS,
            "mu_is": mu(w), "sigma_is": sigma(w), "es99_is": es99(w)}
    print(f"sparsified: gross={feas['gross']:.4f} net={feas['net']:+.2e} box={feas['box']:.4f} "
          f"legs={nL}L/{nS}S mu={feas['mu_is']:+.6f}/d es99={feas['es99_is']:.4%} "
          f"(budget {ES_BUDGET_UNIT:.2%})")
    sized = {a: float(w[i]) for i, a in enumerate(assets) if w[i] != 0.0}
    print("sized weights:", {k: f"{v:+.4f}" for k, v in sized.items()})
    assert nL <= 4 and nS <= 4 and feas["box"] <= BOX + 1e-9, "sparsify violated caps"
    if not (abs(feas["gross"] - 1.0) < 1e-9 and abs(feas["net"]) < 1e-9
            and feas["es99_is"] <= ES_BUDGET_UNIT + 1e-9):
        print("VERDICT: FAIL -- sparsified book violates constraints (infeasible post-sparsify).")
        Path("artifacts/carry_sized_book.json").write_text(json.dumps(
            {"verdict": "FAIL", "reason": "post-sparsify infeasible", "feas": feas,
             "weights": sized}, indent=2, default=float))
        return 0

    # ---- ONE OOS touch through the IDENTICAL runner ----
    oos_touches += 1
    assert oos_touches == 1, "more than one OOS touch"
    wframe = pd.DataFrame(np.tile(w, (len(day_index), 1)), index=day_index, columns=assets)
    wframe = wframe.reindex(columns=symbols).fillna(0.0)
    fm = {}
    for s in symbols:
        idx = pd.DatetimeIndex(pd.to_datetime(data[s].index, utc=True))
        ser = data[s]["funding"].astype(float)
        ser.index = idx
        fm[s] = ser[idx.hour.isin(FUNDING_MARK_HOURS)]
    fals.fund_marks_hourly = pd.DataFrame(fm).sort_index()
    fund_marks = daily_funding_frame(data).reindex(day_index).ffill()
    from vectorflow.validation.intraday_brackets import simulate_bracket_execution
    sim = simulate_bracket_execution(
        ohlc=ohlc, symbols=symbols, hour_index=hour_index,
        signal_weights=wframe, stop_loss_pct=None,
        trailing_take_profit_pct=None, fee_rate=FEE_RATE,
        slippage=SLIPPAGE, execution_lag_days=1,
        cascade_range_threshold=None)
    w_exec = wframe.shift(1).fillna(0.0)
    assert fals.GEAR == 0.30, "gear must be 0.30"
    eq, fund_summary = fals.geared_hourly_path(sim, w_exec, fund_marks, day_index)
    oos_days = day_index[(day_index >= pd.Timestamp(OOS_START, tz="UTC"))
                         & (day_index <= pd.Timestamp(OOS_END, tz="UTC"))]
    m_ = fals.touch_metrics(eq, oos_days)
    dfr = m_["dfr"]
    boot = fals.bootstrap(dfr)
    scored = compute_prop_score([{
        "key": "carry_sized", "pass_prob": boot["pass_prob"],
        "max_dd": abs(m_["max_dd_touch"]), "worst_day": abs(m_["worst_touch"]),
        "median_days": boot["median_days"] if np.isfinite(boot["median_days"]) else 1e9,
        "max_daily_gain": m_["max_gain"]}])[0]
    print(f"\nOOS hourly-TOUCH : worst={m_['worst_touch']:.3%} maxDD={m_['max_dd_touch']:.3%}")
    print(f"OOS close-to-close: worst={m_['worst_close']:.3%} maxDD={m_['max_dd_close']:.3%} "
          f"net={m_['net']:+.3%} Sharpe={m_['sharpe']:+.3f}")
    print(f"bootstrap: P(pass)={boot['pass_prob']:.1%} P(ruin)={boot['ruin_prob']:.1%} "
          f"median={'inf' if not np.isfinite(boot['median_days']) else f'{boot['median_days']:.0f}d'}")
    print(f"Q_prop={scored['q_prop']:.4f} passed={scored['passed']} failed={scored['failed_constraints']}")

    kills = []
    if not (m_["net"] > 0 and m_["sharpe"] > 0):
        kills.append(f"(i) OOS net={m_['net']:+.3%}/Sharpe={m_['sharpe']:+.3f} <= 0")
    if m_["worst_touch"] <= -0.03 or m_["max_dd_touch"] <= -(1.0 - 23500.0 / 25000.0):
        kills.append("(ii) touch barrier breach at gear 0.30")
    if boot["pass_prob"] < 0.50 or boot["ruin_prob"] > 0.05:
        kills.append(f"(iii) P(pass)={boot['pass_prob']:.1%}/P(ruin)={boot['ruin_prob']:.1%}")
    if not (m_["sharpe"] > 0):
        kills.append("(iv) OOS sign <= 0")
    verdict = "PASS -- sized book clears the barriers" if not kills else "FAIL -- " + "; ".join(kills)
    print(f"VERDICT: {verdict}")
    print("killed baseline: touch MaxDD -8.802%, P(pass) 39.2%, P(ruin) 34.0%")
    print(f"OOS touches: {oos_touches} (must be 1)")

    Path("artifacts/carry_sized_book.json").write_text(json.dumps({
        "weights": sized, "constraint": {"type": "ES99_EVT_scaled<=0.05_unit", "value": feas["es99_is"]},
        "is_fit": {"mu_per_day": feas["mu_is"], "sigma": feas["sigma_is"], "n_is": len(is_days),
                   "K": K_SCEN, "seed": SCEN_SEED, "slsqp_iters": res.nit},
        "oos": {"net": m_["net"], "sharpe": m_["sharpe"], "worst_touch": m_["worst_touch"],
                "maxdd_touch": m_["max_dd_touch"], "worst_close": m_["worst_close"],
                "maxdd_close": m_["max_dd_close"], "pass_prob": boot["pass_prob"],
                "ruin_prob": boot["ruin_prob"], "median_days": boot["median_days"],
                "q_prop": scored["q_prop"], "q_passed": scored["passed"],
                "q_failed": scored["failed_constraints"]},
        "baseline": {"maxdd_touch": -0.08802, "pass_prob": 0.392, "ruin_prob": 0.340},
        "oos_touches": oos_touches, "verdict": verdict,
    }, indent=2, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
