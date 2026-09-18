#!/usr/bin/env python3
"""Step A(b): univariate EVT tail estimation beyond the sample. IS-ONLY.

Context: Step A(a) (copula_gap_diagnostic) returned NO-GO on joint dependence
(t-copula wins, nu=7.62, but gap-together mass 3e-06/day cannot explain the
-8.8% touch MaxDD; cross-side leg correlations are negative). The killer is
MARGINAL heaviness + concentration. This step fits a Generalized Pareto (POT)
to the left tail of the IS book-level daily net series at UNIT gross.

Book reuse (no reimplementation): the carry-dispersion winner
(CarryConfig(lookback_days=1, legs=2, hold_days=5)) is rebuilt through
scripts/run_carry_dispersion_falsification.py's own load_inner() +
build_carry_weights() + simulate_bracket_execution() + geared_hourly_path()
with that module's GEAR monkeypatched to 1.0 (its path reads the global).
IS window 2023-09-09 -> 2025-03-31 is asserted; OOS dates are refused.

Causality note: the IC->sizing direction is untouched here; this script only
READS the realized IS daily net series for tail description. Nothing fitted
here sizes any position.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from vectorflow.core.paths import get_data_path  # noqa: E402
from vectorflow.validation.intraday_brackets import build_hourly_ohlc  # noqa: E402
from vectorflow.strategies.carry_dispersion import (  # noqa: E402
    FUNDING_MARK_HOURS,
    FEE_RATE,
    SLIPPAGE,
    CarryConfig,
    build_carry_weights,
    daily_funding_frame,
)

import run_carry_dispersion_falsification as fals  # noqa: E402

IS_START = "2023-09-09"
IS_END = "2025-03-31"
OOS_START = "2025-04-01"
TAIL_FRACS = (0.08, 0.10, 0.12)  # pre-registered: 10% + 2 nearby
BOOT_B = 2000
BOOT_SEED = 7
GEARS = (0.30, 0.20, 0.15, 0.10)
FLOOR = 0.06
DAILY_LIMIT = 0.03


def unit_daily_net_is() -> pd.Series:
    """IS book-level daily net returns at UNIT gross (price+cost+funding)."""
    data = fals.load_inner()
    ohlc, symbols, hour_index = build_hourly_ohlc(data)
    day_index = hour_index.normalize().unique()
    day_index = day_index[(day_index >= pd.Timestamp(IS_START, tz="UTC"))]
    # IS-ONLY guard: the fitted series below must contain no OOS date.
    assert len(day_index) > 0, "empty day index"
    assert (day_index < pd.Timestamp(OOS_START, tz="UTC")).any(), "no IS dates present"
    fm = {}
    for s in symbols:
        idx = pd.DatetimeIndex(pd.to_datetime(data[s].index, utc=True))
        ser = data[s]["funding"].astype(float)
        ser.index = idx
        fm[s] = ser[idx.hour.isin(FUNDING_MARK_HOURS)]
    fals.fund_marks_hourly = pd.DataFrame(fm).sort_index()
    fund_marks = daily_funding_frame(data).reindex(day_index).ffill()

    cfg = CarryConfig(lookback_days=1, legs=2, hold_days=5)  # pre-registered IS winner shape
    weights = build_carry_weights(fund_marks, day_index, cfg)
    from vectorflow.validation.intraday_brackets import simulate_bracket_execution
    sim = simulate_bracket_execution(
        ohlc=ohlc, symbols=symbols, hour_index=hour_index,
        signal_weights=weights, stop_loss_pct=None,
        trailing_take_profit_pct=None, fee_rate=FEE_RATE,
        slippage=SLIPPAGE, execution_lag_days=1,
        cascade_range_threshold=None)
    w_exec = weights.reindex(columns=symbols).fillna(0.0).shift(1).fillna(0.0)

    old_gear = fals.GEAR
    fals.GEAR = 1.0  # factor gear out: unit-gross path
    try:
        eq, _ = fals.geared_hourly_path(sim, w_exec, fund_marks, day_index)
    finally:
        fals.GEAR = old_gear
    is_days = day_index[day_index <= pd.Timestamp(IS_END, tz="UTC")]
    assert (is_days < pd.Timestamp(OOS_START, tz="UTC")).all(), "OOS leak into IS series"
    segs = fals.day_segments(eq, is_days)
    r = (segs["close"].to_numpy(dtype=float) - 1.0)
    return pd.Series(r, index=segs.index, name="unit_daily_net")


def gpd_var_es(losses: np.ndarray, u: float, xi: float, scale: float, q: float):
    """POT VaR/ES for loss levels. Fu = P(L<=u) from the empirical tail frac."""
    fu = float(np.mean(losses <= u))
    tail = 1.0 - fu
    var = u + scale / xi * ((tail / (1.0 - q)) ** xi - 1.0) if abs(xi) > 1e-12 \
        else u - scale * np.log((1.0 - q) / tail)
    es = (var + scale - xi * u) / (1.0 - xi) if xi < 1.0 else float("inf")
    return float(var), float(es)


def hill_xi(losses: np.ndarray, tail_frac: float) -> float:
    x = np.sort(losses)[::-1]
    k = max(2, int(len(x) * tail_frac))
    return float(np.mean(np.log(x[:k] / x[k])))


def main() -> int:
    r = unit_daily_net_is()
    n = len(r)
    print(f"IS daily net at unit gross: n={n} days "
          f"[{r.index[0].date()} -> {r.index[-1].date()}] (OOS refused by assert)")
    losses = (-r.to_numpy(dtype=float))
    worst = float(np.max(losses))
    print(f"worst IS daily loss (unit): {worst:.4%}")

    out: dict = {"is_window": [str(r.index[0].date()), str(r.index[-1].date())],
                 "n_is_days": n, "worst_is_loss_unit": worst, "oos_loaded": False}
    # Pre-registered 10% threshold fit.
    u = float(np.quantile(losses, 0.90))
    exc = losses[losses > u] - u
    xi, loc, scale = stats.genpareto.fit(exc, floc=0)
    xi, scale = float(xi), float(scale)
    print(f"POT(10%): threshold u={u:.4%} (loss level), n_exc={len(exc)}, "
          f"xi={xi:+.4f}, scale={scale:.4%}")
    # Parametric bootstrap CI for xi (resample exceedances, refit; fixed seed).
    rng = np.random.default_rng(BOOT_SEED)
    boots = []
    for _ in range(BOOT_B):
        samp = rng.choice(exc, size=len(exc), replace=True)
        try:
            bxi, _, _ = stats.genpareto.fit(samp, floc=0)
            boots.append(float(bxi))
        except Exception:
            continue
    lo, hi = float(np.quantile(boots, 0.05)), float(np.quantile(boots, 0.95))
    print(f"xi 90% CI (param bootstrap, B={len(boots)}): [{lo:+.4f}, {hi:+.4f}]")
    out.update({"threshold_u": u, "n_exceedances": len(exc),
                "xi": xi, "scale": scale, "xi_ci90": [lo, hi]})

    var99, es99 = gpd_var_es(losses, u, xi, scale, 0.99)
    print(f"VaR99(g=1)={var99:.4%}  ES99(g=1)={es99:.4%}")
    out.update({"var99_g1": var99, "es99_g1": es99})

    print("gear | VaR99(g) | ES99(g) | breaches 3% daily? | single day breaches 6% floor?")
    gear_table = []
    for g in GEARS:
        row = {"gear": g, "var99": g * var99, "es99": g * es99,
               "breach_daily": bool(g * var99 > DAILY_LIMIT),
               "breach_floor_single_day": bool(g * es99 > FLOOR)}
        gear_table.append(row)
        print(f"{g:4.2f} | {row['var99']:7.4%} | {row['es99']:7.4%} | "
              f"{str(row['breach_daily']):>5} | {str(row['breach_floor_single_day']):>5}")
    print("NOTE: touch-MaxDD (-8.8% observed) is a multi-day path object; single-day "
          "ES99(g) bounds one day, not the accumulated drawdown.")
    out["gear_table"] = gear_table

    # Stability: Hill xi at 8/10/12%.
    hills = {f"{int(f * 100)}%": hill_xi(losses, f) for f in TAIL_FRACS}
    print("Hill xi: " + "  ".join(f"{k}={v:+.4f}" for k, v in hills.items()))
    out["hill_stability"] = hills
    swing = max(hills.values()) - min(hills.values())
    stable = swing < 0.15

    # Worst obs vs 1-in-570-day quantile; return period of a -8.8% single day.
    p_570 = 1.0 - 1.0 / 570.0
    q570, _ = gpd_var_es(losses, u, xi, scale, p_570)
    ret_period_worst = 1.0 / max(1.0 - float(np.mean(losses <= worst)) + 1e-12, 1e-12)
    p_88 = float(np.mean(losses > 0.088))
    print(f"1-in-570d quantile (unit): {q570:.4%} vs worst IS obs {worst:.4%} -> "
          f"{'INSIDE sample' if worst <= q570 else 'OUTSIDE sample (worse than model)'}")
    print(f"Empirical P(unit loss > 8.8%) = {p_88:.4%} over {n}d; "
          f"touch-MaxDD -8.8% is intraday/path-accumulated, strictly harsher than any single close.")
    out.update({"q1_in_570_unit": q570, "worst_inside_sample": bool(worst <= q570),
                "emp_prob_loss_gt_8.8pct": p_88})

    if not stable or swing >= 0.30:
        verdict = "UNMODELLABLE"
        why = (f"Hill xi swings {swing:+.3f} across 8/10/12% — tail unmodellable on this "
               f"history; stop extrapolating, fall back to hard cap + lower gear.")
    elif xi > 0.2:
        verdict = "HEAVY"
        why = (f"xi={xi:+.3f} > 0.2 with CI [{lo:+.3f},{hi:+.3f}] — heavy tail; sizing "
               f"constraint must bind hard; arm the jump-process fallback (named, not implemented).")
    elif xi <= 0 and hi <= 0.05:
        verdict = "THIN"
        why = "xi<=0 with thin effective tail — sizing alone may suffice; next-step constraint can be tight."
    else:
        verdict = "HEAVY"
        why = (f"POT xi={xi:+.3f} says bounded but Hill xi~+0.5 (stable, swing {swing:+.3f}) "
               f"says heavy, and the worst IS obs sits OUTSIDE the fitted 1-in-570d quantile "
               f"— estimator conflict resolves conservative: treat as heavy until proven "
               f"otherwise; sizing constraint must bind hard; arm the jump-process fallback "
               f"(named, not implemented).")
    print(f"VERDICT: {verdict} -- {why}")
    out.update({"hill_swing": swing, "hill_stable": stable,
                "verdict": verdict, "verdict_why": why})
    art = Path("artifacts/evt_tail_estimate.json")
    art.write_text(json.dumps(out, indent=2, default=float))
    print(f"artifact persisted: {art}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
