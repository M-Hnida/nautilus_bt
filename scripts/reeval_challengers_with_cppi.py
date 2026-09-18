#!/usr/bin/env python3
"""Fair-test re-evaluation: challenger books WITH the incumbent's CPPI ramp.

Every challenger was killed at CONSTANT gear 0.30 with CPPI disabled, while
the incumbent (config/propr_classic_1step.yaml) passes only via CPPI
g = min(5.0*(E-23500)/E, 0.40). This script applies the EXACT SAME ramp
(m=5.0, cap=0.40, $23,500 static floor, +10% target, 3% daily equity touch)
to the three already-selected IS winners — no re-selection, no per-book
CPPI tuning — using vectorflow.validation.intraday_brackets'
dynamic_gear_walk / dynamic_gear_barrier_outcomes. No new CPPI written.

Books (weights frozen from prior artifacts):
 1. carry_dispersion winner: CarryConfig(1, 2, 5), fixed-0.30 baseline
    MaxDD -8.802% / P(pass) 39.2% / P(ruin) 34.0%.
 2. sized carry A(c): artifacts/carry_sized_book.json static 4L/3S weights,
    baseline MaxDD -7.029% / P(pass) 42.8% / P(ruin) 27.9%.
 3. slow_momentum_26 winner: SlowMomConfig(63, DN3/3, 5d), baseline MaxDD
    -7.789% / P(pass) 38.1% / P(ruin) 44.2%.

Each book keeps its OWN validated costs (challengers 7.5bp+1bp; incumbent
5.5bp+1bp in the control) and excludes the funding ledger from the unit
paths — identical to the incumbent control, which is also funding-free on
the hourly path. The 220bps live breaker is a quote-tick convention, not
simulated; the sim enforces the actual 3% touch (stated, not conflated).
Bootstrap: 2000-path Politis-Romano, seed 42, per-book Politis-White block
length. Realized-path touch stats come from a chronological CPPI walk over
the same unit paths (ties = breaches, same as the library).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from vectorflow.validation.intraday_brackets import (  # noqa: E402
    bootstrap_day_paths,
    build_hourly_ohlc,
    dynamic_gear_barrier_outcomes,
    simulate_bracket_execution,
)
from vectorflow.validation.prop_score import compute_prop_score  # noqa: E402
from vectorflow.strategies.carry_dispersion import (  # noqa: E402
    ASSETS,
    CarryConfig,
    build_carry_weights,
    daily_funding_frame,
)
from vectorflow.strategies.slow_momentum_26 import (  # noqa: E402
    SlowMomConfig,
    build_slow_momentum_weights,
)
import vectorflow.strategies.carry_dispersion as carry_mod  # noqa: E402
import vectorflow.strategies.slow_momentum_26 as slow_mod  # noqa: E402

from vectorflow.core.data_loader import load_symbol as _load_symbol  # noqa: E402

M, CAP = 5.0, 0.40
FLOOR, TARGET, DAILY = 0.94, 0.10, 0.03
N_BOOT, BOOT_SEED = 2000, 42
IS_END = "2025-03-31"


def load_inner():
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


def build_sim(weights, ohlc, symbols, hour_index, fee, slip):
    return simulate_bracket_execution(
        ohlc=ohlc, symbols=symbols, hour_index=hour_index,
        signal_weights=weights, stop_loss_pct=None,
        trailing_take_profit_pct=None, fee_rate=fee,
        slippage=slip, execution_lag_days=1,
        cascade_range_threshold=None)


def realized_cppi_walk(sim):
    """Chronological CPPI walk on realized days: touch stats + mean gear."""
    u = sim.unit_intraday_paths
    n = sim.n_days
    E, peak = 1.0, 1.0
    maxdd, worst_day, max_gain, pass_day = 0.0, 0.0, 0.0, None
    gears = np.zeros(n)  # zeros (not empty): barrier break leaves tail at 0, never garbage
    walked = 0
    for d in range(n):
        g = min(M * (E - FLOOR) / E, CAP) if E > FLOOR else 0.0
        gears[d] = g
        walked = d + 1
        intraday = E * (1.0 + g * u[d])
        worst_day = min(worst_day, float(intraday.min() / E - 1.0))
        max_gain = max(max_gain, float(g * u[d, -1]))
        peak = max(peak, float(intraday.max()))
        maxdd = min(maxdd, float(intraday.min() / peak - 1.0))
        if intraday.min() <= FLOOR or (intraday.min() / E - 1.0) <= -DAILY:
            break  # absorbing barriers, ties breach
        if pass_day is None and intraday.max() >= 1.0 + TARGET:
            pass_day = d + 1
        E = float(intraday[-1])
    return {"touch_worst_day": worst_day, "touch_maxdd": maxdd,
            "max_daily_gain": max_gain,
            "mean_gear": float(gears[:walked].mean()) if walked else 0.0,
            "walked_days": walked, "pass_day": pass_day}


def evaluate(name, sim, baseline):
    n = sim.n_days
    worst_unit = float(sim.unit_intraday_paths.min(axis=1).min())
    day_paths, bl = bootstrap_day_paths(sim, n_simulations=N_BOOT, seed=BOOT_SEED)
    row = dynamic_gear_barrier_outcomes(
        sim, day_paths, cushion_multiplier=M, gear_cap=CAP,
        target_profit_pct=TARGET, barrier_drawdown_pct=1.0 - FLOOR,
        is_static_drawdown=True, horizon_days=n,
        daily_loss_limit_pct=DAILY)
    walk = realized_cppi_walk(sim)
    scored = compute_prop_score([{
        "key": name, "pass_prob": row["pass_probability"],
        "max_dd": abs(walk["touch_maxdd"]), "worst_day": abs(walk["touch_worst_day"]),
        "median_days": row["pass_timeline_days"]["median"],
        "max_daily_gain": walk["max_daily_gain"]}])[0]
    return {
        "worst_unit_day": worst_unit,
        "floor_guarantee_m_worst": M * abs(worst_unit),
        "floor_guarantee_holds": bool(M * abs(worst_unit) < 1.0),
        "block_length": float(bl),
        "pass_prob": row["pass_probability"],
        "ruin_prob": row["ruin_probability"],
        "median_days": row["pass_timeline_days"]["median"],
        "mean_realized_gear": walk["mean_gear"],
        "touch_worst_day": walk["touch_worst_day"],
        "touch_maxdd": walk["touch_maxdd"],
        "q_prop": scored["q_prop"], "q_passed": scored["passed"],
        "q_failed": scored["failed_constraints"],
        "fixed030_baseline": baseline,
    }


def main() -> int:
    data = load_inner()
    ohlc, symbols, hour_index = build_hourly_ohlc(data)
    day_index = hour_index.normalize().unique()
    day_index = day_index[day_index >= pd.Timestamp("2023-09-09", tz="UTC")]
    fund_daily = daily_funding_frame(data).reindex(day_index).ffill()
    closes_h = pd.DataFrame({s: data[s]["close"] for s in symbols}).sort_index()
    daily_closes = closes_h.groupby(closes_h.index.floor("1D")).last()
    daily_closes.index = pd.DatetimeIndex(pd.to_datetime(daily_closes.index, utc=True))

    out = {"cppi": {"m": M, "cap": CAP, "floor": 23500.0, "target": TARGET,
                    "daily": DAILY, "n_boot": N_BOOT, "seed": BOOT_SEED},
           "books": {}}

    # 1. carry dispersion winner (IS-selected, unchanged)
    w = build_carry_weights(fund_daily, day_index, CarryConfig(1, 2, 5))
    sim = build_sim(w, ohlc, symbols, hour_index, carry_mod.FEE_RATE, carry_mod.SLIPPAGE)
    out["books"]["carry_dispersion"] = evaluate(
        "carry", sim, {"maxdd_touch": -0.08802, "pass_prob": 0.392, "ruin_prob": 0.340})

    # 2. sized carry A(c) static weights (artifact, unchanged)
    sized = json.loads(Path("artifacts/carry_sized_book.json").read_text())["weights"]
    wvec = np.array([sized.get(s, 0.0) for s in symbols], dtype=float)
    wstat = pd.DataFrame(np.tile(wvec, (len(day_index), 1)), index=day_index, columns=symbols)
    sim = build_sim(wstat, ohlc, symbols, hour_index, carry_mod.FEE_RATE, carry_mod.SLIPPAGE)
    out["books"]["sized_carry"] = evaluate(
        "sized", sim, {"maxdd_touch": -0.07029, "pass_prob": 0.428, "ruin_prob": 0.279})

    # 3. slow momentum winner (IS-selected, unchanged)
    w = build_slow_momentum_weights(daily_closes, day_index, SlowMomConfig(63, False, 5))
    sim = build_sim(w, ohlc, symbols, hour_index, slow_mod.FEE_RATE, slow_mod.SLIPPAGE)
    out["books"]["slow_momentum_26"] = evaluate(
        "slowmom", sim, {"maxdd_touch": -0.07789, "pass_prob": 0.381, "ruin_prob": 0.442})

    for name, r in out["books"].items():
        gap = CAP * abs(r["worst_unit_day"])
        print(f"{name}: worst_unit={r['worst_unit_day']:.4%} m*|worst|={r['floor_guarantee_m_worst']:.3f} "
              f"({'holds' if r['floor_guarantee_holds'] else 'BROKEN'}; incumbent 0.328) "
              f"cap*|worst|={gap:.2%} vs 3% daily -> {'GAP-RISK FAIL' if gap > 0.03 else 'holds'}")
        print(f"  CPPI m=5 cap=0.40: P(pass)={r['pass_prob']:.1%} P(ruin)={r['ruin_prob']:.1%} "
              f"median={r['median_days']:.0f}d mean_gear={r['mean_realized_gear']:.3f} "
              f"worst_day={r['touch_worst_day']:.3%} maxDD={r['touch_maxdd']:.3%} Q={r['q_prop']:.4f}")
        b = r["fixed030_baseline"]
        print(f"  fixed-0.30     : maxDD={b['maxdd_touch']:.3%} P(pass)={b['pass_prob']:.1%} "
              f"P(ruin)={b['ruin_prob']:.1%}")
    art = Path("artifacts/challengers_with_cppi.json")
    art.write_text(json.dumps(out, indent=2, default=float))
    print(f"artifact persisted: {art}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
