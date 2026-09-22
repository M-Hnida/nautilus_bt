#!/usr/bin/env python3
"""Propr Classic 1-Step validation plots (PNG). All series computed live.

Regenerates ``plots/propr_classic_1step_validation.png`` (4 panels: CPPI
equity vs barriers, underwater curve, bootstrap outcome/timeline, CPPI gear).
"""
# ruff: noqa: E402, F841
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from vectorflow.core.data_loader import load_symbol as _load_symbol
from vectorflow.core.config_manager import load_strategy_config
from vectorflow.validation.intraday_brackets import (
    build_hourly_ohlc, build_signal_weights, simulate_bracket_execution,
    dynamic_gear_walk, dynamic_gear_barrier_outcomes, bootstrap_day_paths,
)

U = ["BTCUSDT","ETHUSDT","SOLUSDT","DOGEUSDT","AVAXUSDT","NEARUSDT","LINKUSDT","BNBUSDT","ADAUSDT","APTUSDT"]
CAP, TARGET, FLOOR, DAILY = 25000.0, 0.10, 0.06, 0.03
M, CAP_G = 5.0, 0.40
OUT = REPO / "plots" / "propr_classic_1step_validation.png"


def main() -> None:
    data = {}
    for s in U:
        df = _load_symbol(s)
        data[s] = df

    params = load_strategy_config("propr_classic_1step").get("parameters", {})
    ohlc, symbols, hour_index = build_hourly_ohlc(data)
    weights = build_signal_weights(data, params)
    sim = simulate_bracket_execution(ohlc=ohlc, symbols=symbols, hour_index=hour_index, signal_weights=weights,
                                     stop_loss_pct=None, trailing_take_profit_pct=None,
                                     fee_rate=0.00055, slippage=0.0001, cascade_range_threshold=None)

    n = sim.n_days
    idx = np.arange(n)
    gears, opens = dynamic_gear_walk(sim, idx, cushion_multiplier=M, gear_cap=CAP_G,
                                     barrier_drawdown_pct=FLOOR, is_static_drawdown=True)
    marks = opens[:, None] * (1.0 + gears[:, None] * sim.unit_intraday_paths)
    closes = opens * (1.0 + gears * sim.unit_intraday_paths[:, -1])
    hourly_grid = marks.reshape(n, 24)
    equity_flat = (CAP * hourly_grid).ravel()
    day_ts = sim.day_index
    hour_ts = sim.hour_index
    peak = np.maximum.accumulate(equity_flat)
    dd = equity_flat / peak - 1.0

    day_open = CAP * opens
    sod = marks.min(axis=1) / opens - 1.0

    day_paths, bl = bootstrap_day_paths(sim, n_simulations=2000, seed=42)
    verdict = dynamic_gear_barrier_outcomes(sim, day_paths, cushion_multiplier=M, gear_cap=CAP_G,
                                            target_profit_pct=TARGET, barrier_drawdown_pct=FLOOR,
                                            is_static_drawdown=True, horizon_days=n, daily_loss_limit_pct=DAILY)

    split_day = int(n * 0.70)
    oos_ts = day_ts[split_day]

    fig, ax = plt.subplots(4, 1, figsize=(15, 17), sharex=False,
                           gridspec_kw={"height_ratios": [3, 1.5, 1.5, 1.4]})
    fig.patch.set_facecolor("#0e1117")
    for a in ax:
        a.set_facecolor("#0e1117")
        a.tick_params(colors="#c9d1d9")
        for sp in a.spines.values():
            sp.set_color("#30363d")
        a.grid(alpha=0.15, color="#8b949e")

    # P1 equity vs barriers
    a1 = ax[0]
    a1.plot(hour_ts, equity_flat, color="#00e676", lw=1.4, label="CPPI equity (hourly marks, $25k)")
    a1.axhline(CAP * (1 + TARGET), color="#00b0ff", ls="--", lw=1.4, label=f"Target +10%  (${CAP*1.1:,.0f})")
    a1.axhline(CAP * (1 - FLOOR), color="#ff5252", ls="--", lw=1.6, label=f"Static floor -6%  (${CAP*0.94:,.0f})")
    a1.axvline(oos_ts, color="#ffd600", ls=":", lw=1.6, label=f"IS/OOS split ({oos_ts.date()})")
    a1.set_title(f"Strategy A - Propr Classic 1-Step CPPI (m=5, cap=0.40)   |   "
                 f"bootstrap P(pass)={verdict['pass_probability']:.1%}  P(ruin)={verdict['ruin_probability']:.1%}  "
                 f"median={verdict['pass_timeline_days']['median']/30.44:.1f}mo",
                 color="#e6edf3", fontsize=12)
    a1.set_ylabel("Equity ($)", color="#c9d1d9")
    a1.legend(loc="upper left", facecolor="#161b22", edgecolor="#30363d", labelcolor="#c9d1d9", fontsize=9)
    a1.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))

    # P2 underwater
    a2 = ax[1]
    a2.fill_between(hour_ts, dd * 100, 0, color="#ef5350", alpha=0.55, label="Drawdown (hourly)")
    a2.axhline(-FLOOR * 100, color="#ff5252", ls="--", lw=1.4, label="-6.0% static floor")
    a2.axhline(-DAILY * 100, color="#ff9800", ls="--", lw=1.2, label="-3.0% daily loss")
    a2.set_ylabel("Drawdown (%)", color="#c9d1d9")
    a2.set_title(f"Underwater curve   |   intraday MaxDD={float(dd.min()):.2%}   worst SOD day={float(sod.min()):.2%}   "
                 f"floor breaches={int((marks <= 1-FLOOR).sum())}   daily breaches={int((sod <= -DAILY).sum())}",
                 color="#e6edf3", fontsize=11)
    a2.legend(loc="lower left", facecolor="#161b22", edgecolor="#30363d", labelcolor="#c9d1d9", fontsize=9)

    # P3 bootstrap outcome + timeline
    a3 = ax[2]
    tl = verdict["pass_timeline_days"]
    outcome_labels = ["P(pass)", "P(ruin)", "P(undecided)"]
    outcome_vals = [verdict["pass_probability"] * 100, verdict["ruin_probability"] * 100,
                    verdict["undecided_probability"] * 100]
    colors = ["#00e676", "#ff5252", "#8b949e"]
    bars = a3.bar(outcome_labels, outcome_vals, color=colors, alpha=0.85, width=0.55)
    for b, v in zip(bars, outcome_vals):
        a3.text(b.get_x() + b.get_width() / 2, v + 2, f"{v:.1f}%", ha="center", color="#e6edf3", fontsize=10)
    a3.set_ylim(0, 108)
    a3.set_ylabel("% of 2000 paths", color="#c9d1d9")
    a3.set_title(f"Bootstrap ({day_paths.shape[0]} stationary block-bootstrap paths, block len {bl:.2f}d, seed 42)   |   "
                 f"time to +10%: p25 {tl['fastest_25_percent']/30.44:.1f}mo, median {tl['median']/30.44:.1f}mo, "
                 f"p75 {tl['slowest_75_percent']/30.44:.1f}mo",
                 color="#e6edf3", fontsize=11)
    a3.text(0.99, 0.72, f"ruin by daily-loss: {verdict['ruin_by_daily_loss_probability']*100:.1f}%\n"
                        f"ruin by drawdown : {verdict['ruin_by_max_drawdown_probability']*100:.1f}%",
            transform=a3.transAxes, ha="right", va="top", color="#c9d1d9", fontsize=9,
            bbox=dict(facecolor="#161b22", edgecolor="#30363d"))

    # P4 gear
    a4 = ax[3]
    a4.plot(day_ts, gears, color="#b388ff", lw=1.3, label=f"CPPI gear (mean {gears.mean():.3f})")
    a4.axhline(CAP_G, color="#ff5252", ls="--", lw=1.2, label=f"gear cap {CAP_G:.2f}")
    a4.axhline(M * FLOOR, color="#00e676", ls=":", lw=1.4, label=f"initial gear m*6% = {M*FLOOR:.2f}")
    a4.axvline(oos_ts, color="#ffd600", ls=":", lw=1.4)
    a4.set_ylabel("gross gear", color="#c9d1d9")
    a4.set_xlabel("date", color="#c9d1d9")
    a4.set_title("Cushion-proportional gear  g_d = min(5*(E_d - $23,500)/E_d, 0.40)   set at 00:00 UTC open",
                 color="#e6edf3", fontsize=11)
    a4.legend(facecolor="#161b22", edgecolor="#30363d", labelcolor="#c9d1d9", fontsize=9)

    plt.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUT, dpi=140, facecolor=fig.get_facecolor(), bbox_inches="tight")
    print(f"[OK] saved {OUT}  ({OUT.stat().st_size/1024:.0f} KB)")
    print(f"     days={n}  split={oos_ts.date()}  bl={bl:.2f}d")
    print(f"     intraday MaxDD={float(dd.min()):.2%}  worstSOD={float(sod.min()):.2%}  meanGear={gears.mean():.3f}")
    print(f"     bootstrap P(pass)={verdict['pass_probability']:.1%} P(ruin)={verdict['ruin_probability']:.1%} "
          f"median={verdict['pass_timeline_days']['median']/30.44:.1f}mo")


if __name__ == "__main__":
    main()
