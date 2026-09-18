#!/usr/bin/env python3
"""
S2 Funding-Spread RV: Prop-Viability Barrier Test
===================================================
misc/new_mechanisms_test.py ran the funding-spread relative-value mechanism
(long the most-negative-funding asset, short the most-positive, beta-weighted
dollar-neutral, 24-72h holds) at unit gross notional. The SIGNAL has positive
net expectancy (avgR_net +0.00118/episode, 53.6% win, Sharpe +1.44) but at
unit gross the equity path breaches every prop barrier (MaxDD -51%, worst
day -17.6%). That is a SIZING failure, not a signal failure.

This script asks: is there a sizing (constant gear or CPPI ramp on the
static floor) under which the SAME causal hourly return stream passes the
Propr Classic 1-Step barriers (+10% target, 6% static floor, 3% daily loss
touch)?

Method:
1. Rebuild run_s2 verbatim (same constants, same causal .shift(1) fills,
   same funding carry and costs) -> hourly net return stream at unit gross.
2. Restructure into (n_days, 24) unit intraday paths measured from each
   00:00 UTC open (the prop daily-loss convention), no resampling.
3. Worst-day and MaxDD feasibility at constant gear g: closed-form bounds
   plus exact scan.
4. Stationary block bootstrap (same protocol as scripts/run_propr_cppi.py:
   Politis-White block length, 2000 paths, seed 42) -> barrier verdicts for
   constant gear grid and CPPI m x cap grid, both Propr equity limits as
   absorbing barriers on the hourly path, ties are breaches.
5. Honest reporting per Rule 2: if no sizing passes, that is the verdict.

Conventions identical to misc/new_mechanisms_test.py: taker 0.0004 +
slippage 0.0001 per side on turnover notional; funding per-bar as stored.

Run: python scripts/run_s2_prop_viability.py
"""

from __future__ import annotations

import logging
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vectorflow.core.data_loader import load_symbol as _load_symbol
from vectorflow.validation.intraday_brackets import (
    BARS_PER_DAY,
    bootstrap_day_paths,
    dynamic_gear_barrier_outcomes,
)
from vectorflow.validation.quant_validator import (
    estimate_optimal_block_length,
    stationary_block_resample,
)

log = logging.getLogger("S2PropViability")

# --- identical to misc/new_mechanisms_test.py ---------------------------
SYMBOLS_10 = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "DOGEUSDT", "AVAXUSDT",
              "NEARUSDT", "LINKUSDT", "BNBUSDT", "ADAUSDT", "APTUSDT"]
COST_PER_SIDE = 0.0005
VEL_WIN = 168

# --- Propr Classic 1-Step barriers (identical to run_propr_cppi.py) -----
PROPR_TARGET: float = 0.10
PROPR_STATIC_BARRIER: float = 0.06
PROPR_DAILY_LOSS: float = 0.03

BOOTSTRAP_SIMULATIONS: int = 2000
BOOTSTRAP_SEED: int = 42
MONTHS_PER_DAY: float = 30.4375

CONSTANT_GRID: List[float] = [0.02, 0.05, 0.10, 0.15, 0.20, 0.30]
MULTIPLIER_GRID: List[float] = [3.0, 5.0, 7.0]
CAP_GRID: List[float] = [0.05, 0.10, 0.20]


def load_1h() -> Dict[str, pd.DataFrame]:
    data = {}
    for sym in SYMBOLS_10:
        df = _load_symbol(sym)
        data[sym] = df.sort_index()
    return data


def close_panel(data: dict) -> pd.DataFrame:
    return pd.DataFrame({s: data[s]["close"].astype(float)
                         for s in SYMBOLS_10}).sort_index().dropna()


def ols_beta(la: pd.Series, lb: pd.Series, i: int, win: int = 168) -> float:
    if i < win:
        return 1.0
    y = la.iloc[i - win:i].to_numpy()
    x = lb.iloc[i - win:i].to_numpy()
    X = np.column_stack([np.ones_like(x), x])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return float(beta[1]) if np.isfinite(beta[1]) else 1.0


def run_s2_net_hourly(data: dict, px: pd.DataFrame) -> pd.Series:
    """
    run_s2 from misc/new_mechanisms_test.py, returning the hourly NET return
    stream at unit gross (price PnL + funding carry - turnover costs).
    Verbatim causal structure: funding ranked on .shift(1), positions filled
    one bar later, funding carry as-stored.
    """
    fund = pd.DataFrame({s: data[s]["funding"].reindex(px.index).fillna(0.0).astype(float)
                         for s in SYMBOLS_10})
    logp = np.log(px)
    pos = pd.DataFrame(0.0, index=px.index, columns=SYMBOLS_10)
    fund_pnl = pd.Series(0.0, index=px.index)
    cur_l, cur_s = None, None
    ep_wl, ep_ws = 0.0, 0.0
    held = 0
    cost_acc = 0.0
    fund_ep_carry = 0.0
    idx = list(px.index)
    for i, t in enumerate(idx):
        fr = fund.shift(1).loc[t]
        if fr.isna().all():
            continue
        l_sym, s_sym = str(fr.idxmin()), str(fr.idxmax())
        if cur_l is None:
            b = ols_beta(logp[l_sym], logp[s_sym], i)
            wl = abs(b) / (1.0 + abs(b)) if np.isfinite(b) and b != 0 else 0.5
            ws = -1.0 / (1.0 + abs(b)) if np.isfinite(b) and b != 0 else -0.5
            cur_l, cur_s, held = l_sym, s_sym, 0
            ep_wl, ep_ws = wl, ws
            cost_acc = (abs(wl) + abs(ws)) * COST_PER_SIDE
            fund_ep_carry = 0.0
        else:
            held += 1
            rank_flip = (l_sym != cur_l) or (s_sym != cur_s)
            if (held >= 72) or (held >= 24 and rank_flip):
                cost_acc += (abs(ep_wl) + abs(ep_ws)) * COST_PER_SIDE
                b = ols_beta(logp[l_sym], logp[s_sym], i)
                wl = abs(b) / (1.0 + abs(b)) if np.isfinite(b) and b != 0 else 0.5
                ws = -1.0 / (1.0 + abs(b)) if np.isfinite(b) and b != 0 else -0.5
                cur_l, cur_s, held = l_sym, s_sym, 0
                ep_wl, ep_ws = wl, ws
                cost_acc = (abs(wl) + abs(ws)) * COST_PER_SIDE
                fund_ep_carry = 0.0
        pos.loc[t, cur_l] = ep_wl
        pos.loc[t, cur_s] = ep_ws
        carry = -(ep_wl * float(fund[cur_l].loc[t]) + ep_ws * float(fund[cur_s].loc[t]))
        fund_pnl.loc[t] = carry
        fund_ep_carry += carry
    pos = pos.shift(1).fillna(0.0)
    rets = px.pct_change().fillna(0.0)
    price_rets = (pos * rets).sum(axis=1)
    price_rets = price_rets + fund_pnl.shift(1).fillna(0.0)
    notional = pos.abs().sum(axis=1)
    turnover = notional.diff().abs().fillna(0.0)
    turnover.iloc[0] = float(notional.iloc[0])
    return price_rets - turnover * COST_PER_SIDE


def hourly_net_to_unit_paths(net_hourly: pd.Series) -> Tuple[np.ndarray, pd.DatetimeIndex]:
    """
    Fold an hourly net-return stream into (n_days, 24) fractional paths
    measured from each day's 00:00 UTC open. The path is the CUMULATIVE
    equity factor from the day open: path[:, t] = prod(1 + r[:t+1]) - 1,
    so path[:, -1] is the day's total return (open-mark to close-mark).
    """
    df = net_hourly.to_frame("r")
    grouped = df.groupby([df.index.year, df.index.month, df.index.day])
    rows = []
    day_keys = []
    for (_, _, _), day_df in grouped:
        if len(day_df) != BARS_PER_DAY:
            continue
        factors = np.cumprod(1.0 + day_df["r"].to_numpy()) - 1.0
        rows.append(factors)
        day_keys.append(day_df.index[0].normalize())
    return np.asarray(rows, dtype=np.float64), pd.DatetimeIndex(day_keys)


def hourly_stats(unit_paths: np.ndarray) -> Dict[str, float]:
    daily = unit_paths[:, -1]  # day total return (open-mark to close-mark)
    eq = np.cumprod(1.0 + daily)
    years = len(daily) / 365.0
    cagr = float(eq[-1] ** (1.0 / years) - 1.0)
    mu = float(np.mean(daily))
    sd = float(np.std(daily, ddof=1))
    sharpe = float(mu / sd * np.sqrt(365)) if sd > 0 else 0.0
    down = daily[daily < 0]
    dsd = float(np.sqrt(np.mean(down ** 2))) if down.size else 0.0
    sortino = float(mu / dsd * np.sqrt(365)) if dsd > 0 else 0.0
    peak = np.maximum.accumulate(eq)
    maxdd = float((eq / peak - 1.0).min())
    worst = float(daily.min())
    return {"n_days": len(daily), "cagr": cagr, "sharpe": sharpe,
            "sortino": sortino, "maxdd": maxdd, "worst_day": worst,
            "calmar": cagr / abs(maxdd) if maxdd < 0 else 0.0}


def log_section(title: str) -> None:
    log.info("")
    log.info("=" * 92)
    log.info(f"  {title}")
    log.info("=" * 92)


def log_row(label: str, row: Dict[str, Any]) -> None:
    timeline = row["pass_timeline_days"]
    initial = row.get("initial_gear", row.get("gross_exposure_scale"))
    log.info(
        f"  {label:<18} {initial:>7.3f}"
        f"{row['pass_probability']:>9.1%}{row['ruin_probability']:>9.1%}"
        f"{row['ruin_by_daily_loss_probability']:>8.1%}{row['ruin_by_max_drawdown_probability']:>8.1%}"
        f"{row['undecided_probability']:>8.1%}"
        f"{timeline['median'] / MONTHS_PER_DAY:>9.1f}{timeline['slowest_75_percent'] / MONTHS_PER_DAY:>9.1f}"
    )


def log_header() -> None:
    log.info(f"  {'model':<18} {'g0/g':>7}{'P(pass)':>9}{'P(ruin)':>9}{'ruinDL':>8}{'ruinDD':>8}{'undec':>8}"
             f"{'med mo':>9}{'p75 mo':>9}")
    log.info("  " + "-" * 88)


def bootstrap_s2_paths(
    unit_paths: np.ndarray,
    n_simulations: int = BOOTSTRAP_SIMULATIONS,
    seed: int = BOOTSTRAP_SEED,
) -> Tuple[np.ndarray, float]:
    """Stationary block bootstrap on S2 daily unit returns (day-index paths)."""
    daily = unit_paths[:, -1]
    block_length = estimate_optimal_block_length(daily)
    block_length = float(np.clip(block_length, 1.0, float(len(daily))))
    day_space = np.arange(len(daily), dtype=np.int64)
    rng = np.random.default_rng(seed)
    paths = np.stack([
        stationary_block_resample(day_space, len(daily), block_length, rng).astype(np.int64)
        for _ in range(n_simulations)
    ])
    return paths, block_length


def simulate_barriers_from_paths(
    unit_paths: np.ndarray,
    day_indices: np.ndarray,
    gross_exposure_scale: Optional[float],
    cushion_multiplier: Optional[float],
    gear_cap: Optional[float],
    horizon_days: int,
) -> Dict[str, Any]:
    """
    Evaluate Propr barriers on the S2 hourly return stream for either a
    constant gear or the CPPI dynamic rule, using the intraday_brackets
    barrier functions via a lightweight adapter.
    """

    class _S2Sim:
        pass

    sim = _S2Sim()
    sim.unit_intraday_paths = unit_paths  # hourly path from day open, fraction
    sim.n_days = int(unit_paths.shape[0])
    sim.unit_daily_paths = unit_paths[:, -1] - unit_paths[:, 0]

    day_paths = day_indices

    if gross_exposure_scale is not None:
        return bootstrap_barrier_s2(
            sim, day_paths, gross_exposure_scale, horizon_days
        )
    return dynamic_gear_barrier_s2(
        sim, day_paths, cushion_multiplier, gear_cap, horizon_days
    )


def bootstrap_barrier_s2(sim, day_paths, g, horizon_days) -> Dict[str, Any]:
    """Constant-gear barrier outcomes, adapted from bootstrap_barrier_outcomes."""
    never = np.iinfo(np.int64).max
    unit_paths = sim.unit_intraday_paths
    n_paths = int(day_paths.shape[0])
    horizon_days = int(min(horizon_days, sim.n_days))
    sampled_all = day_paths[:, :horizon_days]

    static_floor = 1.0 - PROPR_STATIC_BARRIER
    target_level = 1.0 + PROPR_TARGET
    daily_floor_factor = 1.0 - PROPR_DAILY_LOSS

    passed_count = ruined_count = daily_loss_ruined = barrier_ruined = 0
    days_to_pass: List[np.ndarray] = []

    chunk = 500
    for start in range(0, n_paths, chunk):
        stop = min(start + chunk, n_paths)
        sampled = sampled_all[start:stop]
        batch = sampled.shape[0]

        equity = np.ones(batch)
        peak = np.ones(batch)
        verdict = np.zeros(batch, dtype=np.int8)
        pass_step = np.full(batch, never, dtype=np.int64)

        for d in range(horizon_days):
            live = verdict == 0
            n_live = int(live.sum())
            if n_live == 0:
                break
            live_idx = np.flatnonzero(live)
            u = unit_paths[sampled[live_idx, d]]
            factors = 1.0 + g * u
            marks = equity[live_idx][:, None] * factors

            target_hit = marks >= target_level
            barrier_hit = marks <= static_floor
            daily_hit = factors <= daily_floor_factor

            target_h = np.argmax(target_hit, axis=1)
            target_h = np.where(target_hit.any(axis=1), target_h, 24)
            barrier_h = np.argmax(barrier_hit, axis=1)
            barrier_h = np.where(barrier_hit.any(axis=1), barrier_h, 24)
            daily_h = np.argmax(daily_hit, axis=1)
            daily_h = np.where(daily_hit.any(axis=1), daily_h, 24)

            newly_passed = target_h < np.minimum(barrier_h, daily_h)
            newly_daily = (~newly_passed) & (daily_h < 24) & (daily_h <= barrier_h)
            newly_barrier = (~newly_passed) & (~newly_daily) & (barrier_h < 24)

            for j, k in enumerate(live_idx):
                if newly_passed[j]:
                    verdict[k] = 1
                    pass_step[k] = 1 + d * 24 + target_h[j]
                elif newly_daily[j]:
                    verdict[k] = 3
                elif newly_barrier[j]:
                    verdict[k] = 2
                else:
                    equity[k] = marks[j, -1]
                    peak[k] = max(peak[k], marks[j].max())

        passed_count += int((verdict == 1).sum())
        ruined_count += int((verdict >= 2).sum())
        daily_loss_ruined += int((verdict == 3).sum())
        barrier_ruined += int((verdict == 2).sum())
        days_to_pass.append(np.ceil(pass_step[verdict == 1] / 24))

    pass_days = np.concatenate(days_to_pass) if days_to_pass else np.array([])
    n_total = n_paths
    undecided = n_total - passed_count - ruined_count

    def quantile(v: float) -> float:
        return float(np.percentile(pass_days, v)) if pass_days.size else 0.0

    return {
        "pass_probability": passed_count / n_total,
        "ruin_probability": ruined_count / n_total,
        "ruin_by_daily_loss_probability": daily_loss_ruined / n_total,
        "ruin_by_max_drawdown_probability": barrier_ruined / n_total,
        "undecided_probability": undecided / n_total,
        "pass_timeline_days": {
            "fastest_25_percent": quantile(25.0),
            "median": quantile(50.0),
            "slowest_75_percent": quantile(75.0),
        },
        "gross_exposure_scale": float(g),
        "initial_gear": float(g),
    }


def dynamic_gear_barrier_s2(sim, day_paths, m, cap, horizon_days) -> Dict[str, Any]:
    """CPPI barrier outcomes on the S2 stream, per dynamic_gear_barrier_outcomes."""
    never = np.iinfo(np.int64).max
    unit_paths = sim.unit_intraday_paths
    n_paths = int(day_paths.shape[0])
    horizon_days = int(min(horizon_days, sim.n_days))

    static_floor = 1.0 - PROPR_STATIC_BARRIER
    target_level = 1.0 + PROPR_TARGET
    daily_floor_factor = 1.0 - PROPR_DAILY_LOSS

    passed_count = ruined_count = daily_loss_ruined = barrier_ruined = 0
    days_to_pass: List[np.ndarray] = []
    gear_integral_total = 0.0
    walked_days_total = 0

    chunk = 500
    for start in range(0, n_paths, chunk):
        stop = min(start + chunk, n_paths)
        sampled = day_paths[start:stop, :horizon_days]
        batch = sampled.shape[0]

        equity = np.ones(batch)
        peak = np.ones(batch)
        verdict = np.zeros(batch, dtype=np.int8)
        pass_step = np.full(batch, never, dtype=np.int64)
        gear_integral = np.zeros(batch)
        days_live = np.zeros(batch, dtype=np.int64)

        for d in range(horizon_days):
            live = verdict == 0
            n_live = int(live.sum())
            if n_live == 0:
                break
            live_idx = np.flatnonzero(live)
            u = unit_paths[sampled[live_idx, d]]
            cushion = np.maximum(equity[live_idx] - static_floor, 0.0)
            gear = np.minimum(m * cushion / equity[live_idx], cap)
            factors = 1.0 + gear[:, None] * u
            marks = equity[live_idx][:, None] * factors

            target_hit = marks >= target_level
            barrier_hit = marks <= static_floor
            daily_hit = factors <= daily_floor_factor

            target_h = np.argmax(target_hit, axis=1)
            target_h = np.where(target_hit.any(axis=1), target_h, 24)
            barrier_h = np.argmax(barrier_hit, axis=1)
            barrier_h = np.where(barrier_hit.any(axis=1), barrier_h, 24)
            daily_h = np.argmax(daily_hit, axis=1)
            daily_h = np.where(daily_hit.any(axis=1), daily_h, 24)

            newly_passed = target_h < np.minimum(barrier_h, daily_h)
            newly_daily = (~newly_passed) & (daily_h < 24) & (daily_h <= barrier_h)
            newly_barrier = (~newly_passed) & (~newly_daily) & (barrier_h < 24)

            for j, k in enumerate(live_idx):
                gear_integral[k] += gear[j]
                days_live[k] += 1
                if newly_passed[j]:
                    verdict[k] = 1
                    pass_step[k] = 1 + d * 24 + target_h[j]
                elif newly_daily[j]:
                    verdict[k] = 3
                elif newly_barrier[j]:
                    verdict[k] = 2
                else:
                    equity[k] = marks[j, -1]
                    peak[k] = max(peak[k], marks[j].max())

        passed_count += int((verdict == 1).sum())
        ruined_count += int((verdict >= 2).sum())
        daily_loss_ruined += int((verdict == 3).sum())
        barrier_ruined += int((verdict == 2).sum())
        days_to_pass.append(np.ceil(pass_step[verdict == 1] / 24))
        gear_integral_total += float(gear_integral.sum())
        walked_days_total += int(days_live.sum())

    pass_days = np.concatenate(days_to_pass) if days_to_pass else np.array([])
    undecided = n_paths - passed_count - ruined_count

    def quantile(v: float) -> float:
        return float(np.percentile(pass_days, v)) if pass_days.size else 0.0

    return {
        "pass_probability": passed_count / n_paths,
        "ruin_probability": ruined_count / n_paths,
        "ruin_by_daily_loss_probability": daily_loss_ruined / n_paths,
        "ruin_by_max_drawdown_probability": barrier_ruined / n_paths,
        "undecided_probability": undecided / n_paths,
        "pass_timeline_days": {
            "fastest_25_percent": quantile(25.0),
            "median": quantile(50.0),
            "slowest_75_percent": quantile(75.0),
        },
        "cushion_multiplier": float(m),
        "gear_cap": float(cap),
        "initial_gear": float(min(m * PROPR_STATIC_BARRIER, cap)),
        "mean_realized_gear": gear_integral_total / walked_days_total if walked_days_total else 0.0,
    }


def main() -> None:
    started = time.time()
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)

    log_section("0. THE S2 FUNDING-SPREAD SIGNAL AT UNIT GROSS")
    log.info("  misc/new_mechanisms_test.py S2 verdict: signal edge positive, sizing fails prop gates.")
    log.info("  This test: does ANY sizing make the same stream Propr-viable?")

    log_section("1. REBUILD THE CAUSAL HOURLY NET STREAM")
    data = load_1h()
    px = close_panel(data)
    net_hourly = run_s2_net_hourly(data, px)
    log.info(f"  universe: {len(px.columns)} assets, {len(px):,} hourly bars, "
             f"{px.index[0].date()} -> {px.index[-1].date()}")

    unit_paths, day_index = hourly_net_to_unit_paths(net_hourly)
    stats = hourly_stats(unit_paths)
    log.info(f"  complete days folded: {stats['n_days']}")
    log.info(f"  unit-gross: CAGR {stats['cagr']:+.2%}  Sharpe {stats['sharpe']:.2f}  "
             f"Sortino {stats['sortino']:.2f}  MaxDD {stats['maxdd']:.2%}  "
             f"worst day {stats['worst_day']:.2%}")
    worst_hour = float(unit_paths.min())
    log.info(f"  worst unit INTRADAY hour: {worst_hour:.2%}  (gate: gear x |worst| < 3%)")

    log_section("2. CONSTANT-GEAR FEASIBILITY BOUNDS")
    worst_day_close = float((unit_paths[:, -1] - unit_paths[:, 0]).min())
    worst_day_intraday = float(unit_paths.min(axis=1).min())  # most negative hourly mark vs open
    log.info(f"  worst unit day (close-to-close): {worst_day_close:.2%}")
    log.info(f"  worst unit day (intraday mark vs 00:00 open): {worst_day_intraday:.2%}")
    log.info("  Daily-loss bound g_max = 3% / |worst intraday day|:")
    g_bound = PROPR_DAILY_LOSS / abs(worst_day_intraday)
    log.info(f"    g <= {g_bound:.4f}  (before any margin for live gap risk)")
    log.info("  Static-floor per-day bound (no cushion logic): g <= 6% / |worst| :")
    log.info(f"    g <= {PROPR_STATIC_BARRIER / abs(worst_day_intraday):.4f}")

    log_section("3. BOOTSTRAP BARRIER VERDICTS (2000 paths, seed 42)")
    day_paths, block_length = bootstrap_s2_paths(unit_paths)
    log.info(f"  stationary block bootstrap on S2 daily returns: block length {block_length:.2f} d")
    n_days = unit_paths.shape[0]

    log_header()
    log.info("  constant gear:")
    constant_rows: List[Dict[str, Any]] = []
    for g in CONSTANT_GRID:
        row = bootstrap_barrier_s2_from_paths(unit_paths, day_paths, g, n_days)
        constant_rows.append(row)
        log_row(f"const g={g:.2f}", row)

    log.info("  CPPI (m x cap):")
    cppi_rows: List[Dict[str, Any]] = []
    for m in MULTIPLIER_GRID:
        for cap in CAP_GRID:
            row = dynamic_gear_barrier_s2_from_paths(unit_paths, day_paths, m, cap, n_days)
            cppi_rows.append(row)
            log_row(f"m={m:.0f} cap={cap:.2f}", row)

    log_section("4. VERDICT")
    best_const = max(constant_rows, key=lambda r: r["pass_probability"])
    best_cppi = max(cppi_rows, key=lambda r: r["pass_probability"])
    log.info(f"  best constant gear: g={best_const['gross_exposure_scale']:.2f} "
             f"P(pass) {best_const['pass_probability']:.1%} P(ruin) {best_const['ruin_probability']:.1%} "
             f"median {best_const['pass_timeline_days']['median'] / MONTHS_PER_DAY:.1f} mo")
    log.info(f"  best CPPI: m={best_cppi['cushion_multiplier']:.0f} cap={best_cppi['gear_cap']:.2f} "
             f"P(pass) {best_cppi['pass_probability']:.1%} P(ruin) {best_cppi['ruin_probability']:.1%} "
             f"median {best_cppi['pass_timeline_days']['median'] / MONTHS_PER_DAY:.1f} mo")

    ref_pass = 0.986
    log.info(f"  reference (current DMFD+CPPI strategy): P(pass) {ref_pass:.1%}, P(ruin) 0.0%, median 6.6 mo")
    log.info("")
    if best_cppi["pass_probability"] < ref_pass and best_const["pass_probability"] < ref_pass:
        log.info("  VERDICT: NO SIZING OF S2 BEATS THE INCUMBENT -- the funding-spread RV signal")
        log.info("  carries positive expectancy but its hourly path is too volatile relative to")
        log.info("  its edge for the Propr barriers. REJECTED as a standalone prop strategy.")
    else:
        log.info("  VERDICT: a sizing of S2 matches or beats the incumbent -- worth a deeper look.")
    log.info("")
    log.info(f"  total runtime {time.time() - started:.1f}s")


def bootstrap_barrier_s2_from_paths(unit_paths, day_paths, g, horizon_days):
    class _S:
        pass
    s = _S()
    s.unit_intraday_paths = unit_paths
    s.n_days = int(unit_paths.shape[0])
    return bootstrap_barrier_s2(s, day_paths, g, horizon_days)


def dynamic_gear_barrier_s2_from_paths(unit_paths, day_paths, m, cap, horizon_days):
    class _S:
        pass
    s = _S()
    s.unit_intraday_paths = unit_paths
    s.n_days = int(unit_paths.shape[0])
    return dynamic_gear_barrier_s2(s, day_paths, m, cap, horizon_days)


if __name__ == "__main__":
    main()
