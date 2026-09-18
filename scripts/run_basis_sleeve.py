#!/usr/bin/env python3
"""
Random-Maturity Perp-Spot Basis Sleeve vs the Daily Multi-Factor Book
=====================================================================
Implements the basis arbitrage of arXiv 2212.06888 (He, Manela, Ross,
von Wachter, "Fundamentals of Perpetual Futures") on our 10-asset Binance
universe, and measures whether adding it to the production book lifts the
composite Sharpe to the pre-registered targets.

STRATEGY (paper-faithful, random maturity):
  basis_t = perp_close_t / spot_close_t - 1, hourly.
  ENTER when |basis| exceeds the full round-trip trading cost (a position
  opened at that deviation converges to >= 0 net P&L); direction:
    basis > +threshold  -> long spot / short perp (perp rich)
    basis < -threshold  -> short spot / long perp (perp cheap)
  EXIT when the basis sign crosses zero (deviation converged), or flip
  directly to the opposite side if the opposite threshold is breached.
  Leg weights +/-0.5 of the symbol's sleeve capital; each symbol gets a
  fixed 1/10 of sleeve capital (no cross-sectional ranking).

  Two variants (paper Tables 6/7):
    basis_unres  unrestricted: both directions, short-spot leg pays a
                 borrow cost (BORROW_ANNUAL, applied hourly on the leg).
    basis_lso    long-spot-only: only the long-spot / short-perp side
                 (perp-rich deviations), no borrow needed.

EXECUTION REALISM (AGENTS.MD Rule 3):
  Positions decided on close[t] earn returns from t+1 onward (.shift(1)
  on the hourly position series). Friction is charged on the executed
  turnover of BOTH legs at retail taker fees + slippage. Perp funding is
  credited hourly as raw_rate/8 per held hour (the CSV column repeats the
  raw 8h rate on every hourly row -- FUNDING_FFILL_FACTOR, same fix as
  scripts/run_signal_composite.py). Hourly sleeve returns are compounded
  into daily returns before compositing.

PRE-REGISTERED PROTOCOL (fixed before running):
  * Book rebuilt identically to scripts/run_signal_composite.py (same
    engine, same 4bp+1bp cost model).
  * Sleeve eligibility: standalone Sharpe >= 0.5 AND |corr(book)| <= 0.5.
  * Composites (inverse-vol weighted): book; book+basis_unres;
    book+basis_lso; book+both (if both eligible).
  * SUCCESS: composite Sharpe >= 2.0.  STRETCH: >= 2.2.
  * Sensitivity grid (threshold x0.5/x1.5/x2, vip fee tier, borrow x2) is
    ROBUSTNESS REPORTING ONLY -- never used to select the headline result.
  * Every result printed regardless of outcome (Rule 2).

DEPLOYMENT CAVEAT: the prop account is futures-only; the spot leg cannot
live inside it. This experiment measures the edge; deployment (side
capital vs prop book) is a separate decision made only after measurement.

Run: .venv\\Scripts\\python.exe scripts/run_basis_sleeve.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from run_signal_composite import (  # noqa: E402
    FUNDING_FFILL_FACTOR,
    composite_stream,
    load_universe,
    stream_metrics,
)
from vectorflow.core.config_manager import load_strategy_config  # noqa: E402
from vectorflow.core.paths import get_data_path, get_plot_path  # noqa: E402
from vectorflow.validation.intraday_brackets import (  # noqa: E402
    ANNUAL_DAYS,
    build_hourly_ohlc,
    build_signal_weights,
    simulate_bracket_execution,
)

# =====================================================================
# Constants
# =====================================================================
DEFAULT_SYMBOLS: List[str] = [
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "DOGEUSDT", "AVAXUSDT",
    "NEARUSDT", "LINKUSDT", "BNBUSDT", "ADAUSDT", "APTUSDT",
]

# Retail (VIP0) Binance fee tier, per side, per leg:
SPOT_TAKER: float = 0.0010     # 10 bp spot taker
PERP_TAKER: float = 0.0005     # 5 bp USDSTM futures taker
SLIPPAGE: float = 0.0001       # 1 bp per side per leg (liquid large caps)
# VIP tier for robustness reporting only:
VIP_SPOT_TAKER: float = 0.0004
VIP_PERP_TAKER: float = 0.0002

# Cost of ONE side (entry OR exit) of a full flip, per unit of symbol
# capital: each leg trades 0.5 weight -> 0.5*(fee+slip) per leg, both legs.
def one_way_cost(spot_fee: float = SPOT_TAKER, perp_fee: float = PERP_TAKER) -> float:
    return 0.5 * (spot_fee + SLIPPAGE) + 0.5 * (perp_fee + SLIPPAGE)


# Round-trip cost = full flip (0 -> +1 -> 0) = 2 * one_way_cost. This is
# the entry threshold: a position opened at |basis| = round_trip_cost
# breaks even if the basis converges exactly to zero.
def round_trip_cost(spot_fee: float = SPOT_TAKER, perp_fee: float = PERP_TAKER) -> float:
    return 2.0 * one_way_cost(spot_fee, perp_fee)


THRESHOLD_MULT: float = 1.0    # entry threshold = mult * round-trip cost
BORROW_ANNUAL: float = 0.05    # short-spot borrow cost (paper: ~5%/yr)
HOURS_PER_YEAR: float = 24.0 * 365.0

# Book cost model (identical to run_signal_composite.py):
BOOK_TAKER_FEE: float = 0.0004
BOOK_SLIPPAGE: float = 0.0001

SUCCESS_SHARPE: float = 2.0
STRETCH_SHARPE: float = 2.2
MIN_SLEEVE_SHARPE: float = 0.5
MAX_SLEEVE_CORR: float = 0.5

WIDTH: int = 100


def rule(char: str = "=") -> None:
    print(char * WIDTH)


def section(title: str) -> None:
    print()
    rule()
    print(f"  {title}")
    rule()


# =====================================================================
# Data
# =====================================================================
def load_spot(symbols: List[str] = DEFAULT_SYMBOLS) -> Dict[str, pd.DataFrame]:
    """Load the hourly spot datasets downloaded by scripts/download_spot_data.py."""
    data: Dict[str, pd.DataFrame] = {}
    for symbol in symbols:
        file_path = get_data_path(f"{symbol}_1h_spot.csv")
        if not file_path.is_file():
            raise FileNotFoundError(f"Spot dataset for {symbol} not found at {file_path}")
        frame = pd.read_csv(file_path, index_col=0, parse_dates=True)
        if frame.index.tz is None:
            frame.index = frame.index.tz_localize("UTC")
        data[symbol] = frame
    return data


def align_pair(
    perp: pd.DataFrame,
    spot: pd.DataFrame,
) -> pd.DataFrame:
    """Inner-join perp and spot hourly frames on timestamp."""
    joined = pd.DataFrame({
        "perp_close": perp["close"],
        "spot_close": spot["close"],
        "funding": perp["funding"],
    }).dropna()
    return joined


# =====================================================================
# Sleeve engine
# =====================================================================
def basis_positions(
    basis: np.ndarray,
    threshold: float,
    long_spot_only: bool,
) -> np.ndarray:
    """
    Causal random-maturity state machine on the hourly basis series.

    Returns pos[t] in {-1, 0, +1}: the direction decided AT close[t]
    (+1 = long spot / short perp). The caller applies .shift(1) before
    crediting returns, so the decision only earns from t+1 onward.
    """
    n = len(basis)
    pos = np.zeros(n)
    state = 0
    for t in range(n):
        b = basis[t]
        if state == 0:
            if b > threshold:
                state = 1
            elif not long_spot_only and b < -threshold:
                state = -1
        elif state == 1:
            if b < 0.0:
                state = 0
                if not long_spot_only and b < -threshold:
                    state = -1
        else:  # state == -1
            if b > 0.0:
                state = 0
                if b > threshold:
                    state = 1
        pos[t] = state
    return pos


def sleeve_hourly_returns(
    pairs: Dict[str, pd.DataFrame],
    threshold_mult: float = THRESHOLD_MULT,
    long_spot_only: bool = False,
    spot_fee: float = SPOT_TAKER,
    perp_fee: float = PERP_TAKER,
    borrow_annual: float = BORROW_ANNUAL,
) -> Tuple[pd.Series, Dict[str, Any]]:
    """
    Build the causal hourly sleeve return stream across all symbols.

    Per symbol (capital weight 1/n_symbols, legs +/-0.5 within it):
      price P&L   0.5*dir*(spot_ret - perp_ret)      (hedged convergence)
      funding     -perp_w * raw_rate/8 per hour      (short perp receives f>0)
      borrow      -0.5*borrow_annual/HOURS_PER_YEAR  on short-spot hours
      friction    |delta executed weight| * (fee+slip) per leg, charged on
                  the weight CHANGE at execution time (shifted positions)
    Hourly returns across symbols are averaged (fixed 1/n capital each) and
    compounded into daily returns by the caller.
    """
    n_symbols = len(pairs)
    capital_weight = 1.0 / n_symbols
    leg = 0.5 * capital_weight
    rt_cost = round_trip_cost(spot_fee, perp_fee)
    threshold = threshold_mult * rt_cost
    borrow_hourly = borrow_annual / HOURS_PER_YEAR

    per_symbol_daily: Dict[str, pd.Series] = {}
    stats: Dict[str, Any] = {
        "threshold": threshold,
        "round_trip_cost": rt_cost,
        "long_spot_only": long_spot_only,
        "per_symbol": {},
    }

    for symbol, frame in pairs.items():
        basis = (frame["perp_close"] / frame["spot_close"] - 1.0).to_numpy()
        pos = basis_positions(basis, threshold, long_spot_only)
        pos_series = pd.Series(pos, index=frame.index)

        # Causality: the decision at close[t] executes into t+1's return.
        executed = pos_series.shift(1).fillna(0.0)

        spot_ret = frame["spot_close"].pct_change().fillna(0.0)
        perp_ret = frame["perp_close"].pct_change().fillna(0.0)
        price_pnl = leg * executed * (spot_ret - perp_ret)

        # Funding: perp weight = -leg*executed; short perp (executed>0)
        # receives positive funding. raw/8 = true hourly accrual.
        funding_rate = frame["funding"] / FUNDING_FFILL_FACTOR
        funding_pnl = leg * executed * funding_rate

        # Borrow cost on short-spot hours (executed < 0 -> spot leg short).
        if long_spot_only:
            borrow_pnl = pd.Series(0.0, index=frame.index)
        else:
            short_spot = (-executed).clip(lower=0.0)
            borrow_pnl = -leg * short_spot * borrow_hourly

        # Friction on executed weight changes: each leg trades
        # delta*leg notional per side at (fee + slippage); one_way_cost
        # sums both legs for a 1.0 position change, so a full flip
        # (delta=2) charges exactly round_trip_cost*leg.
        delta = executed.diff().abs().fillna(executed.abs())
        friction = delta * leg * one_way_cost(spot_fee, perp_fee)

        hourly = price_pnl + funding_pnl + borrow_pnl - friction
        daily = (1.0 + hourly).groupby(hourly.index.normalize()).prod() - 1.0
        per_symbol_daily[symbol] = daily

        active = float((executed != 0.0).mean())
        flips = int((delta > 0.0).sum())
        stats["per_symbol"][symbol] = {
            "bars": int(len(frame)),
            "active_fraction": active,
            "flips": flips,
            "mean_abs_basis_bp": float(np.mean(np.abs(basis)) * 1e4),
            "sharpe_hourly_annualized": float(
                hourly.mean() / (hourly.std(ddof=1) + 1e-12) * np.sqrt(HOURS_PER_YEAR)
            ),
        }

    sleeve_hourly = pd.concat(per_symbol_daily, axis=1).mean(axis=1)
    return sleeve_hourly, stats


# =====================================================================
# Book (identical construction to run_signal_composite.py)
# =====================================================================
def rebuild_book() -> Tuple[pd.Series, Dict[str, pd.DataFrame]]:
    data = load_universe()
    ohlc, symbols, hour_index = build_hourly_ohlc(data)
    params = load_strategy_config("prop_firm_multi_factor").get("parameters", {})
    signal_weights = build_signal_weights(data, params)
    simulation = simulate_bracket_execution(
        ohlc, symbols, hour_index, signal_weights,
        stop_loss_pct=None, trailing_take_profit_pct=None,
        fee_rate=BOOK_TAKER_FEE, slippage=BOOK_SLIPPAGE,
        cascade_range_threshold=None,
    )
    book_daily = pd.Series(simulation.unit_daily_paths, index=simulation.day_index)
    return book_daily, data


# =====================================================================
# Main
# =====================================================================
def main() -> None:
    started = time.time()
    rt = round_trip_cost()
    report: Dict[str, Any] = {"protocol": {
        "success_sharpe": SUCCESS_SHARPE,
        "stretch_sharpe": STRETCH_SHARPE,
        "min_sleeve_sharpe": MIN_SLEEVE_SHARPE,
        "max_sleeve_corr": MAX_SLEEVE_CORR,
        "spot_taker": SPOT_TAKER,
        "perp_taker": PERP_TAKER,
        "slippage": SLIPPAGE,
        "round_trip_cost": rt,
        "threshold": THRESHOLD_MULT * rt,
        "borrow_annual": BORROW_ANNUAL,
        "funding_ffill_factor": FUNDING_FFILL_FACTOR,
    }}

    section("0. SETUP")
    book_daily, perp_data = rebuild_book()
    spot_data = load_spot()
    pairs: Dict[str, pd.DataFrame] = {}
    for symbol in DEFAULT_SYMBOLS:
        pairs[symbol] = align_pair(perp_data[symbol], spot_data[symbol])
    lengths = {s: len(f) for s, f in pairs.items()}
    first = max(f.index[0] for f in pairs.values())
    last = min(f.index[-1] for f in pairs.values())
    print(f"  book: {len(book_daily):,} days  ({book_daily.index[0].date()} -> {book_daily.index[-1].date()})")
    print(f"  aligned hourly pairs: {min(lengths.values()):,} - {max(lengths.values()):,} bars per symbol")
    print(f"  common window: {first.date()} -> {last.date()}")
    print(f"  cost tier (retail VIP0): spot {SPOT_TAKER:.2%} + perp {PERP_TAKER:.2%} taker, "
          f"{SLIPPAGE:.2%} slip/side -> round trip {rt:.2%} of flip notional")
    print(f"  entry threshold: |basis| > {THRESHOLD_MULT * rt * 1e4:.1f} bp   exit: basis sign-crosses 0")
    report["setup"] = {
        "book_days": int(len(book_daily)),
        "pair_bars": lengths,
        "window": [str(first.date()), str(last.date())],
    }

    section("1. BASIS CHARACTERISTICS (hourly, per symbol)")
    print(f"  {'symbol':<10}{'bars':>8}{'mean|b| bp':>12}{'p95|b| bp':>11}{'max|b| bp':>11}")
    print("  " + "-" * (WIDTH - 4))
    for symbol, frame in pairs.items():
        b = (frame["perp_close"] / frame["spot_close"] - 1.0).abs() * 1e4
        print(f"  {symbol:<10}{len(b):>8,}{b.mean():>12.2f}{b.quantile(0.95):>11.2f}{b.max():>11.2f}")

    section("2. SLEEVE VARIANTS (main specification)")
    streams: Dict[str, pd.Series] = {"book": book_daily}
    sleeve_stats: Dict[str, Any] = {}
    for name, lso in (("basis_unres", False), ("basis_lso", True)):
        stream, stats = sleeve_hourly_returns(pairs, long_spot_only=lso)
        streams[name] = stream
        sleeve_stats[name] = stats
        active = float(np.mean([s["active_fraction"] for s in stats["per_symbol"].values()]))
        flips = sum(s["flips"] for s in stats["per_symbol"].values())
        print(f"  {name}: built (active {active:.1%} of hours, {flips} flips total, "
              f"threshold {stats['threshold'] * 1e4:.1f} bp)")

    # Align on the common daily index (book days; sleeve days before the
    # common window start are dropped, after are flat/zero = honest state).
    aligned = pd.DataFrame(streams)
    common = aligned.dropna(how="all").index.intersection(book_daily.index)
    common = common[common >= first.normalize()]
    aligned = aligned.loc[common].fillna(0.0)
    print(f"  aligned streams: {aligned.shape[0]} days x {aligned.shape[1]} streams")

    section("3. STANDALONE METRICS (full common sample)")
    print(f"  {'stream':<14}{'ann ret':>9}{'ann vol':>9}{'Sharpe':>8}{'Sortino':>9}{'MaxDD':>8}{'worst d':>9}")
    print("  " + "-" * (WIDTH - 4))
    metrics: Dict[str, Dict[str, float]] = {}
    for name in aligned.columns:
        m = stream_metrics(aligned[name])
        metrics[name] = m
        print(
            f"  {name:<14}{m['annualized_return']:>9.1%}{m['annualized_volatility']:>9.1%}"
            f"{m['sharpe_ratio']:>8.2f}{m['sortino_ratio']:>9.2f}{m['max_drawdown']:>8.1%}"
            f"{m['worst_day']:>9.2%}"
        )
    report["standalone"] = metrics
    report["sleeve_stats"] = sleeve_stats

    section("4. YEAR-BY-YEAR SLEEVE SHARPE (decay check, paper reports ~11%/yr)")
    years = sorted(set(common.year))
    print(f"  {'year':<8}" + "".join(f"{n:>16}" for n in aligned.columns if n != "book") + f"{'corr(book,unres)':>18}")
    for year in years:
        mask = aligned.index.year == year
        row = aligned[mask]
        cells = "".join(
            f"{stream_metrics(row[n])['sharpe_ratio']:>16.2f}" for n in row.columns if n != "book"
        )
        c = float(row["book"].corr(row["basis_unres"])) if mask.sum() > 2 else float("nan")
        print(f"  {year:<8}{cells}{c:>18.2f}")

    section("5. CORRELATION WITH THE BOOK")
    corr_report: Dict[str, float] = {}
    for name in aligned.columns:
        if name == "book":
            continue
        c = float(aligned["book"].corr(aligned[name]))
        corr_report[name] = c
        s = metrics[name]["sharpe_ratio"]
        ok = (s >= MIN_SLEEVE_SHARPE) and (abs(c) <= MAX_SLEEVE_CORR)
        print(f"  {name:<14} Sharpe {s:>6.2f}  corr(book) {c:>+6.2f}  -> "
              f"{'ELIGIBLE' if ok else 'NOT eligible'}")
    report["correlation"] = corr_report

    section("6. COMPOSITES (inverse-vol weighted)")
    eligible = [n for n, c in corr_report.items()
                if metrics[n]["sharpe_ratio"] >= MIN_SLEEVE_SHARPE and abs(c) <= MAX_SLEEVE_CORR]
    combos: List[Tuple[str, List[str]]] = [("book", ["book"])]
    for name in eligible:
        combos.append((f"book+{name}", ["book", name]))
    if len(eligible) == 2:
        combos.append(("book+both", ["book"] + eligible))
    rows: List[Dict[str, Any]] = []
    for label, names in combos:
        comp = composite_stream({n: aligned[n] for n in names})
        rows.append({"label": label, "streams": names, **stream_metrics(comp)})
    rows.sort(key=lambda r: r["sharpe_ratio"], reverse=True)
    print(f"  {'composite':<28}{'Sharpe':>8}{'ann vol':>9}{'ann ret':>9}{'MaxDD':>8}{'worst d':>9}")
    print("  " + "-" * (WIDTH - 4))
    for r in rows:
        print(
            f"  {r['label']:<28}{r['sharpe_ratio']:>8.2f}{r['annualized_volatility']:>9.1%}"
            f"{r['annualized_return']:>9.1%}{r['max_drawdown']:>8.1%}{r['worst_day']:>9.2%}"
        )
    report["composites"] = rows

    section("6b. ECONOMIC SCALE DIAGNOSTIC (is the sleeve investable?)")
    # Inverse-vol weights: a near-zero-vol sleeve swamps the weighting.
    frame = aligned[["book"] + [n for n in eligible]]
    inv_vol = 1.0 / frame.std(ddof=1)
    iv_weights = inv_vol / inv_vol.sum()
    print("  inverse-vol weights: " + "  ".join(f"{n} {iv_weights[n]:.2%}" for n in frame.columns))
    # Deployed capital: the long-spot side ties up only 0.5 of each symbol's
    # allocation (short perp is margined); the unrestricted short-spot side
    # ties up the full 1.0. Report returns on deployed capital as well.
    for name in eligible:
        m = metrics[name]
        deployed = 0.5 if name == "basis_lso" else 1.0
        print(f"  {name:<14} ann ret on sleeve capital {m['annualized_return']:>7.3%}   "
              f"on deployed capital (~{deployed:.0%} tied up) {m['annualized_return'] / deployed:>7.3%}   "
              f"ann vol {m['annualized_volatility']:>7.3%}   MaxDD {m['max_drawdown']:>8.4%}")
    # Equal-capital composite (50/50): the honest 'what if I split my money'
    # view, since inverse-vol on a ~0-vol stream is a leverage illusion.
    eq_rows: List[Dict[str, Any]] = []
    for name in eligible:
        comp = 0.5 * aligned["book"] + 0.5 * aligned[name]
        eq_rows.append({"label": f"book+{name} (50/50 capital)", **stream_metrics(comp)})
    print()
    print(f"  {'equal-capital composite':<34}{'Sharpe':>8}{'ann vol':>9}{'ann ret':>9}{'MaxDD':>8}")
    for r in eq_rows:
        print(f"  {r['label']:<34}{r['sharpe_ratio']:>8.2f}{r['annualized_volatility']:>9.1%}"
              f"{r['annualized_return']:>9.1%}{r['max_drawdown']:>8.1%}")
    report["scale_diagnostic"] = {
        "inverse_vol_weights": {n: float(iv_weights[n]) for n in frame.columns},
        "deployed_capital_return": {
            n: metrics[n]["annualized_return"] / (0.5 if n == "basis_lso" else 1.0)
            for n in eligible
        },
        "equal_capital_composites": eq_rows,
    }

    section("7. SENSITIVITY (robustness reporting only -- NOT selection)")
    sens: List[Dict[str, Any]] = []
    grid: List[Tuple[str, Dict[str, Any]]] = [
        ("threshold x0.5", {"threshold_mult": 0.5}),
        ("threshold x1.5", {"threshold_mult": 1.5}),
        ("threshold x2.0", {"threshold_mult": 2.0}),
        ("vip fees", {"spot_fee": VIP_SPOT_TAKER, "perp_fee": VIP_PERP_TAKER}),
        ("borrow x2 (10%/yr)", {"borrow_annual": 2.0 * BORROW_ANNUAL}),
    ]
    for label, kwargs in grid:
        for lso, name in ((False, "basis_unres"), (True, "basis_lso")):
            stream, _ = sleeve_hourly_returns(pairs, long_spot_only=lso, **kwargs)
            stream = stream.reindex(common).fillna(0.0)
            m = stream_metrics(stream)
            comp_m = stream_metrics(composite_stream({"book": aligned["book"], name: stream}))
            sens.append({"variant": label, "sleeve": name,
                         "sleeve_sharpe": m["sharpe_ratio"],
                         "composite_sharpe": comp_m["sharpe_ratio"]})
            print(f"  {label:<20}{name:<14} sleeve Sharpe {m['sharpe_ratio']:>6.2f}   "
                  f"book+{name} composite {comp_m['sharpe_ratio']:>6.2f}")
    report["sensitivity"] = sens

    section("8. VERDICT (pre-registered thresholds)")
    winner = rows[0]
    book_sharpe = metrics["book"]["sharpe_ratio"]
    print(f"  book alone:        Sharpe {book_sharpe:.3f}  ann ret {metrics['book']['annualized_return']:.1%}")
    print(f"  best composite:    {winner['label']}  Sharpe {winner['sharpe_ratio']:.3f}  "
          f"ann ret {winner['annualized_return']:.2%}  ann vol {winner['annualized_volatility']:.2%}")
    print(f"  success (>= {SUCCESS_SHARPE:.1f}): {'YES' if winner['sharpe_ratio'] >= SUCCESS_SHARPE else 'NO'}")
    print(f"  stretch (>= {STRETCH_SHARPE:.1f}): {'YES' if winner['sharpe_ratio'] >= STRETCH_SHARPE else 'NO'}")
    if winner["annualized_return"] < metrics["book"]["annualized_return"]:
        print("  WARNING (Rule 2): the winning composite passes the Sharpe threshold but its "
              "absolute return is BELOW the book alone -- inverse-vol weighting of a near-zero-vol "
              "sleeve de-levers the whole portfolio. Sharpe success here does NOT imply economic "
              "improvement; see section 6b.")
    if corr_report:
        rho = corr_report.get("basis_unres", next(iter(corr_report.values())))
        for target in (SUCCESS_SHARPE, STRETCH_SHARPE):
            need = float(target * np.sqrt(2.0 * (1.0 + rho)) - book_sharpe)
            print(f"  at corr(book) {rho:+.2f}, a single sleeve needs standalone Sharpe "
                  f"{need:.2f} for composite {target:.1f}")
    report["verdict"] = {
        "winner": winner["label"],
        "winner_sharpe": winner["sharpe_ratio"],
        "book_sharpe": book_sharpe,
        "success": bool(winner["sharpe_ratio"] >= SUCCESS_SHARPE),
        "stretch": bool(winner["sharpe_ratio"] >= STRETCH_SHARPE),
    }

    section("9. ARTIFACTS")
    payload_path = get_plot_path("basis_sleeve.json")
    payload_path.write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    print(f"  wrote {payload_path}")
    print()
    print(f"  total runtime {time.time() - started:.1f}s")
    rule()


if __name__ == "__main__":
    main()
