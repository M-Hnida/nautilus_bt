"""
Rolling-start challenge evaluation on the exact research engine.

A single backtest is one challenge attempt starting on one date. This starts a fresh attempt
every `every_days` across the history and runs each through `run_simulation` until the
policy passes it, fails it, or the data ends (undecided). Every attempt uses the real
historical path, the full execution policy (sizing, breaker, intrabar barriers) and the same
precomputed causal signal -- nothing is resampled, so the outcome rates are empirical
frequencies over overlapping windows, not independent probabilities.

Research protocol (METHODOLOGY §10): everything is judged on the RESEARCH window only (data up
to `RESEARCH_END`); the holdout from `HOLDOUT_START` is opened once, for a final candidate.
Every evaluation is appended to `reports/research_ledger.jsonl` so the number of trials behind
a result is on record (multiple-testing correction needs it).
"""

from __future__ import annotations

import datetime as dt
import json
import subprocess
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from vectorflow.core.paths import PROJECT_ROOT
from vectorflow.sim.market import MarketData, load_market
from vectorflow.sim.signals import compute_signal
from vectorflow.sim.policy import daily_equity
from vectorflow.sim.simulator import run_simulation
from vectorflow.sim.spec import RunSpec
from vectorflow.validation.execution_sensitivity import sharpe_standard_error

RESEARCH_START = "2024-03-07"           # first tradable day after the 180-day warmup
HOLDOUT_START = "2025-12-01"            # ~31% of the tradable period; untouched during research
RESEARCH_END = "2025-11-30 23:00"       # last bar (open time) visible to research runs
LEDGER_PATH = PROJECT_ROOT / "reports" / "research_ledger.jsonl"

# Rule sets as recorded in AGENTS.md Rule 6. Breakers are the policy's pre-emptive stop, tighter
# than the firm's limit.
RULE_SETS: Dict[str, Dict[str, Any]] = {
    "propr_1step": {"name": "propr_1step", "max_loss_pct": 0.06, "daily_loss_pct": 0.03,
                    "daily_loss_basis": "equity", "breaker_pct": 0.022, "profit_target_pct": 0.10},
    "ftmo_phase1": {"name": "ftmo_phase1", "max_loss_pct": 0.10, "daily_loss_pct": 0.05,
                    "daily_loss_basis": "balance", "daily_reset_tz": "Europe/Prague",
                    "breaker_pct": 0.04, "profit_target_pct": 0.10},
    "funding_pips_phase1": {"name": "funding_pips_phase1", "max_loss_pct": 0.10, "daily_loss_pct": 0.05,
                            "daily_loss_basis": "max", "breaker_pct": 0.04, "profit_target_pct": 0.08},
}


def evaluate_challenge_starts(
    spec: RunSpec,
    market: MarketData,
    weights: pd.DataFrame,
    every_days: int = 7,
) -> pd.DataFrame:
    """One row per attempt: start, status, reason, days to decision, return at decision."""
    if spec.prop is None:
        raise ValueError("challenge evaluation needs prop rules")
    first = spec.trade_start or market.close_time[0]
    starts = pd.date_range(first, market.close_time[-1], freq=f"{int(every_days)}D")
    # Re-feed enough bars before each start that the latest pre-start decision is pending.
    lead = int(pd.Timedelta(spec.execution.signal_timeframe) / market.exec_timeframe) + spec.execution.execution_delay_bars + 1
    prop = spec.prop.model_copy(update={"halt_on_target": True})

    rows: List[Dict[str, Any]] = []
    for start in starts:
        attempt = spec.with_overrides(start=start.isoformat(), prop=prop.model_dump())
        i0 = max(0, int(market.close_time.searchsorted(start)) - lead)
        result = run_simulation(attempt, market.slice(i0), weights, stop_when_terminated=True)
        verdict = result.summary["prop"]
        decided_at = verdict["pass_ts"] if verdict["status"] == "passed" else verdict["fail_ts"]
        end = pd.Timestamp(decided_at) if decided_at else result.records.index[-1]
        rows.append(
            {
                "start": start,
                "status": verdict["status"] if verdict["status"] != "active" else "undecided",
                "reason": verdict["fail_reason"],
                "days": (end - start) / pd.Timedelta(days=1),
                "return": result.summary["total_return"],
                "breakers": result.summary["breaker_triggers"],
            }
        )
    return pd.DataFrame(rows)


def summarize_challenges(attempts: pd.DataFrame) -> Dict[str, Any]:
    n = len(attempts)
    passed = attempts[attempts["status"] == "passed"]
    failed = attempts[attempts["status"] == "failed"]
    decided = len(passed) + len(failed)
    fail_days = (failed["start"] + pd.to_timedelta(failed["days"], unit="D")).dt.normalize()
    return {
        "attempts": n,
        "pass_rate": len(passed) / n if n else 0.0,
        "fail_rate": len(failed) / n if n else 0.0,
        "undecided_rate": 1.0 - decided / n if n else 0.0,
        "pass_rate_of_decided": len(passed) / decided if decided else float("nan"),
        "fail_reasons": failed["reason"].value_counts().to_dict(),
        "median_days_to_pass": float(passed["days"].median()) if len(passed) else float("nan"),
        "p75_days_to_pass": float(np.percentile(passed["days"], 75)) if len(passed) else float("nan"),
        "median_days_to_fail": float(failed["days"].median()) if len(failed) else float("nan"),
        # Overlapping attempts share market events: count the distinct days that caused failures.
        "distinct_fail_days": int(fail_days.nunique()),
        "top_fail_days": {str(d.date()): int(c) for d, c in fail_days.value_counts().head(5).items()},
    }


def evaluate_candidate(
    label: str,
    hypothesis: str,
    spec: RunSpec,
    rule_sets: Optional[List[str]] = None,
    every_days: int = 14,
    marking: str = "intrabar_worst",
    record: bool = True,
    window: Optional[Tuple[str, str]] = None,
    open_holdout: bool = False,
) -> Dict[str, Any]:
    """Full-period metrics + rolling challenges for one candidate.

    `window` = (first tradable day, last bar) defaults to the research window. A window reaching
    past `RESEARCH_END` reads the holdout and is refused unless `open_holdout=True`, which the
    ledger records. `spec.sizing.floor_pct` is replaced by each rule set's max loss so CPPI sizes
    against the floor being evaluated. The result is appended to the research ledger unless
    `record=False`.
    """
    start, end = window or (RESEARCH_START, RESEARCH_END)
    if pd.Timestamp(end) > pd.Timestamp(RESEARCH_END) and not open_holdout:
        raise ValueError(f"window end {end} reads the holdout (from {HOLDOUT_START}); pass open_holdout=True")
    spec = spec.with_overrides(start=start, end=end)
    market = load_market(spec)
    weights = compute_signal(spec.strategy, market.frames(), spec.params, spec.execution.signal_timeframe)
    run = run_simulation(spec, market, weights)
    full = run.summary
    daily = daily_equity(run.records["equity"])
    daily = daily[daily.index >= spec.trade_start]
    daily_returns = daily.pct_change().dropna()
    full["sharpe_se"] = sharpe_standard_error(daily_returns.to_numpy()) if len(daily_returns) > 2 else float("nan")
    full.update(_profit_ratios(full, daily, spec.initial_cash))
    result: Dict[str, Any] = {
        "label": label,
        "hypothesis": hypothesis,
        "strategy": spec.strategy,
        "window": [start, end],
        "holdout_opened": bool(open_holdout),
        "marking": marking,
        "every_days": every_days,
        "spec": spec.model_dump(mode="json"),
        "full_period": {k: full[k] for k in (
            "total_return", "annual_return", "sharpe", "sharpe_se", "sortino", "max_drawdown_daily", "calmar",
            "worst_day_close", "worst_day_intrabar", "mean_gross_exposure", "return_per_gross", "n_fills",
            "total_commission", "total_funding", "fee_share_of_gross_pnl", "calendar_year_returns")},
        "challenges": {},
    }
    for name in (list(RULE_SETS) if rule_sets is None else rule_sets):
        rules = {**RULE_SETS[name], "barrier_marking": marking}
        challenge_spec = spec.with_overrides(
            prop=rules, sizing={**spec.sizing.model_dump(), "floor_pct": rules["max_loss_pct"]}
        )
        attempts = evaluate_challenge_starts(challenge_spec, market, weights, every_days=every_days)
        result["challenges"][name] = summarize_challenges(attempts)
    if record:
        _append_ledger(result)
    return result


def _profit_ratios(full: Dict[str, Any], daily: pd.Series, initial_cash: float) -> Dict[str, Any]:
    """Capital efficiency: what the edge earns per unit of capital, drawdown and cost."""
    years = max((daily.index[-1] - daily.index[0]) / pd.Timedelta(days=365.25), 1e-9) if len(daily) > 1 else float("nan")
    growth = float(daily.iloc[-1] / daily.iloc[0]) if len(daily) > 1 else 1.0
    annual = growth ** (1.0 / years) - 1.0 if growth > 0 else -1.0
    gross = full["mean_gross_exposure"]
    dd = full["max_drawdown_daily"]
    # Gross P&L before fees = equity change + fees (funding stays in: it is part of the edge).
    pnl_before_fees = (full["final_equity"] - initial_cash) + full["total_commission"]
    yearly = daily.groupby(daily.index.year).agg(["first", "last"])
    return {
        "annual_return": annual,
        "return_per_gross": annual / gross if gross > 0 else float("nan"),
        "calmar": annual / dd if dd > 0 else float("nan"),
        "fee_share_of_gross_pnl": full["total_commission"] / pnl_before_fees if pnl_before_fees > 0 else float("nan"),
        "calendar_year_returns": {int(y): float(r["last"] / r["first"] - 1.0) for y, r in yearly.iterrows()},
    }


def ablate(
    label: str,
    spec: RunSpec,
    variants: Dict[str, Dict[str, Any]],
    rule_set: str = "funding_pips_phase1",
    every_days: int = 14,
    base: Optional[Dict[str, Any]] = None,
    window: Optional[Tuple[str, str]] = None,
) -> Dict[str, Any]:
    """Drop-one ablation on the research window; every variant is a ledger trial.

    `variants` maps a feature name to the param overrides that remove it (e.g.
    {"asset_trend_gate": {"use_asset_trend_gate": False}}); for a `blend`, pass
    {"components": [...]} without the sleeve. Verdicts compare the base with the feature
    removed, in units of the base Sharpe standard error (Mertens 2002) -- a conservative
    yardstick, since the two paths are positively correlated:

      ESSENTIAL  removing it costs > 1 SE of Sharpe, or raises the challenge fail rate > 10pp
      HARMFUL    removing it gains > 1 SE of Sharpe without raising the fail rate
      NEUTRAL    otherwise -- inside the noise, so prefer the simpler model (remove it)
    """
    base = base or evaluate_candidate(f"{label}__base", "ablation base", spec, [rule_set], every_days, window=window)
    b_full, b_ch = base["full_period"], base["challenges"][rule_set]
    se = b_full["sharpe_se"]
    rows = []
    for feature, overrides in variants.items():
        variant_spec = spec.with_overrides(params={**spec.params, **overrides})
        res = evaluate_candidate(f"{label}__without_{feature}", f"ablation: remove {feature}",
                                 variant_spec, [rule_set], every_days, window=window)
        v_full, v_ch = res["full_period"], res["challenges"][rule_set]
        d_sharpe = b_full["sharpe"] - v_full["sharpe"]           # > 0: the feature helps
        d_fail = v_ch["fail_rate"] - b_ch["fail_rate"]           # > 0: removing it adds failures
        if d_sharpe > se or d_fail > 0.10:
            verdict = "ESSENTIAL"
        elif -d_sharpe > se and d_fail <= 0.0:
            verdict = "HARMFUL"
        else:
            verdict = "NEUTRAL"
        rows.append({"feature": feature, "sharpe_without": v_full["sharpe"], "delta_sharpe": d_sharpe,
                     "max_drawdown_without": v_full["max_drawdown_daily"], "calmar_without": v_full["calmar"],
                     "delta_sharpe_in_se": d_sharpe / se if se else float("nan"),
                     "pass_without": v_ch["pass_rate"], "fail_without": v_ch["fail_rate"],
                     "delta_fail": d_fail, "verdict": verdict})
    return {"label": label, "rule_set": rule_set, "base_sharpe": b_full["sharpe"], "sharpe_se": se,
            "base_max_drawdown": b_full["max_drawdown_daily"], "base_calmar": b_full["calmar"],
            "base_pass": b_ch["pass_rate"], "base_fail": b_ch["fail_rate"], "features": rows}


def format_ablation(report: Dict[str, Any]) -> str:
    lines = [f"ABLATION {report['label']} [{report['rule_set']}]: base sharpe {report['base_sharpe']:.2f} "
             f"(SE {report['sharpe_se']:.2f}), maxDD {report['base_max_drawdown']:.1%}, calmar {report['base_calmar']:.2f}, "
             f"pass {report['base_pass']:.0%} fail {report['base_fail']:.0%}"]
    for r in report["features"]:
        lines.append(f"    - {r['feature']:28s} sharpe without {r['sharpe_without']:5.2f} "
                     f"(delta {r['delta_sharpe']:+.2f} = {r['delta_sharpe_in_se']:+.1f} SE) maxDD {r['max_drawdown_without']:.1%} "
                     f"calmar {r['calmar_without']:.2f} "
                     f"pass/fail without {r['pass_without']:.0%}/{r['fail_without']:.0%} -> {r['verdict']}")
    return "\n".join(lines)


def _append_ledger(result: Dict[str, Any]) -> None:
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT,
                            capture_output=True, text=True, check=False).stdout.strip()
    entry = {"recorded_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
             "commit": commit, **result}
    LEDGER_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LEDGER_PATH, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, default=str) + "\n")


def ledger_trial_count() -> int:
    if not LEDGER_PATH.is_file():
        return 0
    with open(LEDGER_PATH, "r", encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def format_result(result: Dict[str, Any]) -> str:
    f = result["full_period"]
    lines = [f"{result['label']} [{result['window'][0]} -> {result['window'][1]}]: return {f['total_return']:+.1%} "
             f"(annual {f['annual_return']:+.1%}, per unit gross {f['return_per_gross']:+.1%}) sharpe {f['sharpe']:.2f} "
             f"(SE {f['sharpe_se']:.2f}) maxDD {f['max_drawdown_daily']:.1%} calmar {f['calmar']:.2f} "
             f"worst day {f['worst_day_close']:+.2%} / intrabar {f['worst_day_intrabar']:+.2%} "
             f"gross {f['mean_gross_exposure']:.2f} fee share {f['fee_share_of_gross_pnl']:.0%}",
             "    years: " + " ".join(f"{y} {r:+.1%}" for y, r in f["calendar_year_returns"].items())]
    for name, c in result["challenges"].items():
        lines.append(f"    {name:20s} pass {c['pass_rate']:4.0%} fail {c['fail_rate']:4.0%} undec "
                     f"{c['undecided_rate']:4.0%} median {c['median_days_to_pass']:4.0f}d "
                     f"fail days {c['distinct_fail_days']} {c['top_fail_days']}")
    return "\n".join(lines)


__all__ = [
    "HOLDOUT_START",
    "LEDGER_PATH",
    "RESEARCH_END",
    "RESEARCH_START",
    "RULE_SETS",
    "ablate",
    "evaluate_candidate",
    "evaluate_challenge_starts",
    "format_ablation",
    "format_result",
    "ledger_trial_count",
    "summarize_challenges",
]
