"""
The validation battery (AGENTS.md Rule 7) for ANY daily-return series.

Engine-agnostic: pass returns from a tier-1 vectorbt exploration (`pf.returns()` resampled to
daily), from the exact engine, or from NautilusTrader. Every statistic comes from an existing,
tested primitive -- this module only wires them and applies the pass/fail thresholds:

  metrics            vectorbt returns accessor (365-day year)
  OOS split          chronological, last `oos_fraction`; SR_OOS / SR_IS >= 0.6
  bootstrap          quant_validator.run_bootstrap_monte_carlo (Politis-Romano stationary,
                     Politis-White block length): drawdown VaR95 / VaR99
  prop barrier       quant_validator.run_prop_barrier_monte_carlo (when prop rules are given)
  stress             quant_validator.run_stress_test_analysis (-15% shock, 2x costs)
  deflated Sharpe    multiple_testing.compute_deflated_sharpe_ratio (n_trials = ledger size)
  CPCV               purged_cv.run_cpcv_evaluation
  regimes            regime_robustness.evaluate_regime_robustness (when a benchmark is given)
  walk-forward       walk_forward.walk_forward_select (when candidate streams are given)

Resampling daily returns ignores path-dependent sizing (CPPI, breaker); for prop challenges the
rolling-start challenge on real paths (`vectorflow.sim.research`) remains the primary measure.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, Dict, Mapping, Optional, Tuple

import numpy as np
import pandas as pd
import vectorbt as vbt  # noqa: F401  (registers the .vbt accessor)

from vectorflow.validation.multiple_testing import compute_deflated_sharpe_ratio
from vectorflow.validation.purged_cv import run_cpcv_evaluation
from vectorflow.validation.quant_validator import (
    run_bootstrap_monte_carlo,
    run_prop_barrier_monte_carlo,
    run_stress_test_analysis,
)
from vectorflow.validation.regime_robustness import evaluate_regime_robustness
from vectorflow.validation.walk_forward import WalkForwardConfig, walk_forward_select

if TYPE_CHECKING:
    from vectorflow.sim.simulator import EngineResult
    from vectorflow.sim.spec import RunSpec

OOS_STABILITY_MIN: float = 0.60     # AGENTS.md Rule 7.1
RUIN_TOLERANCE: float = 0.05        # "0% or strictly bounded": bounded at 5% of bootstrap paths
STATS_KEYS = ("Total Return [%]", "Annualized Return [%]", "Annualized Volatility [%]", "Max Drawdown [%]",
              "Max Drawdown Duration", "Sharpe Ratio", "Sortino Ratio", "Calmar Ratio", "Skew", "Kurtosis",
              "Tail Ratio", "Value at Risk")


def _stats(returns: pd.Series) -> Dict[str, Any]:
    raw = returns.vbt.returns(freq="1D", year_freq="365 days").stats()
    return {k: (str(raw[k]) if isinstance(raw[k], pd.Timedelta) else float(raw[k])) for k in STATS_KEYS if k in raw}


def run_battery(
    daily_returns: pd.Series,
    *,
    label: str,
    rules: Optional[Dict[str, Any]] = None,
    n_trials: int = 1,
    benchmark_returns: Optional[pd.Series] = None,
    exposure: Optional[pd.Series] = None,
    annual_turnover: Optional[float] = None,
    fee_rate: float = 0.00055,
    slippage: float = 0.0001,
    candidates: Optional[Mapping[str, pd.Series]] = None,
    oos_fraction: float = 0.30,
    n_simulations: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """`rules` = {"target": 0.10, "max_loss": 0.06, "static": True} for prop barriers (or None)."""
    r = daily_returns.dropna()
    if len(r) < 60:
        raise ValueError(f"{label}: only {len(r)} daily returns -- too short to validate")
    split = int(len(r) * (1.0 - oos_fraction))
    is_stats, oos_stats = _stats(r.iloc[:split]), _stats(r.iloc[split:])
    stability = oos_stats["Sharpe Ratio"] / is_stats["Sharpe Ratio"] if is_stats["Sharpe Ratio"] > 0 else float("nan")
    barrier = rules["max_loss"] if rules else None

    report: Dict[str, Any] = {
        "label": label,
        "period": [str(r.index[0]), str(r.index[-1])],
        "n_days": int(len(r)),
        "stats": _stats(r),
        "oos_split": {"split_date": str(r.index[split]), "oos_fraction": oos_fraction,
                      "in_sample": is_stats, "out_of_sample": oos_stats, "stability_ratio": stability},
        "bootstrap": run_bootstrap_monte_carlo(r, n_simulations=n_simulations, seed=seed),
        "stress": run_stress_test_analysis(
            r, static_drawdown_barrier=barrier if barrier else 0.10, base_fee_rate=fee_rate,
            base_slippage=slippage, annual_turnover=annual_turnover,
            exposure_series=None if exposure is None else exposure.reindex(r.index).ffill().fillna(0.0),
            is_static_drawdown=rules["static"] if rules else True,
        ),
        "deflated_sharpe": compute_deflated_sharpe_ratio(r, n_trials=max(1, int(n_trials)), annualization_factor=365.0),
        "cpcv": run_cpcv_evaluation(r),
    }
    if rules:
        report["prop_barrier"] = run_prop_barrier_monte_carlo(
            r, target_profit_pct=rules["target"], barrier_drawdown_pct=rules["max_loss"],
            is_static_drawdown=rules["static"], n_simulations=n_simulations, horizon_days=365, seed=seed)
    if benchmark_returns is not None:
        report["regimes"] = evaluate_regime_robustness(r, benchmark_returns.reindex(r.index).fillna(0.0))
    if candidates:
        report["walk_forward"] = walk_forward_select(candidates, WalkForwardConfig(train_days=365, test_days=90))

    oos_dd = oos_stats["Max Drawdown [%]"] / 100.0
    var99 = report["bootstrap"]["drawdown_distribution"]["var_99_max_dd"]
    flash = report["stress"]["flash_crash_stress"]
    checks = {
        "oos_stability >= 0.6": bool(stability >= OOS_STABILITY_MIN),
        "deflated_sharpe_significant": bool(report["deflated_sharpe"]["is_statistically_significant"]),
        "profitable_at_2x_costs": bool(report["stress"]["friction_shock"]["remains_profitable"]),
        "survives_flash_crash": bool(flash.get("survived_prop_barrier", True)),
    }
    if barrier:
        checks.update({
            "oos_max_drawdown <= barrier": bool(oos_dd <= barrier),
            "var99_max_drawdown <= barrier": bool(abs(var99) <= barrier),
            f"p_ruin <= {RUIN_TOLERANCE:.0%}": bool(report["prop_barrier"]["ruin_probability"] <= RUIN_TOLERANCE),
        })
    if candidates:
        wfe = report["walk_forward"]["walk_forward_efficiency"]
        checks["walk_forward_efficiency >= 0.5"] = bool(np.isfinite(wfe) and wfe >= 0.5)
    report["checks"] = checks
    report["verdict"] = "PASS" if all(checks.values()) else "FAILED"
    return report


def inputs_from_run(spec: "RunSpec", result: "EngineResult", market: Any = None) -> Dict[str, Any]:
    """Battery inputs from one exact-engine or Nautilus run: daily returns after the trade start,
    measured gross exposure (flash-crash shock), annual turnover (2x-cost shock), the spec's costs
    and prop rules, and BTC as the regime benchmark when it is in the universe."""
    from vectorflow.sim.policy import daily_equity

    records = result.records[result.records.index >= spec.trade_start]
    daily = daily_equity(records["equity"])
    returns = daily.pct_change().dropna()
    years = max(len(returns) / 365.0, 1e-9)
    inputs: Dict[str, Any] = {
        "daily_returns": returns,
        "exposure": records["gross_exposure"].resample("1D").mean(),
        "annual_turnover": result.summary["traded_notional"] / float(daily.mean()) / years,
        "fee_rate": spec.execution.fee_rate,
        "slippage": spec.execution.slippage_rate,
        "rules": ({"target": spec.prop.profit_target_pct or 0.10, "max_loss": spec.prop.max_loss_pct,
                   "static": spec.prop.max_loss_type == "static"} if spec.prop else None),
    }
    if market is not None and "BTCUSDT" in market.symbols:
        btc = pd.Series(market.close[:, market.symbols.index("BTCUSDT")], index=market.close_time).ffill()
        inputs["benchmark_returns"] = daily_equity(btc).pct_change()
    return inputs


def save_report(report: Dict[str, Any], returns: pd.Series, stem: str) -> Tuple[str, str]:
    from vectorflow.core.paths import PROJECT_ROOT

    out = PROJECT_ROOT / "reports" / "validation" / f"{stem}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=lambda o: o.item() if isinstance(o, np.generic) else str(o)),
                   encoding="utf-8")
    html = PROJECT_ROOT / "plots" / f"{stem}_validation.html"
    html.parent.mkdir(parents=True, exist_ok=True)
    plot_battery(returns, report).write_html(str(html))
    return str(out), str(html)


def format_battery(report: Dict[str, Any]) -> str:
    s, o = report["stats"], report["oos_split"]
    bs, dsr = report["bootstrap"], report["deflated_sharpe"]
    lines = [
        f"VALIDATION {report['verdict']} -- {report['label']} ({report['period'][0][:10]} -> {report['period'][1][:10]}, "
        f"{report['n_days']} days)",
        f"  annual {s['Annualized Return [%]']:+.1f}%  vol {s['Annualized Volatility [%]']:.1f}%  sharpe {s['Sharpe Ratio']:.2f}  "
        f"sortino {s['Sortino Ratio']:.2f}  calmar {s['Calmar Ratio']:.2f}  maxDD {s['Max Drawdown [%]']:.1f}% "
        f"({s['Max Drawdown Duration']})",
        f"  OOS split {o['split_date'][:10]}: sharpe IS {o['in_sample']['Sharpe Ratio']:.2f} -> OOS "
        f"{o['out_of_sample']['Sharpe Ratio']:.2f} (stability {o['stability_ratio']:.2f}), OOS maxDD "
        f"{o['out_of_sample']['Max Drawdown [%]']:.1f}%",
        f"  bootstrap ({bs['n_simulations']} paths, block {bs['mean_block_length_days']:.1f}d): maxDD VaR95 "
        f"{abs(bs['drawdown_distribution']['var_95_max_dd']):.1%} / VaR99 {abs(bs['drawdown_distribution']['var_99_max_dd']):.1%}; "
        f"sharpe p5..p95 {bs['sharpe_distribution']['percentile_5']:.2f}..{bs['sharpe_distribution']['percentile_95']:.2f}",
        f"  deflated sharpe {dsr['deflated_sharpe_ratio']:.2f} over {dsr['n_trials']} trials (hurdle {dsr['hurdle_sharpe']:.2f}); "
        f"CPCV positive-sharpe paths {report['cpcv']['positive_sharpe_ratio']:.0%}",
        f"  stress: 2x costs sharpe {report['stress']['friction_shock']['shocked_sharpe']:.2f}",
    ]
    if "prop_barrier" in report:
        pb = report["prop_barrier"]
        lines.append(f"  prop barrier ({pb['horizon_days']}d): pass {pb['pass_probability']:.0%} ruin "
                     f"{pb['ruin_probability']:.0%} undecided {pb['undecided_probability']:.0%}")
    if "walk_forward" in report:
        wf = report["walk_forward"]
        lines.append(f"  walk-forward: {wf['config']['n_folds']} folds, efficiency {wf['walk_forward_efficiency']:.2f}, "
                     f"{wf['verdict']}")
    lines.append("  checks: " + ", ".join(f"{k} {'OK' if v else 'FAIL'}" for k, v in report["checks"].items()))
    return "\n".join(lines)


def plot_battery(daily_returns: pd.Series, report: Dict[str, Any]) -> Any:
    """vectorbt's drawdown plot of the equity curve (peaks, valleys, recoveries), OOS split marked."""
    equity = (1.0 + daily_returns.dropna()).cumprod()
    fig = equity.vbt.drawdowns.plot()
    fig.add_vline(x=report["oos_split"]["split_date"], line_dash="dash")
    fig.update_layout(title=f"{report['label']} -- {report['verdict']}")
    return fig


__all__ = ["format_battery", "inputs_from_run", "plot_battery", "run_battery", "save_report"]
