#!/usr/bin/env python3
"""
Quantitative Ablation & Feature Sensitivity Engine
===================================================
A standardized, framework-wide engine for systematic feature pruning ("drop-one" ablation),
one-at-a-time (OAT) parameter sensitivity sweeps, and Optuna fANOVA feature importance.

Adheres strictly to AGENTS.md:
- Rule 1: Direct code provenance through BacktestRunner execution.
- Rule 2: Unvarnished reporting of degraded or neutral features.
- Rule 3: Execution realism (causal lag, fees, slippage, CPPI dynamic gearing).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from backtest.runner import BacktestResult, BacktestRunner

logger = logging.getLogger("AblationEngine")


@dataclass
class AblationResult:
    """Individual trial result in an ablation study."""
    name: str
    feature_toggled: Optional[str]
    parameters: Dict[str, Any]
    total_return_pct: float
    sharpe_ratio: float
    max_drawdown_pct: float
    lowest_equity: float
    worst_sod_loss_pct: float
    floor_breach_count: int
    prop_status: str
    delta_return: float = 0.0
    delta_sharpe: float = 0.0
    delta_max_dd: float = 0.0
    classification: str = "NEUTRAL"


def _format_dataframe_as_markdown(df: pd.DataFrame) -> str:
    """Native Markdown table formatter without external dependencies."""
    headers = [str(c) for c in df.columns]
    rows = [[str(val) for val in row] for row in df.itertuples(index=False)]

    col_widths = [len(h) for h in headers]
    for row in rows:
        for i, val in enumerate(row):
            col_widths[i] = max(col_widths[i], len(val))

    header_line = "| " + " | ".join(h.ljust(col_widths[i]) for i, h in enumerate(headers)) + " |"
    separator_line = "| " + " | ".join("-" * col_widths[i] for i in range(len(headers))) + " |"
    data_lines = [
        "| " + " | ".join(val.ljust(col_widths[i]) for i, val in enumerate(row)) + " |"
        for row in rows
    ]
    return "\n".join([header_line, separator_line] + data_lines)


@dataclass
class AblationReport:
    """Comprehensive report summarizing a drop-one ablation study."""
    strategy_name: str
    baseline: AblationResult
    trials: List[AblationResult] = field(default_factory=list)

    def to_dataframe(self) -> pd.DataFrame:
        """Convert results to a structured Pandas DataFrame."""
        rows = []
        all_trials = [self.baseline] + self.trials
        for r in all_trials:
            rows.append({
                "Configuration": r.name,
                "Feature": r.feature_toggled or "ALL_ACTIVE",
                "Return (%)": round(r.total_return_pct, 2),
                "Δ Return": round(r.delta_return, 2),
                "Sharpe": round(r.sharpe_ratio, 3),
                "Δ Sharpe": round(r.delta_sharpe, 3),
                "Max DD (%)": round(r.max_drawdown_pct, 2),
                "Δ Max DD": round(r.delta_max_dd, 2),
                "Lowest Eq ($)": round(r.lowest_equity, 2),
                "Worst SOD (%)": round(r.worst_sod_loss_pct, 2),
                "Floor Breaches": r.floor_breach_count,
                "Prop Status": r.prop_status,
                "Classification": r.classification,
            })
        return pd.DataFrame(rows)

    def to_markdown(self) -> str:
        """Generate a formatted Markdown audit table."""
        df = self.to_dataframe()
        header = f"# Drop-One Feature Ablation Report: {self.strategy_name}\n\n"
        desc = (
            "Ablation evaluates the marginal contribution of each layer by disabling it in isolation (`drop-one`).\n"
            "- **`ESSENTIAL`**: Disabling degrades Sharpe by > 0.05 or increases Max DD by > 1.0pp.\n"
            "- **`NEUTRAL`**: Disabling causes minimal performance impact (|ΔSharpe| < 0.05).\n"
            "- **`PRUNE_CANDIDATE`**: Disabling improves Sharpe or reduces Max DD (layer adds negative alpha/drag).\n\n"
        )
        return header + desc + _format_dataframe_as_markdown(df) + "\n"

    def print_table(self) -> None:
        """Render colorized terminal table using Rich or tabulate."""
        try:
            from rich.console import Console
            from rich.table import Table

            console = Console()
            table = Table(
                title=f"Drop-One Feature Ablation: {self.strategy_name}",
                header_style="bold cyan",
            )
            table.add_column("Configuration", style="bold")
            table.add_column("Return (%)", justify="right")
            table.add_column("Δ Return", justify="right")
            table.add_column("Sharpe", justify="right")
            table.add_column("Δ Sharpe", justify="right")
            table.add_column("Max DD (%)", justify="right")
            table.add_column("Worst SOD", justify="right")
            table.add_column("Prop Status", justify="center")
            table.add_column("Classification", justify="center")

            # Baseline
            b = self.baseline
            table.add_row(
                b.name,
                f"{b.total_return_pct:+.2f}%",
                "—",
                f"{b.sharpe_ratio:.3f}",
                "—",
                f"{b.max_drawdown_pct:.2f}%",
                f"{b.worst_sod_loss_pct:.2f}%",
                f"[green]{b.prop_status}[/green]" if b.prop_status == "PASSED" else f"[red]{b.prop_status}[/red]",
                "[bold blue]BASELINE[/bold blue]",
            )

            # Trials
            for t in self.trials:
                d_ret_str = f"{t.delta_return:+.2f}%"
                d_ret_styled = f"[green]{d_ret_str}[/green]" if t.delta_return > 0 else (
                    f"[red]{d_ret_str}[/red]" if t.delta_return < 0 else d_ret_str
                )

                d_sh_str = f"{t.delta_sharpe:+.3f}"
                d_sh_styled = f"[green]{d_sh_str}[/green]" if t.delta_sharpe > 0 else (
                    f"[red]{d_sh_str}[/red]" if t.delta_sharpe < 0 else d_sh_str
                )

                class_style = {
                    "ESSENTIAL": "bold green",
                    "NEUTRAL": "yellow",
                    "PRUNE_CANDIDATE": "bold red",
                }.get(t.classification, "white")

                table.add_row(
                    t.name,
                    f"{t.total_return_pct:+.2f}%",
                    d_ret_styled,
                    f"{t.sharpe_ratio:.3f}",
                    d_sh_styled,
                    f"{t.max_drawdown_pct:.2f}%",
                    f"{t.worst_sod_loss_pct:.2f}%",
                    f"[green]{t.prop_status}[/green]" if t.prop_status == "PASSED" else f"[red]{t.prop_status}[/red]",
                    f"[{class_style}]{t.classification}[/{class_style}]",
                )

            console.print(table)
        except ImportError:
            print(self.to_markdown())


@dataclass
class SensitivityReport:
    """Report summarizing a 1D or 2D parameter sensitivity sweep."""
    strategy_name: str
    parameter_name: str
    trials: List[AblationResult] = field(default_factory=list)

    def to_dataframe(self) -> pd.DataFrame:
        """Convert sensitivity results to DataFrame."""
        rows = []
        for r in self.trials:
            param_val = r.parameters.get(self.parameter_name, "N/A")
            rows.append({
                self.parameter_name: param_val,
                "Return (%)": round(r.total_return_pct, 2),
                "Sharpe": round(r.sharpe_ratio, 3),
                "Max DD (%)": round(r.max_drawdown_pct, 2),
                "Lowest Eq ($)": round(r.lowest_equity, 2),
                "Worst SOD (%)": round(r.worst_sod_loss_pct, 2),
                "Floor Breaches": r.floor_breach_count,
                "Prop Status": r.prop_status,
            })
        return pd.DataFrame(rows)

    def to_markdown(self) -> str:
        """Generate Markdown table."""
        df = self.to_dataframe()
        header = f"# Parameter Sensitivity Sweep: {self.strategy_name} ({self.parameter_name})\n\n"
        return header + _format_dataframe_as_markdown(df) + "\n"

    def print_table(self) -> None:
        """Render colorized sensitivity table using Rich."""
        try:
            from rich.console import Console
            from rich.table import Table

            console = Console()
            table = Table(
                title=f"Sensitivity Sweep: {self.strategy_name} -> {self.parameter_name}",
                header_style="bold magenta",
            )
            table.add_column(self.parameter_name, justify="right", style="bold")
            table.add_column("Return (%)", justify="right")
            table.add_column("Sharpe", justify="right")
            table.add_column("Max DD (%)", justify="right")
            table.add_column("Lowest Eq ($)", justify="right")
            table.add_column("Worst SOD", justify="right")
            table.add_column("Prop Status", justify="center")

            for r in self.trials:
                param_val = str(r.parameters.get(self.parameter_name, "N/A"))
                status_styled = (
                    f"[green]{r.prop_status}[/green]"
                    if r.prop_status == "PASSED"
                    else f"[red]{r.prop_status}[/red]"
                )
                table.add_row(
                    param_val,
                    f"{r.total_return_pct:+.2f}%",
                    f"{r.sharpe_ratio:.3f}",
                    f"{r.max_drawdown_pct:.2f}%",
                    f"${r.lowest_equity:,.2f}",
                    f"{r.worst_sod_loss_pct:.2f}%",
                    status_styled,
                )
            console.print(table)
        except ImportError:
            print(self.to_markdown())


class AblationEngine:
    """
    Framework-wide ablation and feature sensitivity engine.

    Connects directly to BacktestRunner to execute causal backtests across parameter
    permutations, compute marginal deltas, and classify strategy components.
    """

    def __init__(
        self,
        strategy_name: str,
        runner: Optional[BacktestRunner] = None,
        evaluate_propr: bool = True,
        use_demo_data: bool = False,
        time_range: Optional[str] = None,
    ) -> None:
        self.strategy_name = strategy_name
        self.runner = runner or BacktestRunner(
            strategy_name,
            use_demo_data=use_demo_data,
            time_range=time_range,
        )
        self.evaluate_propr = evaluate_propr
        self.config = self.runner.config
        self.default_params = self.config.get("parameters", {}).copy()

    def _extract_metrics(self, res: BacktestResult, name: str, feature: Optional[str] = None) -> AblationResult:
        """Extract standardized metrics from BacktestResult."""
        metrics = res.metrics
        prop = res.prop_firm or {}
        return AblationResult(
            name=name,
            feature_toggled=feature,
            parameters=res.parameters or {},
            total_return_pct=float(metrics.get("total_return_pct", 0.0)),
            sharpe_ratio=float(metrics.get("sharpe_ratio", 0.0)),
            max_drawdown_pct=float(metrics.get("max_drawdown_pct", 0.0)),
            lowest_equity=float(prop.get("lowest_equity", 0.0)),
            worst_sod_loss_pct=float(prop.get("worst_daily_drawdown_pct", 0.0)),
            floor_breach_count=int(prop.get("floor_breach_count", 0)),
            prop_status=str(prop.get("status", "UNKNOWN")),
        )

    def discover_ablation_features(self) -> List[str]:
        """
        Discover candidate features for drop-one ablation.
        First checks YAML `ablation.drop_one`; falls back to auto-discovering all `use_*` booleans.
        """
        yaml_ablation = self.config.get("ablation", {})
        if "drop_one" in yaml_ablation and isinstance(yaml_ablation["drop_one"], list):
            return list(yaml_ablation["drop_one"])

        # Auto-discover boolean flags starting with 'use_'
        discovered = [
            k for k, v in self.default_params.items()
            if (k.startswith("use_") or k.startswith("enable_")) and isinstance(v, bool)
        ]
        return sorted(discovered)

    def run_drop_one(self, features: Optional[List[str]] = None) -> AblationReport:
        """
        Execute drop-one ablation study:
        1. Evaluates baseline (all features active).
        2. Disables each feature one at a time (`feature = False`).
        3. Computes deltas and classifies each feature.
        """
        target_features = features or self.discover_ablation_features()
        if not target_features:
            raise ValueError(f"No toggleable boolean features found in {self.strategy_name} config.")

        # 1. Baseline Run
        logger.info(f"Running Baseline for {self.strategy_name}...")
        res_base = self.runner.run(evaluate_propr=self.evaluate_propr)
        base_result = self._extract_metrics(res_base, name="[FULL] Baseline (All Active)")

        trials: List[AblationResult] = []

        # 2. Iterate each feature
        for feat in target_features:
            feat_name = feat.replace("use_", "").replace("_", " ").title()
            label = f"- Without {feat_name}"
            logger.info(f"Ablating feature: {feat}...")

            trial_params = {feat: False}
            res_trial = self.runner.run(parameters=trial_params, evaluate_propr=self.evaluate_propr)
            trial_result = self._extract_metrics(res_trial, name=label, feature=feat)

            # Deltas: Trial minus Baseline
            # Positive delta return = removing feature improved return
            # Negative delta return = removing feature hurt return (baseline was better)
            d_ret = trial_result.total_return_pct - base_result.total_return_pct
            d_sharpe = trial_result.sharpe_ratio - base_result.sharpe_ratio
            d_dd = trial_result.max_drawdown_pct - base_result.max_drawdown_pct

            trial_result.delta_return = d_ret
            trial_result.delta_sharpe = d_sharpe
            trial_result.delta_max_dd = d_dd

            # Classification logic:
            # If removing hurts Sharpe by > 0.05 or inflates Max DD by > 1.0pp -> ESSENTIAL
            # If removing improves Sharpe by > 0.05 or reduces Max DD by > 1.0pp -> PRUNE_CANDIDATE
            if d_sharpe < -0.05 or d_dd > 1.0 or (trial_result.prop_status != "PASSED" and base_result.prop_status == "PASSED"):
                trial_result.classification = "ESSENTIAL"
            elif d_sharpe > 0.05 or d_dd < -1.0:
                trial_result.classification = "PRUNE_CANDIDATE"
            else:
                trial_result.classification = "NEUTRAL"

            trials.append(trial_result)

        return AblationReport(
            strategy_name=self.strategy_name,
            baseline=base_result,
            trials=trials,
        )

    def run_sensitivity_sweep(
        self,
        parameter_name: str,
        values: Sequence[Any],
    ) -> SensitivityReport:
        """
        Execute 1D parameter sensitivity sweep across values.
        """
        trials: List[AblationResult] = []
        for val in values:
            logger.info(f"Sweeping {parameter_name} = {val}...")
            res = self.runner.run(parameters={parameter_name: val}, evaluate_propr=self.evaluate_propr)
            label = f"{parameter_name}={val}"
            trial_result = self._extract_metrics(res, name=label)
            trials.append(trial_result)

        return SensitivityReport(
            strategy_name=self.strategy_name,
            parameter_name=parameter_name,
            trials=trials,
        )

    def run_importance_study(
        self,
        param_grid: Optional[Dict[str, List[Any]]] = None,
        n_trials: int = 40,
        target_metric: str = "sharpe_ratio",
    ) -> Dict[str, float]:
        """
        Use Optuna fANOVA (functional Analysis of Variance) to quantify the relative
        percentage of target metric variance driven by each parameter.
        """
        import optuna

        optuna.logging.set_verbosity(optuna.logging.WARNING)

        grid = param_grid or {}
        if not grid:
            # Default to toggling discovered boolean features
            discovered = self.discover_ablation_features()
            grid = {feat: [True, False] for feat in discovered}

        if len(grid) <= 1:
            raise ValueError("Parameter importance requires at least 2 parameters in grid.")

        study = optuna.create_study(direction="maximize")

        def objective(trial: optuna.Trial) -> float:
            sample_params = {}
            for param, choices in grid.items():
                sample_params[param] = trial.suggest_categorical(param, choices)

            res = self.runner.run(parameters=sample_params, evaluate_propr=self.evaluate_propr)
            val = float(res.metrics.get(target_metric, 0.0))
            # Penalize disqualifications
            if self.evaluate_propr and res.prop_firm and res.prop_firm.get("status") != "PASSED":
                val -= 10.0
            return val

        study.optimize(objective, n_trials=n_trials)

        importances = optuna.importance.get_param_importances(study)
        return {k: round(v, 4) for k, v in importances.items()}
