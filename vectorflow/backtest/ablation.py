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
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from vectorflow.backtest.runner import BacktestResult, BacktestRunner
from vectorflow.validation.multiple_testing import (
    compute_deflated_sharpe_ratio,
    compute_probability_of_backtest_overfitting,
)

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


@dataclass
class CandidateResult(AblationResult):
    """Result of a candidate enhancement trial with multiple-testing and OOS metrics."""
    dsr_p_value: float = 0.0
    is_statistically_significant: bool = False
    oos_sharpe: float = 0.0
    oos_stability: float = 0.0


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
                "Delta Ret": round(r.delta_return, 2),
                "Sharpe": round(r.sharpe_ratio, 3),
                "Delta Sharpe": round(r.delta_sharpe, 3),
                "Max DD (%)": round(r.max_drawdown_pct, 2),
                "Delta MaxDD": round(r.delta_max_dd, 2),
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
            "- **`NEUTRAL`**: Disabling causes minimal performance impact (|Delta Sharpe| < 0.05).\n"
            "- **`PRUNE_CANDIDATE`**: Disabling improves Sharpe or reduces Max DD (layer adds negative alpha/drag).\n\n"
        )
        return header + desc + _format_dataframe_as_markdown(df) + "\n"

    def print_table(self) -> None:
        """Render colorized terminal table using Rich or tabulate."""
        try:
            from rich.console import Console
            from rich.table import Table

            console = Console(width=max(Console().width, 115))
            table = Table(
                title=f"Drop-One Feature Ablation: {self.strategy_name}",
                header_style="bold cyan",
            )
            table.add_column("Configuration", style="bold")
            table.add_column("Return (%)", justify="right")
            table.add_column("Delta Ret", justify="right")
            table.add_column("Sharpe", justify="right")
            table.add_column("Delta Sharpe", justify="right")
            table.add_column("Max DD (%)", justify="right")
            table.add_column("Worst SOD", justify="right")
            table.add_column("Prop Status", justify="center")
            table.add_column("Classification", justify="center")

            # Baseline
            b = self.baseline
            table.add_row(
                b.name,
                f"{b.total_return_pct:+.2f}%",
                "-",
                f"{b.sharpe_ratio:.3f}",
                "-",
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


@dataclass
class EnhancementReport:
    """Comprehensive report summarizing candidate enhancement ablation with multiple-testing controls."""
    strategy_name: str
    baseline: AblationResult
    trials: List[CandidateResult] = field(default_factory=list)
    pbo_metrics: Optional[Dict[str, Any]] = None

    def to_dataframe(self) -> pd.DataFrame:
        """Convert enhancement results to DataFrame."""
        rows = []
        all_trials = [self.baseline] + self.trials
        for r in all_trials:
            row = {
                "Configuration": r.name,
                "Return (%)": round(r.total_return_pct, 2),
                "Delta Ret": round(r.delta_return, 2),
                "Sharpe": round(r.sharpe_ratio, 3),
                "Delta Sharpe": round(r.delta_sharpe, 3),
                "Max DD (%)": round(r.max_drawdown_pct, 2),
                "Worst SOD (%)": round(r.worst_sod_loss_pct, 2),
                "Floor Breaches": r.floor_breach_count,
                "Prop Status": r.prop_status,
                "DSR p-val": round(getattr(r, "dsr_p_value", 1.0), 3),
                "OOS Stability": round(getattr(r, "oos_stability", 1.0), 2),
                "Classification": r.classification,
            }
            rows.append(row)
        return pd.DataFrame(rows)

    def to_markdown(self) -> str:
        """Generate Markdown audit table."""
        df = self.to_dataframe()
        header = f"# Candidate Enhancement Ablation Report: {self.strategy_name}\n\n"
        desc = (
            "Systematic evaluation of candidate quantitative enhancements against baseline (default-off).\n"
            "- Pre-registered hypotheses with multiple-testing correction (Deflated Sharpe Ratio, N=4 trials).\n"
            "- Out-of-sample stability: 70% In-Sample / 30% Out-of-Sample holdout split.\n"
            "- Acceptance Gate: Delta Sharpe >= 0.0, Worst SOD >= -3.00%, Breaches == 0, DSR >= 0.95, OOS Stability >= 0.60.\n\n"
        )
        pbo_str = ""
        if self.pbo_metrics:
            pbo_val = self.pbo_metrics.get("probability_of_backtest_overfitting", 0.0)
            pbo_str = f"**Probability of Backtest Overfitting (PBO)**: {pbo_val:.1%} (Threshold: <= 50.0%)\n\n"
        return header + desc + pbo_str + _format_dataframe_as_markdown(df) + "\n"

    def print_table(self) -> None:
        """Render colorized terminal table using Rich or markdown fallback."""
        try:
            from rich.console import Console
            from rich.table import Table

            console = Console(width=max(Console().width, 125))
            table = Table(
                title=f"Candidate Enhancement Ablation: {self.strategy_name}",
                header_style="bold cyan",
            )
            table.add_column("Configuration", style="bold", min_width=25)
            table.add_column("Return (%)", justify="right")
            table.add_column("Delta Ret", justify="right")
            table.add_column("Sharpe", justify="right")
            table.add_column("Delta Sharpe", justify="right")
            table.add_column("Max DD (%)", justify="right")
            table.add_column("Worst SOD", justify="right")
            table.add_column("Prop Status", justify="center")
            table.add_column("DSR p-val", justify="right")
            table.add_column("OOS Stab", justify="right")
            table.add_column("Decision", justify="center")

            b = self.baseline
            table.add_row(
                b.name,
                f"{b.total_return_pct:+.2f}%",
                "-",
                f"{b.sharpe_ratio:.3f}",
                "-",
                f"{b.max_drawdown_pct:.2f}%",
                f"{b.worst_sod_loss_pct:.2f}%",
                f"[green]{b.prop_status}[/green]" if b.prop_status == "PASSED" else f"[red]{b.prop_status}[/red]",
                "-",
                "-",
                "[bold blue]BASELINE[/bold blue]",
            )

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
                    "ACCEPTED": "bold green",
                    "NEUTRAL": "yellow",
                    "REJECTED": "bold red",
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
                    f"{t.dsr_p_value:.3f}",
                    f"{t.oos_stability:.2f}",
                    f"[{class_style}]{t.classification}[/{class_style}]",
                )

            console.print(table)
            if self.pbo_metrics:
                pbo_val = self.pbo_metrics.get("probability_of_backtest_overfitting", 0.0)
                console.print(f"[bold]Probability of Backtest Overfitting (PBO):[/bold] {pbo_val:.1%}")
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
        base_overrides: Optional[Dict[str, Any]] = None,
    ) -> SensitivityReport:
        """
        Execute 1D parameter sensitivity sweep across values.
        """
        trials: List[AblationResult] = []
        base_params = base_overrides.copy() if base_overrides else {}
        for val in values:
            logger.info(f"Sweeping {parameter_name} = {val}...")
            trial_params = base_params.copy()
            trial_params[parameter_name] = val
            res = self.runner.run(parameters=trial_params, evaluate_propr=self.evaluate_propr)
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

    def run_candidate_enhancement_study(
        self,
        candidate_configs: Optional[Dict[str, Dict[str, Any]]] = None,
        oos_split_ratio: float = 0.70,
        n_pbo_splits: int = 10,
    ) -> EnhancementReport:
        """
        Execute candidate enhancement ablation study against baseline.

        Evaluates pre-registered candidate hypotheses with:
        1. Direct deltas relative to baseline.
        2. Deflated Sharpe Ratio (DSR) controlling for selection bias across N trials.
        3. Probability of Backtest Overfitting (PBO) across K rolling splits.
        4. Chronological In-Sample / Out-of-Sample stability check (70% IS / 30% OOS).
        5. Absolute compliance with prop firm barrier floors (0 breaches).
        """
        if candidate_configs is None:
            candidate_configs = {
                "T1_INERTIA_DEADBAND": {
                    "use_nan_deadband": True,
                },
                "T2_TERMINAL_TAPER": {
                    "use_terminal_taper": True,
                    "terminal_taper_threshold_pct": 0.015,
                    "expected_win_return_pct": 0.015,
                    "terminal_gear_floor": 0.0,
                },
                "T3_DOWNSIDE_JUMP_RATIO": {
                    "use_downside_jump_filter": True,
                    "djr_threshold": 0.65,
                    "djr_min_scale": 0.50,
                },
                "T4_ALL_COMBINED": {
                    "use_nan_deadband": True,
                    "use_terminal_taper": True,
                    "terminal_taper_threshold_pct": 0.015,
                    "expected_win_return_pct": 0.015,
                    "terminal_gear_floor": 0.0,
                    "use_downside_jump_filter": True,
                    "djr_threshold": 0.65,
                    "djr_min_scale": 0.50,
                },
            }

        # 1. Baseline Run (Candidate features explicitly turned OFF)
        base_params = {
            "use_nan_deadband": False,
            "use_terminal_taper": False,
            "use_downside_jump_filter": False,
        }
        logger.info(f"Running Baseline for {self.strategy_name}...")
        res_base = self.runner.run(parameters=base_params, evaluate_propr=self.evaluate_propr)
        base_result = self._extract_metrics(res_base, name="[BASELINE] Current Production")
        base_returns = res_base.equity_series.pct_change().dropna()

        trials: List[CandidateResult] = []
        all_return_series: Dict[str, pd.Series] = {"baseline": base_returns}

        n_trials = len(candidate_configs)

        # 2. Candidate Trials
        for cand_name, cand_params in candidate_configs.items():
            logger.info(f"Evaluating candidate enhancement: {cand_name}...")
            res_trial = self.runner.run(parameters=cand_params, evaluate_propr=self.evaluate_propr)
            extracted = self._extract_metrics(res_trial, name=cand_name, feature=cand_name)

            d_ret = extracted.total_return_pct - base_result.total_return_pct
            d_sharpe = extracted.sharpe_ratio - base_result.sharpe_ratio
            d_dd = extracted.max_drawdown_pct - base_result.max_drawdown_pct

            trial_returns = res_trial.equity_series.pct_change().dropna()
            all_return_series[cand_name] = trial_returns

            # Deflated Sharpe Ratio
            dsr_res = compute_deflated_sharpe_ratio(
                daily_returns=trial_returns,
                n_trials=n_trials,
                benchmark_sharpe=base_result.sharpe_ratio,
            )
            dsr_p = float(dsr_res.get("deflated_sharpe_ratio", 0.0))
            is_stat_sig = bool(dsr_res.get("is_statistically_significant", False))

            # Chronological OOS holdout stability
            n_samples = len(trial_returns)
            split_idx = int(n_samples * oos_split_ratio)
            is_r = trial_returns.iloc[:split_idx]
            oos_r = trial_returns.iloc[split_idx:]

            is_sr = float(is_r.mean() / (is_r.std() + 1e-9) * np.sqrt(365.25))
            oos_sr = float(oos_r.mean() / (oos_r.std() + 1e-9) * np.sqrt(365.25))
            oos_stab = float(oos_sr / max(is_sr, 1e-6)) if is_sr > 0 else 0.0

            # Classification
            is_passed_barriers = (
                extracted.prop_status == "PASSED"
                and extracted.worst_sod_loss_pct >= -3.00
                and extracted.floor_breach_count == 0
            )
            if not is_passed_barriers or d_sharpe < -0.05 or d_dd > 1.0:
                classification = "REJECTED"
            elif d_sharpe >= 0.0 and is_stat_sig and oos_stab >= 0.60:
                classification = "ACCEPTED"
            else:
                classification = "NEUTRAL"

            trial_cand = CandidateResult(
                name=cand_name,
                feature_toggled=cand_name,
                parameters=cand_params,
                total_return_pct=extracted.total_return_pct,
                sharpe_ratio=extracted.sharpe_ratio,
                max_drawdown_pct=extracted.max_drawdown_pct,
                lowest_equity=extracted.lowest_equity,
                worst_sod_loss_pct=extracted.worst_sod_loss_pct,
                floor_breach_count=extracted.floor_breach_count,
                prop_status=extracted.prop_status,
                delta_return=d_ret,
                delta_sharpe=d_sharpe,
                delta_max_dd=d_dd,
                classification=classification,
                dsr_p_value=dsr_p,
                is_statistically_significant=is_stat_sig,
                oos_sharpe=oos_sr,
                oos_stability=oos_stab,
            )
            trials.append(trial_cand)

        # 3. Probability of Backtest Overfitting (PBO) across K splits
        pbo_metrics = None
        try:
            df_rets = pd.DataFrame(all_return_series).dropna()
            n_rows, n_strats = df_rets.shape
            if n_strats >= 2 and n_rows >= 30:
                block_size = max(1, n_rows // n_pbo_splits)
                is_matrix = np.zeros((n_pbo_splits, n_strats), dtype=np.float64)
                oos_matrix = np.zeros((n_pbo_splits, n_strats), dtype=np.float64)

                for k in range(n_pbo_splits):
                    oos_start = k * block_size
                    oos_end = (k + 1) * block_size if k < n_pbo_splits - 1 else n_rows
                    oos_idx = np.zeros(n_rows, dtype=bool)
                    oos_idx[oos_start:oos_end] = True
                    is_idx = ~oos_idx

                    is_slice = df_rets.iloc[is_idx]
                    oos_slice = df_rets.iloc[oos_idx]

                    is_srs = (is_slice.mean() / (is_slice.std() + 1e-9) * np.sqrt(365.25)).to_numpy()
                    oos_srs = (oos_slice.mean() / (oos_slice.std() + 1e-9) * np.sqrt(365.25)).to_numpy()

                    is_matrix[k] = is_srs
                    oos_matrix[k] = oos_srs

                pbo_metrics = compute_probability_of_backtest_overfitting(is_matrix, oos_matrix)
        except Exception as exc:
            logger.warning(f"PBO computation failed: {exc}")

        return EnhancementReport(
            strategy_name=self.strategy_name,
            baseline=base_result,
            trials=trials,
            pbo_metrics=pbo_metrics,
        )
