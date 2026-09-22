#!/usr/bin/env python3
"""
Unified Strategy Backtest Runner
================================
Core backtesting engine that imports strategies from the central Strategy Registry,
executes backtests through VectorBT, and performs institutional prop firm auditing.
"""

from dataclasses import dataclass
import inspect
from pathlib import Path
from typing import Any, Dict, Optional, Union
import logging
import pandas as pd
import vectorbt as vbt

from vectorflow.backtest.data import load_universe_data
from vectorflow.backtest.metrics import (
    calculate_performance_metrics,
    evaluate_prop_firm_barriers,
    PROPR_CAPITAL,
    PROPR_STATIC_FLOOR,
    PROPR_DAILY_LOSS,
    PROPR_TARGET_PROFIT,
)
from vectorflow.core.config_manager import load_strategy_config
from vectorflow.strategies import StrategyPortfolioFunction, get_strategy, list_strategies

logger = logging.getLogger("BacktestRunner")


@dataclass
class BacktestResult:
    """Structured result returned by BacktestRunner."""
    strategy_name: str
    portfolio: vbt.Portfolio
    metrics: Dict[str, float]
    prop_firm: Optional[Dict[str, Any]] = None
    parameters: Optional[Dict[str, Any]] = None

    @property
    def equity_series(self) -> pd.Series:
        series = self.portfolio.value()
        if isinstance(series, pd.DataFrame):
            return series.sum(axis=1)
        return series

    def plot(
        self,
        symbol: Optional[str] = None,
        output_path: Optional[Union[str, Path]] = None,
        settings: Optional[Any] = None,
    ) -> Any:
        """
        Generate comprehensive dark-themed Plotly figure with default connected trade lines,
        entry/exit markers, portfolio equity, and drawdown.
        """
        from vectorflow.visualization.plotters import plot_portfolio_with_trades

        fig = plot_portfolio_with_trades(
            portfolio=self.portfolio,
            strategy_name=self.strategy_name,
            symbol=symbol,
            settings=settings,
        )
        if output_path:
            path = Path(output_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            fig.write_html(str(path))
            logger.info(f"Saved interactive trade plot to {path}")
        return fig


class BacktestRunner:
    """
    Modular, reusable backtest runner for any registered VectorFlow strategy.
    """

    def __init__(
        self,
        strategy_name: str,
        config_overrides: Optional[Dict[str, Any]] = None,
        use_demo_data: bool = False,
        time_range: Optional[str] = None,
    ) -> None:
        self.strategy_name = strategy_name
        self.use_demo_data = use_demo_data
        self.time_range = time_range
        self.config = self._load_configuration(config_overrides)
        self.strategy_function = self._resolve_strategy_function(strategy_name)
        self.data: Optional[Union[pd.DataFrame, Dict[str, pd.DataFrame]]] = None

    def _load_configuration(self, overrides: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        try:
            cfg = load_strategy_config(self.strategy_name) or {}
        except FileNotFoundError:
            cfg = {}
        if overrides:
            cfg.update(overrides)
        return cfg

    def _resolve_strategy_function(self, requested_name: str) -> StrategyPortfolioFunction:
        """Resolve the execution strategy for a configuration.

        A config file name is a *configuration* identity, not necessarily a strategy name.
        Configs declare the strategy they belong to via the top-level ``strategy:`` field
        (e.g. ``config/propr_classic_1step.yaml`` declares ``prop_firm_multi_factor``).
        Honouring that field makes every configuration runnable through this canonical
        path, instead of each one needing a bespoke runner script under ``scripts/``.

        Fails closed: a declared-but-unregistered strategy is an error, never a silent
        fallback to the file name (that could execute a different strategy than declared).
        """
        declared = self.config.get("strategy")
        if isinstance(declared, str) and declared.strip():
            name = declared.strip()
            try:
                return get_strategy(name)
            except KeyError as err:
                raise KeyError(
                    f"Config '{self.strategy_name}' declares strategy '{name}', which is not "
                    f"registered. Available strategies: [{', '.join(list_strategies())}]"
                ) from err
        return get_strategy(requested_name)

    def _execution_kwargs(self, active_params: Dict[str, Any]) -> Dict[str, Any]:
        """Optional execution kwargs a configuration may request from its strategy.

        These are *execution* options -- they select how the book is simulated, not what it
        trades. They live as config keys so this canonical path can reach them. They used to be
        function arguments that no runner passed, which made the keys inert: the hourly bracket
        audit was reachable only from bespoke scripts under ``scripts/``, and the same class of
        bug left ``use_funding`` charging nothing.

        Only kwargs the target strategy actually accepts are forwarded, so a strategy that cannot
        model brackets is never handed them.
        """
        candidates: Dict[str, Any] = {}
        if bool(active_params.get("use_intraday_barriers", False)):
            candidates["use_intraday_barriers"] = True
        if bool(active_params.get("use_intraday_barriers", False)) or bool(
            active_params.get("use_downside_jump_filter", False)
        ):
            candidates["hourly_data"] = self.data
        if not candidates:
            return {}
        accepted = inspect.signature(self.strategy_function).parameters
        return {key: value for key, value in candidates.items() if key in accepted}

    def load_data(self) -> Union[pd.DataFrame, Dict[str, pd.DataFrame]]:
        """Load and cache the strategy universe data."""
        if self.data is None:
            self.data = load_universe_data(
                strategy_name=self.strategy_name,
                time_range=self.time_range,
                use_demo_data=self.use_demo_data,
                config=self.config,
            )
        return self.data

    def run(
        self,
        parameters: Optional[Dict[str, Any]] = None,
        evaluate_propr: bool = False,
    ) -> BacktestResult:
        """
        Execute strategy backtest.

        Parameters:
            parameters: Optional parameter overrides.
            evaluate_propr: If True, evaluates Prop Firm barrier constraints.

        Returns:
            BacktestResult: Structured backtest results and performance metrics.
        """
        if self.data is None:
            self.load_data()

        active_params = self.config.get("parameters", {}).copy()
        if parameters:
            active_params.update(parameters)

        portfolio = self.strategy_function(self.data, active_params, **self._execution_kwargs(active_params))
        metrics = calculate_performance_metrics(portfolio)

        prop_firm_results: Optional[Dict[str, Any]] = None
        if evaluate_propr:
            initial_cap = float(active_params.get("initial_cash", PROPR_CAPITAL))
            floor = float(active_params.get("static_floor", PROPR_STATIC_FLOOR))
            daily_limit = float(active_params.get("daily_loss_limit", PROPR_DAILY_LOSS))
            target_pct = float(active_params.get("target_profit", PROPR_TARGET_PROFIT))
            prop_firm_results = evaluate_prop_firm_barriers(
                portfolio=portfolio,
                initial_capital=initial_cap,
                static_floor=floor,
                daily_loss_limit_pct=daily_limit,
                target_profit_pct=target_pct,
            )

        return BacktestResult(
            strategy_name=self.strategy_name,
            portfolio=portfolio,
            metrics=metrics,
            prop_firm=prop_firm_results,
            parameters=active_params,
        )

    @staticmethod
    def print_summary(result: BacktestResult) -> None:
        """Print institutional summary tearsheet to stdout."""
        metrics = result.metrics
        print("\n" + "=" * 75)
        print(f" BACKTEST PERFORMANCE SUMMARY: {result.strategy_name.upper()}")
        print("=" * 75)
        print(f"  Total Return:          {metrics['total_return_pct']:>+10.2f}%")
        print(f"  Annualized Return:     {metrics['annualized_return_pct']:>+10.2f}%")
        print(f"  Sharpe Ratio:          {metrics['sharpe_ratio']:>10.3f}")
        print(f"  Sortino Ratio:         {metrics['sortino_ratio']:>10.3f}")
        print(f"  Max Drawdown:          {metrics['max_drawdown_pct']:>10.2f}%")
        print(f"  Calmar Ratio:          {metrics['calmar_ratio']:>10.3f}")
        print(f"  Win Rate:              {metrics['win_rate_pct']:>10.1f}%")
        print(f"  Profit Factor:         {metrics['profit_factor']:>10.2f}")
        print(f"  Total Trades:          {int(metrics['total_trades']):>10d}")

        if result.prop_firm is not None:
            pf = result.prop_firm
            print("-" * 75)
            print(" PROP FIRM CHALLENGE BARRIER AUDIT (Propr Classic 1-Step)")
            print("-" * 75)
            print(f"  Challenge Status:      {pf['status']}")
            print(f"  Initial Capital:       ${pf['initial_capital']:>10,.2f}")
            print(f"  Ending Equity:         ${pf['ending_equity']:>10,.2f}")
            print(f"  Peak Equity:           ${pf['peak_equity']:>10,.2f}")
            print(f"  Lowest Equity:         ${pf['lowest_equity']:>10,.2f}")
            print(f"  Static Floor ($23.5k): ${pf['static_floor']:>10,.2f} -> "
                  f"{'BREACH' if pf['floor_breached'] else 'PASS'} (Breach Ct: {pf['floor_breach_count']})")
            print(f"  Worst SOD Daily Loss:  {pf['worst_daily_drawdown_pct']:>10.2f}% -> "
                  f"{'BREACH' if pf['daily_loss_breached'] else 'PASS'} (Limit: -{pf['daily_loss_limit_pct']:.1f}%)")
            target_str = f"HIT on Day {pf['days_to_target']} ({pf['months_to_target']:.1f} mo)" if pf['target_hit'] else "NOT HIT"
            print(f"  Target +10% ($27.5k):  {target_str}")

        # Bootstrap first-passage verdict. create_portfolio computes it whenever the config
        # enables hourly barriers, but nothing displayed it: it was reported only by bespoke
        # scripts under scripts/. This keeps the probabilistic verdict against the committed
        # barrier pair (P(Ruin) must be 0 or tightly bounded) on the canonical path.
        verdict = getattr(result.portfolio, "_barrier_verdict", None)
        if isinstance(verdict, dict) and verdict:
            n_sims = verdict.get("n_simulations")
            block = verdict.get("block_length_days")
            print("-" * 75)
            print(" BOOTSTRAP FIRST-PASSAGE VERDICT (stationary block bootstrap)")
            if n_sims or block:
                basis = []
                if n_sims:
                    basis.append(f"{int(n_sims)} paths")
                if block:
                    basis.append(f"block length {float(block):.2f} d")
                print(f"  Basis: {' | '.join(basis)} (Politis & Romano 1994; Politis & White 2004)")
            print("-" * 75)
            for label, key in (
                ("P(Pass target):", "pass_probability"),
                ("P(Ruin by static floor):", "ruin_by_max_drawdown_probability"),
                ("P(Ruin by daily loss):", "ruin_by_daily_loss_probability"),
                ("Overall P(Ruin):", "ruin_probability"),
            ):
                value = verdict.get(key)
                if value is not None:
                    print(f"  {label:<30}{float(value):>9.1%}")
            timeline = verdict.get("pass_timeline_days") or {}
            for label, key in (("Median time to pass (days):", "median"),
                               ("75th pct time to pass (days):", "slowest_75_percent")):
                value = timeline.get(key)
                # 0 means "nothing passed", not "passed instantly" -- reporting it would mislead.
                if value:
                    print(f"  {label:<30}{float(value):>9.0f}")

        # The realized path is deterministic: on a single day sequence these are 0/1 flags, so it
        # is reported as a categorical outcome rather than as a probability.
        realized = getattr(result.portfolio, "_barrier_verdict_realized", None)
        if isinstance(realized, dict) and realized:
            if realized.get("pass_probability"):
                outcome = "PASSED"
            elif realized.get("ruin_probability"):
                outcome = "RUINED"
            elif realized.get("undecided_probability"):
                outcome = "UNDECIDED"
            else:
                outcome = "n/a"
            print(f"  {'Realized path first-passage:':<30}{outcome:>9}")

        # Latest target allocation: the live-facing signal a runner script used to print.
        try:
            positions = result.portfolio.asset_value(group_by=False)
        except (AttributeError, KeyError, ValueError, TypeError):
            positions = None
        if positions is not None and len(positions):
            equity = float(result.portfolio.value().iloc[-1])
            print("-" * 75)
            print(f" LATEST TARGET ALLOCATION ({positions.index[-1]:%Y-%m-%d})")
            print("-" * 75)
            for column in positions.columns:
                value = float(positions[column].iloc[-1])
                share = (value / equity * 100.0) if equity else 0.0
                print(f"  {column:<30}{share:>8.1f}%  (${value:,.2f})")
            cash = float(result.portfolio.cash().iloc[-1])
            share = (cash / equity * 100.0) if equity else 0.0
            print(f"  {'CASH':<30}{share:>8.1f}%  (${cash:,.2f})")
        print("=" * 75 + "\n")


def run_backtest(
    strategy_name: str,
    time_range: Optional[str] = None,
    evaluate_propr: bool = False,
    use_demo_data: bool = False,
    parameters: Optional[Dict[str, Any]] = None,
    plot: bool = False,
    plot_path: Optional[Union[str, Path]] = None,
    symbol: Optional[str] = None,
) -> BacktestResult:
    """Convenience top-level function to run a backtest."""
    runner = BacktestRunner(
        strategy_name=strategy_name,
        time_range=time_range,
        use_demo_data=use_demo_data,
    )
    result = runner.run(parameters=parameters, evaluate_propr=evaluate_propr)
    BacktestRunner.print_summary(result)
    if plot:
        out_file = plot_path or (Path("plots") / f"{strategy_name}_trades.html")
        result.plot(symbol=symbol, output_path=out_file)
        print(f"  Interactive Trade Plot: {out_file}")
    return result
