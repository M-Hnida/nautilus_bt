#!/usr/bin/env python3
"""
Unified Strategy Backtest Runner
================================
Core backtesting engine that imports strategies from the central Strategy Registry,
executes backtests through VectorBT, and performs institutional prop firm auditing.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import logging
import numpy as np
import pandas as pd
import vectorbt as vbt

from backtest.data import load_universe_data
from backtest.metrics import (
    calculate_performance_metrics,
    evaluate_prop_firm_barriers,
    PROPR_CAPITAL,
    PROPR_STATIC_FLOOR,
    PROPR_DAILY_LOSS,
    PROPR_TARGET_PROFIT,
)
from vectorflow.core.config_manager import load_strategy_config
from vectorflow.strategies import STRATEGY_REGISTRY, get_strategy, list_strategies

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
        self.strategy_function = get_strategy(strategy_name)
        self.data: Optional[Union[pd.DataFrame, Dict[str, pd.DataFrame]]] = None

    def _load_configuration(self, overrides: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        try:
            cfg = load_strategy_config(self.strategy_name) or {}
        except FileNotFoundError:
            cfg = {}
        if overrides:
            cfg.update(overrides)
        return cfg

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

        portfolio = self.strategy_function(self.data, active_params)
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
