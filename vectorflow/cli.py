#!/usr/bin/env python3
"""
VectorFlow CLI & Strategy Engine
================================
Main entry point and orchestration engine for the VectorFlow trading system.
Encapsulates data loading, backtesting, optimization, and validation pipelines.
"""

import argparse
from datetime import timedelta
import logging
import os
import sys
from types import SimpleNamespace
from typing import Any, Dict, List, Optional
import warnings
import pandas as pd
import vectorbt as vbt

from vectorflow.core.binance_client import (
    build_hourly_frame,
    make_synthetic_data,
)
from vectorflow.core.config_manager import load_strategy_config
from vectorflow.core.data_loader import load_ohlc_csv, symbol_from_path
from vectorflow.core.paths import CONFIG_DIRECTORY, DATA_DIRECTORY, get_data_path
from vectorflow.core.portfolio_builder import (
    create_portfolio,
    get_available_strategies,
    get_optimization_grid,
    get_strategy_info,
)
from vectorflow.scaffold import scaffold_new_strategy
from vectorflow.optimization.grid_search import run_optimization
from vectorflow.optimization.param_monte_carlo import run_monte_carlo_analysis
from vectorflow.utils.config_validator import quick_validate
from vectorflow.validation.path_randomization import run_path_randomization_mc
from vectorflow.validation.walk_forward import run_walkforward_analysis
from vectorflow.visualization.plotters import plot_comprehensive_analysis

warnings.filterwarnings("ignore")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("VectorFlow")

TIME_RANGE_DAYS = {
    "3m": 90,
    "6m": 180,
    "1y": 365,
    "2y": 730,
}


class StrategyEngine:
    """Core engine responsible for data loading, backtesting, and validation."""

    def __init__(self, strategy_name: str, use_demo_data: bool = False, seed: Optional[int] = None):
        self.strategy_name = strategy_name
        self.use_demo_data = use_demo_data
        self.seed = seed
        self.config = self._load_config()
        self.primary_data = None

    def _load_config(self) -> Dict[str, Any]:
        try:
            raw_config = load_strategy_config(self.strategy_name) or {}
        except FileNotFoundError:
            logger.warning(
                f"No config file for '{self.strategy_name}'; running with built-in strategy "
                f"defaults. Add config/{self.strategy_name}.yaml to set parameters and data."
            )
            raw_config = {}

        config = raw_config.copy()
        config["name"] = self.strategy_name

        if not quick_validate(self.strategy_name, config, auto_fix=False):
            logger.warning(f"Configuration for '{self.strategy_name}' has potential validation warnings.")

        return config

    def load_data(self, time_range: Optional[str] = None):
        """Load required dataset, supporting synthetic demo data, CSV files, and Binance futures."""
        logger.info(f"Loading data for {self.strategy_name} ({time_range or 'Full History'})...")

        if self.use_demo_data:
            logger.info("Using synthetic BTC perpetual data (demo mode)...")
            px, funding = make_synthetic_data()
            self.primary_data = build_hourly_frame(px, funding)
            return

        # Standard CSV discovery from config
        csv_paths = self.config.get("csv_path", [])
        if not csv_paths:
            csv_paths = self.config.get("parameters", {}).get("csv_path", [])
        if not csv_paths and "data" in self.config and "path" in self.config["data"]:
            csv_paths = [self.config["data"]["path"]]

        if isinstance(csv_paths, str):
            csv_paths = [csv_paths]

        if not csv_paths:
            if DATA_DIRECTORY.exists():
                csv_paths = [str(f) for f in DATA_DIRECTORY.glob("*.csv")]

        if not csv_paths:
            raise ValueError(f"No CSV data files configured or found for {self.strategy_name}.")

        # Load every configured CSV. A single file yields one OHLC DataFrame;
        # multiple files yield a {symbol: DataFrame} panel so cross-sectional
        # strategies actually see the full universe instead of one arbitrary file.
        loaded_frames: Dict[str, pd.DataFrame] = {}
        for csv_path in csv_paths:
            target_csv = get_data_path(csv_path)
            frame = load_ohlc_csv(target_csv)

            # Apply time_range anchored to each frame's latest available timestamp
            if time_range and time_range in TIME_RANGE_DAYS:
                days = TIME_RANGE_DAYS[time_range]
                end_timestamp = frame.index.max()
                start_timestamp = end_timestamp - timedelta(days=days)
                frame = frame[frame.index >= start_timestamp]

            loaded_frames[symbol_from_path(target_csv)] = frame

        if len(loaded_frames) == 1:
            self.primary_data = next(iter(loaded_frames.values()))
            logger.info(f"[OK] Loaded {len(self.primary_data)} bars from {csv_paths[0]}")
        else:
            self.primary_data = loaded_frames
            bar_counts = ", ".join(f"{symbol}={len(frame)}" for symbol, frame in loaded_frames.items())
            logger.info(f"[OK] Loaded multi-asset panel ({len(loaded_frames)} symbols): {bar_counts}")

    def run_backtest(self, parameters: Dict[str, Any]) -> vbt.Portfolio:
        """Run backtest with given parameters."""
        portfolio = create_portfolio(self.strategy_name, self.primary_data, parameters)
        return portfolio

    def run_optimization(self) -> Dict[str, Any]:
        """Run parameter optimization."""
        logger.info("[OPT] Running Parameter Optimization...")
        grid = get_optimization_grid(self.strategy_name)
        if not grid:
            logger.warning("No optimization grid found. Skipping.")
            return {}

        objective = self.config.get("optimization_objective", "Sharpe Ratio")
        return run_optimization(self.strategy_name, self.primary_data, grid, objective=objective)

    def run_monte_carlo(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        """Run Monte Carlo parameter sensitivity analysis."""
        logger.info("[MC] Running Parameter Monte Carlo Analysis...")
        return run_monte_carlo_analysis(self.primary_data, self.strategy_name, parameters, seed=self.seed)

    def run_path_monte_carlo(self, portfolio: vbt.Portfolio) -> Dict[str, Any]:
        """Run Path Randomization Monte Carlo analysis."""
        logger.info("[MC] Running Path Monte Carlo Analysis...")
        return run_path_randomization_mc(portfolio, seed=self.seed)

    def run_walk_forward(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        """Run Walk-Forward analysis."""
        logger.info("[WF] Running Walk-Forward Analysis...")
        context = SimpleNamespace(
            name=self.strategy_name,
            parameters=parameters,
            get_required_timeframes=lambda: ["1h"],
        )
        return run_walkforward_analysis(context, self.primary_data)

    def run_pipeline(self, mode: str = "fast") -> Dict[str, Any]:
        """Execute backtesting, optimization, and validation pipeline."""
        results = {"success": False, "config": self.config, "results": {}}

        try:
            default_parameters = self.config.get("parameters", {})
            default_portfolio = self.run_backtest(default_parameters)
            results["results"]["default_portfolio"] = default_portfolio

            if mode == "fast":
                self._generate_plots(results["results"], mode)
                results["success"] = True
                return results

            optimized_parameters = default_parameters.copy()
            if mode in ["full", "param_monte_carlo", "walkforward"]:
                opt_results = self.run_optimization()
                if opt_results.get("best_params"):
                    optimized_parameters.update(opt_results["best_params"])
                results["results"]["optimization"] = opt_results

            optimized_portfolio = self.run_backtest(optimized_parameters)
            results["results"]["optimized_portfolio"] = optimized_portfolio

            if mode in ["full", "param_monte_carlo"]:
                results["results"]["param_monte_carlo"] = self.run_monte_carlo(optimized_parameters)

            if mode in ["full", "path_monte_carlo"]:
                results["results"]["path_monte_carlo"] = self.run_path_monte_carlo(optimized_portfolio)

            if "path_monte_carlo" in results["results"]:
                results["results"]["monte_carlo"] = results["results"]["path_monte_carlo"]
            elif "param_monte_carlo" in results["results"]:
                results["results"]["monte_carlo"] = results["results"]["param_monte_carlo"]

            if mode in ["full", "walkforward"]:
                results["results"]["walkforward"] = self.run_walk_forward(optimized_parameters)

            self._generate_plots(results["results"], mode)
            results["success"] = True
            return results

        except Exception as error:
            logger.exception("Pipeline execution failed")
            results["error"] = str(error)
            return results

    def _generate_plots(self, results_dict: Dict[str, Any], mode: str):
        """Generate visualizations for portfolio."""
        default_portfolio = results_dict.get("default_portfolio")
        optimized_portfolio = results_dict.get("optimized_portfolio")
        portfolio = optimized_portfolio or default_portfolio
        if portfolio:
            # Pass the pre-optimization portfolio too (only when optimization ran
            # and produced a distinct result) so the default-vs-optimized
            # comparison chart renders.
            comparison = (
                {self.strategy_name: default_portfolio}
                if optimized_portfolio is not None and default_portfolio is not None
                else None
            )
            try:
                plot_comprehensive_analysis(
                    {self.strategy_name: portfolio},
                    self.strategy_name,
                    mc_results=results_dict.get("monte_carlo"),
                    wf_results=results_dict.get("walkforward"),
                    default_portfolios=comparison,
                )
            except Exception as plot_err:
                logger.warning(f"Could not render plots: {plot_err}")


class CLI:
    """User-facing command line interface."""

    @staticmethod
    def get_user_choice(options: List[str], prompt: str) -> int:
        while True:
            try:
                choice = input(f"{prompt} (1-{len(options)}): ").strip()
                if not choice:
                    return 0
                index = int(choice) - 1
                if 0 <= index < len(options):
                    return index
                print(f"[ERR] Invalid choice. Enter 1-{len(options)}")
            except ValueError:
                print("Invalid input. Please enter a valid number.")

    @staticmethod
    def interactive_mode():
        print("\n>> VectorFlow Strategy Runner")
        print("=============================")

        strategies = get_available_strategies()
        if not strategies:
            print("[ERR] No strategies registered.")
            return

        print("\nAvailable Strategies:")
        for idx, strategy in enumerate(strategies, 1):
            print(f"{idx}. {strategy}")

        strategy_idx = CLI.get_user_choice(strategies, "Select Strategy")
        strategy_name = strategies[strategy_idx]

        ranges = ["3m", "6m", "1y", "2y", "Full History"]
        print("\nTime Range:")
        for idx, r in enumerate(ranges, 1):
            print(f"{idx}. {r}")
        range_idx = CLI.get_user_choice(ranges, "Select Range (Default: 2y)")
        selected_range = ranges[range_idx] if range_idx < 4 else None

        modes = [
            ("Quick Analysis (Backtest Only)", "fast"),
            ("Full Analysis (Opt + Param MC + WF)", "full"),
            ("Parameter Monte Carlo", "param_monte_carlo"),
            ("Path Randomization Monte Carlo", "path_monte_carlo"),
            ("Walk-Forward", "walkforward"),
        ]
        print("\nAnalysis Mode:")
        for idx, (label, _) in enumerate(modes, 1):
            print(f"{idx}. {label}")

        mode_idx = CLI.get_user_choice(modes, "Select Mode (Default: Quick)")
        selected_mode = modes[mode_idx][1]

        CLI.run(strategy_name, selected_range, selected_mode)

    @staticmethod
    def run(strategy_name: str, time_range: Optional[str], mode: str, use_demo_data: bool = False, seed: Optional[int] = None):
        print(f"\n>> Starting {mode.upper()} analysis for '{strategy_name}'...")
        engine = StrategyEngine(strategy_name, use_demo_data=use_demo_data, seed=seed)

        try:
            engine.load_data(time_range=time_range)
            results = engine.run_pipeline(mode=mode)

            if results["success"]:
                CLI.print_summary(results["results"])
                print("\n[OK] Analysis Completed Successfully!")
            else:
                print(f"\n[ERR] Analysis Failed: {results.get('error')}")
        except KeyboardInterrupt:
            print("\n[!] Interrupted by user.")
        except Exception as err:
            logger.exception("Execution error")
            print(f"\n[ERR] Execution Error: {err}")

    @staticmethod
    def print_summary(results: Dict[str, Any]):
        print("\n" + "=" * 60)
        print("PERFORMANCE SUMMARY")
        print("=" * 60)

        portfolio = results.get("optimized_portfolio") or results.get("default_portfolio")
        if not portfolio:
            print("No portfolio results to display.")
            return

        def to_scalar(val: Any) -> float:
            if hasattr(val, "values"):
                arr = val.values
                return float(arr[0]) if len(arr) == 1 else float(np.nanmean(arr))
            return float(val)

        strategy_return = to_scalar(portfolio.total_return()) * 100.0
        sharpe_ratio = to_scalar(portfolio.sharpe_ratio())
        max_drawdown = to_scalar(portfolio.max_drawdown()) * 100.0

        print(f"Total Return: {strategy_return:.2f}%")
        print(f"Sharpe Ratio: {sharpe_ratio:.3f}")
        print(f"Max Drawdown: {abs(max_drawdown):.2f}%")

        trades_count = len(portfolio.trades.records)
        if trades_count > 0:
            win_rate = to_scalar(portfolio.trades.win_rate()) * 100.0
            print(f"Win Rate:     {win_rate:.1f}%")
            print(f"Total Trades: {trades_count}")
        else:
            print("Total Trades: 0")

        # Holding benchmark
        try:
            holding_portfolio = vbt.Portfolio.from_holding(
                close=portfolio.close,
                init_cash=portfolio.init_cash,
                fees=0.0,
                freq=portfolio.wrapper.freq,
            )
            holding_return = to_scalar(holding_portfolio.total_return()) * 100.0
            excess_return = strategy_return - holding_return
            benchmark_label = "[OUTPERFORM]" if strategy_return > holding_return else "[UNDERPERFORM]"
            print("-" * 60)
            print(f"Buy & Hold:   {holding_return:.2f}%")
            print(f"Alpha:        {excess_return:+.2f}% {benchmark_label}")
        except Exception:
            pass

        path_mc = results.get("path_monte_carlo")
        if path_mc and "statistics" in path_mc:
            stats_mc = path_mc["statistics"]
            p_val = stats_mc.get("p_value_return", 1.0)
            significance = "Statistically Significant (p < 0.05)" if p_val < 0.05 else "Not Statistically Significant (p >= 0.05)"
            print("-" * 60)
            print(f"Path Monte Carlo Null Hypothesis Edge Test:")
            print(f"  P-value: {p_val:.4f} ({significance})")
            print(f"  5th-95th Return Range: [{stats_mc.get('percentile_return_5', 0):.1f}%, {stats_mc.get('percentile_return_95', 0):.1f}%]")
            print(f"  95% Worst-Case Drawdown: {stats_mc.get('percentile_max_dd_95', 0):.1f}%")

        print("=" * 60)

    @staticmethod
    def list_strategies():
        print("\n" + "=" * 75)
        print("VECTORFLOW REGISTERED STRATEGIES")
        print("=" * 75)
        info = get_strategy_info()
        if not info:
            print("No strategies registered.")
            return

        print(f"{'Strategy Name':<28} | {'Parameters':<12} | {'Opt Grid':<12} | {'Config File':<12}")
        print("-" * 75)
        for name, details in info.items():
            cfg_exists = (CONFIG_DIRECTORY / f"{name}.yaml").exists()
            cfg_status = "[YES]" if cfg_exists else "[MODULE ONLY]"
            n_params = len(details.get("default_parameters", {}))
            opt_status = f"{details.get('number_of_parameters', 0)} keys" if details.get("has_optimization_grid") else "[NONE]"
            print(f"{name:<28} | {n_params:<12} | {opt_status:<12} | {cfg_status:<12}")
        print("=" * 75)
        print("\nCreate a new strategy with: python -m vectorflow.cli new-strategy <name>\n")


def main():
    # Dispatch custom subcommands
    if len(sys.argv) > 1 and sys.argv[1] in ("new", "new-strategy"):
        if len(sys.argv) < 3:
            print("[ERR] Missing strategy name.")
            print("Usage: python -m vectorflow.cli new-strategy <strategy_name> [--force]")
            sys.exit(1)
        strategy_name = sys.argv[2]
        force = "--force" in sys.argv
        try:
            res = scaffold_new_strategy(strategy_name, force=force)
            print("\n" + "=" * 70)
            print(f"[SUCCESS] Created and Registered Strategy: '{strategy_name}'")
            print("=" * 70)
            print(f"  [STRATEGY]  {res['strategy_file']}")
            print(f"  [CONFIG]    {res['config_file']}")
            print(f"  [REGISTRY]  {res['init_file']}")
            print("-" * 70)
            print("Next steps:")
            print(f"  1. Run backtest:  python -m vectorflow.cli {strategy_name} --demo")
            print(f"  2. Run validation: python -m vectorflow.validation {strategy_name} --demo")
            print("=" * 70 + "\n")
            return
        except Exception as err:
            print(f"\n[ERR] Strategy scaffolding failed: {err}\n")
            sys.exit(1)

    if len(sys.argv) > 1 and sys.argv[1] == "list":
        CLI.list_strategies()
        return

    if len(sys.argv) > 1 and sys.argv[1] == "backtest":
        from backtest.runner import run_backtest
        bt_parser = argparse.ArgumentParser(prog="python -m vectorflow.cli backtest", description="Run strategy backtest via BacktestRunner")
        bt_parser.add_argument("strategy", help="Strategy name from registry")
        bt_parser.add_argument("--propr", action="store_true", help="Evaluate Propr Classic 1-Step barrier rules")
        bt_parser.add_argument("--range", dest="time_range", choices=["3m", "6m", "1y", "2y"], default=None)
        bt_parser.add_argument("--demo", action="store_true", help="Run on synthetic data")
        bt_args = bt_parser.parse_args(sys.argv[2:])
        run_backtest(
            strategy_name=bt_args.strategy,
            time_range=bt_args.time_range,
            evaluate_propr=bt_args.propr,
            use_demo_data=bt_args.demo,
        )
        return

    parser = argparse.ArgumentParser(description="VectorFlow Strategy Execution Engine")
    parser.add_argument("strategy", nargs="?", help="Strategy name to run")
    parser.add_argument("--mode", choices=["fast", "full", "param_monte_carlo", "path_monte_carlo", "walkforward"], default="fast")
    parser.add_argument("--full", action="store_true", help="Run full analysis pipeline")
    parser.add_argument("--param-monte-carlo", action="store_true", help="Run parameter Monte Carlo")
    parser.add_argument("--path-monte-carlo", action="store_true", help="Run path randomization Monte Carlo")
    parser.add_argument("--walkforward", action="store_true", help="Run walk-forward analysis")
    parser.add_argument("--propr", action="store_true", help="Evaluate Propr Classic 1-Step barrier rules")
    parser.add_argument("--range", dest="time_range", choices=["3m", "6m", "1y", "2y"], default=None)
    parser.add_argument("--demo", action="store_true", help="Run on synthetic data (offline demo mode)")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducible Monte Carlo runs")

    args = parser.parse_args()

    if not args.strategy:
        CLI.interactive_mode()
        return

    if args.propr:
        from backtest.runner import run_backtest
        run_backtest(
            strategy_name=args.strategy,
            time_range=args.time_range,
            evaluate_propr=True,
            use_demo_data=args.demo,
        )
        return

    mode = args.mode
    if args.full:
        mode = "full"
    elif args.param_monte_carlo:
        mode = "param_monte_carlo"
    elif args.path_monte_carlo:
        mode = "path_monte_carlo"
    elif args.walkforward:
        mode = "walkforward"

    CLI.run(args.strategy, args.time_range, mode, use_demo_data=args.demo, seed=args.seed)


if __name__ == "__main__":
    main()
