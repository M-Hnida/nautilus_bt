#!/usr/bin/env python3
"""
CLI entry point for python -m backtest
"""

import argparse
from pathlib import Path
import sys
from vectorflow.backtest.runner import BacktestRunner, run_backtest
from vectorflow.strategies import list_strategies


def main():
    parser = argparse.ArgumentParser(description="VectorFlow Unified Backtest Engine")
    parser.add_argument(
        "strategy",
        nargs="?",
        default=None,
        help="Strategy name from registry (e.g. residual_fip_multi_factor)",
    )
    parser.add_argument("--strategy", dest="opt_strategy", default=None, help="Strategy name alternative")
    parser.add_argument("--propr", action="store_true", help="Evaluate Propr Classic 1-Step barrier rules")
    parser.add_argument("--range", dest="time_range", choices=["3m", "6m", "1y", "2y"], default=None, help="Backtest time range")
    parser.add_argument("--demo", action="store_true", help="Run on synthetic BTC demo data")
    parser.add_argument("--plot", action="store_true", help="Generate interactive HTML plot with connected trade lines")
    parser.add_argument("--symbol", default=None, help="Target asset symbol to display on price panel")
    parser.add_argument("--list", action="store_true", help="List all registered strategies")

    # Ablation & Sensitivity CLI Flags
    parser.add_argument("--ablate", action="store_true", help="Execute drop-one feature ablation study")
    parser.add_argument("--features", default=None, help="Comma-separated list of features to ablate (defaults to auto-detect)")
    parser.add_argument("--sweep", dest="sweep_param", default=None, help="Parameter name to run 1D sensitivity sweep on")
    parser.add_argument("--values", dest="sweep_values", default=None, help="Comma-separated values for --sweep (e.g. 0.0,0.02,0.04)")
    parser.add_argument("--importance", action="store_true", help="Run Optuna fANOVA parameter importance analysis")
    parser.add_argument("--export-report", dest="export_report", default=None, help="Output markdown path for ablation report")

    args = parser.parse_args()

    if args.list or (len(sys.argv) > 1 and sys.argv[1] == "list"):
        strategies = list_strategies()
        print("\nRegistered Strategies in Strategy Registry:")
        for s in strategies:
            print(f"  - {s}")
        print("")
        return

    strategy_name = args.strategy or args.opt_strategy
    if not strategy_name:
        parser.print_help()
        print("\nRegistered strategies: " + ", ".join(list_strategies()))
        sys.exit(1)

    # 1. Ablation Mode
    if args.ablate:
        from vectorflow.backtest.ablation import AblationEngine

        runner = BacktestRunner(strategy_name, use_demo_data=args.demo, time_range=args.time_range)
        engine = AblationEngine(strategy_name, runner=runner, evaluate_propr=True)
        target_features = [f.strip() for f in args.features.split(",")] if args.features else None

        print(f"\n[AblationEngine] Running Drop-One Ablation Study for '{strategy_name}'...\n")
        report = engine.run_drop_one(features=target_features)
        report.print_table()

        if args.export_report:
            out_path = Path(args.export_report)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(report.to_markdown(), encoding="utf-8")
            print(f"\nSaved ablation report to: {out_path}")
        return

    # 2. Parameter Sensitivity Sweep Mode
    if args.sweep_param:
        from vectorflow.backtest.ablation import AblationEngine

        if not args.sweep_values:
            print("Error: --values required when using --sweep (e.g. --values 0.00,0.02,0.04)")
            sys.exit(1)

        raw_vals = [v.strip() for v in args.sweep_values.split(",")]
        # Auto-cast floats/ints/bools
        parsed_vals = []
        for v in raw_vals:
            if v.lower() in ("true", "false"):
                parsed_vals.append(v.lower() == "true")
            else:
                try:
                    parsed_vals.append(float(v) if "." in v else int(v))
                except ValueError:
                    parsed_vals.append(v)

        runner = BacktestRunner(strategy_name, use_demo_data=args.demo, time_range=args.time_range)
        engine = AblationEngine(strategy_name, runner=runner, evaluate_propr=True)

        print(f"\n[AblationEngine] Running Sensitivity Sweep for '{args.sweep_param}' on '{strategy_name}'...\n")
        sens_report = engine.run_sensitivity_sweep(args.sweep_param, parsed_vals)
        sens_report.print_table()

        if args.export_report:
            out_path = Path(args.export_report)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(sens_report.to_markdown(), encoding="utf-8")
            print(f"\nSaved sensitivity report to: {out_path}")
        return

    # 3. Optuna Parameter Importance Mode
    if args.importance:
        from vectorflow.backtest.ablation import AblationEngine

        runner = BacktestRunner(strategy_name, use_demo_data=args.demo, time_range=args.time_range)
        engine = AblationEngine(strategy_name, runner=runner, evaluate_propr=True)

        print(f"\n[AblationEngine] Running Optuna fANOVA Parameter Importance for '{strategy_name}'...\n")
        importances = engine.run_importance_study()
        print("Optuna fANOVA Feature Importance Scores:")
        for param, score in importances.items():
            bar = "#" * int(score * 40)
            print(f"  {param:30s} | {score:6.3f} {bar}")
        return

    # Standard Backtest Run
    run_backtest(
        strategy_name=strategy_name,
        time_range=args.time_range,
        evaluate_propr=args.propr,
        use_demo_data=args.demo,
        plot=args.plot,
        symbol=args.symbol,
    )


if __name__ == "__main__":
    main()
