#!/usr/bin/env python3
"""
VectorFlow Universal Quantitative Validation Module
===================================================
Agnostic, institutional validation CLI supporting any strategy, timeframe, or asset universe.
Performs:
1. Chronological Out-of-Sample (OOS) degradation validation.
2. Stationary block-bootstrap Monte Carlo (Politis & Romano 1994, Politis & White 2004).
3. Permutation null test for genuine empirical edge.
4. Exogenous market shock & friction stress testing.
5. Optional: Target profit / drawdown barrier simulation (e.g. for prop firm or custom risk mandates).
"""

from __future__ import annotations
import argparse
import sys
from typing import Dict, List, Optional
import pandas as pd

from vectorflow.core.binance_client import build_hourly_frame, make_synthetic_data
from vectorflow.core.config_manager import load_strategy_config
from vectorflow.core.paths import get_data_path
from vectorflow.core.portfolio_builder import (
    create_portfolio,
    get_available_strategies,
    get_default_parameters,
)

from vectorflow.validation.quant_validator import (
    DEFAULT_MONTE_CARLO_RUNS,
    DEFAULT_OUT_OF_SAMPLE_RATIO,
    PROP_STATIC_BARRIER_DEFAULT,
    PROP_TARGET_DEFAULT,
    run_bootstrap_monte_carlo,
    run_out_of_sample_validation,
    run_prop_barrier_monte_carlo,
    run_stress_test_analysis,
)


def load_strategy_universe(
    strategy_name: str,
    custom_symbols: Optional[List[str]] = None,
    use_demo: bool = False,
) -> Dict[str, pd.DataFrame]:
    """
    Dynamically resolve and load the universe datasets for a strategy.
    Prioritizes demo data if requested, then files listed in strategy config YAML,
    falling back to custom symbols or data directory.
    """
    if use_demo:
        px, funding = make_synthetic_data()
        return {"BTCUSDT": build_hourly_frame(px, funding)}

    data_dict: Dict[str, pd.DataFrame] = {}

    # Check strategy config for explicitly defined files
    csv_paths: List[str] = []
    try:
        cfg = load_strategy_config(strategy_name)
        if "csv_path" in cfg:
            raw_paths = cfg["csv_path"]
            csv_paths = raw_paths if isinstance(raw_paths, list) else [raw_paths]
    except FileNotFoundError:
        pass

    if csv_paths:
        for p in csv_paths:
            resolved = get_data_path(p)
            if not resolved.is_file():
                continue
            sym = resolved.stem.split("_")[0]
            df = pd.read_csv(resolved, index_col=0, parse_dates=True)
            if not isinstance(df.index, pd.DatetimeIndex):
                df.index = pd.to_datetime(df.index, utc=True)
            elif df.index.tz is None:
                df.index = df.index.tz_localize("UTC")
            data_dict[sym] = df
        if data_dict:
            return data_dict

    # Fallback: custom symbols or scan available files in data directory
    symbols = custom_symbols or [
        "BTCUSDT", "ETHUSDT", "SOLUSDT", "DOGEUSDT", "AVAXUSDT",
        "NEARUSDT", "LINKUSDT", "BNBUSDT", "ADAUSDT", "APTUSDT"
    ]

    for sym in symbols:
        # Check standard futures with funding, then plain CSV
        candidate = get_data_path(f"{sym}_1h_futures_with_funding.csv")
        if not candidate.is_file():
            candidate = get_data_path(f"{sym}_1h.csv")
        if not candidate.is_file():
            continue

        df = pd.read_csv(candidate, index_col=0, parse_dates=True)
        if not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index, utc=True)
        elif df.index.tz is None:
            df.index = df.index.tz_localize("UTC")
        data_dict[sym] = df

    return data_dict


def main():
    available_strats = get_available_strategies()
    parser = argparse.ArgumentParser(
        description="VectorFlow Universal Quantitative Validation Engine",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "strategy_pos",
        nargs="?",
        default=None,
        help="Strategy identifier to validate (positional)",
    )
    parser.add_argument(
        "--strategy",
        type=str,
        default=None,
        help=f"Strategy identifier to validate. Available registered: {available_strats}",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run on synthetic perpetual data (offline demo mode)",
    )
    parser.add_argument(
        "--simulations",
        type=int,
        default=DEFAULT_MONTE_CARLO_RUNS,
        help="Number of block-bootstrap Monte Carlo simulations",
    )
    parser.add_argument(
        "--oos-ratio",
        type=float,
        default=DEFAULT_OUT_OF_SAMPLE_RATIO,
        help="Proportion of data reserved for out-of-sample testing",
    )
    parser.add_argument(
        "--symbols",
        type=str,
        nargs="+",
        default=None,
        help="Optional explicit list of symbols (e.g. BTCUSDT ETHUSDT)",
    )
    parser.add_argument(
        "--eval-barrier",
        action="store_true",
        help="Optionally evaluate absorbing barrier dynamics (profit target vs drawdown floor)",
    )
    parser.add_argument(
        "--target-profit",
        type=float,
        default=PROP_TARGET_DEFAULT,
        help="Target profit percentage for barrier evaluation (e.g. 0.10 for +10%%)",
    )
    parser.add_argument(
        "--static-barrier",
        type=float,
        default=PROP_STATIC_BARRIER_DEFAULT,
        help="Static drawdown barrier threshold (e.g. 0.06 for -6%%)",
    )
    parser.add_argument(
        "--trailing-barrier",
        type=float,
        default=None,
        help="Trailing drawdown barrier threshold (e.g. 0.10 for -10%% trailing)",
    )

    args = parser.parse_args()

    # Determine strategy name
    strategy_name = args.strategy_pos or args.strategy or "adaptive_trend_reversion"

    print("=" * 80)
    print(f"       VECTORFLOW INSTITUTIONAL VALIDATION ENGINE: {strategy_name.upper()}       ")
    print("=" * 80)

    # 1. Load Data
    data_dict = load_strategy_universe(
        strategy_name,
        custom_symbols=args.symbols,
        use_demo=args.demo,
    )
    if not data_dict:
        print(f"[ERROR] No datasets found for strategy '{strategy_name}'.")
        sys.exit(1)

    print(f"[DATA] Loaded {len(data_dict)} assets: {list(data_dict.keys())}\n")

    # 2. Resolve Parameters dynamically from strategy config
    strategy_params = get_default_parameters(strategy_name)

    def strategy_factory(data_input, params_input):
        return create_portfolio(strategy_name, data_input, params_input)

    # 3. Out-of-Sample Validation
    print("1. CHRONOLOGICAL OUT-OF-SAMPLE (OOS) VALIDATION...")
    oos_results = run_out_of_sample_validation(
        portfolio_factory=strategy_factory,
        data=data_dict,
        parameters=strategy_params,
        out_of_sample_ratio=args.oos_ratio,
    )

    is_m = oos_results["in_sample"]
    oos_m = oos_results["out_of_sample"]
    print(f"   - In-Sample Sharpe:     {is_m['sharpe_ratio']:.2f} (CAGR: {is_m['annualized_cagr']*100:.1f}%, MaxDD: {is_m['max_drawdown']*100:.1f}%)")
    print(f"   - Out-of-Sample Sharpe: {oos_m['sharpe_ratio']:.2f} (CAGR: {oos_m['annualized_cagr']*100:.1f}%, MaxDD: {oos_m['max_drawdown']*100:.1f}%)")
    print(f"   - Stability Ratio:      {oos_results['stability_ratio']:.2f}")
    print(f"   - OOS Validation:       {'[PASS]' if oos_results['passed_validation'] else '[FAIL]'}\n")

    # 4. Stationary Block-Bootstrap Monte Carlo
    print(f"2. STATIONARY BLOCK-BOOTSTRAP MONTE CARLO ({args.simulations} RUNS)...")
    full_portfolio = strategy_factory(data_dict, strategy_params)
    port_val = full_portfolio.value()
    if isinstance(port_val, pd.DataFrame):
        port_val = port_val.sum(axis=1)
    daily_returns = port_val.resample("1D").last().pct_change().dropna()
    try:
        records = full_portfolio.orders.records_readable
        traded_notional = float((records["Size"].abs() * records["Price"]).sum())
        annual_turnover = traded_notional / max(float(port_val.mean()), 1e-12)
        annual_turnover /= max(len(port_val) / 365.25, 1e-12)
    except (AttributeError, KeyError, TypeError, ValueError):
        annual_turnover = None

    mc_results = run_bootstrap_monte_carlo(daily_returns, n_simulations=args.simulations, seed=42)
    s_dist = mc_results["sharpe_distribution"]
    d_dist = mc_results["drawdown_distribution"]
    c_dist = mc_results["cagr_distribution"]

    print("   - Resampling Method:    Stationary Block Bootstrap (Politis & Romano, 1994)")
    print(f"   - Optimal Block Length: {mc_results['mean_block_length_days']:.2f} days (Politis & White, 2004)")
    print(f"   - Median Sharpe Ratio:  {s_dist['median']:.2f} (90% CI: [{s_dist['percentile_5']:.2f}, {s_dist['percentile_95']:.2f}])")
    print(f"   - Median CAGR:          {c_dist['median']*100:.1f}% (90% CI: [{c_dist['percentile_5']*100:.1f}%, {c_dist['percentile_95']*100:.1f}%])")
    print(f"   - 95% Worst-Case MaxDD: {d_dist['var_95_max_dd']*100:.1f}%")
    print(f"   - Permutation p-value:  {mc_results['empirical_p_value']:.4f} ({'[PASS] Genuine Edge' if mc_results['is_statistically_significant'] else '[FAIL]'}) \n")

    # 5. Stress Testing
    print("3. EXOGENOUS SHOCK & FRICTION STRESS TESTING...")
    stress_results = run_stress_test_analysis(
        daily_returns,
        market_dump_shock=-0.15,
        fee_shock_multiplier=2.0,
        annual_turnover=annual_turnover,
    )
    flash = stress_results["flash_crash_stress"]
    fric = stress_results["friction_shock"]
    print(f"   - Flash Crash Shock (-15% Day Dump): MaxDD {flash['max_drawdown_after_shock']*100:.1f}% (peak-to-trough, midpoint placement)")
    print(f"   - Barrier Distance:                  {flash['barrier_distance']*100:.1f}% [{flash['barrier_measure']}, worst-case shock day] -> Survived: {flash['survived_prop_barrier']}")
    print(f"   - Friction Shock (2x Taker Fees):    Remains Net Profitable: {fric['remains_profitable']} (CAGR: {fric['shocked_cagr']*100:.1f}%, Sharpe: {fric['shocked_sharpe']:.2f})\n")

    # 6. Optional Barrier Evaluation (e.g. for prop firm challenges or custom capital preservation floors)
    if args.eval_barrier:
        is_static = args.trailing_barrier is None
        barrier_pct = args.static_barrier if is_static else args.trailing_barrier
        model_name = "Static Drawdown Floor" if is_static else "Trailing Drawdown Floor"

        print(f"4. ABSORBING BARRIER EVALUATION ({model_name.upper()})...")
        barrier_res = run_prop_barrier_monte_carlo(
            daily_returns=daily_returns,
            target_profit_pct=args.target_profit,
            barrier_drawdown_pct=barrier_pct,
            is_static_drawdown=is_static,
            n_simulations=args.simulations,
            seed=42,
        )
        timeline = barrier_res["pass_timeline_days"]
        print(f"   - Target: +{args.target_profit*100:.0f}% | Barrier: -{barrier_pct*100:.0f}% ({model_name})")
        print(f"   - Probability of Passing P(Pass): {barrier_res['pass_probability']*100:.1f}%")
        print(f"   - Probability of Ruin P(Ruin):    {barrier_res['ruin_probability']*100:.1f}%")
        print(f"   - Median Time to Pass:            {timeline['median']:.0f} days ({timeline['median']/30.4:.1f} months)")
        print(f"   - Fastest 25% Time to Pass:       {timeline['fastest_25_percent']:.0f} days ({timeline['fastest_25_percent']/30.4:.1f} months)\n")

    print("=" * 80)
    print("                         VALIDATION COMPLETE                                  ")
    print("=" * 80)


if __name__ == "__main__":
    main()
