#!/usr/bin/env python3
"""
Prop Firm Quantitative Strategy Execution & Compliance Engine
============================================================
Executes the empirically validated Daily Multi-Factor Alpha (DMFD) with:
1. Dynamic Bayesian Shrunk IC
2. Meta-Confidence Signal Gate (Dub0x3A)
3. Alpha-Weighted Risk Parity across 10 liquid perpetuals
4. Prop-Firm Conservative Gross Exposure Scaling
5. Causal t+1 execution lag (signals computed on bar t fill at bar t+1)
6. Rule-set verification (Max DD, Daily Loss, Consistency where applicable)

Two rule sets are supported:
* ``hyrotrader`` (default): 10% Max DD, 5% daily loss, 40% consistency,
  8% target, $50k account -- the original calibration target.
* ``propr``: Propr Classic 1-Step -- 6% static Max DD, 3% daily loss, NO
  consistency rule, +10% target, $25k account (propr.xyz/rules v1.0.5).

Note: stop-loss / trailing take-profit brackets are not modeled on daily bars;
intraday bracket behavior is simulated by vectorflow.validation.intraday_brackets,
and the full Propr barrier calibration (both equity limits on the hourly path,
block-bootstrap P(pass)/P(ruin) frontier) lives in
scripts/run_propr_calibration.py. The daily-bar report below CANNOT see
intraday equity touches, so its daily-loss check is a close-to-close proxy.

The rebalance tolerance is now read from the config (the calibrated intraday
pipeline uses the config value); the previous hard-coded 3% band diverged from
config/prop_firm_multi_factor.yaml's 5%.
"""

import argparse
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd
import vectorbt as vbt

from vectorflow.core.config_manager import load_strategy_config
from vectorflow.core.data_loader import load_universe as _load_universe
from vectorflow.strategies.daily_multi_factor import (
    DEFAULT_EXECUTION_LAG_BARS,
    extract_resampled_series,
    compute_composite_scores,
    compute_target_allocations,
    apply_tolerance_band,
)
from vectorflow.strategies.prop_firm_multi_factor import evaluate_prop_firm_compliance

# =====================================================================
# Top-Level Constants & Prop Firm Risk Parameters
# =====================================================================
DEFAULT_SYMBOLS: List[str] = [
    "BTCUSDT",
    "ETHUSDT",
    "SOLUSDT",
    "DOGEUSDT",
    "AVAXUSDT",
    "NEARUSDT",
    "LINKUSDT",
    "BNBUSDT",
    "ADAUSDT",
    "APTUSDT",
]

# Prop firm rule sets actually traded (fees and limits from each firm's rulebook)
RULESETS: Dict[str, Dict[str, Any]] = {
    "hyrotrader": {
        "label": "HYROTRADER",
        "capital": 50000.0,          # $50,000 sweet-spot account
        "fee": 379.0,                # $379 one-time fee, refundable on first payout
        "fee_refundable": True,
        "max_drawdown_limit": 0.10,  # 10.0% Max Total Drawdown limit
        "daily_loss_limit": 0.05,    # 5.0% Max Daily Loss limit
        "consistency_limit": 0.40,   # 40% consistency rule
        "target_phase_1": 0.08,      # 8.0% Profit Target ($4,000)
        "profit_split": 0.80,        # 80% payout to trader
    },
    "propr": {
        "label": "PROPR CLASSIC 1-STEP",
        "capital": 25000.0,          # $25,000 account
        "fee": 275.0,                # $275 one-time fee, NON-refundable
        "fee_refundable": False,
        "max_drawdown_limit": 0.06,  # 6.0% static drawdown floor ($23,500)
        "daily_loss_limit": 0.03,    # 3.0% of start-of-day balance, equity touch
        "consistency_limit": None,   # Propr has no consistency rule
        "target_phase_1": 0.10,      # +10% profit target ($27,500)
        "profit_split": 0.80,        # 80% payout to trader
    },
}

# Strategy sizing controls (fallbacks; the config normally supplies these)
PROP_GROSS_EXPOSURE_SCALE: float = 0.115  # config/prop_firm_multi_factor.yaml default gear
REBALANCE_TOLERANCE_BAND: float = 0.05    # 5% buffer to avoid friction
BYBIT_TAKER_FEE: float = 0.00055           # 0.055% taker fee
ESTIMATED_SLIPPAGE: float = 0.0001        # 0.01% slippage


def load_universe_data(symbols: List[str]) -> Dict[str, pd.DataFrame]:
    """Thin wrapper over the shared loader (see vectorflow.core.data_loader)."""
    return _load_universe(symbols)


def run_prop_firm_simulation(
    gross_scale: float = PROP_GROSS_EXPOSURE_SCALE,
    account_capital: float = RULESETS["hyrotrader"]["capital"],
    config_name: str = "prop_firm_multi_factor",
) -> Tuple[vbt.Portfolio, pd.Series, Dict[str, Any]]:
    """Execute backtest and evaluate prop firm performance metrics."""
    data_dict = load_universe_data(DEFAULT_SYMBOLS)
    config = load_strategy_config(config_name)
    params = config.get("parameters", {})

    closes, volumes, fundings = extract_resampled_series(data_dict, timeframe="1D")

    # 1. Compute multi-factor scores with Bayesian Shrunk IC
    composite_scores = compute_composite_scores(
        closes=closes,
        volumes=volumes,
        fundings=fundings,
        lookback_fast=params.get("lookback_fast", 3),
        lookback_slow=params.get("lookback_slow", 14),
        trend_window=params.get("trend_window", 30),
        funding_window=params.get("funding_window", 3),
        volume_vol_window=params.get("volume_vol_window", 14),
        use_dynamic_ic=params.get("use_dynamic_ic", True),
        ic_lookback_days=params.get("ic_lookback_days", 30),
    )

    # 2. Determine target allocations via Sortino Risk Parity & Dispersion Scaling
    raw_allocations = compute_target_allocations(
        closes=closes,
        composite_scores=composite_scores,
        top_assets_count=params.get("top_assets_count", 3),
        volatility_window=params.get("volatility_window", 20),
        btc_regime_window=params.get("btc_regime_window", 50),
        bars_per_day=1,
        use_confidence_gate=params.get("use_confidence_gate", True),
        min_confidence=params.get("min_confidence", 0.15),
        use_entropy_filter=params.get("use_entropy_filter", False),
        allocation_method=params.get("allocation_method", "sortino_risk_parity"),
        use_asset_trend_gate=params.get("use_asset_trend_gate", True),
        asset_trend_window=params.get("asset_trend_window", 20),
        use_dispersion_scaling=params.get("use_dispersion_scaling", True),
        dispersion_window=params.get("dispersion_window", 30),
        dispersion_multiplier=params.get("dispersion_multiplier", 0.25),
        target_vol=params.get("target_vol", 0.15),
        max_asset_weight=params.get("max_asset_weight", 0.30),
    )

    # 3. Apply tolerance band to avoid friction (config is the single source
    #    of truth -- the calibrated intraday pipeline uses the same value)
    tolerance = float(params.get("rebalance_tolerance", REBALANCE_TOLERANCE_BAND))
    buffered_allocations = apply_tolerance_band(raw_allocations, tolerance_band=tolerance)

    # 4. Scale allocations for prop firm risk budget
    scaled_allocations = buffered_allocations * gross_scale

    # 5. Causal execution lag: targets from day t's close fill at day t+1's close
    executed_allocations = scaled_allocations.shift(DEFAULT_EXECUTION_LAG_BARS).fillna(0.0)

    # 6. Build portfolio
    portfolio = vbt.Portfolio.from_orders(
        close=closes,
        size=executed_allocations,
        size_type="targetpercent",
        fees=BYBIT_TAKER_FEE,
        slippage=ESTIMATED_SLIPPAGE,
        freq="1D",
        init_cash=account_capital,
        cash_sharing=True,
    )

    # 7. Extract daily returns
    daily_values = portfolio.value()
    daily_returns = daily_values.pct_change().dropna()

    # Calculate metrics
    total_return = portfolio.total_return()
    annualized_return = portfolio.annualized_return()
    sharpe_ratio = portfolio.sharpe_ratio()
    sortino_ratio = portfolio.sortino_ratio()
    calmar_ratio = portfolio.calmar_ratio()
    max_drawdown = portfolio.max_drawdown()
    worst_single_day = daily_returns.min()
    best_single_day = daily_returns.max()

    trades = portfolio.trades
    trade_profit_factor = float(trades.profit_factor()) if hasattr(trades, "profit_factor") else 0.0
    win_rate = float(trades.win_rate()) if hasattr(trades, "win_rate") else 0.0
    pos_sum = daily_returns[daily_returns > 0].sum()
    neg_sum = abs(daily_returns[daily_returns < 0].sum())
    daily_profit_factor = float(pos_sum / neg_sum) if neg_sum > 0 else 0.0

    metrics: Dict[str, Any] = {
        "total_return": total_return,
        "annualized_return": annualized_return,
        "sharpe_ratio": sharpe_ratio,
        "sortino_ratio": sortino_ratio,
        "calmar_ratio": calmar_ratio,
        "trade_profit_factor": trade_profit_factor,
        "daily_profit_factor": daily_profit_factor,
        "win_rate": win_rate,
        "max_drawdown": max_drawdown,
        "worst_single_day": worst_single_day,
        "best_single_day": best_single_day,
    }

    return portfolio, daily_returns, metrics


def print_prop_firm_report(
    metrics: Dict[str, Any],
    gross_scale: float,
    capital: float,
    ruleset: Dict[str, Any],
) -> None:
    """Print comprehensive prop firm compliance and payout evaluation report."""
    label = str(ruleset["label"])
    fee = float(ruleset["fee"])
    fee_note = (
        "(100% refundable on first payout)"
        if ruleset["fee_refundable"]
        else "(non-refundable, charged on activation)"
    )
    print("=" * 72)
    print(f"       {label} QUANTITATIVE PROP FIRM COMPLIANCE REPORT       ")
    print("=" * 72)
    print(f"  Account Capital:          ${capital:,.2f}")
    print(f"  Challenge Cost:           ${fee:,.2f} {fee_note}")
    print(f"  Capital Leverage Ratio:   {capital / fee:.1f}x Buying Power Multiple")
    print(f"  Target Gross Exposure:    {gross_scale * 100:.1f}% (Conservative Prop Scaling)")
    print("-" * 72)
    print(f"  Annualized Return (CAGR): {metrics['annualized_return']:>8.2%}")
    print(f"  Sharpe Ratio:             {metrics['sharpe_ratio']:>8.3f}")
    print(f"  Sortino Ratio:            {metrics['sortino_ratio']:>8.3f}")
    print(f"  Calmar Ratio:             {metrics['calmar_ratio']:>8.3f}")
    print(f"  Trade Profit Factor:      {metrics['trade_profit_factor']:>8.3f}")
    print(f"  Daily Profit Factor:      {metrics['daily_profit_factor']:>8.3f}")
    print(f"  Trade Win Rate:           {metrics['win_rate']:>8.2%}")
    print("-" * 72)
    print(f"  {label} RULES AUDIT (daily-bar proxy):")

    # 1. Total Max Drawdown Rule
    dd_limit = float(ruleset["max_drawdown_limit"])
    max_dd = abs(metrics["max_drawdown"])
    dd_safe = max_dd < dd_limit
    dd_status = "PASS (SAFE)" if dd_safe else "FAIL (BREACH)"
    print(f"  1. Max Total Drawdown:     {metrics['max_drawdown']:>8.2%}  (Limit: -{dd_limit:.1%}) -> {dd_status}")
    print(f"     Safety Buffer:          {dd_limit - max_dd:>8.2%} remaining before rule breach")

    # 2. Daily Loss Limit
    day_limit = float(ruleset["daily_loss_limit"])
    worst_day = abs(metrics["worst_single_day"])
    day_safe = worst_day < day_limit
    day_status = "PASS (SAFE)" if day_safe else "FAIL (BREACH)"
    print(f"  2. Worst Single Day:       {metrics['worst_single_day']:>8.2%}  (Limit:  -{day_limit:.1%}) -> {day_status}")
    print(f"     Safety Buffer:          {day_limit - worst_day:>8.2%} remaining before circuit breach")
    print(f"     (close-to-close proxy only: the equity-based intraday touch is audited")
    print(f"      by scripts/run_propr_calibration.py on the hourly path)")

    # 3. Consistency Rule (only when the rule set has one)
    consistency_limit = ruleset["consistency_limit"]
    if consistency_limit is not None:
        consistency_pct = metrics["consistency_share_pct"]
        cons_safe = consistency_pct < float(consistency_limit) * 100.0
        cons_status = "PASS (SAFE)" if cons_safe else "FAIL (BREACH)"
        print(f"  3. Best Single Day Gain:   {metrics['best_single_day']:>8.2%}")
        print(f"     Consistency Share:      {consistency_pct:>8.1f}%  (Limit: < {consistency_limit:.0%}) -> {cons_status}")
    else:
        print(f"  3. Consistency Rule:        NONE (not enforced by this rule set)")

    # 4. Stop-Loss Requirement
    print("  4. Stop-Loss Brackets:      NOT MODELED on daily bars (see validation.intraday_brackets)")

    print("-" * 72)
    profit_split = float(ruleset["profit_split"])
    monthly_est = (metrics["annualized_return"] / 12.0) * capital
    trader_payout = monthly_est * profit_split

    print(f"  PAYOUT & CASHFLOW PROJECTIONS (${capital:,.0f} ACCOUNT):")
    print(f"  Gross Monthly Generation:  ${monthly_est:>8.2f} / month")
    print(f"  Trader Payout ({profit_split:.0%} Split): ${trader_payout:>8.2f} / month")
    if ruleset["fee_refundable"]:
        payout_eur = trader_payout * 0.92  # approx USD/EUR rate
        print(f"                             (~EUR{payout_eur:,.2f}/month)")
        print(f"  Payback Period on ${fee:,.0f}:    {fee / trader_payout:.1f} months (Fee refunded on month 1!)")
    else:
        print(f"  Payback Period on ${fee:,.0f}:    {fee / trader_payout:.1f} months (fee NOT refunded)")
    print("=" * 72)


def parse_args() -> argparse.Namespace:
    """Command-line entry: rule set, config, capital and gross scale."""
    parser = argparse.ArgumentParser(description="Prop firm strategy backtest and compliance report")
    parser.add_argument(
        "--ruleset", choices=sorted(RULESETS.keys()), default="hyrotrader",
        help="Prop firm rule set used for the compliance audit (default: hyrotrader)",
    )
    parser.add_argument(
        "--config", default="prop_firm_multi_factor",
        help="Strategy config name (default: prop_firm_multi_factor; "
             "Propr Classic 1-Step gear: propr_classic_1step)",
    )
    parser.add_argument(
        "--capital", type=float, default=None,
        help="Account capital override (default: the rule set's standard size)",
    )
    parser.add_argument(
        "--gross-scale", type=float, default=None,
        help="Gross exposure scale override (default: the config's gross_exposure_scale)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ruleset = RULESETS[args.ruleset]
    config_name = args.config
    capital = float(args.capital) if args.capital is not None else float(ruleset["capital"])

    params = load_strategy_config(config_name).get("parameters", {})
    gross_scale = (
        float(args.gross_scale)
        if args.gross_scale is not None
        else float(params.get("gross_exposure_scale", PROP_GROSS_EXPOSURE_SCALE))
    )

    portfolio, daily_returns, metrics = run_prop_firm_simulation(
        gross_scale=gross_scale,
        account_capital=capital,
        config_name=config_name,
    )
    compliance = evaluate_prop_firm_compliance(
        portfolio,
        capital=capital,
        target_profit_rate=float(ruleset["target_phase_1"]),
        max_drawdown_limit=float(ruleset["max_drawdown_limit"]),
        daily_loss_limit=float(ruleset["daily_loss_limit"]),
        consistency_limit=ruleset["consistency_limit"],
    )
    metrics["consistency_share_pct"] = compliance["consistency_share_pct"]
    metrics["is_compliant"] = compliance["is_compliant"]

    print_prop_firm_report(metrics, gross_scale, capital, ruleset)


if __name__ == "__main__":
    main()
