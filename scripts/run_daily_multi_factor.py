#!/usr/bin/env python3
"""
Run Daily Multi-Factor Perpetual Dispersion Strategy (DMFD)
===========================================================
Executes backtest over historical futures data with funding rates,
evaluates performance metrics with very slight fees, and prints
the current daily trade signal.
"""

from pathlib import Path
from typing import Dict
import pandas as pd
from vectorflow.core.config_manager import load_strategy_config
from vectorflow.core.paths import get_data_path
from vectorflow.strategies.daily_multi_factor import create_portfolio

DEFAULT_SYMBOLS = [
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


def load_dataset(symbol: str) -> pd.DataFrame:
    """Load hourly futures CSV with funding rate."""
    file_path = get_data_path(f"{symbol}_1h_futures_with_funding.csv")
    if not file_path.is_file():
        raise FileNotFoundError(f"Missing futures data for {symbol} at {file_path}")

    dataframe = pd.read_csv(file_path, index_col=0, parse_dates=True)
    if not isinstance(dataframe.index, pd.DatetimeIndex):
        dataframe.index = pd.to_datetime(dataframe.index, utc=True)
    elif dataframe.index.tz is None:
        dataframe.index = dataframe.index.tz_localize("UTC")
    return dataframe


def main() -> None:
    print("=" * 65)
    print("  Daily Multi-Factor Perpetual Dispersion Strategy (DMFD)  ")
    print("=" * 65)

    # 1. Load configuration
    config = load_strategy_config("daily_multi_factor")
    params = config.get("parameters", {})
    symbols = params.get("universe", DEFAULT_SYMBOLS)

    # 2. Load multi-asset dataset
    data_dict: Dict[str, pd.DataFrame] = {}
    for symbol in symbols:
        data_dict[symbol] = load_dataset(symbol)
    print(f"Loaded {len(data_dict)} assets: {', '.join(data_dict.keys())}")

    print(f"\nParameters: {params}")
    print(f"Configured Fees: {params.get('fee_rate', 0.0002) * 100:.3f}% fee + {params.get('slippage', 0.0001) * 100:.3f}% slippage")


    # 3. Build & evaluate portfolio
    portfolio = create_portfolio(data_dict, params)

    total_return = portfolio.total_return()
    annualized_return = portfolio.annualized_return()
    sharpe_ratio = portfolio.sharpe_ratio()
    calmar_ratio = portfolio.calmar_ratio()
    max_drawdown = portfolio.max_drawdown()
    trade_count = portfolio.trades.count()
    profit_factor = portfolio.trades.profit_factor()

    print("\n" + "=" * 65)
    print("                    BACKTEST PERFORMANCE                   ")
    print("=" * 65)
    print(f"  Total Return:        {total_return:>10.2%}")
    print(f"  Annualized (CAGR):   {annualized_return:>10.2%}")
    print(f"  Sharpe Ratio:        {sharpe_ratio:>10.3f}")
    print(f"  Calmar Ratio:        {calmar_ratio:>10.3f}")
    print(f"  Max Drawdown:        {max_drawdown:>10.2%}")
    print(f"  Profit Factor:       {profit_factor:>10.3f}")
    print(f"  Total Trades:        {trade_count:>10}")
    print("=" * 65)

    # 4. Display latest daily signal
    positions = portfolio.asset_value(group_by=False)
    latest_date = positions.index[-1]
    print(f"\n[Latest Daily Rebalance Status - {latest_date.strftime('%Y-%m-%d')}]")
    total_val = portfolio.value().iloc[-1]

    for col in positions.columns:
        val = positions[col].iloc[-1]
        pct = (val / total_val) * 100 if total_val > 0 else 0.0
        print(f"  {col}: {pct:.1f}% allocation (${val:,.2f})")

    cash = portfolio.cash().iloc[-1]
    cash_pct = (cash / total_val) * 100 if total_val > 0 else 0.0
    print(f"  CASH:     {cash_pct:.1f}% allocation (${cash:,.2f})")
    print("=" * 65)


if __name__ == "__main__":
    main()
