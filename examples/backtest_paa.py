import pandas as pd
import vectorbt as vbt
import yfinance as yf
import sys
import os

# Add parent directory to path to import vectorflow
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vectorflow.strategies.paa import create_portfolio

def main():
    # PAA-12 Universe (12 offensive, 2 defensive)
    OFFENSIVE = [
        "SPY", "QQQ", "IWM", "VGK", "EWJ", "VWO", # Equities
        "VNQ", "DBC", "GLD",                      # Real Assets
        "TLT", "LQD", "HYG"                       # Bonds
    ]
    DEFENSIVE = ["SHY", "IEF"]                    # Cash/Safety proxies

    ALL_SYMBOLS = OFFENSIVE + DEFENSIVE
    START_DATE = "2008-01-01"
    END_DATE = "2024-01-01"

    print(f"Fetching Data for {len(ALL_SYMBOLS)} symbols...")
    data = yf.download(ALL_SYMBOLS, start=START_DATE, end=END_DATE, interval="1d")
    
    # Handle YFinance MultiIndex columns
    if isinstance(data.columns, pd.MultiIndex):
        data = data['Close']
        
    data = data.ffill().dropna()

    print("\nRunning Protective Asset Allocation (PAA)...")
    pf = create_portfolio(
        close=data,
        params={
            "offensive_assets": OFFENSIVE,
            "defensive_assets": DEFENSIVE,
            "top_o": 6,  # Hold top 6 offensive assets when fully risk-on
            "top_d": 1   # Hold top 1 defensive asset when risk-off
        },
        init_cash=10000,
        fees=0.001
    )

    print("\n--- Strategy Statistics ---")
    stats = pf.stats()
    print(stats[['Total Return [%]', 'Max Drawdown [%]', 'Sharpe Ratio', 'Calmar Ratio', 'Total Trades']])

    # Benchmark: 60/40 SPY/TLT
    print("\n--- Benchmark (60/40 SPY/TLT) ---")
    bench_weights = pd.DataFrame(0.0, index=data.index, columns=data.columns)
    bench_weights["SPY"] = 0.6
    bench_weights["TLT"] = 0.4
    
    # Align dates
    bench_weights = bench_weights.loc[pf.close.index]
    bench_close = data.loc[pf.close.index]

    bench_pf = vbt.Portfolio.from_orders(
        close=bench_close,
        size=bench_weights,
        size_type='targetpercent',
        group_by=True,
        cash_sharing=True,
        init_cash=10000,
        fees=0.001,
        freq='1d'
    )
    
    print(bench_pf.stats()[['Total Return [%]', 'Max Drawdown [%]', 'Sharpe Ratio', 'Calmar Ratio']])

    # Plot
    fig = pf.plot()
    fig.write_html("paa_backtest_results.html")
    print("\nChart saved to paa_backtest_results.html")

if __name__ == "__main__":
    main()
