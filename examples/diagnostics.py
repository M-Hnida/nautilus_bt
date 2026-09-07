import pandas as pd
import vectorbt as vbt
import numpy as np

def print_diagnostic_metrics(pf: vbt.Portfolio, name: str = "Strategy"):
    print(f"\n" + "="*50)
    print(f"DIAGNOSTIC REPORT: {name}")
    print("="*50)
    
    trades = pf.trades.records_readable
    if len(trades) == 0:
        print("No trades executed.")
        return
        
    total_trades = len(trades)
    
    start_date = pd.to_datetime(pf.wrapper.index[0])
    end_date = pd.to_datetime(pf.wrapper.index[-1])
    years = (end_date - start_date).days / 365.25
    trades_per_year = total_trades / years
    trades_per_month = trades_per_year / 12
    
    trade_values = trades['Size'] * trades['Avg Entry Price']
    avg_trade_val = trade_values.mean()
    median_trade_val = trade_values.median()
    
    micro_trades = (trade_values < (avg_trade_val * 0.05)).sum()
    micro_trade_pct = (micro_trades / total_trades) * 100
    
    holding_periods = pd.to_datetime(trades['Exit Timestamp']) - pd.to_datetime(trades['Entry Timestamp'])
    avg_holding_days = holding_periods.dt.days.mean()
    
    print(f"Total Trades:           {total_trades}")
    print(f"Trades Per Year:        {trades_per_year:.1f}")
    print(f"Trades Per Month:       {trades_per_month:.1f}")
    print(f"Avg Holding Period:     {avg_holding_days:.1f} days")
    print(f"")
    print(f"--- Clutter & Sizing Analysis ---")
    print(f"Avg Trade Value:        ${avg_trade_val:.2f}")
    print(f"Median Trade Value:     ${median_trade_val:.2f}")
    print(f"Micro-Trades (<5% avg): {micro_trades} ({micro_trade_pct:.1f}% of all trades)")
    print(f"Total Fees Paid:        ${pf.stats()['Total Fees Paid']:.2f}")
    
    if micro_trade_pct > 20 or trades_per_month > 20:
        print("\n[WARNING]: High amount of micro-trades or extreme frequency detected!")
        print("This indicates 'Daily Rebalancing Drag' (target weights ffilled daily).")
        print("The equity curve will look jumpy/cluttered and fees will destroy live alpha.")
    else:
        print("\n[CLEAN]: Trade frequency and sizing look structurally sound. No micro-trading detected.")
        
    print("="*50 + "\n")
