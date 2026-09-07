import pandas as pd
import yfinance as yf
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vectorflow.strategies.paa import create_portfolio
from diagnostics import print_diagnostic_metrics

OFFENSIVE = ["SPY", "QQQ", "IWM", "VGK", "EWJ", "VWO", "VNQ", "DBC", "GLD", "TLT", "LQD", "HYG"]
DEFENSIVE = ["SHY", "IEF"]
ALL_SYMBOLS = OFFENSIVE + DEFENSIVE

data = yf.download(ALL_SYMBOLS, start="2008-01-01", end="2024-01-01", interval="1d")
if isinstance(data.columns, pd.MultiIndex):
    data = data['Close']
data = data.ffill().dropna()

pf = create_portfolio(
    close=data,
    params={
        "offensive_assets": OFFENSIVE,
        "defensive_assets": DEFENSIVE,
        "top_o": 6,  
        "top_d": 1   
    },
    init_cash=10000,
    fees=0.001
)

print_diagnostic_metrics(pf, "Protective Asset Allocation (PAA) Fixed Logic")
