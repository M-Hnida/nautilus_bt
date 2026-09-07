#!/usr/bin/env python3
"""Simple strategy test against METHODOLOGY.md requirements."""

import warnings
import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime

warnings.filterwarnings("ignore")

MIN_SHARPE = 1.4
MAX_DD = 0.20
MAX_BETA = 0.3

OFFENSIVE = ["SPY", "VEA", "VWO", "AGG"]
DEFENSIVE = ["SHY", "IEF", "LQD"]


def download_multi_asset():
    tickers = OFFENSIVE + DEFENSIVE
    data = yf.download(tickers, start="2015-01-01", progress=False)
    close = data["Close"].dropna()
    print(f"Data: {close.index[0].date()} to {close.index[-1].date()} ({len(close)} days)")
    return close


def download_single(ticker, interval="1d"):
    kwargs = {"interval": interval, "progress": False}
    kwargs.update({"start": "2020-01-01"} if interval == "1d" else {"period": "730d"})
    data = yf.download(ticker, **kwargs)
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    data.columns = [c.lower() for c in data.columns]
    return data


def get_metrics(portfolio, benchmark_returns=None):
    stats = portfolio.stats()
    metrics = {
        "return": stats.get("Total Return [%]", 0),
        "sharpe": stats.get("Sharpe Ratio", 0),
        "max_dd": abs(stats.get("Max Drawdown [%]", 0)),
        "trades": stats.get("Total Trades", 0),
    }
    
    if benchmark_returns is not None:
        pr = portfolio.returns()
        aligned = pd.concat([pr, benchmark_returns], axis=1).dropna()
        if len(aligned) > 30:
            cov = aligned.cov()
            var = aligned.iloc[:, 1].var()
            metrics["beta"] = cov.iloc[0, 1] / var if var > 0 else np.nan
    
    return metrics


def test_multi_asset_strategies():
    from vectorflow.core.portfolio_builder import create_portfolio, get_default_parameters
    
    close = download_multi_asset()
    benchmark = close["SPY"].pct_change().dropna()
    
    strategies = {
        "vaa": {},
        "paa": {},
        "risk_parity": {},
        "ts_momentum": {"long_only": True},
        "xsm": {},
    }
    
    results = []
    for name, overrides in strategies.items():
        params = get_default_parameters(name)
        params.update({"initial_cash": 10000, "fee": 0.0005, "freq": "1d"})
        params.update(overrides)
        params["offensive_assets"] = OFFENSIVE
        params["defensive_assets"] = DEFENSIVE
        
        try:
            pf = create_portfolio(name, close, params)
            m = get_metrics(pf, benchmark)
            passed = m["sharpe"] >= MIN_SHARPE and m["max_dd"] <= MAX_DD * 100
            if "beta" in m and m["beta"] > MAX_BETA:
                passed = False
            results.append({"strategy": name, **m, "passed": passed})
        except Exception as e:
            results.append({"strategy": name, "sharpe": 0, "max_dd": 100, "passed": False, "error": str(e)[:50]})
    
    return results


def test_single_asset_strategies():
    from vectorflow.core.portfolio_builder import create_portfolio, get_default_parameters

    data = download_single("BTC-USD", interval="1h")

    strategies = ["liquidation_flush"]
    results = []
    
    for name in strategies:
        params = get_default_parameters(name)
        params.update({"initial_cash": 10000, "fee": 0.0004, "freq": "1h"})
        
        try:
            pf = create_portfolio(name, data, params)
            m = get_metrics(pf)
            passed = m["sharpe"] >= MIN_SHARPE and m["max_dd"] <= MAX_DD * 100
            results.append({"strategy": name, **m, "passed": passed})
        except Exception as e:
            results.append({"strategy": name, "sharpe": 0, "max_dd": 100, "passed": False, "error": str(e)[:50]})
    
    return results


def print_report(results):
    print("\n" + "=" * 80)
    print(f"{'Strategy':<20} {'Return':>10} {'Sharpe':>8} {'MaxDD':>8} {'Beta':>8} {'Status':<10}")
    print("=" * 80)
    
    for r in sorted(results, key=lambda x: x.get("sharpe", 0), reverse=True):
        status = "PASS" if r.get("passed") else "FAIL"
        beta = f"{r.get('beta', 'N/A'):.2f}" if r.get("beta") and not np.isnan(r.get("beta", np.nan)) else "N/A"
        print(f"{r['strategy']:<20} {r.get('return', 0):>9.1f}% {r.get('sharpe', 0):>8.2f} {r.get('max_dd', 0):>7.1f}% {beta:>8} {status:<10}")
    
    print("=" * 80)
    
    passed = sum(1 for r in results if r.get("passed"))
    print(f"\nSummary: {passed}/{len(results)} strategies pass METHODOLOGY requirements")
    print(f"Thresholds: Sharpe >= {MIN_SHARPE}, MaxDD <= {MAX_DD*100}%, Beta <= {MAX_BETA}")


if __name__ == "__main__":
    print("=" * 80)
    print("METHODOLOGY COMPLIANCE TEST")
    print("=" * 80)
    
    results = test_multi_asset_strategies()
    results.extend(test_single_asset_strategies())
    print_report(results)
