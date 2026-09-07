#!/usr/bin/env python3
"""
Download 3-Year 1h Perpetual Price and Funding History for Top 10 Crypto Assets
"""

import time
from vectorflow.core.binance_client import load_or_fetch_perpetual_data

TARGET_SYMBOLS = [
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

def main():
    print(f"Downloading/verifying 3-year data for {len(TARGET_SYMBOLS)} perpetual futures assets...")
    for sym in TARGET_SYMBOLS:
        t0 = time.time()
        df = load_or_fetch_perpetual_data(sym, years=3.0)
        dur = time.time() - t0
        print(f"  [OK] {sym:10s}: {len(df)} bars ({df.index[0].strftime('%Y-%m-%d')} to {df.index[-1].strftime('%Y-%m-%d')}) in {dur:.1f}s")

if __name__ == "__main__":
    main()
