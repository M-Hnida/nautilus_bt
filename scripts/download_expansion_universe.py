#!/usr/bin/env python3
"""
Download the liquidity-ranked expansion universe for the breadth study.

Selection rule (mechanical, no performance filter): the largest Binance
USDT-M perpetuals by market presence that are NOT already on disk, ranked by
the exchange's own liquidity ordering (BTC/ETH/majors first), plus two late
listers (TIA, WIF) included so the full-history filter below is exercised on
real data rather than asserted.

The daily signal pipeline inner-joins all symbols
(`extract_resampled_series` -> `pd.DataFrame(...).dropna()`), so a symbol
listed after 2023-09-09 would silently truncate the whole calibration window.
Consumers of this data must therefore keep only symbols whose history starts
on or before the 10-asset common start -- late listers are excluded by data
coverage, never by how they performed.

Run: python scripts/download_expansion_universe.py
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vectorflow.core.binance_client import load_or_fetch_perpetual_data

EXPANSION_SYMBOLS = [
    "XRPUSDT",
    "LTCUSDT",
    "TRXUSDT",
    "BCHUSDT",
    "DOTUSDT",
    "UNIUSDT",
    "ATOMUSDT",
    "FILUSDT",
    "ARBUSDT",
    "OPUSDT",
    "AAVEUSDT",
    "LDOUSDT",
    "INJUSDT",
    "RUNEUSDT",
    "SUIUSDT",
    "SEIUSDT",
    "PEPEUSDT",
    "ORDIUSDT",
    "TIAUSDT",   # listed 2023-11: expected to fail the full-history filter
    "WIFUSDT",   # listed 2024-03: expected to fail the full-history filter
]


def main() -> None:
    print(f"Downloading/verifying 3y 1h perpetual data for {len(EXPANSION_SYMBOLS)} expansion symbols...", flush=True)
    failures = []
    for symbol in EXPANSION_SYMBOLS:
        started = time.time()
        try:
            frame = load_or_fetch_perpetual_data(symbol, years=3.0)
            print(
                f"  [OK]   {symbol:10s}: {len(frame):6d} bars, starts {frame.index[0].date()} "
                f"({time.time() - started:.1f}s)",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001 - report and continue with the rest
            failures.append(symbol)
            print(f"  [FAIL] {symbol:10s}: {exc} ({time.time() - started:.1f}s)", flush=True)
    print(f"\ndone: {len(EXPANSION_SYMBOLS) - len(failures)} ok, {len(failures)} failed -> {failures}", flush=True)


if __name__ == "__main__":
    main()
