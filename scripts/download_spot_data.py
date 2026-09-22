#!/usr/bin/env python3
"""
Download 3-Year 1h Binance SPOT klines for the 10-asset perp universe.

Needed by scripts/research/run_basis_sleeve.py: the random-maturity perp-spot basis
trade (arXiv 2212.06888, He/Manela/Ross/von Wachter) requires spot prices
to compute the hourly perp-spot deviation. The repo currently only ships
futures data.

Spot endpoint: https://api.binance.com/api/v3/klines (public, no auth).
Falls back to https://data-api.binance.vision/api/v3/klines (public market
data mirror, fewer geo restrictions) on failure.

Caches to data/{SYMBOL}_1h_spot.csv with the same layout as the futures
files: timestamp,open,high,low,close,volume

Run: python scripts/download_spot_data.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vectorflow.core.paths import DATA_DIRECTORY  # noqa: E402

SPOT_HOSTS = [
    "https://api.binance.com",
    "https://data-api.binance.vision",
]
KLINES_PATH = "/api/v3/klines"
PAGE_LIMIT = 1000
REQUEST_TIMEOUT_SECONDS = 20
RATE_LIMIT_SLEEP_SECONDS = 0.15

SPOT_KLINE_COLUMNS = [
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_volume",
    "trades_count",
    "taker_buy_base_volume",
    "taker_buy_quote_volume",
    "ignore",
]

TARGET_SYMBOLS = [
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "DOGEUSDT", "AVAXUSDT",
    "NEARUSDT", "LINKUSDT", "BNBUSDT", "ADAUSDT", "APTUSDT",
]


def fetch_spot_klines(
    symbol: str,
    start_milliseconds: int,
    end_milliseconds: int,
) -> pd.DataFrame:
    """Fetch full 1h spot OHLCV history, paginating and retrying across hosts."""
    records = []
    cursor = start_milliseconds
    last_error: Exception | None = None

    while cursor < end_milliseconds:
        batch = None
        for host in SPOT_HOSTS:
            try:
                response = requests.get(
                    f"{host}{KLINES_PATH}",
                    params={
                        "symbol": symbol.upper(),
                        "interval": "1h",
                        "startTime": cursor,
                        "endTime": end_milliseconds,
                        "limit": PAGE_LIMIT,
                    },
                    timeout=REQUEST_TIMEOUT_SECONDS,
                )
                response.raise_for_status()
                batch = response.json()
                break
            except Exception as exc:  # try the next host on any failure
                last_error = exc
                time.sleep(1.0)
        if batch is None:
            raise RuntimeError(f"No spot host worked for {symbol}: {last_error}")
        if not batch:
            break

        records.extend(batch)
        cursor = batch[-1][0] + 1
        if len(batch) < PAGE_LIMIT:
            break
        time.sleep(RATE_LIMIT_SLEEP_SECONDS)

    if not records:
        raise ValueError(f"No spot kline data returned for {symbol}")

    frame = pd.DataFrame(records, columns=SPOT_KLINE_COLUMNS)
    frame["open_time"] = pd.to_datetime(frame["open_time"], unit="ms", utc=True)
    for column in ("open", "high", "low", "close", "volume"):
        frame[column] = frame[column].astype(float)
    frame = frame.drop_duplicates(subset="open_time").sort_values("open_time")
    result = frame[["open_time", "open", "high", "low", "close", "volume"]].set_index("open_time")
    result.index.name = "timestamp"
    return result


def main() -> None:
    DATA_DIRECTORY.mkdir(parents=True, exist_ok=True)
    end_ms = int(time.time() * 1000)
    start_ms = end_ms - int(3 * 365 * 24 * 3600 * 1000)

    print(f"Downloading 3y spot 1h data for {len(TARGET_SYMBOLS)} symbols...")
    for symbol in TARGET_SYMBOLS:
        started = time.time()
        frame = fetch_spot_klines(symbol, start_ms, end_ms)
        path = DATA_DIRECTORY / f"{symbol}_1h_spot.csv"
        frame.to_csv(path)
        print(
            f"  [OK] {symbol:10s}: {len(frame):,} bars "
            f"({frame.index[0].strftime('%Y-%m-%d')} to {frame.index[-1].strftime('%Y-%m-%d')}) "
            f"in {time.time() - started:.1f}s -> {path.name}"
        )
    print("done")


if __name__ == "__main__":
    main()
