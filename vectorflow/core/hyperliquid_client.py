#!/usr/bin/env python3
"""
Hyperliquid Public Data Client.
Fetches historical 1h candles and 1h funding rate history without requiring an API key.
"""

import time
from pathlib import Path
from typing import Optional, Tuple
import numpy as np
import pandas as pd
import requests

from vectorflow.core.paths import DATA_DIRECTORY

HYPERLIQUID_API_URL = "https://api.hyperliquid.xyz/info"
REQUEST_TIMEOUT_SECONDS = 20
PAGE_SLEEP_SECONDS = 0.25


def fetch_hyperliquid_funding(
    coin: str = "BTC",
    start_time_ms: Optional[int] = None,
    end_time_ms: Optional[int] = None,
) -> pd.DataFrame:
    """
    Fetch full 1-hour funding rate history from Hyperliquid's public info endpoint.
    Hyperliquid updates funding every hour (cadence = 1h).
    """
    if start_time_ms is None:
        end_time_ms = int(time.time() * 1000)
        start_time_ms = end_time_ms - int(3 * 365 * 24 * 3600 * 1000)
    elif end_time_ms is None:
        end_time_ms = int(time.time() * 1000)

    records = []
    cursor = start_time_ms

    while cursor < end_time_ms:
        payload = {
            "type": "fundingHistory",
            "coin": coin.upper(),
            "startTime": cursor,
            "endTime": end_time_ms,
        }

        response = requests.post(HYPERLIQUID_API_URL, json=payload, timeout=REQUEST_TIMEOUT_SECONDS)
        response.raise_for_status()
        batch = response.json()

        if not batch:
            break

        records.extend(batch)
        new_cursor = batch[-1]["time"] + 1

        if new_cursor <= cursor or len(batch) < 500:
            break

        cursor = new_cursor
        time.sleep(PAGE_SLEEP_SECONDS)

    if not records:
        raise ValueError(f"No funding history returned from Hyperliquid for {coin}")

    dataframe = pd.DataFrame(records)
    dataframe["time"] = pd.to_datetime(dataframe["time"], unit="ms", utc=True)
    dataframe["fundingRate"] = dataframe["fundingRate"].astype(float)
    dataframe["premium"] = dataframe["premium"].astype(float)

    # Clean duplicates and index by timestamp
    dataframe = dataframe.drop_duplicates(subset=["time"]).sort_values("time")
    result = dataframe.set_index("time")[["fundingRate", "premium"]]
    result.index.name = "timestamp"
    return result


def fetch_hyperliquid_candles(
    coin: str = "BTC",
    interval: str = "1h",
    start_time_ms: Optional[int] = None,
    end_time_ms: Optional[int] = None,
) -> pd.DataFrame:
    """
    Fetch historical OHLCV candles from Hyperliquid's candleSnapshot endpoint.
    """
    if start_time_ms is None:
        end_time_ms = int(time.time() * 1000)
        start_time_ms = end_time_ms - int(3 * 365 * 24 * 3600 * 1000)
    elif end_time_ms is None:
        end_time_ms = int(time.time() * 1000)

    records = []
    cursor = start_time_ms

    while cursor < end_time_ms:
        payload = {
            "type": "candleSnapshot",
            "req": {
                "coin": coin.upper(),
                "interval": interval,
                "startTime": cursor,
                "endTime": end_time_ms,
            },
        }

        response = requests.post(HYPERLIQUID_API_URL, json=payload, timeout=REQUEST_TIMEOUT_SECONDS)
        response.raise_for_status()
        batch = response.json()

        if not batch:
            break

        records.extend(batch)
        new_cursor = batch[-1]["T"] + 1

        if new_cursor <= cursor or len(batch) < 500:
            break

        cursor = new_cursor
        time.sleep(PAGE_SLEEP_SECONDS)

    if not records:
        raise ValueError(f"No candle data returned from Hyperliquid for {coin}")

    dataframe = pd.DataFrame(records)
    dataframe["timestamp"] = pd.to_datetime(dataframe["t"], unit="ms", utc=True)

    dataframe["open"] = dataframe["o"].astype(float)
    dataframe["high"] = dataframe["h"].astype(float)
    dataframe["low"] = dataframe["l"].astype(float)
    dataframe["close"] = dataframe["c"].astype(float)
    dataframe["volume"] = dataframe["v"].astype(float)

    cols = ["timestamp", "open", "high", "low", "close", "volume"]
    result = dataframe[cols].drop_duplicates(subset=["timestamp"]).sort_values("timestamp").set_index("timestamp")
    return result


def load_or_fetch_hyperliquid_data(
    coin: str = "BTC",
    years: float = 1.0,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """
    Fetch and merge Hyperliquid 1h candles with 1h funding rates.
    Caches locally to data/{coin}_hyperliquid_1h_with_funding.csv.
    """
    DATA_DIRECTORY.mkdir(parents=True, exist_ok=True)
    cache_path = DATA_DIRECTORY / f"{coin.upper()}_hyperliquid_1h_with_funding.csv"

    if cache_path.exists() and not force_refresh:
        return pd.read_csv(cache_path, index_col=0, parse_dates=True)

    end_ms = int(time.time() * 1000)
    start_ms = end_ms - int(years * 365 * 24 * 3600 * 1000)

    candles_df = fetch_hyperliquid_candles(coin=coin, interval="1h", start_time_ms=start_ms, end_time_ms=end_ms)
    funding_df = fetch_hyperliquid_funding(coin=coin, start_time_ms=start_ms, end_time_ms=end_ms)

    # Floor funding timestamps to hour for exact alignment with 1h candles
    funding_df.index = funding_df.index.floor("h")
    funding_df = funding_df[~funding_df.index.duplicated(keep="last")]

    # Hyperliquid funding is hourly, clean inner join
    merged = candles_df.join(funding_df, how="inner")
    merged.rename(columns={"fundingRate": "funding"}, inplace=True)
    merged["return_1h"] = merged["close"].pct_change()

    merged.dropna(subset=["funding", "close"], inplace=True)
    merged.to_csv(cache_path)
    return merged
