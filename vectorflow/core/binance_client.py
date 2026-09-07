#!/usr/bin/env python3
"""
Binance USD-M Futures public data client and synthetic data generator.
Fetches klines and funding rates without requiring authentication, with local CSV caching.
"""

import time
from pathlib import Path
from typing import Optional, Tuple
import numpy as np
import pandas as pd
import requests

from vectorflow.core.paths import DATA_DIRECTORY

BINANCE_FUTURES_BASE_URL = "https://fapi.binance.com"
KLINES_ENDPOINT = "/fapi/v1/klines"
FUNDING_RATE_ENDPOINT = "/fapi/v1/fundingRate"

KLINES_PAGE_LIMIT = 1500
FUNDING_PAGE_LIMIT = 1000
REQUEST_TIMEOUT_SECONDS = 20
RATE_LIMIT_SLEEP_SECONDS = 0.2

KLINE_COLUMNS = [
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


def fetch_klines(
    symbol: str,
    interval: str = "1h",
    start_milliseconds: Optional[int] = None,
    end_milliseconds: Optional[int] = None,
) -> pd.DataFrame:
    """
    Fetch full OHLCV history from Binance USD-M futures public endpoint.
    Paginates automatically through historical data.
    """
    if start_milliseconds is None:
        # Default to 3 years of history
        end_milliseconds = int(time.time() * 1000)
        start_milliseconds = end_milliseconds - int(3 * 365 * 24 * 3600 * 1000)
    elif end_milliseconds is None:
        end_milliseconds = int(time.time() * 1000)

    records = []
    cursor = start_milliseconds

    while cursor < end_milliseconds:
        parameters = {
            "symbol": symbol.upper(),
            "interval": interval,
            "startTime": cursor,
            "endTime": end_milliseconds,
            "limit": KLINES_PAGE_LIMIT,
        }

        response = requests.get(
            f"{BINANCE_FUTURES_BASE_URL}{KLINES_ENDPOINT}",
            params=parameters,
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        batch = response.json()

        if not batch:
            break

        records.extend(batch)
        cursor = batch[-1][0] + 1

        if len(batch) < KLINES_PAGE_LIMIT:
            break

        time.sleep(RATE_LIMIT_SLEEP_SECONDS)

    if not records:
        raise ValueError(f"No kline data returned from Binance for {symbol}")

    dataframe = pd.DataFrame(records, columns=KLINE_COLUMNS)
    dataframe["open_time"] = pd.to_datetime(dataframe["open_time"], unit="ms", utc=True)

    numeric_columns = ["open", "high", "low", "close", "volume"]
    for column in numeric_columns:
        dataframe[column] = dataframe[column].astype(float)

    result = dataframe[["open_time", "open", "high", "low", "close", "volume"]].set_index("open_time")
    result.index.name = "timestamp"
    return result


def fetch_funding_rates(
    symbol: str,
    start_milliseconds: Optional[int] = None,
    end_milliseconds: Optional[int] = None,
) -> pd.DataFrame:
    """
    Fetch full funding rate history (8h cadence) from Binance USD-M futures.
    """
    if start_milliseconds is None:
        end_milliseconds = int(time.time() * 1000)
        start_milliseconds = end_milliseconds - int(3 * 365 * 24 * 3600 * 1000)
    elif end_milliseconds is None:
        end_milliseconds = int(time.time() * 1000)

    records = []
    cursor = start_milliseconds

    while cursor < end_milliseconds:
        parameters = {
            "symbol": symbol.upper(),
            "startTime": cursor,
            "endTime": end_milliseconds,
            "limit": FUNDING_PAGE_LIMIT,
        }

        response = requests.get(
            f"{BINANCE_FUTURES_BASE_URL}{FUNDING_RATE_ENDPOINT}",
            params=parameters,
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        batch = response.json()

        if not batch:
            break

        records.extend(batch)
        cursor = batch[-1]["fundingTime"] + 1

        if len(batch) < FUNDING_PAGE_LIMIT:
            break

        time.sleep(RATE_LIMIT_SLEEP_SECONDS)

    if not records:
        raise ValueError(f"No funding rate data returned from Binance for {symbol}")

    dataframe = pd.DataFrame(records)
    dataframe["fundingTime"] = pd.to_datetime(dataframe["fundingTime"], unit="ms", utc=True)
    dataframe["fundingRate"] = dataframe["fundingRate"].astype(float)

    result = dataframe.set_index("fundingTime")[["fundingRate"]]
    result.index.name = "timestamp"
    return result


def build_hourly_frame(prices_dataframe: pd.DataFrame, funding_dataframe: pd.DataFrame) -> pd.DataFrame:
    """
    Align hourly OHLCV with 8h funding rate by forward filling funding rates onto hourly timestamps.
    """
    merged_dataframe = prices_dataframe.copy()
    forward_filled_funding = funding_dataframe.reindex(merged_dataframe.index, method="ffill")
    merged_dataframe["funding"] = forward_filled_funding["fundingRate"]
    merged_dataframe["return_1h"] = merged_dataframe["close"].pct_change()

    valid_data = merged_dataframe.dropna(subset=["funding"])
    if valid_data.empty:
        raise ValueError("Merged price and funding dataset is empty after alignment.")

    return valid_data


def load_or_fetch_perpetual_data(
    symbol: str = "BTCUSDT",
    years: float = 3.0,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """
    Load cached perpetual price and funding data from data directory or fetch from Binance.
    """
    DATA_DIRECTORY.mkdir(parents=True, exist_ok=True)
    cache_path = DATA_DIRECTORY / f"{symbol.upper()}_1h_futures_with_funding.csv"

    if cache_path.exists() and not force_refresh:
        loaded_df = pd.read_csv(cache_path, index_col=0, parse_dates=True)
        if not loaded_df.empty:
            return loaded_df

    end_milliseconds = int(time.time() * 1000)
    start_milliseconds = end_milliseconds - int(years * 365 * 24 * 3600 * 1000)

    price_dataframe = fetch_klines(symbol, interval="1h", start_milliseconds=start_milliseconds, end_milliseconds=end_milliseconds)
    funding_dataframe = fetch_funding_rates(symbol, start_milliseconds=start_milliseconds, end_milliseconds=end_milliseconds)

    combined_dataframe = build_hourly_frame(price_dataframe, funding_dataframe)
    combined_dataframe.to_csv(cache_path)
    return combined_dataframe


def make_synthetic_data(
    number_of_hours: int = 24000,
    seed: int = 7,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Generate synthetic BTC-like price and funding series for offline testing and demo mode.
    Simulates ~15 crowded leverage buildup and liquidation flush events.
    """
    random_generator = np.random.default_rng(seed)
    date_index = pd.date_range("2021-01-01", periods=number_of_hours, freq="1h", tz="UTC")

    returns = random_generator.normal(0, 0.004, number_of_hours)
    funding = random_generator.normal(0.00005, 0.0002, number_of_hours)

    number_of_events = 15
    for _ in range(number_of_events):
        event_start = random_generator.integers(200, number_of_hours - 200)

        # Build-up: funding creeps positive, price drifts up
        for bar_idx in range(event_start, min(event_start + 72, number_of_hours)):
            funding[bar_idx] += 0.0004
            returns[bar_idx] += 0.001

        # Flush: sharp drop over ~24h, funding collapses
        for bar_idx in range(event_start + 72, min(event_start + 96, number_of_hours)):
            returns[bar_idx] -= 0.02
            funding[bar_idx] -= 0.001

        # Deceleration + reversion over the next 48h
        for bar_idx in range(event_start + 96, min(event_start + 144, number_of_hours)):
            returns[bar_idx] += 0.006
            funding[bar_idx] += 0.0001

    initial_price = 30000.0
    price_series = initial_price * np.exp(np.cumsum(returns))

    price_dataframe = pd.DataFrame({"close": price_series}, index=date_index)
    price_dataframe["open"] = price_dataframe["close"].shift(1).fillna(price_dataframe["close"].iloc[0])
    noise_high = random_generator.uniform(0, 0.002, number_of_hours)
    noise_low = random_generator.uniform(0, 0.002, number_of_hours)

    price_dataframe["high"] = price_dataframe[["open", "close"]].max(axis=1) * (1.0 + noise_high)
    price_dataframe["low"] = price_dataframe[["open", "close"]].min(axis=1) * (1.0 - noise_low)
    price_dataframe["volume"] = random_generator.uniform(100, 1000, number_of_hours)
    price_dataframe.index.name = "timestamp"

    # Funding posts every 8 hours
    funding_index = date_index[::8]
    funding_values = funding[::8][: len(funding_index)]
    funding_dataframe = pd.DataFrame({"fundingRate": funding_values}, index=funding_index)
    funding_dataframe.index.name = "timestamp"

    return price_dataframe, funding_dataframe
