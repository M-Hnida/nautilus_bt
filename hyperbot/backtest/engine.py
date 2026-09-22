#!/usr/bin/env python3
"""
Shared NautilusTrader Backtest Wiring
=====================================
Common instrument factory, historical bar loader, and universe definition
shared by the PCA sprinter and Propr Classic 1-Step backtests.
"""

from __future__ import annotations

from decimal import Decimal
import logging
from typing import Dict, List, Tuple
import pandas as pd

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId, Symbol
from nautilus_trader.model.instruments import CryptoPerpetual
from nautilus_trader.model.objects import Currency, Money, Price, Quantity

from vectorflow.core.paths import get_data_path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("NautilusBacktest")

SYMBOLS: Tuple[str, ...] = (
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "DOGEUSDT", "AVAXUSDT",
    "NEARUSDT", "LINKUSDT", "BNBUSDT", "ADAUSDT", "APTUSDT",
)


def create_crypto_perpetual(symbol: str, venue_str: str = "BYBIT") -> CryptoPerpetual:
    """Create a linear USDT-margined CryptoPerpetual instrument for NautilusTrader."""
    base_sym = symbol.replace("USDT", "")
    inst_id_str = f"{symbol}-PERP.{venue_str}"

    base = Currency.from_str(base_sym)
    usdt = Currency.from_str("USDT")

    return CryptoPerpetual(
        instrument_id=InstrumentId.from_str(inst_id_str),
        raw_symbol=Symbol(symbol),
        base_currency=base,
        quote_currency=usdt,
        settlement_currency=usdt,
        is_inverse=False,
        price_precision=4,
        size_precision=4,
        price_increment=Price.from_str("0.0001"),
        size_increment=Quantity.from_str("0.0001"),
        ts_event=0,
        ts_init=0,
        max_quantity=Quantity.from_str("100000.0000"),
        min_quantity=Quantity.from_str("0.0001"),
        min_notional=Money(5.00, usdt),
        max_price=Price.from_str("500000.00"),
        min_price=Price.from_str("0.0001"),
        margin_init=Decimal("0.10"),  # 10x max leverage
        margin_maint=Decimal("0.05"),
        maker_fee=Decimal("0.0002"),
        taker_fee=Decimal("0.00055"),  # 5.5 bps fee
    )


def load_nautilus_bars(
    symbols: Tuple[str, ...] = SYMBOLS,
    timeframe: str = "1D",
    venue_str: str = "BYBIT",
) -> Tuple[Dict[str, List[Bar]], Dict[str, Dict[pd.Timestamp, float]]]:
    """Load historical data (1D or 1H) and convert into native Nautilus Bar objects and fundings."""
    nautilus_bars: Dict[str, List[Bar]] = {}
    funding_lookup: Dict[str, Dict[pd.Timestamp, float]] = {}
    tf_upper = timeframe.upper()

    for sym in symbols:
        file_path = get_data_path(f"{sym}_1h_futures_with_funding.csv")
        if not file_path.is_file():
            raise FileNotFoundError(f"Missing data file: {file_path}")

        df = pd.read_csv(file_path, index_col=0, parse_dates=True)
        if not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index, utc=True)
        elif df.index.tz is None:
            df.index = df.index.tz_localize("UTC")

        inst_str = f"{sym}-PERP.{venue_str}"

        if tf_upper == "1H":
            bar_type = BarType.from_str(f"{inst_str}-1-HOUR-LAST-EXTERNAL")
            df_bars = df.dropna()
            funding_lookup[inst_str] = {ts: float(row["funding"]) for ts, row in df_bars.iterrows()}
        else:
            bar_type = BarType.from_str(f"{inst_str}-1-DAY-LAST-EXTERNAL")
            # Resample 1h to 1D daily bars with mean daily funding rate
            df_bars = df.resample("1D").agg({
                "open": "first",
                "high": "max",
                "low": "min",
                "close": "last",
                "volume": "sum",
                "funding": "mean",
            }).dropna()
            funding_lookup[inst_str] = {ts: float(row["funding"]) for ts, row in df_bars.iterrows()}

        bars_list: List[Bar] = []
        for ts, row in df_bars.iterrows():
            o = float(row["open"])
            h = max(float(row["high"]), o)
            lo = min(float(row["low"]), o)
            c = float(row["close"])
            h = max(h, c)
            lo = min(lo, c)
            v = max(float(row["volume"]), 0.0)

            ts_ns = int(ts.timestamp() * 1e9)

            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{o:.4f}"),
                high=Price.from_str(f"{h:.4f}"),
                low=Price.from_str(f"{lo:.4f}"),
                close=Price.from_str(f"{c:.4f}"),
                volume=Quantity.from_str(f"{min(v, 1_000_000.0):.4f}"),
                ts_event=ts_ns,
                ts_init=ts_ns,
            )
            bars_list.append(bar)

        nautilus_bars[inst_str] = bars_list

    return nautilus_bars, funding_lookup


def load_daily_nautilus_bars(
    symbols: Tuple[str, ...] = SYMBOLS,
    venue_str: str = "BYBIT",
) -> Tuple[Dict[str, List[Bar]], Dict[str, Dict[pd.Timestamp, float]]]:
    """Backwards-compatible alias for 1D bar loading."""
    return load_nautilus_bars(symbols, timeframe="1D", venue_str=venue_str)


__all__ = [
    "SYMBOLS",
    "create_crypto_perpetual",
    "load_daily_nautilus_bars",
    "load_nautilus_bars",
]
