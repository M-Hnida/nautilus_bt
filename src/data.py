"""
Data loading utilities for finding and loading market data into BacktestEngine.
"""

from pathlib import Path
import logging
from typing import Any, List, Mapping, Optional, Tuple

from nautilus_trader.backtest.engine import BacktestEngine
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.data import BarType, BarSpecification, Bar
from nautilus_trader.model.enums import BarAggregation, PriceType, AggregationSource
from nautilus_trader.persistence.wranglers import BarDataWrangler

import pandas as pd

logger = logging.getLogger(__name__)

COMMON_CRYPTO_QUOTES = (
    "USDT",
    "USDC",
    "FDUSD",
    "BUSD",
    "TUSD",
    "USD",
    "BTC",
    "ETH",
    "BNB",
    "EUR",
)


def parse_timeframe(timeframe: str) -> Tuple[int, BarAggregation]:
    """Parse a timeframe string (e.g., '1h', '15m', 'D') into quantity and unit."""
    tf = timeframe.lower()
    if tf.endswith("h"):
        return int(tf[:-1]), BarAggregation.HOUR
    elif tf.endswith("m"):
        return int(tf[:-1]), BarAggregation.MINUTE
    elif tf.endswith("d") or tf == "d":
        quantity = int(tf[:-1]) if len(tf) > 1 else 1
        return quantity, BarAggregation.DAY
    elif tf.endswith("s"):
        return int(tf[:-1]), BarAggregation.SECOND
    else:
        # Fallback or assume minutes if just a number
        if tf.isdigit():
            return int(tf), BarAggregation.MINUTE
        return 1, BarAggregation.HOUR


def find_data_file(data_dir: Path, symbol: str, timeframe: str) -> Optional[Path]:
    """
    Find a data file for the given symbol and timeframe.

    Searches for files matching patterns like:
    - EURUSD_m15.csv
    - EURUSD_15m_2021-2025.csv
    """
    # Build pattern variants to handle naming inconsistencies
    patterns = [
        f"*{symbol}*{timeframe}*.csv",
    ]

    # Handle m15 vs 15m discrepancy
    if timeframe.startswith("m"):
        alt_tf = timeframe[1:] + "m"  # m15 -> 15m
        patterns.append(f"*{symbol}*{alt_tf}*.csv")
    elif timeframe[:-1].isdigit() and timeframe.endswith("m"):
        alt_tf = "m" + timeframe[:-1]  # 15m -> m15
        patterns.append(f"*{symbol}*{alt_tf}*.csv")

    candidates = []
    for pattern in patterns:
        candidates.extend(data_dir.glob(pattern))

    if not candidates:
        return None

    # Return largest file (prefer fuller datasets)
    candidates.sort(key=lambda p: p.stat().st_size, reverse=True)
    return candidates[0]


def infer_market_type(symbol: str, instrument_type: Optional[str] = None) -> str:
    """Infer which downloader to use for an instrument."""
    if instrument_type:
        return instrument_type.lower()

    symbol_upper = symbol.upper()
    if symbol_upper in {"BTCUSD", "ETHUSD"}:
        return "crypto"

    if symbol_upper.endswith("USDT"):
        return "crypto"

    if symbol_upper.startswith(("BTC", "ETH", "SOL", "XRP")):
        return "crypto"

    return "forex"


def format_download_symbol(symbol: str, market: str) -> str:
    """Format an instrument symbol for the configured downloader."""
    if market != "crypto" or "/" in symbol:
        return symbol

    symbol_upper = symbol.upper()
    for quote in COMMON_CRYPTO_QUOTES:
        if symbol_upper.endswith(quote) and len(symbol_upper) > len(quote):
            base = symbol_upper[: -len(quote)]
            return f"{base}/{quote}"

    return symbol_upper


def normalize_download_timeframe(timeframe: str, market: str) -> str:
    """Normalize timeframe strings to downloader-specific formats."""
    tf = timeframe.lower()
    if market != "forex":
        return tf

    if tf.startswith(("m", "h", "d")):
        return tf

    if tf.endswith(("m", "h", "d")) and tf[:-1].isdigit():
        return f"{tf[-1]}{tf[:-1]}"

    return tf


def _download_crypto_data(
    symbol: str,
    timeframe: str,
    days: int,
    exchange: str,
    output_dir: Path,
) -> Path:
    """Download crypto data using the configured exchange downloader."""
    from scripts.data_downloaders import CryptoDownloader

    downloader = CryptoDownloader(exchange_id=exchange, data_dir=output_dir)
    return downloader.download(symbol=symbol, timeframe=timeframe, days=days)


def _download_forex_data(
    symbol: str,
    timeframe: str,
    days: int,
    output_dir: Path,
) -> Path:
    """Download forex data using the Dukascopy downloader."""
    from scripts.data_downloaders import ForexDownloader

    downloader = ForexDownloader(data_dir=output_dir)
    return downloader.download(symbol=symbol, timeframe=timeframe, days=days)


def resolve_data_path(
    instrument_config: Mapping[str, Any],
    default_data_dir: Path = Path("data"),
) -> Optional[Path]:
    """
    Resolve an instrument data path and optionally auto-download when missing.

    Supported config shape on each instrument:
      autodownload:
        market: crypto | forex
        symbol: BTC/USDT   # optional override
        timeframe: 15m     # optional override
        days: 30
        exchange: binance  # crypto only
        output: data       # optional output directory override
    """
    symbol = str(instrument_config["symbol"])
    timeframe = str(instrument_config.get("timeframe", "1h"))

    explicit_data = instrument_config.get("data")
    explicit_path = Path(str(explicit_data)) if explicit_data else None
    if explicit_path and explicit_path.exists():
        return explicit_path

    search_dir = explicit_path.parent if explicit_path else default_data_dir
    discovered = find_data_file(search_dir, symbol, timeframe)
    if discovered and discovered.exists():
        return discovered

    autodownload_config = instrument_config.get("autodownload")
    if autodownload_config is None:
        return None

    if isinstance(autodownload_config, Mapping):
        autodownload = dict(autodownload_config)
    else:
        raise ValueError("instrument.autodownload must be a mapping")

    market = str(
        autodownload.get("market")
        or infer_market_type(symbol, instrument_config.get("type"))
    ).lower()
    download_symbol = str(
        autodownload.get("symbol") or format_download_symbol(symbol, market)
    )
    download_timeframe = normalize_download_timeframe(
        str(autodownload.get("timeframe", timeframe)),
        market,
    )
    days = int(autodownload.get("days", 30 if market == "crypto" else 365))

    output_value = autodownload.get("output")
    if output_value:
        output_dir = Path(str(output_value))
    elif explicit_path:
        output_dir = explicit_path.parent
    else:
        output_dir = default_data_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"Auto-downloading missing data for {symbol} "
        f"({market}, {download_timeframe}, {days} days)..."
    )

    if market == "crypto":
        exchange = str(autodownload.get("exchange", "binance"))
        return _download_crypto_data(
            symbol=download_symbol,
            timeframe=download_timeframe,
            days=days,
            exchange=exchange,
            output_dir=output_dir,
        )

    if market == "forex":
        return _download_forex_data(
            symbol=download_symbol,
            timeframe=download_timeframe,
            days=days,
            output_dir=output_dir,
        )

    raise ValueError(
        f"Unsupported autodownload market '{market}' for instrument {symbol}"
    )


def validate_bars_dataframe(df: pd.DataFrame, symbol: str) -> bool:
    """Validate raw bar data before processing."""
    if df.empty:
        return False

    # Chronological Check
    if not df.index.is_monotonic_increasing:
        logger.warning(f"Data for {symbol} is not strictly chronological. Sorting...")
        df.sort_index(inplace=True)

    # Validation
    try:
        if (df["high"] < df["low"]).any():
            logger.warning(f"Data for {symbol} contains bars where High < Low.")
        if (df["close"] > df["high"]).any():
            logger.warning(f"Data for {symbol} contains bars where Close > High.")
    except KeyError:
        # Columns might not exist in raw check but will be required later
        pass

    return True


def load_bars_from_csv(
    engine: BacktestEngine,
    instrument: Instrument,
    csv_path: Path,
    timeframe: str = "1h",
) -> int:
    """
    Load bars from CSV into the engine.
    """
    duration, agg = parse_timeframe(timeframe)

    # Create BarType
    bar_type = BarType(
        instrument.id,
        BarSpecification(duration, agg, PriceType.LAST),
        AggregationSource.EXTERNAL,
    )

    # Read CSV
    try:
        with open(csv_path, "r") as f:
            first_line = f.readline().strip()

        has_header = "timestamp" in first_line.lower() or "open" in first_line.lower()
        is_comma_sep = "," in first_line

        if is_comma_sep and has_header:
            # Standard Format
            df = pd.read_csv(csv_path)
            df.columns = df.columns.str.lower()

            # Find timestamp column (support multiple naming conventions)
            ts_col = None
            for col_name in ["timestamp", "time", "datetime", "date"]:
                if col_name in df.columns:
                    ts_col = col_name
                    break

            if ts_col is None:
                raise ValueError(
                    f"No timestamp column found. Available: {list(df.columns)}"
                )

            df[ts_col] = pd.to_datetime(df[ts_col], utc=True)
            df = df.set_index(ts_col)
            df.index.name = "timestamp"  # Normalize index name
        else:
            # MT4/MT5 Export Format (often space separated, no header)
            df = pd.read_csv(
                csv_path,
                sep=r"\s+",
                header=None,
                names=["date", "time", "open", "high", "low", "close", "volume"],
            )
            # Combine Date and Time
            df["timestamp"] = pd.to_datetime(
                df["date"].astype(str) + " " + df["time"].astype(str), utc=True
            )
            df = df.set_index("timestamp").drop(columns=["date", "time"])

        # Clean data - keep only OHLCV columns
        required_cols = ["open", "high", "low", "close", "volume"]

        # Filter to only required columns
        available_cols = [col for col in required_cols if col in df.columns]
        if len(available_cols) < 4:  # Need at least OHLC
            raise ValueError(f"Missing required columns. Found: {list(df.columns)}")

        df = df[available_cols].copy()

        # Convert to float64 (required by wrangler)
        for col in available_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")

        df = df.dropna()

        if not validate_bars_dataframe(df, str(instrument.id)):
            return 0

        # Process with wrangler
        wrangler = BarDataWrangler(bar_type=bar_type, instrument=instrument)
        bars: List[Bar] = wrangler.process(df)

        if not bars:
            return 0

        # Add to engine
        engine.add_data(bars)  # type: ignore
        return len(bars)

    except Exception as e:
        logger.error(f"Error loading {csv_path}: {e}")
        return 0
