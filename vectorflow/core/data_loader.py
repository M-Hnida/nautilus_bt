#!/usr/bin/env python3
"""
Robust and clean OHLCV data loader for CSV files.
Parses CSV files, enforces datetime indexes, standardizes column names,
and integrates funding rate feeds.
"""

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union
import pandas as pd

from vectorflow.core.paths import get_data_path

REQUIRED_COLUMNS = ["open", "high", "low", "close"]
STANDARD_COLUMNS = ["open", "high", "low", "close", "volume"]

#: Core research universe: the liquid USDT-perp majors with full 3-year history.
#: Callers with a wider or narrower book should pass `symbols` explicitly.
DEFAULT_UNIVERSE: List[str] = [
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "DOGEUSDT", "AVAXUSDT",
    "NEARUSDT", "LINKUSDT", "BNBUSDT", "ADAUSDT", "APTUSDT",
]

#: Filename template for the hourly futures series that carries a funding column.
FUNDING_CSV_TEMPLATE = "{symbol}_1h_futures_with_funding.csv"


def load_ohlc_csv(
    file_path: Union[str, Path],
    start_date: Optional[Union[str, datetime]] = None,
    end_date: Optional[Union[str, datetime]] = None,
    delimiter: Optional[str] = None,
) -> pd.DataFrame:
    """
    Load OHLCV CSV data with robust timestamp parsing and standardized column names.

    Args:
        file_path: Path to CSV file (resolved via get_data_path if relative)
        start_date: Optional filter start date
        end_date: Optional filter end date
        delimiter: Optional CSV delimiter

    Returns:
        Clean DataFrame indexed by DatetimeIndex with lowercase column names.
    """
    resolved_path = get_data_path(str(file_path))
    if not resolved_path.is_file():
        raise FileNotFoundError(f"Data file not found: {file_path} (resolved to {resolved_path})")

    try:
        dataframe = pd.read_csv(
            resolved_path,
            sep=delimiter if delimiter else None,
            index_col=0,
            parse_dates=True,
            engine="c" if delimiter == "," else "python",
        )
    except Exception as error:
        raise ValueError(f"Failed to parse CSV file at {resolved_path}: {error}") from error

    # Standardize column names to lowercase
    dataframe.columns = [str(col).strip().lower() for col in dataframe.columns]

    # Ensure index is DatetimeIndex
    if not isinstance(dataframe.index, pd.DatetimeIndex):
        try:
            dataframe.index = pd.to_datetime(dataframe.index, utc=True, format="ISO8601")
        except (ValueError, TypeError):
            dataframe.index = pd.to_datetime(dataframe.index, utc=True, format="mixed")
    elif dataframe.index.tz is None:
        dataframe.index = dataframe.index.tz_localize("UTC")

    # Validate required columns
    missing_columns = [col for col in REQUIRED_COLUMNS if col not in dataframe.columns]
    if missing_columns:
        raise ValueError(f"File {resolved_path} is missing required OHLC columns: {missing_columns}")

    # Remove duplicates and sort by timestamp
    dataframe = dataframe[~dataframe.index.duplicated(keep="first")]
    dataframe = dataframe.sort_index()

    # Apply date filters
    if start_date is not None:
        start_timestamp = pd.to_datetime(start_date, utc=True)
        dataframe = dataframe[dataframe.index >= start_timestamp]

    if end_date is not None:
        end_timestamp = pd.to_datetime(end_date, utc=True)
        dataframe = dataframe[dataframe.index <= end_timestamp]

    if dataframe.empty:
        raise ValueError(f"No data points remain for {resolved_path} after applying date filters.")

    return dataframe


def load_ohlc_with_funding_csv(
    file_path: Union[str, Path],
    start_date: Optional[Union[str, datetime]] = None,
    end_date: Optional[Union[str, datetime]] = None,
) -> pd.DataFrame:
    """
    Load OHLCV CSV that also contains a 'funding' or 'fundingrate' column.
    """
    dataframe = load_ohlc_csv(file_path, start_date=start_date, end_date=end_date)
    if "fundingrate" in dataframe.columns and "funding" not in dataframe.columns:
        dataframe.rename(columns={"fundingrate": "funding"}, inplace=True)

    return dataframe


# =============================================================================
# Data-shape adapters
# -----------------------------------------------------------------------------
# Strategies are fed one of three shapes depending on the config:
#   - a single OHLC DataFrame        (one CSV)
#   - a dict {symbol: OHLC DataFrame} (multiple CSVs)
#   - a wide close-price panel        (columns = assets)
# These helpers let any strategy accept any of the three without special-casing
# in the engine. They are intentionally tiny and pure.
# =============================================================================


def symbol_from_path(file_path: Union[str, Path]) -> str:
    """Derive a symbol label from a CSV filename (BTCUSDT_1h_...csv -> BTCUSDT)."""
    return Path(file_path).stem.split("_")[0]


def to_close_panel(data: Union[pd.DataFrame, Dict[str, pd.DataFrame]]) -> pd.DataFrame:
    """Normalize any supported data shape into a wide DataFrame of close prices."""
    if isinstance(data, pd.DataFrame):
        # Single OHLC frame -> one-column panel; already-wide panel -> passthrough.
        return data[["close"]] if "close" in data.columns else data

    if isinstance(data, dict):
        closes: Dict[str, pd.Series] = {}
        for symbol, frame in data.items():
            if isinstance(frame, pd.Series):
                closes[symbol] = frame
            elif isinstance(frame, pd.DataFrame) and "close" in frame.columns:
                closes[symbol] = frame["close"]
            else:
                raise TypeError(f"Cannot extract a close series for '{symbol}' from {type(frame)}.")
        # Align on the common timestamp intersection: cross-sectional strategies
        # require every asset to be present at each bar.
        return pd.DataFrame(closes).sort_index().dropna()

    raise TypeError(f"Unsupported data type for close panel: {type(data)}.")


def to_ohlc(data: Union[pd.DataFrame, Dict[str, pd.DataFrame]], symbol: Optional[str] = None) -> pd.DataFrame:
    """Normalize any supported data shape into a single OHLC DataFrame."""
    if isinstance(data, pd.DataFrame):
        return data

    if isinstance(data, dict):
        if symbol is not None and symbol in data:
            return data[symbol]
        return next(iter(data.values()))

    raise TypeError(f"Unsupported data type for OHLC frame: {type(data)}.")


def slice_data(data: Any, start_index: int, end_index: int) -> Any:
    """Positional slice that works for a single DataFrame or a dict of frames."""
    if isinstance(data, pd.DataFrame):
        return data.iloc[start_index:end_index]
    if isinstance(data, dict):
        return {symbol: frame.iloc[start_index:end_index] for symbol, frame in data.items()}
    raise TypeError(f"Unsupported data type for slicing: {type(data)}.")


def data_length(data: Any) -> int:
    """Number of bars in a single DataFrame or a dict of frames."""
    if isinstance(data, pd.DataFrame):
        return len(data)
    if isinstance(data, dict):
        return len(next(iter(data.values())))
    raise TypeError(f"Unsupported data type for length: {type(data)}.")


def data_index(data: Any) -> pd.DatetimeIndex:
    """DatetimeIndex of a single DataFrame or a dict of frames."""
    frame = data if isinstance(data, pd.DataFrame) else next(iter(data.values()))
    return frame.index


# =============================================================================
# Universe loading
# -----------------------------------------------------------------------------
# Before this existed, 17 separate research scripts each re-implemented their own
# `load_universe` / `load_universe_data` / `load_dataset` helper around the same
# three lines: resolve the CSV, read it, normalise the index to UTC. These are the
# single canonical versions.
#
# Note on `load_ohlc_csv` reuse: that loader additionally standardises column names,
# enforces REQUIRED_COLUMNS and applies date filtering. Routing the universe loader
# through it would silently change the frame contract for existing callers, so this
# deliberately performs the plain read that the scripts it replaces performed. The
# only normalisation applied is the timezone-aware UTC DatetimeIndex they all shared.
# =============================================================================


def load_symbol(
    symbol: str,
    start_date: Optional[Union[str, datetime]] = None,
    end_date: Optional[Union[str, datetime]] = None,
) -> pd.DataFrame:
    """
    Load one hourly futures frame (OHLCV + funding) for a single symbol.

    Args:
        symbol: Base symbol, e.g. ``"BTCUSDT"``.
        start_date: Optional inclusive lower bound on the index.
        end_date: Optional inclusive upper bound on the index.

    Returns:
        DataFrame indexed by a timezone-aware UTC DatetimeIndex.

    Raises:
        FileNotFoundError: If the funding CSV for the symbol is missing.
    """
    file_path = get_data_path(FUNDING_CSV_TEMPLATE.format(symbol=symbol))
    if not file_path.is_file():
        raise FileNotFoundError(f"Dataset for {symbol} not found at {file_path}")

    dataframe = pd.read_csv(file_path, index_col=0, parse_dates=True)
    if not isinstance(dataframe.index, pd.DatetimeIndex):
        dataframe.index = pd.to_datetime(dataframe.index, utc=True)
    elif dataframe.index.tz is None:
        dataframe.index = dataframe.index.tz_localize("UTC")

    if start_date is not None:
        dataframe = dataframe.loc[dataframe.index >= pd.Timestamp(start_date, tz="UTC")]
    if end_date is not None:
        dataframe = dataframe.loc[dataframe.index <= pd.Timestamp(end_date, tz="UTC")]

    return dataframe


def load_universe(
    symbols: Optional[Sequence[str]] = None,
    start_date: Optional[Union[str, datetime]] = None,
    end_date: Optional[Union[str, datetime]] = None,
) -> Dict[str, pd.DataFrame]:
    """
    Load hourly futures frames (OHLCV + funding) for a universe of symbols.

    Args:
        symbols: Symbols to load. Defaults to :data:`DEFAULT_UNIVERSE`.
        start_date: Optional inclusive lower bound applied to every frame.
        end_date: Optional inclusive upper bound applied to every frame.

    Returns:
        ``{symbol: DataFrame}`` in the order requested. Frames are NOT aligned to a
        common index; callers that need a rectangular panel should use
        :func:`vectorflow.strategies.daily_multi_factor.extract_resampled_series`,
        which aligns on the intersection and drops incomplete assets.
    """
    universe = list(DEFAULT_UNIVERSE if symbols is None else symbols)
    return {
        symbol: load_symbol(symbol, start_date=start_date, end_date=end_date)
        for symbol in universe
    }
