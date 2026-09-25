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
from vectorflow.validation.funding_ledger import aggregate_funding_rates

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


def resample_panels(
    data: Union[pd.DataFrame, Dict[str, pd.DataFrame]],
    timeframe: str = "1D",
    align: str = "intersection",
) -> Dict[str, pd.DataFrame]:
    """Resample a per-asset OHLCV+funding dataset to `timeframe`, aligned on one index.

    Single source of truth for the panel extraction that the strategies used to
    reimplement. That duplication is where the funding rate was aggregated 8x too high
    (see ``funding_ledger.aggregate_funding_rates``) -- one copy, one place to get it
    right.

    Returns ``{"close", "high", "low", "volume", "funding"}``. Every panel shares the
    close index AND the close's column names, so one panel can never silently fail to
    align with another (a ``close``/``funding`` name mismatch made funding a no-op on
    one input path).

    Conventions: close=last, high=max, low=min, volume=sum, funding=one rate per 8h
    settlement (never a raw hourly row sum). For a dict of per-asset frames, the panels
    are aligned on the intersection of the closes (``dropna``), high/low are
    forward-filled and volume/funding zero-filled. A pre-aligned wide close panel has no
    OHLC or funding data available, so volume defaults to 1.0 and funding to 0.0.

    ``align="listed"`` keeps every bar where at least one asset trades and leaves NaN where an
    asset is not listed (point-in-time universes); the default intersection is unchanged.
    When a frame carries ``funding_settle`` (the rate settled at that hour, 0 elsewhere) the
    funding panel is its exact per-bar sum -- correct for 4h and 8h settlement intervals alike.
    Frames carrying ``quote_volume`` also yield a ``quote_volume`` panel.
    """
    if align not in ("intersection", "listed"):
        raise ValueError(f"align must be 'intersection' or 'listed', got {align!r}")
    freq_rule = timeframe.upper() if timeframe.lower() == "1d" else timeframe.lower()

    if isinstance(data, dict):
        quote_volumes_d: Dict[str, pd.Series] = {}
        opens_d: Dict[str, pd.Series] = {}
        closes_d: Dict[str, pd.Series] = {}
        highs_d: Dict[str, pd.Series] = {}
        lows_d: Dict[str, pd.Series] = {}
        volumes_d: Dict[str, pd.Series] = {}
        fundings_d: Dict[str, pd.Series] = {}

        for asset_name, asset_df in data.items():
            frame = asset_df.copy()
            if not isinstance(frame.index, pd.DatetimeIndex):
                frame.index = pd.to_datetime(frame.index, utc=True)
            elif frame.index.tz is None:
                frame.index = frame.index.tz_localize("UTC")

            close = frame["close"].resample(freq_rule).last()
            closes_d[asset_name] = close
            opens_d[asset_name] = frame["open"].resample(freq_rule).first() if "open" in frame else close.shift(1).fillna(close)
            highs_d[asset_name] = frame["high"].resample(freq_rule).max() if "high" in frame else close
            lows_d[asset_name] = frame["low"].resample(freq_rule).min() if "low" in frame else close
            volumes_d[asset_name] = (
                frame["volume"].resample(freq_rule).sum() if "volume" in frame else pd.Series(1.0, index=close.index)
            )
            if "funding_settle" in frame:
                fundings_d[asset_name] = frame["funding_settle"].resample(freq_rule).sum(min_count=1)
            elif "funding" in frame:
                fundings_d[asset_name] = aggregate_funding_rates(frame["funding"], freq_rule)
            else:
                fundings_d[asset_name] = pd.Series(0.0, index=close.index)
            if "quote_volume" in frame:
                quote_volumes_d[asset_name] = frame["quote_volume"].resample(freq_rule).sum(min_count=1)

        if align == "listed":
            closes = pd.DataFrame(closes_d).dropna(how="all")
            listed = closes.notna()
            panels = {
                "open": pd.DataFrame(opens_d).reindex(closes.index).where(listed),
                "close": closes,
                "high": pd.DataFrame(highs_d).reindex(closes.index).where(listed),
                "low": pd.DataFrame(lows_d).reindex(closes.index).where(listed),
                "volume": pd.DataFrame(volumes_d).reindex(closes.index).fillna(0.0).where(listed),
                "funding": pd.DataFrame(fundings_d).reindex(closes.index).fillna(0.0).where(listed),
            }
            if quote_volumes_d:
                panels["quote_volume"] = pd.DataFrame(quote_volumes_d).reindex(closes.index).where(listed)
            return panels

        closes = pd.DataFrame(closes_d).dropna()
        panels = {
            "open": pd.DataFrame(opens_d).reindex(closes.index).ffill(),
            "close": closes,
            "high": pd.DataFrame(highs_d).reindex(closes.index).ffill(),
            "low": pd.DataFrame(lows_d).reindex(closes.index).ffill(),
            "volume": pd.DataFrame(volumes_d).reindex(closes.index).fillna(0.0),
            "funding": pd.DataFrame(fundings_d).reindex(closes.index).fillna(0.0),
        }
        if quote_volumes_d:
            panels["quote_volume"] = pd.DataFrame(quote_volumes_d).reindex(closes.index).fillna(0.0)
        return panels

    if isinstance(data, pd.DataFrame):
        if "close" in data.columns:
            frame = data.copy()
            if not isinstance(frame.index, pd.DatetimeIndex):
                frame.index = pd.to_datetime(frame.index, utc=True)
            elif frame.index.tz is None:
                frame.index = frame.index.tz_localize("UTC")

            closes = frame[["close"]].resample(freq_rule).last().dropna()
            column = closes.columns[0]
            opens = (
                frame[["open"]].resample(freq_rule).first().reindex(closes.index)
                if "open" in frame
                else closes.shift(1).fillna(closes)
            )
            highs = frame[["high"]].resample(freq_rule).max().reindex(closes.index) if "high" in frame else closes
            lows = frame[["low"]].resample(freq_rule).min().reindex(closes.index) if "low" in frame else closes
            volumes = (
                frame["volume"].resample(freq_rule).sum().to_frame(column).reindex(closes.index)
                if "volume" in frame
                else pd.DataFrame(1.0, index=closes.index, columns=closes.columns)
            )
            fundings = (
                aggregate_funding_rates(frame["funding"], freq_rule).to_frame(column).reindex(closes.index)
                if "funding" in frame
                else pd.DataFrame(0.0, index=closes.index, columns=closes.columns)
            )
            return {
                "open": opens,
                "close": closes,
                "high": highs,
                "low": lows,
                "volume": volumes.fillna(0.0),
                "funding": fundings.fillna(0.0),
            }

        closes = data.copy()
        return {
            "open": closes.shift(1).fillna(closes),
            "close": closes,
            "high": closes,
            "low": closes,
            "volume": pd.DataFrame(1.0, index=closes.index, columns=closes.columns),
            "funding": pd.DataFrame(0.0, index=closes.index, columns=closes.columns),
        }

    raise TypeError(f"Unsupported data type: {type(data)}. Must be DataFrame or Dict[str, DataFrame].")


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
