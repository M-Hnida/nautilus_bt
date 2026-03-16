"""
Data conversion utilities for NautilusTrader objects.

Pattern: Adapter
Converts NautilusTrader native objects to pandas DataFrames for analysis/plotting.
"""

import pandas as pd
from nautilus_trader.model.data import Bar


def bars_to_dataframe(bars: list[Bar]) -> pd.DataFrame:
    """
    Convert NautilusTrader Bar objects to a pandas DataFrame.

    Args:
        bars: List of Bar objects from cache.bars() or similar

    Returns:
        DataFrame with datetime index and OHLCV columns
    """
    if not bars:
        return pd.DataFrame()

    data = {
        "open": [b.open.as_double() for b in bars],
        "high": [b.high.as_double() for b in bars],
        "low": [b.low.as_double() for b in bars],
        "close": [b.close.as_double() for b in bars],
        "volume": [b.volume.as_double() for b in bars],
    }

    df = pd.DataFrame(data, index=pd.to_datetime([b.ts_event for b in bars], utc=True))
    df.index.name = "timestamp"
    return df
