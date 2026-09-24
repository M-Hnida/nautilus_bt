"""
Canonical market data shared by both engines.

Everything an engine could otherwise derive differently is fixed here, once:

* **Bars.** Aligned on the intersection of the universe's timestamps, cleaned so that
  high >= max(open, close) and low <= min(open, close) (Nautilus rejects anything else),
  and quantized to decimal precision with ``rint(x * 10^p) / 10^p``. That is the nearest
  double to the decimal, which is exactly what a Nautilus ``Price``/``Quantity`` returns,
  so both engines see bit-identical numbers.
* **Timestamps.** Source files are indexed by bar OPEN time. Engines act at bar CLOSE
  (``close_time = open_time + exec_timeframe``); a bar is never visible before it closes.
* **Funding.** One rate per 8h block (the block mean, as in
  ``vectorflow.validation.funding_ledger.aggregate_funding_rates``), settled at the block
  start S on the position held at S, BEFORE any fill stamped S, marked at the close of the
  bar ending at S. Longs pay a positive rate.
* **Lot constraints.** Per-symbol qty step / min qty / min notional from a venue spec file;
  missing symbols get a derived step and are flagged ``spec_source="derived"``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import yaml

from vectorflow.core.data_loader import FUNDING_CSV_TEMPLATE
from vectorflow.core.paths import CONFIG_DIRECTORY, get_data_path
from vectorflow.sim.spec import RunSpec
from vectorflow.validation.funding_ledger import FUNDING_BLOCK

# Nautilus fixed-point limits (standard-precision build): 9 decimals, u64 raw quantity.
MAX_PRECISION: int = 9
QUANTITY_MAX: float = 18_446_744_073.0


@dataclass(frozen=True)
class InstrumentSpec:
    symbol: str
    price_precision: int
    qty_step: float
    size_precision: int
    min_qty: float
    min_notional: float
    spec_source: str  # "venue_file" | "derived"


@dataclass
class MarketData:
    """Aligned execution-resolution panel. Arrays are (T bars, N symbols)."""

    symbols: List[str]
    open_time: pd.DatetimeIndex
    close_time: pd.DatetimeIndex
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray
    funding_raw: np.ndarray          # source funding column (per-row broadcast), signal input
    funding_settle: np.ndarray       # rate settled at close_time[t] (0 elsewhere)
    instruments: Dict[str, InstrumentSpec]
    exec_timeframe: pd.Timedelta
    meta: Dict[str, object] = field(default_factory=dict)

    @property
    def n_bars(self) -> int:
        return len(self.close_time)

    def slice(self, start: int) -> "MarketData":
        """Bars from index `start` on (signals are computed on the full panel beforehand)."""
        return MarketData(
            symbols=self.symbols,
            open_time=self.open_time[start:],
            close_time=self.close_time[start:],
            open=self.open[start:],
            high=self.high[start:],
            low=self.low[start:],
            close=self.close[start:],
            volume=self.volume[start:],
            funding_raw=self.funding_raw[start:],
            funding_settle=self.funding_settle[start:],
            instruments=self.instruments,
            exec_timeframe=self.exec_timeframe,
            meta=self.meta,
        )

    def frames(self, upto: Optional[int] = None) -> Dict[str, pd.DataFrame]:
        """Per-symbol OHLCV+funding frames indexed by OPEN time (the signal functions'
        input convention), optionally truncated to the first `upto` bars."""
        stop = self.n_bars if upto is None else int(upto)
        idx = self.open_time[:stop]
        return {
            sym: pd.DataFrame(
                {
                    "open": self.open[:stop, j],
                    "high": self.high[:stop, j],
                    "low": self.low[:stop, j],
                    "close": self.close[:stop, j],
                    "volume": self.volume[:stop, j],
                    "funding": self.funding_raw[:stop, j],
                },
                index=idx,
            )
            for j, sym in enumerate(self.symbols)
        }


def quantize(values: np.ndarray, precision: int) -> np.ndarray:
    """Nearest double to the `precision`-decimal value (matches Nautilus fixed-point)."""
    scale = 10.0 ** int(precision)
    return np.rint(np.asarray(values, dtype=np.float64) * scale) / scale


def infer_precision(values: np.ndarray, max_precision: int = MAX_PRECISION) -> int:
    """Smallest decimal precision that represents every value (to 1e-6 of a unit)."""
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    for p in range(max_precision + 1):
        scaled = finite * (10.0 ** p)
        if np.all(np.abs(scaled - np.rint(scaled)) < 1e-6 * np.maximum(1.0, np.abs(scaled) * 1e-9)):
            return p
    return max_precision


def decimals_of(step: float) -> int:
    exponent = Decimal(str(step)).normalize().as_tuple().exponent
    return max(0, -int(exponent))


def load_venue_specs(relative_path: Optional[str]) -> Dict[str, Dict[str, float]]:
    if not relative_path:
        return {}
    path = Path(relative_path)
    if not path.is_absolute():
        path = CONFIG_DIRECTORY / relative_path
    if not path.is_file():
        return {}
    with open(path, "r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    return dict(raw.get("symbols", {}))


def _read_symbol(symbol: str) -> pd.DataFrame:
    path = get_data_path(FUNDING_CSV_TEMPLATE.format(symbol=symbol))
    if not path.is_file():
        raise FileNotFoundError(f"Missing data file for {symbol}: {path}")
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    else:
        df.index = df.index.tz_convert("UTC")
    df = df[~df.index.duplicated(keep="first")].sort_index()
    if "funding" not in df:
        df["funding"] = 0.0
    return df[["open", "high", "low", "close", "volume", "funding"]]


def _resample_exec(df: pd.DataFrame, rule: pd.Timedelta, native: pd.Timedelta) -> pd.DataFrame:
    if rule == native:
        return df
    if rule < native or rule % native != pd.Timedelta(0):
        raise ValueError(f"exec_timeframe {rule} must be a multiple of the data resolution {native}")
    return df.resample(rule).agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum", "funding": "last"}
    ).dropna(subset=["close"])


def _settlement_rates(raw_funding: pd.Series, close_time: pd.DatetimeIndex) -> np.ndarray:
    """Rate settled at each close timestamp: 8h block mean, paid at block start."""
    per_block = raw_funding.resample(FUNDING_BLOCK, origin="start_day").mean().dropna()
    out = np.zeros(len(close_time), dtype=np.float64)
    if per_block.empty:
        return out
    # Settle at the first execution close at or after the block start.
    pos = close_time.searchsorted(per_block.index, side="left")
    valid = pos < len(close_time)
    np.add.at(out, pos[valid], per_block.to_numpy()[valid])
    return out


def load_market(spec: RunSpec) -> MarketData:
    """Build the canonical execution panel for a run."""
    exec_tf = pd.Timedelta(spec.execution.exec_timeframe)
    frames = {sym: _read_symbol(sym) for sym in spec.universe}

    native = min(
        pd.Series(f.index).diff().dropna().mode().iloc[0] for f in frames.values()
    )
    frames = {sym: _resample_exec(f, exec_tf, native) for sym, f in frames.items()}

    common = None
    for f in frames.values():
        common = f.index if common is None else common.intersection(f.index)
    if common is None or common.empty:
        raise ValueError("Universe has no common timestamps")
    if spec.data_start is not None:
        common = common[common >= spec.data_start]
    if spec.data_end is not None:
        common = common[common <= spec.data_end]
    if len(common) < 2:
        raise ValueError("Not enough bars in the requested window")

    open_time = pd.DatetimeIndex(common)
    close_time = open_time + exec_tf
    venue_specs = load_venue_specs(spec.execution.venue_specs_file)

    cols: Dict[str, List[np.ndarray]] = {k: [] for k in ("open", "high", "low", "close", "volume", "funding_raw", "funding_settle")}
    instruments: Dict[str, InstrumentSpec] = {}
    for sym in spec.universe:
        f = frames[sym].loc[open_time]
        p_px = infer_precision(f[["open", "high", "low", "close"]].to_numpy().ravel())
        o, h, lo, c = (quantize(f[k].to_numpy(), p_px) for k in ("open", "high", "low", "close"))
        h = np.maximum(h, np.maximum(o, c))
        lo = np.minimum(lo, np.minimum(o, c))
        vol_raw = np.maximum(f["volume"].to_numpy(dtype=np.float64), 0.0)
        if np.nanmax(vol_raw) >= QUANTITY_MAX:
            raise ValueError(f"{sym} volume exceeds the Nautilus Quantity range")

        cols["open"].append(o)
        cols["high"].append(h)
        cols["low"].append(lo)
        cols["close"].append(c)
        cols["funding_raw"].append(f["funding"].fillna(0.0).to_numpy(dtype=np.float64))
        # Settlement uses the full-resolution source column so exec resampling cannot
        # change the carry.
        raw_f = _read_symbol(sym)["funding"] if exec_tf != native else frames[sym]["funding"]
        raw_f = raw_f[(raw_f.index >= open_time[0]) & (raw_f.index < close_time[-1])]
        settle = _settlement_rates(raw_f, close_time)
        # A block that starts before the first bar closes cannot be settled on a position.
        cols["funding_settle"].append(settle)

        vs = venue_specs.get(sym)
        if vs:
            step = float(vs["qty_step"])
            instruments[sym] = InstrumentSpec(
                symbol=sym,
                price_precision=max(p_px, decimals_of(float(vs.get("tick_size", 10.0 ** -p_px)))),
                qty_step=step,
                size_precision=decimals_of(step),
                min_qty=float(vs.get("min_qty", step)),
                min_notional=float(vs.get("min_notional", spec.execution.min_notional)),
                spec_source="venue_file",
            )
        else:
            max_px = float(np.nanmax(c))
            exponent = int(np.clip(np.floor(np.log10(1.0 / max_px)), -MAX_PRECISION, 0))
            step = float(10.0 ** exponent)
            instruments[sym] = InstrumentSpec(
                symbol=sym,
                price_precision=p_px,
                qty_step=step,
                size_precision=decimals_of(step),
                min_qty=step,
                min_notional=spec.execution.min_notional,
                spec_source="derived",
            )
        # Nautilus requires bar volume precision == instrument size precision.
        cols["volume"].append(quantize(vol_raw, instruments[sym].size_precision))

    stack = {k: np.column_stack(v) for k, v in cols.items()}
    if not spec.execution.use_funding:
        stack["funding_settle"] = np.zeros_like(stack["funding_settle"])
    return MarketData(
        symbols=list(spec.universe),
        open_time=open_time,
        close_time=close_time,
        open=stack["open"],
        high=stack["high"],
        low=stack["low"],
        close=stack["close"],
        volume=stack["volume"],
        funding_raw=stack["funding_raw"],
        funding_settle=stack["funding_settle"],
        instruments=instruments,
        exec_timeframe=exec_tf,
        meta={"native_resolution": str(native)},
    )


__all__ = ["InstrumentSpec", "MarketData", "decimals_of", "infer_precision", "load_market", "quantize"]
