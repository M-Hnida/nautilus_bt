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
* **Point-in-time universes** (``alignment="listed"``). The index is the union of every
  symbol's bars; a symbol is listed (``tradable``) from its first to its last bar. Missing
  bars inside that span (archive holes) become flat bars at the previous close with zero volume
  so signals and marks stay continuous, but they are not ``quoted``: neither engine may trade a
  symbol on a bar that has no real print. Outside the span prices are NaN for signals and the
  engines see the symbol as unlisted. A symbol whose data ends before the panel does is
  treated as delisted: ``force_exit`` marks its last bar so both engines close it there.
* **Exact funding.** Files carrying ``funding_settle`` (the rate settled at that hour) are
  settled from it directly -- correct for 4h and 8h intervals; older files use the 8h-block
  convention above.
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
DELISTING_GAP = pd.Timedelta(days=1)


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
    tradable: np.ndarray             # bool (T, N): symbol listed at this bar (marked)
    quoted: np.ndarray               # bool (T, N): a real bar printed (orders allowed)
    force_exit: np.ndarray           # bool (T, N): last bar before a delisting
    quote_volume: Optional[np.ndarray] = None          # signal input when the source has it
    funding_settle_src: Optional[np.ndarray] = None    # settle rate stamped at the hour's OPEN (signal input)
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
            tradable=self.tradable[start:],
            quoted=self.quoted[start:],
            force_exit=self.force_exit[start:],
            quote_volume=None if self.quote_volume is None else self.quote_volume[start:],
            funding_settle_src=None if self.funding_settle_src is None else self.funding_settle_src[start:],
            meta=self.meta,
        )

    def engine_prices(self, t: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(close, low, high) at bar t with untradable symbols at 0 (they hold no position)."""
        mask = self.tradable[t]
        return (np.where(mask, self.close[t], 0.0), np.where(mask, self.low[t], 0.0),
                np.where(mask, self.high[t], 0.0))

    def frames(self, upto: Optional[int] = None) -> Dict[str, pd.DataFrame]:
        """Per-symbol OHLCV+funding frames indexed by OPEN time (the signal functions'
        input convention), optionally truncated to the first `upto` bars."""
        stop = self.n_bars if upto is None else int(upto)
        idx = self.open_time[:stop]
        frames = {}
        for j, sym in enumerate(self.symbols):
            listed = self.tradable[:stop, j]
            columns = {
                "open": self.open[:stop, j],
                "high": self.high[:stop, j],
                "low": self.low[:stop, j],
                "close": self.close[:stop, j],
                "volume": np.where(listed, self.volume[:stop, j], np.nan),
                "funding": np.where(listed, self.funding_raw[:stop, j], np.nan),
            }
            if self.funding_settle_src is not None:
                columns["funding_settle"] = np.where(listed, self.funding_settle_src[:stop, j], np.nan)
            if self.quote_volume is not None:
                columns["quote_volume"] = self.quote_volume[:stop, j]
            frames[sym] = pd.DataFrame(columns, index=idx)
        return frames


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


def _read_symbol(symbol: str, data_source: Optional[str] = None) -> pd.DataFrame:
    name = FUNDING_CSV_TEMPLATE.format(symbol=symbol)
    path = get_data_path(f"{data_source}/{name}" if data_source else name)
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
    keep = ["open", "high", "low", "close", "volume", "funding"]
    keep += [c for c in ("funding_settle", "quote_volume") if c in df]
    return df[keep]


def _resample_exec(df: pd.DataFrame, rule: pd.Timedelta, native: pd.Timedelta) -> pd.DataFrame:
    if rule == native:
        return df
    if rule < native or rule % native != pd.Timedelta(0):
        raise ValueError(f"exec_timeframe {rule} must be a multiple of the data resolution {native}")
    agg = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum", "funding": "last"}
    agg.update({c: "sum" for c in ("funding_settle", "quote_volume") if c in df})
    return df.resample(rule).agg(agg).dropna(subset=["close"])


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


def _listed_panel(frames: Dict[str, pd.DataFrame], exec_tf: pd.Timedelta) -> tuple[pd.DatetimeIndex, Dict[str, pd.DataFrame]]:
    """Union grid; each symbol forward-filled (flat bars) inside its own first..last bar."""
    first = min(f.index[0] for f in frames.values())
    last = max(f.index[-1] for f in frames.values())
    grid = pd.date_range(first, last, freq=exec_tf)
    out = {}
    for sym, f in frames.items():
        g = f.reindex(grid)
        inside = (grid >= f.index[0]) & (grid <= f.index[-1])
        gap = inside & g["close"].isna().to_numpy()
        g["quoted"] = inside & ~gap
        prev_close = g["close"].ffill()
        for col in ("open", "high", "low", "close"):
            g.loc[gap, col] = prev_close[gap]
        for col in [c for c in ("volume", "funding_settle", "quote_volume") if c in g]:
            g.loc[gap, col] = 0.0
        g.loc[gap, "funding"] = g["funding"].ffill()[gap]
        out[sym] = g
    return grid, out


def load_market(spec: RunSpec) -> MarketData:
    """Build the canonical execution panel for a run."""
    exec_tf = pd.Timedelta(spec.execution.exec_timeframe)
    source = {sym: _read_symbol(sym, spec.data_source) for sym in spec.universe}

    native = min(
        pd.Series(f.index).diff().dropna().mode().iloc[0] for f in source.values()
    )
    frames = {sym: _resample_exec(f, exec_tf, native) for sym, f in source.items()}

    if spec.alignment == "listed":
        index, frames = _listed_panel(frames, exec_tf)
    else:
        index = None
        for f in frames.values():
            index = f.index if index is None else index.intersection(f.index)
        if index is None or index.empty:
            raise ValueError("Universe has no common timestamps")
    if spec.data_start is not None:
        index = index[index >= spec.data_start]
    if spec.data_end is not None:
        index = index[index <= spec.data_end]
    if len(index) < 2:
        raise ValueError("Not enough bars in the requested window")

    open_time = pd.DatetimeIndex(index)
    close_time = open_time + exec_tf
    venue_specs = load_venue_specs(spec.execution.venue_specs_file)
    has_settle = all("funding_settle" in f for f in frames.values())
    has_qv = all("quote_volume" in f for f in frames.values())

    cols: Dict[str, List[np.ndarray]] = {k: [] for k in (
        "open", "high", "low", "close", "volume", "funding_raw", "funding_settle", "tradable", "quoted", "force_exit",
        "quote_volume", "funding_settle_src")}
    instruments: Dict[str, InstrumentSpec] = {}
    volume_scales: Dict[str, float] = {}
    for sym in spec.universe:
        f = frames[sym].reindex(open_time)
        listed = f["close"].notna().to_numpy()
        p_px = infer_precision(f[["open", "high", "low", "close"]].to_numpy().ravel())
        o, h, lo, c = (quantize(f[k].to_numpy(), p_px) for k in ("open", "high", "low", "close"))
        h = np.where(listed, np.fmax(h, np.fmax(o, c)), np.nan)
        lo = np.where(listed, np.fmin(lo, np.fmin(o, c)), np.nan)
        vol_raw = np.maximum(np.nan_to_num(f["volume"].to_numpy(dtype=np.float64)), 0.0)
        # Volumes beyond the Nautilus Quantity range are carried in units of 10^k base units;
        # both engines see the same scaled series (signals use volume changes, not levels).
        peak = float(np.max(vol_raw, initial=0.0))
        volume_scales[sym] = 1.0
        while peak / volume_scales[sym] >= QUANTITY_MAX:
            volume_scales[sym] *= 10.0
        vol_raw = vol_raw / volume_scales[sym]

        cols["open"].append(o)
        cols["high"].append(h)
        cols["low"].append(lo)
        cols["close"].append(c)
        cols["tradable"].append(listed)
        cols["quoted"].append(f["quoted"].fillna(False).to_numpy(dtype=bool) if "quoted" in f else listed)
        # Delisting: the symbol's data ends well before the panel's last bar (files downloaded a
        # few hours apart must not read as delistings).
        exit_mask = np.zeros(len(open_time), dtype=bool)
        if listed.any() and source[sym].index[-1] < index[-1] - DELISTING_GAP:
            exit_mask[np.flatnonzero(listed)[-1]] = True
        cols["force_exit"].append(exit_mask)
        cols["funding_raw"].append(f["funding"].fillna(0.0).to_numpy(dtype=np.float64))
        if has_settle:
            src = f["funding_settle"].fillna(0.0).to_numpy(dtype=np.float64)
            cols["funding_settle_src"].append(src)
            # A rate settled at S (stamped on the hour opening at S) is paid at the bar closing at S.
            settle = np.zeros(len(open_time))
            pos = close_time.searchsorted(open_time[src != 0.0], side="left")
            valid = pos < len(close_time)
            np.add.at(settle, pos[valid], src[src != 0.0][valid])
        else:
            # Settlement uses the full-resolution source column so exec resampling cannot
            # change the carry.
            raw_f = source[sym]["funding"] if exec_tf != native else frames[sym]["funding"]
            raw_f = raw_f[(raw_f.index >= open_time[0]) & (raw_f.index < close_time[-1])].dropna()
            settle = _settlement_rates(raw_f, close_time)
        cols["funding_settle"].append(np.where(listed, settle, 0.0))
        if has_qv:
            cols["quote_volume"].append(f["quote_volume"].to_numpy(dtype=np.float64))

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

    stack = {k: np.column_stack(v) for k, v in cols.items() if v}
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
        tradable=stack["tradable"].astype(bool),
        quoted=stack["quoted"].astype(bool),
        force_exit=stack["force_exit"].astype(bool),
        quote_volume=stack.get("quote_volume"),
        funding_settle_src=stack.get("funding_settle_src"),
        meta={"native_resolution": str(native), "alignment": spec.alignment,
              "volume_scale": {s: v for s, v in volume_scales.items() if v != 1.0}},
    )


__all__ = ["InstrumentSpec", "MarketData", "decimals_of", "infer_precision", "load_market", "quantize"]
