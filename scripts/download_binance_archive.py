#!/usr/bin/env python3
"""Survivorship-aware Binance USDT-M perp history from the public archive (data.binance.vision).

1. Lists every USDT-M perpetual the archive has ever held (delisted ones included).
2. Downloads monthly 1d klines for all of them and ranks liquidity by trailing 30-day quote volume.
3. Candidates = every symbol in the top `--top` at any month-end since `--start`.
4. Downloads 1h klines + funding for the candidates into data/binance_um/ in the repo's
   standard per-symbol CSV format (`FUNDING_CSV_TEMPLATE`), plus:
     quote_volume     -- for point-in-time liquidity universes
     funding_settle   -- the rate settled at that hour (0 elsewhere); exact for 4h/8h intervals
   `funding` keeps the existing convention (last settled rate carried forward per hour).

    python scripts/download_binance_archive.py [--start 2020-01] [--top 60] [--workers 16]

Resumable: finished symbols are skipped. No API key; read-only public files.
"""

from __future__ import annotations

import argparse
import sys
import io
import re
import zipfile
from concurrent.futures import ThreadPoolExecutor
from typing import List, Optional

import pandas as pd
import requests

from vectorflow.core.data_loader import FUNDING_CSV_TEMPLATE
from vectorflow.core.paths import DATA_DIRECTORY

LISTING = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
ARCHIVE = "https://data.binance.vision/data/futures/um"
OUT_DIR = DATA_DIRECTORY / "binance_um"
KLINE_COLS = ["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume",
              "trades", "taker_base", "taker_quote", "ignore"]

session = requests.Session()
session.mount("https://", requests.adapters.HTTPAdapter(pool_connections=64, pool_maxsize=64, max_retries=3))


def list_keys(prefix: str) -> set[str]:
    """File names under an archive prefix (one listing call instead of probing for 404s)."""
    names, marker = set(), ""
    while True:
        r = session.get(LISTING, params={"prefix": prefix, "marker": marker}, timeout=60)
        r.raise_for_status()
        keys = re.findall(r"<Key>([^<]+)</Key>", r.text)
        names.update(k.rsplit("/", 1)[-1] for k in keys if k.endswith(".zip"))
        if "<IsTruncated>true</IsTruncated>" not in r.text or not keys:
            return names
        marker = keys[-1]


def list_usdt_perps() -> List[str]:
    symbols, marker = [], ""
    while True:
        r = session.get(LISTING, params={"delimiter": "/", "prefix": "data/futures/um/monthly/klines/",
                                         "marker": marker}, timeout=60)
        r.raise_for_status()
        symbols += re.findall(r"<Prefix>data/futures/um/monthly/klines/([^/]+)/</Prefix>", r.text)
        if "<IsTruncated>true</IsTruncated>" not in r.text:
            return sorted(s for s in symbols if s.endswith("USDT") and "_" not in s)
        marker = re.findall(r"<NextMarker>([^<]+)</NextMarker>", r.text)[0]


def fetch_csv(url: str) -> Optional[pd.DataFrame]:
    """One archive zip as a DataFrame; None when the file does not exist (not listed that period)."""
    r = session.get(url, timeout=60)
    if r.status_code == 404:
        return None
    r.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        raw = z.read(z.namelist()[0]).decode()
    first = raw.split("\n", 1)[0]
    has_header = not first[:1].isdigit()
    return pd.read_csv(io.StringIO(raw), header=0 if has_header else None)


def periods(start: str) -> tuple[list[str], list[str]]:
    """Monthly periods up to last complete month, plus daily dates of the current month."""
    today = pd.Timestamp.now(tz="UTC").normalize()
    months = [p.strftime("%Y-%m") for p in pd.period_range(start, (today - pd.offsets.MonthBegin(1)).strftime("%Y-%m"), freq="M")
              if p < today.to_period("M")]
    days = [d.strftime("%Y-%m-%d") for d in pd.date_range(today.replace(day=1), today - pd.Timedelta(days=1))]
    return months, days


def klines(symbol: str, interval: str, months: list[str], days: list[str]) -> pd.DataFrame:
    frames = []
    have = list_keys(f"data/futures/um/monthly/klines/{symbol}/{interval}/")
    for m in months:
        name = f"{symbol}-{interval}-{m}.zip"
        if name in have and (df := fetch_csv(f"{ARCHIVE}/monthly/klines/{symbol}/{interval}/{name}")) is not None:
            frames.append(df)
    have_daily = list_keys(f"data/futures/um/daily/klines/{symbol}/{interval}/{symbol}-{interval}-{days[0][:7]}") if days else set()
    for d in days:
        name = f"{symbol}-{interval}-{d}.zip"
        if name in have_daily and (df := fetch_csv(f"{ARCHIVE}/daily/klines/{symbol}/{interval}/{name}")) is not None:
            frames.append(df)
    if not frames:
        return pd.DataFrame(columns=KLINE_COLS)
    out = pd.concat([f.set_axis(KLINE_COLS, axis=1) for f in frames], ignore_index=True)
    out["open_time"] = pd.to_datetime(out["open_time"].astype("int64"), unit="ms", utc=True)
    return out.drop_duplicates("open_time").sort_values("open_time")


def funding(symbol: str, months: list[str]) -> pd.DataFrame:
    have = list_keys(f"data/futures/um/monthly/fundingRate/{symbol}/")
    frames = [f for m in months if f"{symbol}-fundingRate-{m}.zip" in have and (f := fetch_csv(
        f"{ARCHIVE}/monthly/fundingRate/{symbol}/{symbol}-fundingRate-{m}.zip")) is not None]
    if not frames:
        return pd.DataFrame(columns=["calc_time", "funding_interval_hours", "last_funding_rate"])
    out = pd.concat(frames, ignore_index=True)
    # Settlement stamps carry a few ms of jitter after the hour.
    out["calc_time"] = pd.to_datetime(out["calc_time"].astype("int64"), unit="ms", utc=True).dt.floor("h")
    return out.drop_duplicates("calc_time", keep="last").sort_values("calc_time")


def daily_liquidity(symbol: str, months: list[str], days: list[str]) -> Optional[pd.DataFrame]:
    path = OUT_DIR / "daily" / f"{symbol}.csv"
    if path.is_file():
        return pd.read_csv(path, index_col=0, parse_dates=True)
    k = klines(symbol, "1d", months, days)
    if k.empty:
        return None
    df = k.set_index("open_time")[["close", "quote_volume"]].astype(float)
    df.to_csv(path)
    return df


def hourly(symbol: str, months: list[str], days: list[str]) -> str:
    path = OUT_DIR / FUNDING_CSV_TEMPLATE.format(symbol=symbol)
    if path.is_file():
        return f"{symbol}: cached"
    k = klines(symbol, "1h", months, days)
    if k.empty:
        return f"{symbol}: no hourly data"
    df = k.set_index("open_time")[["open", "high", "low", "close", "volume", "quote_volume"]].astype(float)
    df.index.name = "timestamp"
    f = funding(symbol, months)
    settle = pd.Series(0.0, index=df.index)
    if len(f):
        rates = f.set_index("calc_time")["last_funding_rate"].astype(float)
        rates = rates[rates.index.isin(df.index)]
        settle.loc[rates.index] = rates.to_numpy()
        df["funding"] = rates.reindex(df.index).ffill().fillna(0.0)
    else:
        df["funding"] = 0.0
    df["funding_settle"] = settle
    df["return_1h"] = df["close"].pct_change().fillna(0.0)
    df.to_csv(path)
    return f"{symbol}: {len(df)} bars {df.index[0]:%Y-%m-%d} -> {df.index[-1]:%Y-%m-%d}, {int((settle != 0).sum())} settlements"


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2020-01")
    parser.add_argument("--top", type=int, default=60)
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()
    (OUT_DIR / "daily").mkdir(parents=True, exist_ok=True)
    months, days = periods(args.start)

    symbols = list_usdt_perps()
    print(f"{len(symbols)} USDT-M perps in the archive; {len(months)} months + {len(days)} days", flush=True)
    with ThreadPoolExecutor(args.workers) as pool:
        liquidity = dict(zip(symbols, pool.map(lambda s: daily_liquidity(s, months, []), symbols)))
    qv = pd.DataFrame({s: d["quote_volume"] for s, d in liquidity.items() if d is not None and len(d)})
    trailing = qv.rolling(30, min_periods=20).sum()
    month_ends = trailing.resample("ME").last()
    ranks = month_ends.rank(axis=1, ascending=False)
    candidates = sorted(ranks.columns[(ranks <= args.top).any()])
    pd.Series(candidates).to_csv(OUT_DIR / f"candidates_top{args.top}.csv", index=False, header=False)
    trailing.to_csv(OUT_DIR / "trailing_30d_quote_volume.csv")
    print(f"{len(candidates)} symbols were in the top {args.top} by 30d quote volume at some month-end", flush=True)

    with ThreadPoolExecutor(args.workers) as pool:
        for line in pool.map(lambda s: hourly(s, months, days), candidates):
            print(line, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
