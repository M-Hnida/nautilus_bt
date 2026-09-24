#!/usr/bin/env python3
"""Snapshot Bybit V5 linear-perp lot constraints into config/venues/bybit_linear.yaml.

Public read-only endpoint (no key): GET /v5/market/instruments-info?category=linear.
Only symbols with a local data file are written, so the snapshot stays reviewable.
Both engines read this file through `vectorflow.sim.market.load_market`.
"""

from __future__ import annotations

import datetime as dt

import requests
import yaml

from vectorflow.core.data_loader import FUNDING_CSV_TEMPLATE
from vectorflow.core.paths import CONFIG_DIRECTORY, DATA_DIRECTORY

URL = "https://api.bybit.com/v5/market/instruments-info"


def fetch_linear_instruments() -> list[dict]:
    rows: list[dict] = []
    cursor = ""
    while True:
        response = requests.get(URL, params={"category": "linear", "limit": 1000, "cursor": cursor}, timeout=20)
        response.raise_for_status()
        body = response.json()
        if body.get("retCode") != 0:
            raise RuntimeError(f"Bybit error: {body.get('retMsg')}")
        rows.extend(body["result"]["list"])
        cursor = body["result"].get("nextPageCursor") or ""
        if not cursor:
            return rows


def main() -> int:
    local = {p.name.split("_")[0] for p in DATA_DIRECTORY.glob(FUNDING_CSV_TEMPLATE.format(symbol="*"))}
    symbols = {}
    for item in fetch_linear_instruments():
        if item["symbol"] not in local:
            continue
        lot = item["lotSizeFilter"]
        symbols[item["symbol"]] = {
            "qty_step": float(lot["qtyStep"]),
            "min_qty": float(lot["minOrderQty"]),
            "min_notional": float(lot.get("minNotionalValue", 5)),
            "tick_size": float(item["priceFilter"]["tickSize"]),
            "max_leverage": float(item["leverageFilter"]["maxLeverage"]),
        }
    out = CONFIG_DIRECTORY / "venues" / "bybit_linear.yaml"
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "source": URL + "?category=linear",
        "fetched_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "symbols": dict(sorted(symbols.items())),
    }
    with open(out, "w", encoding="utf-8") as handle:
        yaml.safe_dump(payload, handle, sort_keys=False)
    missing = sorted(local - set(symbols))
    print(f"Wrote {len(symbols)} symbols to {out}" + (f"; not listed on Bybit: {missing}" if missing else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
