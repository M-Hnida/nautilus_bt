#!/usr/bin/env python3
"""
General Strategy Quality Audit: Net Sharpe per Strategy
=========================================================
Runs EVERY registered strategy through its own production config and
reports net Sharpe / return / MaxDD / trades on the repo's common data
panel (Binance USDT-perp 1h with funding, 2023-09 -> 2026-09).

Conventions:
* Each strategy runs its OWN config (universe, params, fees, lag). The
  strategies apply their causal execution lag internally.
* vaa has no config in this repo; it is run with a crypto-only
  offensive/defensive split (offensive = 8 alts, defensive = BTC/ETH) and
  flagged as unconfigured.
* Sharpe is vectorbt's annualized Sharpe at the portfolio's configured
  frequency (fees and slippage included as configured).
* diversified_hold is a buy-and-hold BENCHMARK, not a signal -- reported
  for reference.

Purpose: single screen for the general quality ranking; the deletion rule
(Sharpe < 0.8) is decided by the user on these measured numbers.

Run: python scripts/run_strategy_sharpe_audit.py
"""

from __future__ import annotations

import logging
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

from vectorflow.core.config_manager import load_strategy_config
from vectorflow.core.data_loader import load_symbol as _load_symbol
from vectorflow.core.paths import get_data_path
from vectorflow.core.portfolio_builder import create_portfolio, get_available_strategies

logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
log = logging.getLogger("SharpeAudit")

# propr_classic_1step uses the prop_firm_multi_factor builder with its own config.
EXTRA_ENTRIES: List[Dict[str, str]] = [
    {"strategy": "prop_firm_multi_factor", "config": "propr_classic_1step",
     "label": "prop_firm (propr CPPI cfg)"},
]

VAA_FALLBACK_PARAMS: Dict[str, Any] = {
    "offensive_assets": ["SOLUSDT", "DOGEUSDT", "AVAXUSDT", "NEARUSDT", "LINKUSDT",
                         "BNBUSDT", "ADAUSDT", "APTUSDT"],
    "defensive_assets": ["BTCUSDT", "ETHUSDT"],
}


def _load_single(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index, utc=True)
    elif df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    return df.sort_index()


def load_config_data(config_name: str) -> Dict[str, pd.DataFrame]:
    config = load_strategy_config(config_name)
    data: Dict[str, pd.DataFrame] = {}
    for filename in config.get("csv_path", []):
        symbol = filename.replace("_1h_futures_with_funding.csv", "").replace(".csv", "")
        data[symbol] = _load_symbol(symbol)
    return data


def main() -> None:
    strategies = [s for s in get_available_strategies() if s != "strategy_template"]
    log.info("=" * 100)
    log.info("  GENERAL STRATEGY QUALITY AUDIT -- net Sharpe per strategy (own config, own fees)")
    log.info("=" * 100)

    rows = []
    for name in strategies:
        label = name
        config_name = name
        try:
            config = load_strategy_config(config_name)
            params = config.get("parameters", {})
            note = ""
        except FileNotFoundError:
            if name == "vaa":
                params = dict(VAA_FALLBACK_PARAMS)
                note = "no config in repo; crypto-only offensive/defensive fallback"
            else:
                params = {}
                note = "no config; module defaults"
        if name == "liquidation_flush":
            # liquidation_flush.yaml stores data under data.path, not csv_path.
            data = {"BTCUSDT": _load_single(get_data_path("BTCUSDT_1h_2024-2026.csv"))}
        elif name == "vaa":
            data = load_config_data("propr_classic_1step")
        else:
            try:
                data = load_config_data(config_name)
            except FileNotFoundError:
                data = load_config_data("propr_classic_1step")

        try:
            pf = create_portfolio(name, data, params)
            stats = pf.stats()
            sharpe = float(stats["Sharpe Ratio"]) if "Sharpe Ratio" in stats.index else float("nan")
            total_ret = float(stats["Total Return [%]"]) if "Total Return [%]" in stats.index else float("nan")
            maxdd = float(stats["Max Drawdown [%]"]) if "Max Drawdown [%]" in stats.index else float("nan")
            trades = int(stats["Total Trades"]) if "Total Trades" in stats.index else -1
            fee = params.get("fee_rate", params.get("fee", "default"))
            rows.append({"strategy": label, "n_assets": len(data), "fee": fee,
                         "sharpe": sharpe, "total_return_pct": total_ret,
                         "maxdd_pct": maxdd, "trades": trades, "note": note})
            log.info(f"  {label:<28} assets={len(data):<3} Sharpe={sharpe:>7.2f}  "
                     f"return={total_ret:>8.1f}%  MaxDD={maxdd:>7.1f}%  trades={trades:>6}  {note}")
        except Exception as error:
            rows.append({"strategy": label, "n_assets": len(data), "fee": "-",
                         "sharpe": float("nan"), "total_return_pct": float("nan"),
                         "maxdd_pct": float("nan"), "trades": -1,
                         "note": f"ERROR: {str(error)[:80]}"})
            log.info(f"  {label:<28} assets={len(data):<3} ERROR {str(error)[:90]}")

    for extra in EXTRA_ENTRIES:
        label = extra["label"]
        config = load_strategy_config(extra["config"])
        params = config.get("parameters", {})
        data = load_config_data(extra["config"])
        try:
            pf = create_portfolio(extra["strategy"], data, params)
            stats = pf.stats()
            sharpe = float(stats["Sharpe Ratio"])
            total_ret = float(stats["Total Return [%]"])
            maxdd = float(stats["Max Drawdown [%]"])
            trades = int(stats["Total Trades"])
            rows.append({"strategy": label, "n_assets": len(data), "fee": params.get("fee_rate", "-"),
                         "sharpe": sharpe, "total_return_pct": total_ret,
                         "maxdd_pct": maxdd, "trades": trades, "note": ""})
            log.info(f"  {label:<28} assets={len(data):<3} Sharpe={sharpe:>7.2f}  "
                     f"return={total_ret:>8.1f}%  MaxDD={maxdd:>7.1f}%  trades={trades:>6}")
        except Exception as error:
            log.info(f"  {label:<28} ERROR {str(error)[:90]}")

    log.info("=" * 100)
    log.info("  RANKING BY NET SHARPE (annualized, fees included as configured)")
    log.info("=" * 100)
    for row in sorted(rows, key=lambda r: (r["sharpe"] == float("nan"), -(r["sharpe"] if r["sharpe"] == r["sharpe"] else -99))):
        sharpe_str = f"{row['sharpe']:>7.2f}" if row["sharpe"] == row["sharpe"] else "    n/a"
        if row["strategy"] == "diversified_hold":
            verdict = "BENCHMARK (not a signal)"
        elif row["trades"] == 0:
            verdict = "DELETE (0 trades -- flat by design)"
        elif row["sharpe"] != row["sharpe"]:
            verdict = "DELETE (error)"
        elif row["sharpe"] >= 0.8:
            verdict = "KEEP"
        else:
            verdict = "DELETE (<0.8)"
        ret_str = f"{row['total_return_pct']:>8.1f}%" if row["total_return_pct"] == row["total_return_pct"] else "     n/a"
        log.info(f"  {row['strategy']:<28} {sharpe_str}   {verdict:<32} return={ret_str}  note={row['note']}")
    log.info("=" * 100)


if __name__ == "__main__":
    main()
