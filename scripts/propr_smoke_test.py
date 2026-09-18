#!/usr/bin/env python3
"""Propr REST read-only operator probe (places ZERO orders, beta by default).

Chain: health -> health/services -> users/me -> challenge-attempts (discover
accountId) -> account (equity fields) -> positions -> orders -> leverage-limits.
Prints RAW JSON per endpoint so the operator can confirm real field names —
notably the SDK-attested-but-unverified GET /accounts/{id} equity fields.

Usage:
    $env:PROPR_API_KEY = "pk_live_..."   # required
    python scripts/propr_smoke_test.py            # beta
    python scripts/propr_smoke_test.py --live     # live (still read-only)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hyperbot.execution.venues.propr_executor import (
    PROPR_BETA_BASE_URL,
    PROPR_LIVE_BASE_URL,
    ProprAPIError,
    ProprRestClient,
)


def dump(label: str, payload) -> None:
    print(f"\n--- {label} ---")
    print(json.dumps(payload, indent=2, default=str)[:4000])


def main() -> int:
    parser = argparse.ArgumentParser(description="Read-only Propr REST probe (zero orders).")
    parser.add_argument("--live", action="store_true", help="Probe live instead of beta.")
    args = parser.parse_args()

    api_key = os.getenv("PROPR_API_KEY", "")
    if not api_key:
        print("ERROR: PROPR_API_KEY not set. Export it before probing; nothing was called.", file=sys.stderr)
        return 2
    base_url = PROPR_LIVE_BASE_URL if args.live else PROPR_BETA_BASE_URL
    print(f"Probing {base_url} (read-only, zero orders will be placed)...")

    client = ProprRestClient(api_key=api_key, base_url=base_url)
    try:
        dump("GET /health", client.health())
        dump("GET /health/services", client.health_services())
        dump("GET /users/me", client.get_user())
        account_id = client.setup()
        print(f"\nDiscovered accountId: {account_id}")
        dump("GET /accounts/{id} (SDK-ATTESTED, UNVERIFIED — confirm equity fields)",
             client.get_account())
        try:
            print(f"\nComputed equity (balance+uPnl+isoMargin): {client.get_account_equity()}")
        except Exception as exc:
            print(f"\nEquity computation NOT confirmed: {exc}")
        dump("GET /accounts/{id}/positions (RAW)", client.get_positions())
        dump("GET /accounts/{id}/orders (RAW)", client.get_orders())
        dump("GET /leverage-limits/effective", client.get_leverage_limits())
    except ProprAPIError as exc:
        print(f"\nAPI FAILURE: {exc}", file=sys.stderr)
        return 1
    print("\nProbe complete. Zero orders placed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
