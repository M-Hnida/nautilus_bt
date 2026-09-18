#!/usr/bin/env python3
"""
Prop Firm Automated Deployment & Execution CLI
==============================================
CLI interface to run the Bybit V5 execution engine for HyroTrader:
- Supports `--dry-run` (default) for zero-risk order simulation
- Supports `--live` for real capital execution
- Mode `--once`: executes immediate portfolio rebalance
- Mode `--daemon`: runs continuous 60s circuit breaker loop & 00:00 UTC daily rebalance
"""

import argparse
import time
import pandas as pd

from hyperbot.execution.venues.bybit_executor import BybitPropExecutor, DAEMON_POLL_INTERVAL_SECONDS


def main() -> None:
    parser = argparse.ArgumentParser(description="Bybit V5 Prop Firm Automated Deployment")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Execute real orders on Bybit (default is DRY-RUN simulation).",
    )
    parser.add_argument(
        "--testnet",
        action="store_true",
        help="Use Bybit testnet sandbox instead of mainnet.",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["once", "daemon"],
        default="once",
        help="'once' for immediate rebalance check, 'daemon' for 24/7 circuit breaker monitor.",
    )
    args = parser.parse_args()

    is_dry_run = not args.live

    print("=" * 72)
    print("        HYROTRADER BYBIT V5 AUTOMATED DEPLOYMENT ENGINE        ")
    print("=" * 72)
    print(f"  Execution Mode:     {'DRY-RUN (Safe Simulation)' if is_dry_run else 'LIVE CAPITAL EXECUTION'}")
    print(f"  Network:            {'Bybit Testnet' if args.testnet else 'Bybit Linear Mainnet'}")
    print(f"  Operational Loop:   {args.mode.upper()}")
    print("-" * 72)

    executor = BybitPropExecutor(
        testnet=args.testnet,
        dry_run=is_dry_run,
    )

    equity, pnl_pct = executor.check_and_update_session_baseline()
    print(f"  Current Account Equity:  ${equity:,.2f}")
    print(f"  Session PnL (00:00 UTC): {pnl_pct:>+.2%}")
    print(f"  Hard Circuit Breaker:    -{executor.circuit_breaker_loss * 100:.1f}%")
    print(f"  Mandatory Stop-Loss:     {executor.mandatory_stop_loss * 100:.1f}%")
    print("=" * 72)

    if args.mode == "once":
        # Run single rebalance cycle
        triggered = executor.run_circuit_breaker_check()
        if triggered:
            print("  [ALERT] Circuit breaker active. No new trades allowed today.")
        else:
            print("  [OK] Circuit breaker check passed. Portfolio ready for rebalance.")
            # Example simulated rebalance test
            executor.place_prop_bracket_order(
                symbol="BTC/USDT:USDT",
                side="buy",
                amount=0.035,
                current_price=65000.0,
            )

    elif args.mode == "daemon":
        print("  Starting 24/7 background circuit breaker daemon (polling every 60s)...")
        print("  Press Ctrl+C to terminate.")
        try:
            while True:
                triggered = executor.run_circuit_breaker_check()
                now_str = pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d %H:%M:%S UTC")
                status_str = "CIRCUIT BREAKER TRIGGERED" if triggered else "HEALTHY"
                print(f"  [{now_str}] Equity: ${executor.fetch_account_equity():,.2f} | Status: {status_str}")
                time.sleep(DAEMON_POLL_INTERVAL_SECONDS)
        except KeyboardInterrupt:
            print("\n  Daemon terminated cleanly by operator.")


if __name__ == "__main__":
    main()
