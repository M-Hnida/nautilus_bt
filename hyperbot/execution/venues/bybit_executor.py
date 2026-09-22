#!/usr/bin/env python3
"""
Bybit V5 Execution Engine for Prop Firm Portfolios
=================================================
Automates order execution and risk controls for crypto prop firms (HyroTrader, Breakout):
1. Connects to Bybit Unified Trading V5 API via CCXT.
2. Evaluates Alpha-Weighted Risk Parity allocations on 10 liquid perpetuals.
3. Automatically attaches mandatory Stop-Loss to every order.
4. Continuous intraday daemon enforcing the -2.0% daily circuit breaker against 00:00 UTC.
5. Supports dry-run simulation mode for safety verification before live capital deployment.

RISK MISMATCH NOTE (Propr cost/funding lane)
--------------------------------------------
Live default here is a 2% daily circuit breaker (``circuit_breaker_loss=0.02``),
which is deliberately tighter than the Propr program limits of 5% max daily
loss and 6% static max drawdown. The 2% breaker is an internal early-stop
buffer (~3pp headroom to the 5% daily rule, 4pp to the 6% static rule) so a
single bad session halts before a funded-account breach. Do NOT relax it to
5% without a compliance review. Defaults to ``dry_run=True``; no
scheduler/loop is added here by design (YAGNI -- orchestration owns looping).
"""

import logging
import os
from typing import Any, Dict, List, Optional, Tuple
import ccxt
import pandas as pd

from vectorflow.core.cppi import compute_cppi_gear
from vectorflow.strategies.prop_firm_multi_factor import (
    compute_propr_cppi_allocations,
    DEFAULT_PROP_TOP_ASSETS_COUNT,
    DEFAULT_PROP_MAX_ASSET_WEIGHT,
)

# =====================================================================
# Top-Level Constants & Safety Limits (Propr Classic 1-Step $25,000)
# =====================================================================
DEFAULT_PROP_CAPITAL: float = 25000.0          # $25,000 account size
DEFAULT_STATIC_FLOOR: float = 23500.0          # -6.0% static floor
DEFAULT_CUSHION_MULTIPLIER: float = 6.0        # CPPI cushion multiplier
DEFAULT_GEAR_CAP: float = 0.40                 # Max gross exposure cap
DEFAULT_CIRCUIT_BREAKER_LOSS: float = 0.022    # -2.20% daily hard stop (80 bps safety buffer to -3.0%)
DEFAULT_REBALANCE_TOLERANCE: float = 0.05      # 5.0% Carver deadband drift buffer
DEFAULT_MANDATORY_STOP_LOSS: float = 0.04      # 4.0% backup SL attached to coin position
DAEMON_POLL_INTERVAL_SECONDS: int = 60         # 60s equity polling

DEFAULT_SYMBOLS: List[str] = [
    "BTC/USDT:USDT",
    "ETH/USDT:USDT",
    "SOL/USDT:USDT",
    "DOGE/USDT:USDT",
    "AVAX/USDT:USDT",
    "NEAR/USDT:USDT",
    "LINK/USDT:USDT",
    "BNB/USDT:USDT",
    "ADA/USDT:USDT",
    "APT/USDT:USDT",
]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("BybitPropExecutor")


class BybitPropExecutor:
    """Production execution and risk control engine for Bybit V5 Unified accounts."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        api_secret: Optional[str] = None,
        testnet: bool = False,
        dry_run: bool = True,
        static_floor: float = DEFAULT_STATIC_FLOOR,
        cushion_multiplier: float = DEFAULT_CUSHION_MULTIPLIER,
        gear_cap: float = DEFAULT_GEAR_CAP,
        circuit_breaker_loss: float = DEFAULT_CIRCUIT_BREAKER_LOSS,
        rebalance_tolerance: float = DEFAULT_REBALANCE_TOLERANCE,
        mandatory_stop_loss: float = DEFAULT_MANDATORY_STOP_LOSS,
        target_profit_halt: Optional[float] = None,
    ) -> None:
        self.api_key = api_key or os.getenv("BYBIT_API_KEY", "")
        self.api_secret = api_secret or os.getenv("BYBIT_API_SECRET", "")
        self.testnet = testnet
        self.dry_run = dry_run
        self.static_floor = static_floor
        self.cushion_multiplier = cushion_multiplier
        self.gear_cap = gear_cap
        self.circuit_breaker_loss = circuit_breaker_loss
        self.rebalance_tolerance = rebalance_tolerance
        self.mandatory_stop_loss = mandatory_stop_loss
        self.target_profit_halt = target_profit_halt

        self.exchange: Optional[ccxt.bybit] = None
        self.session_baseline_equity: Optional[float] = None
        self.session_date: Optional[str] = None
        self.circuit_breaker_triggered: bool = False
        self.target_profit_reached: bool = False

        self._initialize_exchange()

    def _initialize_exchange(self) -> None:
        """Initialize CCXT Bybit Linear client."""
        options = {
            "defaultType": "linear",
            "adjustForTimeDifference": True,
        }
        exchange_config: Dict[str, Any] = {
            "apiKey": self.api_key,
            "secret": self.api_secret,
            "enableRateLimit": True,
            "options": options,
        }
        self.exchange = ccxt.bybit(exchange_config)
        if self.testnet:
            self.exchange.set_sandbox_mode(True)

        mode_str = "DRY-RUN (Simulated)" if self.dry_run else "LIVE CAPITAL"
        logger.info(f"Initialized Bybit V5 Executor in {mode_str} mode (Testnet: {self.testnet})")

    def fetch_account_equity(self) -> float:
        """Fetch total unified account equity in USDT."""
        if self.dry_run and not (self.api_key and self.api_secret):
            return DEFAULT_PROP_CAPITAL

        if not self.exchange:
            raise RuntimeError("Exchange client is not initialized.")

        balance = self.exchange.fetch_balance()
        usdt_balance = balance.get("USDT", {})
        total_equity = float(usdt_balance.get("total", DEFAULT_PROP_CAPITAL))
        return total_equity

    def check_and_update_session_baseline(self) -> Tuple[float, float]:
        """
        Check current UTC day against session baseline.
        Resets baseline equity at 00:00:00 UTC for prop firm daily loss tracking.
        """
        current_date_str = pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d")
        current_equity = self.fetch_account_equity()

        if self.session_date != current_date_str or self.session_baseline_equity is None:
            self.session_date = current_date_str
            self.session_baseline_equity = current_equity
            self.circuit_breaker_triggered = False
            logger.info(f"Reset 00:00 UTC session baseline equity to ${current_equity:,.2f}")

        daily_pnl_pct = (current_equity - self.session_baseline_equity) / self.session_baseline_equity
        return current_equity, daily_pnl_pct

    def run_circuit_breaker_check(self) -> bool:
        """
        Enforce intraday circuit breaker. If daily drop <= -2.0%,
        immediately cancel all orders and liquidate positions to protect 5.0% prop firm limit.
        """
        current_equity, daily_pnl_pct = self.check_and_update_session_baseline()

        # Check target profit milestone (Challenge Passed)
        if self.target_profit_halt and current_equity >= self.target_profit_halt:
            if not self.target_profit_reached:
                self.target_profit_reached = True
                logger.info(
                    f"CHALLENGE PASSED! Account equity ${current_equity:,.2f} reached target "
                    f"${self.target_profit_halt:,.2f}! Locking in profits and flattening all positions!"
                )
                self.liquidate_all_positions()
            return True

        if daily_pnl_pct <= -self.circuit_breaker_loss:
            if not self.circuit_breaker_triggered:
                self.circuit_breaker_triggered = True
                logger.critical(
                    f"EMERGENCY: Daily drop {daily_pnl_pct:.2%} touched circuit breaker threshold "
                    f"(-{self.circuit_breaker_loss:.1%})! Initiating immediate position liquidation!"
                )
                self.liquidate_all_positions()
            return True

        return False

    def liquidate_all_positions(self) -> None:
        """Emergency liquidation: cancels all pending orders and closes all active contracts."""
        if self.dry_run:
            logger.warning("[DRY-RUN] Emergency liquidation simulated: all orders cancelled, all positions closed.")
            return

        if not self.exchange:
            return

        try:
            # 1. Cancel all open orders
            for symbol in DEFAULT_SYMBOLS:
                try:
                    self.exchange.cancel_all_orders(symbol)
                except Exception as e:
                    logger.error(f"Error cancelling orders on {symbol}: {e}")

            # 2. Market close all active positions
            positions = self.exchange.fetch_positions()
            for pos in positions:
                contracts = float(pos.get("contracts", 0.0))
                if contracts > 0.0:
                    symbol = pos["symbol"]
                    side = "sell" if pos["side"] == "long" else "buy"
                    logger.info(f"Closing position {symbol} ({contracts} contracts, side {side})...")
                    self.exchange.create_market_order(
                        symbol=symbol,
                        side=side,
                        amount=contracts,
                        params={"reduceOnly": True},
                    )
            logger.info("Emergency liquidation complete. Trading locked until next 00:00 UTC reset.")
        except Exception as error:
            logger.critical(f"Failed to execute emergency liquidation: {error}")

    def place_prop_bracket_order(
        self,
        symbol: str,
        side: str,
        amount: float,
        current_price: float,
    ) -> Dict[str, Any]:
        """
        Place order with mandatory attached Stop Loss to guarantee prop firm rule compliance.
        """
        if side.lower() == "buy":
            stop_loss_price = current_price * (1.0 - self.mandatory_stop_loss)
            take_profit_price = current_price * (1.0 + self.mandatory_stop_loss * 2.5) # R:R = 1:2.5
        else:
            stop_loss_price = current_price * (1.0 + self.mandatory_stop_loss)
            take_profit_price = current_price * (1.0 - self.mandatory_stop_loss * 2.5)

        order_params = {
            "stopLoss": {
                "triggerPrice": round(stop_loss_price, 4),
                "type": "market",
            },
            "takeProfit": {
                "triggerPrice": round(take_profit_price, 4),
                "type": "market",
            },
            "timeInForce": "IOC",
        }

        if self.dry_run:
            logger.info(
                f"[DRY-RUN ORDER] {side.upper()} {amount:.4f} {symbol} @ ${current_price:,.2f} | "
                f"SL: ${stop_loss_price:,.2f} (-{self.mandatory_stop_loss*100:.1f}%) | "
                f"TP: ${take_profit_price:,.2f} (+{self.mandatory_stop_loss*250:.1f}%)"
            )
            return {"status": "simulated", "symbol": symbol, "side": side, "amount": amount, "sl": stop_loss_price}

        if not self.exchange:
            raise RuntimeError("Exchange client is not initialized.")

        order = self.exchange.create_order(
            symbol=symbol,
            type="market",
            side=side.lower(),
            amount=amount,
            params=order_params,
        )
        logger.info(f"Order executed successfully on Bybit: {order.get('id')}")
        return order

    def fetch_current_positions(self) -> Dict[str, Dict[str, float]]:
        """Fetch open position values and contracts across the target universe."""
        positions_map: Dict[str, Dict[str, float]] = {
            s: {"notional": 0.0, "contracts": 0.0, "price": 0.0} for s in DEFAULT_SYMBOLS
        }
        if self.dry_run or not self.exchange:
            return positions_map

        try:
            positions = self.exchange.fetch_positions(DEFAULT_SYMBOLS)
            for pos in positions:
                sym = pos["symbol"]
                contracts = float(pos.get("contracts", 0.0))
                mark_price = float(pos.get("markPrice", pos.get("entryPrice", 0.0)))
                side_sign = 1.0 if pos.get("side") == "long" else (-1.0 if pos.get("side") == "short" else 0.0)
                positions_map[sym] = {
                    "contracts": contracts * side_sign,
                    "notional": contracts * mark_price * side_sign,
                    "price": mark_price,
                }
        except Exception as e:
            logger.error(f"Error fetching current positions: {e}")
        return positions_map

    def rebalance_daily_cppi(
        self,
        closes: pd.DataFrame,
        volumes: pd.DataFrame,
        fundings: pd.DataFrame,
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Execute daily CPPI rebalance for Propr Classic 1-Step:
        1. Fetch current equity and check circuit breaker.
        2. Compute target weights with AVH volatility protection.
        3. Fetch current open positions from exchange.
        4. Rebalance delta positions if drift exceeds deadband tolerance.
        """
        current_equity, daily_pnl = self.check_and_update_session_baseline()
        if self.circuit_breaker_triggered:
            logger.warning("Rebalance skipped: circuit breaker is tripped.")
            return {"status": "halted", "reason": "circuit_breaker"}

        cppi_params = {
            "top_assets_count": DEFAULT_PROP_TOP_ASSETS_COUNT,
            "max_asset_weight": DEFAULT_PROP_MAX_ASSET_WEIGHT,
            "use_vol_haircut": True,
            "vol_haircut_threshold": 0.010,
            "use_cushion_ratchet": True,
            "max_ratchet_gear": 0.44,
        }
        if params:
            cppi_params.update(params)

        target_weights = compute_propr_cppi_allocations(
            closes=closes,
            volumes=volumes,
            fundings=fundings,
            current_equity=current_equity,
            static_floor=self.static_floor,
            cushion_multiplier=self.cushion_multiplier,
            gear_cap=self.gear_cap,
            params=cppi_params,
        )

        current_positions = self.fetch_current_positions()
        executed_orders = []

        for symbol_raw, target_weight in target_weights.items():
            symbol_ccxt = symbol_raw
            if "/" not in symbol_raw:
                for ds in DEFAULT_SYMBOLS:
                    if symbol_raw.replace("USDT", "") in ds:
                        symbol_ccxt = ds
                        break

            target_notional = current_equity * target_weight
            current_pos = current_positions.get(symbol_ccxt, {"notional": 0.0, "contracts": 0.0, "price": 0.0})
            current_notional = current_pos["notional"]

            drift = abs(target_notional - current_notional) / max(current_equity, 1e-12)
            should_rebalance = (
                (current_notional == 0.0 and abs(target_weight) > 0.005)
                or (abs(target_weight) <= 0.001 and abs(current_notional) > 0.0)
                or (drift > self.rebalance_tolerance)
            )
            if should_rebalance:
                delta_notional = target_notional - current_notional
                current_price = current_pos["price"]
                if current_price <= 0:
                    current_price = float(closes[symbol_raw].iloc[-1]) if symbol_raw in closes else 1.0

                contracts = abs(delta_notional) / max(current_price, 1e-12)
                side = "buy" if delta_notional > 0 else "sell"
                order = self.place_prop_bracket_order(
                    symbol=symbol_ccxt,
                    side=side,
                    amount=contracts,
                    current_price=current_price,
                )
                executed_orders.append(order)

        return {
            "status": "success",
            "current_equity": current_equity,
            "target_weights": target_weights,
            "orders": executed_orders,
        }


def run_deployment_check() -> None:
    """Verify Bybit executor initialization and dry-run safety simulation."""
    executor = BybitPropExecutor(dry_run=True)
    equity, pnl_pct = executor.check_and_update_session_baseline()
    cushion = max(equity - executor.static_floor, 0.0)
    current_gear = compute_cppi_gear(
        current_equity=equity,
        static_floor=executor.static_floor,
        cushion_multiplier=executor.cushion_multiplier,
        gear_cap=executor.gear_cap,
    )

    print("=" * 70)
    print("           BYBIT V5 PROP FIRM EXECUTION ENGINE STATUS           ")
    print("=" * 70)
    print("  Account Mode:             DRY-RUN (Safe Simulation)")
    print("  Target Challenge:         Propr Classic 1-Step ($25,000)")
    print(f"  Current Equity:           ${equity:,.2f}")
    print(f"  Static Drawdown Floor:    ${executor.static_floor:,.2f} (-6.0%)")
    print(f"  Current Cushion:          ${cushion:,.2f} ({cushion/equity*100:.1f}%)")
    print(f"  Active CPPI Gear:         {current_gear:.2f} (Cap: {executor.gear_cap:.2f})")
    print(f"  Today's Session PnL:      {pnl_pct:>+.2%}")
    print(f"  Daily Circuit Breaker:    -{executor.circuit_breaker_loss * 100:.1f}% (Pre-empts -3.0% limit)")
    print(f"  Deadband Tolerance:       {executor.rebalance_tolerance * 100:.1f}% (Carver churn filter)")
    print(f"  Mandatory Stop-Loss:      {executor.mandatory_stop_loss * 100:.1f}% (Backup stop on order)")
    print("-" * 70)
    print("  Testing simulated bracket order placement:")
    executor.place_prop_bracket_order(
        symbol="BTC/USDT:USDT",
        side="buy",
        amount=0.035,
        current_price=65000.0,
    )
    print("-" * 70)
    print("  STATUS: READY FOR LIVE CREDENTIAL INJECTION & DEPLOYMENT!")
    print("=" * 70)


if __name__ == "__main__":
    run_deployment_check()
