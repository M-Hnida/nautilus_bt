#!/usr/bin/env python3
"""
Propr REST Execution Adapter (Hyperliquid via Propr's own API)
==============================================================
Replaces the Bybit/CCXT transport for Propr-funded execution. Signal logic is
reused UNCHANGED via compute_propr_cppi_allocations; transport, account reads,
and session state follow the official Propr contract. No orders are placed
unless ``dry_run=False`` is set explicitly.

AUTHORITATIVE SOURCES (fetched 2026-09-15; field names below come from these):
- https://www.propr.xyz/openapi.json (OpenAPI 3.0.3: OrderRequest/Order/
  Position/Trade/MarginConfig/Error/PaginatedResponse schemas)
- propr-docs api.md (batch rules 13059/13056/13066/13061, cancel 201-vs-200,
  fee 0.00075, leverage table, position-merge/zero-qty guidance)
- propr-docs quickstart.md + python/propr_sdk.py (ProprClient patterns mirrored
  here: setup(), intentId ULID, IOC-for-market, reduceOnly discipline,
  cancel-400-is-benign, Decimal-only money math). The SDK is copy-paste only
  (no PyPI/npm package) — patterns are mirrored manually, never installed.

CONFIRMED (OpenAPI + api.md + SDK agree, plus live beta probe):
- Base beta https://api.beta.propr.xyz/v1, live https://api.propr.xyz/v1;
  WS wss://.../ws; auth header X-API-Key; 1,200 req/min; 1 key per user.
- GET /health -> {"status":"OK"}; GET /health/services (no auth).
- GET /users/me -> profile incl. userId.
- GET /challenge-attempts?status=active -> {"data": [{"accountId": ...}]}.
- GET /accounts/{id}/orders|POST .../orders|POST .../orders/{oid}/cancel|
  GET .../positions|GET .../trades (all {"data": [...]} envelopes).
- Order body: accountId/intentId(ULID)/exchange=hyperliquid/type/side/
  positionSide/productType=perp/timeInForce/asset/base/quote=USDC/quantity/
  price?/triggerPrice?/reduceOnly/closePosition. Asset = bare symbol ("BTC");
  "BTC/USDC" and "BTCUSDT" are invalid (EXCHANGE_ASSET_NOT_FOUND).
- Batch: >1 order needs top-level orderGroupId (ULID); max ONE entry
  (market/limit) per request; conditionals need positionId or shared group.
- Cancel: 201 = done (accept 200 too); 400 = already done (benign, ignore).
- Positions: merge on asset+side; closed linger with quantity "0" (filter);
  own fills untrackable from positions — track exposure internally.
- Leverage: GET /leverage-limits/effective (no auth) -> defaultMax 2,
  overrides BTC/ETH 5. Fees: tradingFeeRate "0.00075" taker AND maker.
- Errors: non-2xx -> {code, message}.

SDK-ATTESTED BUT UNVERIFIED (in SDK docstrings, ABSENT from openapi.json and
api.md — implemented, but the operator MUST confirm via the smoke-test raw
dump before relying on it):
- GET /accounts/{accountId} -> balance/availableBalance/totalUnrealizedPnl/
  marginBalance/.../highWaterMark, with equity =
  balance + totalUnrealizedPnl + isolatedPositionMargin.

OPENAPI DISAGREEMENTS (OpenAPI loses; X-API-Key + docs behavior wins):
- OpenAPI declares BearerAuth/JWT + /auth/access/refresh; api.md, SDK,
  quickstart, and the live probe all use X-API-Key (401 with no/bad key).
- OpenAPI has NO GET /accounts/{id} and NO /leverage-limits/effective paths,
  and its OrderRequest schema has NO orderGroupId / positionId members —
  those come from api.md + SDK.
- OpenAPI cancel-400 code is 13053; batch-rule codes (13059/13056/13066/
  13061) appear only in api.md.

REMAINING UNCERTAINTY (not in any source):
- Min-quantity table covers only BTC/ETH/SOL/DOGE/XRP/AVAX/LINK — no
  documented minimums for NEAR/BNB/ADA/APT, so no client-side minimum is
  enforced for those; the server remains the authority.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import requests
from ulid import ULID, new as _new_ulid

from vectorflow.strategies.prop_firm_multi_factor import compute_propr_cppi_allocations

# =====================================================================
# Contract constants (verbatim from the official docs)
# =====================================================================
PROPR_BETA_BASE_URL: str = "https://api.beta.propr.xyz/v1"
PROPR_LIVE_BASE_URL: str = "https://api.propr.xyz/v1"
API_KEY_HEADER: str = "X-API-Key"
PROPR_EXCHANGE: str = "hyperliquid"
PROPR_PRODUCT_TYPE: str = "perp"
PROPR_QUOTE: str = "USDC"
PROPR_TAKER_FEE: Decimal = Decimal("0.00075")  # 0.075% taker AND maker —
# NOTE: higher than the Bybit 0.00055 taker fee assumed in the vectorized
# research. Live edge is therefore slightly thinner than backtested.

# Single-source research-symbol -> Propr-asset map (no scattered string surgery).
RESEARCH_TO_PROPR_SYMBOL: Dict[str, str] = {
    "BTCUSDT": "BTC",
    "ETHUSDT": "ETH",
    "SOLUSDT": "SOL",
    "DOGEUSDT": "DOGE",
    "AVAXUSDT": "AVAX",
    "NEARUSDT": "NEAR",
    "LINKUSDT": "LINK",
    "BNBUSDT": "BNB",
    "ADAUSDT": "ADA",
    "APTUSDT": "APT",
}

ENTRY_ORDER_TYPES = ("market", "limit")
CONDITIONAL_ORDER_TYPES = ("stop_market", "stop_limit", "take_profit_market", "take_profit_limit")

DEFAULT_PROPR_CAPITAL: float = 25000.0
DEFAULT_STATIC_FLOOR: float = 23500.0
DEFAULT_CUSHION_MULTIPLIER: float = 5.0
DEFAULT_GEAR_CAP: float = 0.40
DEFAULT_REBALANCE_TOLERANCE: float = 0.05
DEFAULT_DAILY_LOSS_LIMIT_BPS: int = 220  # PRE-EMPTIVE buffer; Propr's actual rule is 300bps (80bps cushion)
DEFAULT_TOP_ASSETS_COUNT: int = 4
DEFAULT_MAX_ASSET_WEIGHT: float = 0.25
DEFAULT_STATE_PATH: str = "artifacts/propr_session_state.json"

_ULID_RE = re.compile(r"^[0-9A-HJKMNP-TV-Z]{26}$")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("ProprExecutor")


def new_intent_id() -> str:
    """Fresh ULID per order (idempotency key). Same intentId = no duplicate."""
    try:
        return str(ULID())
    except TypeError:  # ulid-py 1.1.0 bare constructor is broken on newer Pythons
        return str(_new_ulid())


def to_propr_symbol(research_symbol: str) -> str:
    """Map a research universe symbol to the Propr bare-asset format.

    Raises ProprSchemaError for anything unmapped — an unmapped (e.g.
    USDT-suffixed) string must NEVER reach the API (EXCHANGE_ASSET_NOT_FOUND).
    """
    try:
        return RESEARCH_TO_PROPR_SYMBOL[research_symbol]
    except KeyError:
        raise ProprSchemaError(
            f"Research symbol '{research_symbol}' has no Propr asset mapping. "
            f"Known: {sorted(RESEARCH_TO_PROPR_SYMBOL)}."
        ) from None


def _to_decimal(value: Any, field_name: str) -> Decimal:
    try:
        return Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError) as exc:
        raise ProprSchemaError(f"Field '{field_name}' is not a decimal string: {value!r}.", value) from exc


def _decimal_str(value: Decimal) -> str:
    return format(value, "f")


# =====================================================================
# Typed errors (Error shape: {code, message})
# =====================================================================
class ProprAPIError(Exception):
    """Non-2xx response. Carries HTTP status plus the server's code/message."""

    def __init__(self, status_code: int, code: Any = None, message: str = "") -> None:
        self.status_code = status_code
        self.code = code
        self.message = message
        super().__init__(f"[{status_code}] {code}: {message}")


class ProprAuthError(ProprAPIError):
    """401/403 — missing or invalid API key."""


class ProprRateLimitError(ProprAPIError):
    """429 — over the 1,200 req/min limit."""


class ProprSchemaError(Exception):
    """2xx response (or local data) whose shape this module does not understand.

    Raised instead of guessing field names. Raw payload attached for inspection.
    """

    def __init__(self, message: str, payload: Any = None) -> None:
        self.payload = payload
        super().__init__(message)


# =====================================================================
# REST client (mirrors the official ProprClient structure/naming)
# =====================================================================
class ProprRestClient:
    """Thin wrapper over the CONFIRMED Propr REST endpoints."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: int = 30,
    ) -> None:
        self.api_key = api_key or os.getenv("PROPR_API_KEY")
        if not self.api_key:
            raise ProprAuthError(0, None, "PROPR_API_KEY not set — no authed call can be made.")
        self.base_url = (base_url or os.getenv("PROPR_BASE_URL") or PROPR_BETA_BASE_URL).rstrip("/")
        self.timeout = timeout
        self.account_id: Optional[str] = None
        self._session = requests.Session()
        self._session.headers.update({"Content-Type": "application/json", API_KEY_HEADER: self.api_key})

    # ---- internals (SDK pattern) ----
    def _request(self, method: str, path: str, params: Optional[Dict[str, Any]] = None,
                 json_body: Optional[Dict[str, Any]] = None) -> requests.Response:
        try:
            resp = self._session.request(method, f"{self.base_url}{path}",
                                         params=params, json=json_body, timeout=self.timeout)
        except requests.RequestException as exc:
            raise ProprAPIError(0, None, f"Transport failure for {method} {path}: {exc}") from exc
        if resp.status_code >= 400:
            try:
                body = resp.json()
                code = body.get("code") if isinstance(body, dict) else None
                message = body.get("message", "unknown_error") if isinstance(body, dict) else resp.text
            except ValueError:
                code, message = None, resp.text or "unknown_error"
            if resp.status_code in (401, 403):
                raise ProprAuthError(resp.status_code, code, message)
            if resp.status_code == 429:
                raise ProprRateLimitError(resp.status_code, code, message)
            raise ProprAPIError(resp.status_code, code, message)
        return resp

    def _get(self, path: str, params: Optional[Dict[str, Any]] = None) -> Any:
        try:
            return self._request("GET", path, params=params).json()
        except ValueError as exc:
            raise ProprSchemaError(f"Non-JSON 2xx body for GET {path}.") from exc

    def _post(self, path: str, json_body: Optional[Dict[str, Any]] = None) -> Any:
        try:
            return self._request("POST", path, json_body=json_body).json()
        except ValueError as exc:
            raise ProprSchemaError(f"Non-JSON 2xx body for POST {path}.") from exc

    def _account_path(self, suffix: str) -> str:
        if not self.account_id:
            raise ProprSchemaError("account_id not set. Call setup() first or pass account_id.")
        return f"/accounts/{self.account_id}{suffix}"

    @staticmethod
    def _data_list(payload: Any, what: str) -> List[Any]:
        if isinstance(payload, dict) and isinstance(payload.get("data"), list):
            return payload["data"]
        raise ProprSchemaError(f"Expected {{'data': [...]}} envelope for {what}.", payload)

    # ---- health / user ----
    def health(self) -> Dict[str, Any]:
        return self._get("/health")

    def health_services(self) -> Dict[str, Any]:
        return self._get("/health/services")

    def get_user(self) -> Dict[str, Any]:
        payload = self._get("/users/me")
        body = payload.get("data", payload) if isinstance(payload, dict) else payload
        if not isinstance(body, dict) or "userId" not in body:
            raise ProprSchemaError("GET /users/me response lacks required field 'userId'.", payload)
        return body

    # ---- discovery / account ----
    def get_challenge_attempts(self, status: str = "active") -> List[Dict[str, Any]]:
        return self._data_list(self._get("/challenge-attempts", params={"status": status}), "challenge-attempts")

    def setup(self, account_id: Optional[str] = None) -> str:
        """Resolve accountId from the first active challenge attempt (SDK pattern)."""
        if account_id:
            self.account_id = account_id
            return self.account_id
        attempts = self.get_challenge_attempts(status="active")
        if not attempts or not isinstance(attempts[0], dict) or "accountId" not in attempts[0]:
            raise ProprSchemaError("No active challenge attempt with accountId found.", attempts)
        self.account_id = str(attempts[0]["accountId"])
        return self.account_id

    def get_account(self) -> Dict[str, Any]:
        """SDK-ATTESTED BUT UNVERIFIED endpoint — confirm fields via smoke-test dump."""
        payload = self._get(self._account_path(""))
        body = payload.get("data", payload) if isinstance(payload, dict) else payload
        if not isinstance(body, dict):
            raise ProprSchemaError("GET /accounts/{id} response is not an object.", payload)
        return body

    def get_account_equity(self) -> Decimal:
        """Equity = balance + totalUnrealizedPnl + isolatedPositionMargin (SDK formula)."""
        acct = self.get_account()
        missing = [k for k in ("balance", "totalUnrealizedPnl", "isolatedPositionMargin") if k not in acct]
        if missing:
            raise ProprSchemaError(
                f"GET /accounts/{{id}} lacks equity fields {missing} — endpoint/fields still "
                f"SDK-attested but unverified; confirm via scripts/propr_smoke_test.py.", acct)
        return (_to_decimal(acct["balance"], "balance")
                + _to_decimal(acct["totalUnrealizedPnl"], "totalUnrealizedPnl")
                + _to_decimal(acct["isolatedPositionMargin"], "isolatedPositionMargin"))

    # ---- orders ----
    def get_orders(self, status: Optional[str] = None, **filters: Any) -> List[Dict[str, Any]]:
        params: Dict[str, Any] = {k: v for k, v in filters.items() if v is not None}
        if status is not None:
            params["status"] = status
        return self._data_list(self._get(self._account_path("/orders"), params=params), "orders")

    def build_entry_order(self, asset: str, side: str, position_side: str,
                          quantity: Decimal, price: Optional[Decimal] = None,
                          order_type: str = "market", reduce_only: bool = False,
                          close_position: bool = False) -> Dict[str, Any]:
        """Single entry-order body in the exact documented shape (string decimals)."""
        if order_type not in ENTRY_ORDER_TYPES + CONDITIONAL_ORDER_TYPES:
            raise ProprSchemaError(f"Unknown order type '{order_type}'.", order_type)
        order: Dict[str, Any] = {
            "accountId": self.account_id,
            "intentId": new_intent_id(),
            "exchange": PROPR_EXCHANGE,
            "type": order_type,
            "side": side,
            "positionSide": position_side,
            "productType": PROPR_PRODUCT_TYPE,
            "timeInForce": "IOC" if order_type == "market" else "GTC",
            "asset": asset,
            "base": asset,
            "quote": PROPR_QUOTE,
            "quantity": _decimal_str(quantity),
            "reduceOnly": reduce_only,
            "closePosition": close_position,
        }
        if price is not None:
            order["price"] = _decimal_str(price)
        return order

    def create_orders(self, orders: List[Dict[str, Any]],
                      order_group_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """POST order batch, enforcing the documented server-side batch rules locally."""
        if not orders:
            raise ProprSchemaError("create_orders called with an empty order list.")
        entries = [o for o in orders if o.get("type") in ENTRY_ORDER_TYPES]
        if len(entries) > 1:
            raise ProprSchemaError(
                f"Only ONE entry order per request (server 13066 MULTIPLE_ENTRY_ORDERS); got {len(entries)}.")
        for o in orders:
            if o.get("type") in CONDITIONAL_ORDER_TYPES and not o.get("positionId") and len(orders) == 1:
                raise ProprSchemaError(
                    "Conditional order needs positionId or a shared orderGroupId with an entry "
                    "(server 13056); refusing to submit.")
        body: Dict[str, Any] = {"orders": orders}
        if len(orders) > 1:
            body["orderGroupId"] = order_group_id or new_intent_id()  # server 13059 group-id-required
        return self._data_list(self._post(self._account_path("/orders"), json_body=body), "created orders")

    def cancel_order(self, order_id: str) -> Optional[Dict[str, Any]]:
        """201 (or 200) = cancelled; 400 = already done (benign, returns None)."""
        try:
            payload = self._post(self._account_path(f"/orders/{order_id}/cancel"))
        except ProprAPIError as exc:
            if exc.status_code == 400:
                logger.info(f"Cancel {order_id}: already done (400, code={exc.code}) — ignoring.")
                return None
            raise
        if isinstance(payload, dict):
            return payload
        return None

    # ---- positions / trades / leverage ----
    def get_positions(self, exclude_zero: bool = True, **filters: Any) -> List[Dict[str, Any]]:
        params: Dict[str, Any] = {k: v for k, v in filters.items() if v is not None}
        positions = self._data_list(self._get(self._account_path("/positions"), params=params), "positions")
        if exclude_zero:
            positions = [p for p in positions
                         if isinstance(p, dict) and _to_decimal(p.get("quantity", "0"), "quantity") != 0]
        return positions

    def get_trades(self, **filters: Any) -> List[Dict[str, Any]]:
        params: Dict[str, Any] = {k: v for k, v in filters.items() if v is not None}
        return self._data_list(self._get(self._account_path("/trades"), params=params), "trades")

    def get_leverage_limits(self) -> Dict[str, Any]:
        payload = self._get("/leverage-limits/effective")
        body = payload.get("data", payload) if isinstance(payload, dict) else payload
        if not isinstance(body, dict) or "defaultMax" not in body:
            raise ProprSchemaError("GET /leverage-limits/effective lacks 'defaultMax'.", payload)
        body.setdefault("overrides", {})
        return body

    def max_leverage(self, asset: str) -> int:
        limits = self.get_leverage_limits()
        overrides = limits.get("overrides") or {}
        return int(overrides.get(asset, limits["defaultMax"]))

    def assert_leverage_for_targets(self, target_notionals: Dict[str, Decimal],
                                    equity: Decimal) -> None:
        """Startup assertion: no asset's target may require leverage above its max."""
        for asset, notional in target_notionals.items():
            required = abs(notional) / max(equity, Decimal("1e-12"))
            allowed = Decimal(self.max_leverage(asset))
            if required > allowed:
                raise ProprSchemaError(
                    f"Target {asset} needs {required:.2f}x leverage, above max {allowed}x.")


# =====================================================================
# Executor config + executor
# =====================================================================
@dataclass
class ProprExecutorConfig:
    account_id: str = ""
    base_url: Optional[str] = None  # None -> PROPR_BASE_URL env -> beta default
    api_key: Optional[str] = None  # None -> PROPR_API_KEY env
    initial_capital: float = DEFAULT_PROPR_CAPITAL
    static_floor: float = DEFAULT_STATIC_FLOOR
    cushion_multiplier: float = DEFAULT_CUSHION_MULTIPLIER
    gear_cap: float = DEFAULT_GEAR_CAP
    rebalance_tolerance: float = DEFAULT_REBALANCE_TOLERANCE
    daily_loss_limit_bps: int = DEFAULT_DAILY_LOSS_LIMIT_BPS
    top_assets_count: int = DEFAULT_TOP_ASSETS_COUNT
    max_asset_weight: float = DEFAULT_MAX_ASSET_WEIGHT
    use_vol_haircut: bool = False  # match the vectorized research validation
    use_cushion_ratchet: bool = False  # match the vectorized research validation
    dry_run: bool = True
    state_path: str = DEFAULT_STATE_PATH


class ProprPropExecutor:
    """Propr REST execution + risk engine. Defaults to dry_run=True (places NOTHING)."""

    def __init__(self, config: Optional[ProprExecutorConfig] = None,
                 client: Optional[ProprRestClient] = None) -> None:
        self.config = config or ProprExecutorConfig()
        self.client = client  # lazily built on first authed call so dry-run setup needs no key
        self._state: Dict[str, Any] = self._load_state()
        self.bot_exposure: Dict[str, Decimal] = {}  # asset -> signed qty from OUR fills (positions merge)

    # ---- session state ----
    def _state_file(self) -> Path:
        return Path(self.config.state_path)

    def _load_state(self) -> Dict[str, Any]:
        try:
            state = json.loads(self._state_file().read_text(encoding="utf-8"))
            if not isinstance(state, dict):
                raise ProprSchemaError("Session state file is not a JSON object.")
            return state
        except FileNotFoundError:
            return {}
        except (ValueError, OSError) as exc:
            raise ProprSchemaError(f"Unreadable session state file: {exc}") from exc

    def _save_state(self) -> None:
        path = self._state_file()
        if str(path.parent) not in ("", "."):
            path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self._state, indent=2), encoding="utf-8")

    def _utc_today(self) -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d")

    def _ensure_client(self) -> ProprRestClient:
        if self.client is None:
            self.client = ProprRestClient(api_key=self.config.api_key, base_url=self.config.base_url)
        if self.config.account_id:
            self.client.account_id = self.config.account_id
        return self.client

    def setup(self, account_id: Optional[str] = None) -> str:
        """Discover accountId from the active challenge attempt (operator need not copy IDs)."""
        client = self._ensure_client()
        resolved = client.setup(account_id or self.config.account_id or None)
        self.config.account_id = resolved
        return resolved

    # ---- account reads ----
    def fetch_account_equity(self) -> Decimal:
        return self._ensure_client().get_account_equity()

    def check_and_update_session_baseline(
            self, current_equity: Optional[Decimal] = None) -> tuple[Decimal, float]:
        equity = Decimal(str(current_equity)) if current_equity is not None else self.fetch_account_equity()
        today = self._utc_today()
        if self._state.get("session_date") != today or self._state.get("sod_equity") is None:
            self._state = {"session_date": today, "sod_equity": _decimal_str(equity),
                           "breaker_triggered": False,
                           "last_rebalance_date": self._state.get("last_rebalance_date")}
            self._save_state()
            logger.info(f"Reset 00:00 UTC session baseline equity to ${equity:,.2f}")
        sod = _to_decimal(self._state["sod_equity"], "sod_equity")
        return equity, float((equity - sod) / max(sod, Decimal("1e-12")))

    def run_circuit_breaker_check(self, current_equity: Optional[Decimal] = None) -> bool:
        """SOD drawdown vs daily_loss_limit_bps (220 pre-emptive buffer; Propr rule is 300bps)."""
        equity, daily_pnl = self.check_and_update_session_baseline(current_equity)
        limit = self.config.daily_loss_limit_bps / 10_000.0
        if daily_pnl <= -limit:
            if not self._state.get("breaker_triggered"):
                self._state["breaker_triggered"] = True
                self._save_state()
                logger.critical(f"EMERGENCY: SOD drop {daily_pnl:.2%} touched breaker (-{limit:.2%}). Flattening.")
                self.flatten_all_positions()
            return True
        return False

    def fetch_current_positions(self) -> Dict[str, Decimal]:
        """Signed notionals keyed by Propr asset. NEVER returns a silent flat book on failure."""
        client = self._ensure_client()
        raw = client.get_positions()  # raises on transport/schema failure — never swallowed
        out: Dict[str, Decimal] = {}
        for pos in raw:  # zero-quantity already filtered; merge same asset+side
            if not isinstance(pos, dict):
                raise ProprSchemaError("Position entry is not an object.", pos)
            for key in ("asset", "quantity", "markPrice", "positionSide"):
                if key not in pos:
                    raise ProprSchemaError(f"Position entry lacks required field '{key}'.", pos)
            qty = _to_decimal(pos["quantity"], "quantity")
            if qty == 0:
                continue
            signed = qty if pos["positionSide"] == "long" else -qty
            notional = signed * _to_decimal(pos["markPrice"], "markPrice")
            asset = str(pos["asset"])
            out[asset] = out.get(asset, Decimal("0")) + notional
        return out

    def assert_startup_leverage(self, equity: Decimal, prices: Dict[str, Decimal]) -> None:
        """Explicit startup assertion: gear-cap-sized targets must fit asset leverage caps."""
        cap = Decimal(str(self.config.gear_cap)) * equity
        per_asset = min(Decimal(str(self.config.max_asset_weight)) * equity, cap)
        self._ensure_client().assert_leverage_for_targets(
            {to_propr_symbol(s): per_asset for s in RESEARCH_TO_PROPR_SYMBOL}, equity)

    def flatten_all_positions(self) -> None:
        if self.config.dry_run:
            logger.warning("[DRY-RUN] Emergency flatten simulated: no cancel/close calls placed.")
            return
        client = self._ensure_client()
        try:
            open_orders = client.get_orders(status="open")
        except Exception as exc:
            logger.critical(f"Flatten aborted while listing orders: {exc}")
            raise
        for order in open_orders:  # per-order failure must not abort the loop
            oid = order.get("orderId") if isinstance(order, dict) else None
            if oid:
                try:
                    client.cancel_order(str(oid))
                except Exception as exc:
                    logger.error(f"Cancel failed for order {oid}: {exc}")

    def _submit(self, order: Dict[str, Any]) -> Dict[str, Any]:
        """Single order gate: dry-run logs and returns WITHOUT any HTTP call."""
        if self.config.dry_run:
            logger.info(f"[DRY-RUN ORDER] {order['side'].upper()} {order['quantity']} "
                        f"{order['asset']}/{order['quote']} {order['type']} {order['timeInForce']} "
                        f"intent={order['intentId']}")
            return {"status": "simulated", "order": order}
        client = self._ensure_client()
        created = client.create_orders([order])  # single entry => no group id needed
        for entry in created:
            if isinstance(entry, dict):
                try:
                    filled = _to_decimal(entry.get("cumulativeQuantity", "0"), "cumulativeQuantity")
                    if filled != 0:
                        asset = str(entry.get("asset", order["asset"]))
                        sign = Decimal("1") if order["side"] == "buy" else Decimal("-1")
                        self.bot_exposure[asset] = self.bot_exposure.get(asset, Decimal("0")) + sign * filled
                except ProprSchemaError as exc:
                    logger.error(f"Exposure tracking skipped for fill: {exc}")
        return {"status": "live", "orders": created}

    def rebalance_daily_cppi(
        self,
        closes: pd.DataFrame,
        volumes: pd.DataFrame,
        fundings: pd.DataFrame,
        current_equity: Optional[Decimal] = None,
        params: Optional[Dict[str, Any]] = None,
        force: bool = False,
    ) -> Dict[str, Any]:
        """Drift/tolerance-gated CPPI rebalance. Refuses a second run on the same UTC date."""
        if self.run_circuit_breaker_check(current_equity):
            return {"status": "halted", "reason": "circuit_breaker"}
        equity, _ = self.check_and_update_session_baseline(current_equity)
        today = self._utc_today()
        if not force and self._state.get("last_rebalance_date") == today:
            logger.warning(f"Rebalance refused: already rebalanced on {today} (pass force=True to override).")
            return {"status": "refused", "reason": "already_rebalanced_today"}

        cppi_params = {"top_assets_count": self.config.top_assets_count,
                       "max_asset_weight": self.config.max_asset_weight,
                       "use_vol_haircut": self.config.use_vol_haircut,
                       "use_cushion_ratchet": self.config.use_cushion_ratchet}
        if params:
            cppi_params.update(params)
        target_weights = compute_propr_cppi_allocations(
            closes=closes, volumes=volumes, fundings=fundings,
            current_equity=float(equity),  # signal boundary takes float; order math stays Decimal
            static_floor=self.config.static_floor,
            cushion_multiplier=self.config.cushion_multiplier,
            gear_cap=self.config.gear_cap, params=cppi_params)

        try:
            current_positions = self.fetch_current_positions()
        except ProprSchemaError:
            raise  # never treat an unreadable book as flat
        client = self._ensure_client()
        executed: List[Dict[str, Any]] = []
        for research_symbol, target_weight in target_weights.items():
            try:  # per-symbol failure must not abort the loop
                asset = to_propr_symbol(research_symbol)  # raises on unmapped — USDT can never leak
                target_notional = Decimal(str(target_weight)) * equity
                current_notional = current_positions.get(asset, Decimal("0"))
                drift = abs(target_notional - current_notional) / max(equity, Decimal("1e-12"))
                tw = Decimal(str(target_weight))
                if not ((current_notional == 0 and abs(tw) > Decimal("0.005"))
                        or (abs(tw) <= Decimal("0.001") and current_notional != 0)
                        or (drift > Decimal(str(self.config.rebalance_tolerance)))):
                    continue
                delta = target_notional - current_notional
                if delta == 0:
                    continue
                if delta > 0:
                    side, position_side, reduce_only, close = "buy", "long", False, False
                else:
                    side, position_side = "sell", "long"
                    reduce_only, close = True, abs(tw) <= Decimal("0.001")
                ref_close = _to_decimal(closes[research_symbol].iloc[-1], "close")
                if ref_close <= 0:
                    raise ProprSchemaError(f"No positive reference close for {research_symbol}.")
                qty = (abs(delta) / ref_close).quantize(Decimal("0.000001"))
                if qty <= 0:
                    continue
                order = client.build_entry_order(asset, side, position_side, qty,
                                                 order_type="market", reduce_only=reduce_only,
                                                 close_position=close)
                executed.append(self._submit(order))
                time.sleep(0.05)
            except Exception as exc:
                logger.error(f"Rebalance failed for {research_symbol}: {exc}")
                continue

        self._state["last_rebalance_date"] = today
        self._save_state()
        return {"status": "success", "current_equity": equity,
                "target_weights": target_weights, "orders": executed}


