#!/usr/bin/env python3
"""Unit tests for the Propr REST adapter against the REAL contract (mocked HTTP only)."""

import json
import os
import re
from decimal import Decimal
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from hyperbot.execution.venues.propr_executor import (
    API_KEY_HEADER,
    PROPR_QUOTE,
    RESEARCH_TO_PROPR_SYMBOL,
    ProprAuthError,
    ProprAPIError,
    ProprExecutorConfig,
    ProprPropExecutor,
    ProprRateLimitError,
    ProprRestClient,
    ProprSchemaError,
    new_intent_id,
    to_propr_symbol,
)


@pytest.fixture
def http():
    with patch("requests.Session.request") as m:
        yield m


def _fake_response(status: int, payload=None, text: str = ""):
    resp = MagicMock()
    resp.status_code = status
    resp.text = text or (json.dumps(payload, default=str) if payload is not None else "")
    if payload is not None:
        resp.json.return_value = payload
    else:
        resp.json.side_effect = ValueError("no json")
    return resp


# ---- transport / typed errors ----
def test_auth_header_is_sent(http):
    http.side_effect = [_fake_response(200, {"status": "OK"})]
    client = ProprRestClient(api_key="pk_test_123")
    client.health()
    assert http.call_args[0][1].endswith("/health")
    assert client._session.headers[API_KEY_HEADER] == "pk_test_123"


def test_401_raises_auth_error(http):
    http.side_effect = [_fake_response(401, {"code": 401, "message": "unauthorized"})]
    with pytest.raises(ProprAuthError) as exc_info:
        ProprRestClient(api_key="k").get_user()
    assert exc_info.value.code == 401


def test_429_raises_rate_limit_error(http):
    http.side_effect = [_fake_response(429, {"code": 429, "message": "slow down"})]
    client = ProprRestClient(api_key="k")
    client.account_id = "a"
    with pytest.raises(ProprRateLimitError):
        client.get_positions()


def test_error_shape_carries_code_and_message(http):
    http.side_effect = [_fake_response(400, {"code": 13066, "message": "MULTIPLE_ENTRY_ORDERS"})]
    client = ProprRestClient(api_key="k")
    client.account_id = "a"
    order = client.build_entry_order("BTC", "buy", "long", Decimal("0.001"))
    with pytest.raises(ProprAPIError) as exc_info:
        client.create_orders([order])
    assert exc_info.value.code == 13066


def test_non_json_2xx_raises_schema_error(http):
    http.side_effect = [_fake_response(200, payload=None, text="<html>not json</html>")]
    with pytest.raises(ProprSchemaError):
        ProprRestClient(api_key="k").health()


def test_user_without_userid_raises_schema_error(http):
    http.side_effect = [_fake_response(200, {"email": "a@b.c"})]
    with pytest.raises(ProprSchemaError):
        ProprRestClient(api_key="k").get_user()


# ---- intentId / ULID ----
def test_intent_id_is_ulid_and_unique_per_order():
    seen = {new_intent_id() for _ in range(50)}
    assert len(seen) == 50
    assert all(re.fullmatch(r"[0-9A-HJKMNP-TV-Z]{26}", i) for i in seen)


def test_built_order_carries_fresh_intent_id(http):
    http.side_effect = None
    client = ProprRestClient(api_key="k")
    client.account_id = "urn:prp-account:x"
    o1 = client.build_entry_order("BTC", "buy", "long", Decimal("0.001"))
    o2 = client.build_entry_order("BTC", "buy", "long", Decimal("0.001"))
    assert o1["intentId"] != o2["intentId"]
    assert o1["timeInForce"] == "IOC"  # market default
    o3 = client.build_entry_order("BTC", "buy", "long", Decimal("0.001"),
                                  price=Decimal("90000"), order_type="limit")
    assert o3["timeInForce"] == "GTC" and o3["price"] == "90000"
    assert o3["quote"] == "USDC" and o3["exchange"] == "hyperliquid"


# ---- symbol map ----
def test_symbol_map_covers_exactly_our_10_assets():
    assert set(RESEARCH_TO_PROPR_SYMBOL) == {
        "BTCUSDT", "ETHUSDT", "SOLUSDT", "DOGEUSDT", "AVAXUSDT",
        "NEARUSDT", "LINKUSDT", "BNBUSDT", "ADAUSDT", "APTUSDT",
    }
    assert set(RESEARCH_TO_PROPR_SYMBOL.values()) == {
        "BTC", "ETH", "SOL", "DOGE", "AVAX", "NEAR", "LINK", "BNB", "ADA", "APT",
    }
    assert all("USDT" not in v and "/" not in v for v in RESEARCH_TO_PROPR_SYMBOL.values())


def test_unmapped_symbol_never_reaches_api():
    with pytest.raises(ProprSchemaError):
        to_propr_symbol("BTCUSDT_SPOT")
    with pytest.raises(ProprSchemaError):
        to_propr_symbol("BTC/USDC")


# ---- positions ----
def test_zero_quantity_positions_filtered(http):
    http.side_effect = [_fake_response(200, {"data": [
        {"positionId": "p1", "asset": "BTC", "positionSide": "long", "status": "open",
         "quantity": "0.01", "markPrice": "95000"},
        {"positionId": "p2", "asset": "ETH", "positionSide": "long", "status": "open",
         "quantity": "0", "markPrice": "3000"},
    ]})]
    client = ProprRestClient(api_key="k")
    client.account_id = "a"
    positions = client.get_positions()
    assert [p["positionId"] for p in positions] == ["p1"]


def test_executor_merges_same_asset_side(http):
    http.side_effect = [_fake_response(200, {"data": [
        {"positionId": "p1", "asset": "BTC", "positionSide": "long",
         "quantity": "0.01", "markPrice": "95000"},
        {"positionId": "p2", "asset": "BTC", "positionSide": "long",
         "quantity": "0.02", "markPrice": "96000"},
    ]})]
    ex = ProprPropExecutor(client=ProprRestClient(api_key="k"))
    ex.client.account_id = "a"
    merged = ex.fetch_current_positions()
    assert merged["BTC"] == Decimal("0.01") * Decimal("95000") + Decimal("0.02") * Decimal("96000")


def test_position_missing_required_field_raises(http):
    http.side_effect = [_fake_response(200, {"data": [{"asset": "BTC", "quantity": "1"}]})]
    ex = ProprPropExecutor(client=ProprRestClient(api_key="k"))
    ex.client.account_id = "a"
    with pytest.raises(ProprSchemaError):
        ex.fetch_current_positions()


# ---- cancel semantics ----
def test_cancel_201_and_200_are_success(http):
    http.side_effect = [_fake_response(201, {"orderId": "o1", "status": "cancelled"}),
                        _fake_response(200, {"orderId": "o2", "status": "cancelled"})]
    client = ProprRestClient(api_key="k")
    client.account_id = "a"
    assert client.cancel_order("o1")["status"] == "cancelled"
    assert client.cancel_order("o2")["status"] == "cancelled"


def test_cancel_400_is_benign_none(http):
    http.side_effect = [_fake_response(400, {"code": 13053, "message": "already done"})]
    client = ProprRestClient(api_key="k")
    client.account_id = "a"
    assert client.cancel_order("o9") is None


# ---- equity ----
def test_equity_computation_from_real_fields(http):
    http.side_effect = [_fake_response(200, {
        "balance": "25000.00", "totalUnrealizedPnl": "123.45", "isolatedPositionMargin": "10.00",
        "availableBalance": "24000", "marginBalance": "25123.45"})]
    client = ProprRestClient(api_key="k")
    client.account_id = "a"
    assert client.get_account_equity() == Decimal("25133.45")


def test_equity_missing_fields_raises(http):
    http.side_effect = [_fake_response(200, {"balance": "1"})]
    client = ProprRestClient(api_key="k")
    client.account_id = "a"
    with pytest.raises(ProprSchemaError):
        client.get_account_equity()


# ---- batch rules ----
def test_batch_multiple_entries_rejected_locally(http):
    client = ProprRestClient(api_key="k")
    client.account_id = "a"
    with pytest.raises(ProprSchemaError):
        client.create_orders([{"type": "market"}, {"type": "limit"}])
    http.assert_not_called()


def test_batch_group_id_added_for_multi_order(http):
    http.side_effect = [_fake_response(201, {"data": [{"orderId": "o1"}, {"orderId": "o2"}]})]
    client = ProprRestClient(api_key="k")
    client.account_id = "a"
    entry = client.build_entry_order("BTC", "buy", "long", Decimal("0.001"))
    cond = dict(entry, type="stop_market", intentId=new_intent_id())
    cond.pop("price", None)
    out = client.create_orders([entry, cond])
    assert len(out) == 2
    sent_body = http.call_args[1]["json"]
    assert re.fullmatch(r"[0-9A-HJKMNP-TV-Z]{26}", sent_body["orderGroupId"])


def test_lone_conditional_without_position_rejected(http):
    client = ProprRestClient(api_key="k")
    client.account_id = "a"
    cond = client.build_entry_order("BTC", "sell", "long", Decimal("0.001"), order_type="stop_market")
    with pytest.raises(ProprSchemaError):
        client.create_orders([cond])
    http.assert_not_called()


# ---- setup / leverage ----
def test_setup_discovers_account_id(http):
    http.side_effect = [_fake_response(200, {"data": [{"accountId": "urn:prp-account:abc"}]})]
    client = ProprRestClient(api_key="k")
    assert client.setup() == "urn:prp-account:abc"


def test_leverage_assertion_passes_at_gear_cap(http):
    client = ProprRestClient(api_key="k")
    with patch.object(client, "get_leverage_limits",
                      return_value={"defaultMax": 2, "overrides": {"BTC": 5, "ETH": 5}}):
        client.assert_leverage_for_targets({"BTC": Decimal("6250"), "SOL": Decimal("6250")},
                                           Decimal("25000"))  # 0.25x each — fits
        with pytest.raises(ProprSchemaError):
            client.assert_leverage_for_targets({"SOL": Decimal("75000")}, Decimal("25000"))  # 3x > 2x


# ---- executor behavior ----
def _flat_panels():
    import numpy as np
    dates = pd.date_range("2024-01-01", periods=60, freq="1D", tz="UTC")
    cols = ["BTCUSDT", "ETHUSDT"]
    rng = np.random.default_rng(2)  # yields a nonzero BTC target under default gates
    closes = pd.DataFrame(100.0 * np.exp(np.cumsum(rng.normal(0.001, 0.02, (60, 2)), axis=0)),
                           index=dates, columns=cols)
    return (closes,
            pd.DataFrame(1000.0, index=dates, columns=cols),
            pd.DataFrame(0.0001, index=dates, columns=cols))


def test_dry_run_places_no_order_and_no_usdt_leaks(tmp_path):
    client = ProprRestClient(api_key="pk_test_123")
    client.account_id = "a"
    with patch.object(client, "create_orders", side_effect=AssertionError("must not fire")) as m:
        with patch.object(client, "get_positions", return_value=[]):
            cfg = ProprExecutorConfig(account_id="a", dry_run=True,
                                      state_path=str(tmp_path / "state.json"))
            ex = ProprPropExecutor(config=cfg, client=client)
            out = ex.rebalance_daily_cppi(*_flat_panels(), current_equity=Decimal("25000"))
            assert out["status"] == "success"
            m.assert_not_called()
            bodies = [o["order"] for o in out["orders"]]
            assert bodies, "expected simulated orders on flat panels"
            assert all(o["status"] == "simulated" for o in out["orders"])
            for o in bodies:
                assert "USDT" not in o["asset"] and "/" not in o["asset"]
                assert o["quote"] == PROPR_QUOTE
                assert re.fullmatch(r"[0-9A-HJKMNP-TV-Z]{26}", o["intentId"])


def test_state_round_trip_and_same_date_refusal(tmp_path):
    cfg = ProprExecutorConfig(account_id="a", dry_run=True, state_path=str(tmp_path / "s.json"))
    ex = ProprPropExecutor(config=cfg, client=ProprRestClient(api_key="k"))
    ex._state = {"session_date": ex._utc_today(), "sod_equity": "25000",
                 "breaker_triggered": False, "last_rebalance_date": ex._utc_today()}
    ex._save_state()
    ex2 = ProprPropExecutor(config=cfg, client=ProprRestClient(api_key="k"))
    assert ex2._state["sod_equity"] == "25000"
    out = ex2.rebalance_daily_cppi(*_flat_panels(), current_equity=Decimal("25000"))
    assert out["status"] == "refused" and out["reason"] == "already_rebalanced_today"


def test_missing_key_raises_at_construction():
    saved = os.environ.pop("PROPR_API_KEY", None)
    try:
        with pytest.raises(ProprAuthError):
            ProprRestClient(api_key=None)
    finally:
        if saved is not None:
            os.environ["PROPR_API_KEY"] = saved
