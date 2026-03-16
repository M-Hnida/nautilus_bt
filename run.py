#!/usr/bin/env python3
"""Backtest runner for NautTrader."""

import argparse
import importlib
import sys
import webbrowser
from pathlib import Path
from decimal import Decimal

import yaml

from nautilus_trader.backtest.config import BacktestEngineConfig
from nautilus_trader.backtest.engine import BacktestEngine
from nautilus_trader.config import LoggingConfig, RiskEngineConfig
from nautilus_trader.model import Money, Venue
from nautilus_trader.model.currencies import USD, EUR, GBP, JPY, USDT
from nautilus_trader.model.enums import AccountType, OmsType
from nautilus_trader.test_kit.providers import TestInstrumentProvider
from nautilus_trader.model.identifiers import InstrumentId, Symbol
from nautilus_trader.model.instruments import CryptoPerpetual
from nautilus_trader.model.objects import Currency, Quantity, Price
from nautilus_trader.analysis.tearsheet import create_tearsheet

from src.data import load_bars_from_csv, resolve_data_path
from src.config_selection import (
    discover_strategy_configs,
    display_config_path,
    prompt_for_strategy_config,
    resolve_strategy_config,
)
from src.utils.stats import print_stats


CURRENCIES = {"USD": USD, "EUR": EUR, "GBP": GBP, "JPY": JPY, "USDT": USDT}

CRYPTO_PAIRS = {
    "BTCUSDT": {"base": "BTC", "quote": "USDT", "price_prec": 2, "size_prec": 5},
    "ETHUSDT": {"base": "ETH", "quote": "USDT", "price_prec": 2, "size_prec": 4},
    "BTCUSD": {"base": "BTC", "quote": "USD", "price_prec": 2, "size_prec": 5},
    "ETHUSD": {"base": "ETH", "quote": "USD", "price_prec": 2, "size_prec": 4},
}


def load_class(path: str):
    """Import class from module.path.ClassName string."""
    parts = path.rsplit(".", 1)
    module = importlib.import_module(parts[0])
    return getattr(module, parts[1])


def create_crypto_instrument(symbol: str, venue: Venue) -> CryptoPerpetual:
    """Create CryptoPerpetual instrument."""
    cfg = CRYPTO_PAIRS.get(
        symbol,
        {"base": symbol[:3], "quote": symbol[3:], "price_prec": 2, "size_prec": 5},
    )
    base = Currency.from_str(cfg["base"])
    quote = Currency.from_str(cfg["quote"])

    return CryptoPerpetual(
        instrument_id=InstrumentId(Symbol(symbol), venue),
        raw_symbol=Symbol(symbol),
        base_currency=base,
        quote_currency=quote,
        settlement_currency=quote,
        is_inverse=False,
        price_precision=cfg["price_prec"],
        size_precision=cfg["size_prec"],
        price_increment=Price.from_str(f"0.{'0' * (cfg['price_prec'] - 1)}1"),
        size_increment=Quantity.from_str(f"0.{'0' * (cfg['size_prec'] - 1)}1"),
        lot_size=Quantity.from_str("0.00001"),
        max_quantity=Quantity.from_str("10000"),
        min_quantity=Quantity.from_str("0.00001"),
        max_notional=None,
        min_notional=Money(10, quote),
        max_price=Price.from_str("1000000"),
        min_price=Price.from_str("0.01"),
        margin_init=Decimal("0.05"),
        margin_maint=Decimal("0.025"),
        maker_fee=Decimal("0.0002"),
        taker_fee=Decimal("0.0005"),
        ts_event=0,
        ts_init=0,
    )


def is_crypto(symbol: str) -> bool:
    """Check if symbol is a crypto pair."""
    return (
        symbol in CRYPTO_PAIRS
        or symbol.endswith("USDT")
        or symbol[:3] in ["BTC", "ETH", "SOL", "XRP"]
    )


def run_backtest(config_path: Path):
    """Run backtest from config file."""
    # Load config
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    # Create engine
    engine = BacktestEngine(
        config=BacktestEngineConfig(
            trader_id="BACKTESTER-001",
            logging=LoggingConfig(log_level="INFO"),
            risk_engine=RiskEngineConfig(bypass=True),
        )
    )

    try:
        # Setup venue
        v = cfg.get("venues", [{}])[0]
        venue = Venue(v.get("name", "SIM"))
        ccy_str = v.get("currency", "USD").upper()
        currency = CURRENCIES.get(ccy_str) or Currency.from_str(ccy_str)
        balance = int(v.get("balance", 100_000))

        fee_model = None
        if fee_path := v.get("fee_model"):
            fee_model = load_class(fee_path)()

        engine.add_venue(
            venue=venue,
            oms_type=OmsType.HEDGING
            if v.get("type", "hedging").upper() == "HEDGING"
            else OmsType.NETTING,
            account_type=AccountType.MARGIN
            if v.get("account_type", "margin").upper() == "MARGIN"
            else AccountType.CASH,
            base_currency=None,
            starting_balances=[Money(balance, currency)],
            fee_model=fee_model,
        )

        # Load instruments & data
        loaded = []
        for inst in cfg.get("instruments", []):
            symbol = inst["symbol"]
            tf = inst.get("timeframe", "1h")

            instrument = (
                create_crypto_instrument(symbol, venue)
                if is_crypto(symbol)
                else TestInstrumentProvider.default_fx_ccy(symbol, venue)
            )
            engine.add_instrument(instrument)

            data_path = resolve_data_path(inst, default_data_dir=Path("data"))
            if data_path and data_path.exists():
                count = load_bars_from_csv(engine, instrument, data_path, tf)
                if count > 0:
                    loaded.append(str(instrument.id))
                    print(f"Loaded {count:,} bars for {symbol}")
            else:
                print(f"No data file found for {symbol} ({tf})")

        if not loaded:
            print("ERROR: No data loaded")
            sys.exit(1)

        # Setup strategy
        strat = cfg["strategy"]
        strategy_cls = load_class(f"{strat['module']}.{strat['class']}")
        config_cls = load_class(f"{strat['module']}.{strat['config_class']}")

        params = strat.get("params", {})
        params.setdefault("instrument_id", loaded[0])

        # Filter to valid config fields only
        if hasattr(config_cls, "model_fields"):
            valid_fields = set(config_cls.model_fields.keys())
            params = {k: v for k, v in params.items() if k in valid_fields}

        engine.add_strategy(strategy_cls(config=config_cls(**params)))

        # Run
        print("\n" + "=" * 60)
        print("RUNNING BACKTEST")
        print("=" * 60 + "\n")

        engine.run()

        # Tearsheet
        create_tearsheet(engine, output_path="tearsheet.html")
        print("Tearsheet generated: tearsheet.html")
        webbrowser.open("tearsheet.html")

        # New extensive stats printing
        print_stats(engine, currency=ccy_str)

    finally:
        engine.dispose()


def main():
    """CLI entry point for running a backtest."""
    parser = argparse.ArgumentParser(description="NautTrader Backtest Runner")
    parser.add_argument(
        "config",
        nargs="?",
        help="Path or short name of a strategy config YAML",
    )
    parser.add_argument(
        "--config-dir",
        type=Path,
        default=Path("config/strategies"),
        help="Directory to auto-discover strategy configs from",
    )
    parser.add_argument(
        "--list-configs",
        action="store_true",
        help="List discovered strategy configs and exit",
    )
    args = parser.parse_args()

    configs = discover_strategy_configs(args.config_dir)

    if args.list_configs:
        if not configs:
            print(f"No strategy configs found in {args.config_dir}")
            sys.exit(1)
        print("Available strategy configs:")
        for config in configs:
            print(f"- {display_config_path(config)}")
        return

    try:
        if args.config:
            config_path = resolve_strategy_config(args.config, args.config_dir, configs)
        else:
            if not configs:
                parser.error(f"No strategy configs found in {args.config_dir}")
            if not sys.stdin.isatty() and len(configs) > 1:
                available = ", ".join(display_config_path(path) for path in configs)
                parser.error(
                    "No config provided and interactive input is unavailable. "
                    f"Choose one of: {available}"
                )

            selected = prompt_for_strategy_config(configs)
            if selected is None:
                print("No config selected. Exiting.")
                return
            config_path = selected
    except ValueError as exc:
        parser.error(str(exc))

    print(f"Using config: {display_config_path(config_path)}")
    run_backtest(config_path)


if __name__ == "__main__":
    main()
