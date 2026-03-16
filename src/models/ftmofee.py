from nautilus_trader.backtest.models import FeeModel
from nautilus_trader.model import Money, Price, Quantity
from nautilus_trader.model.currencies import USD, USDT
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.orders import Order


# Symbol fees (spread in price terms, commission rate as percentage of notional)
# Forex: commission per 100k lot in USD
# Crypto: taker fee as percentage (e.g., 0.0005 = 0.05%)
SYMBOL_FEES = {
    # Forex pairs - commission per 100k lot
    "EUR/USD": {"spread": 0.00002, "commission": 5.0, "type": "forex"},
    "GBP/USD": {"spread": 0.00004, "commission": 5.0, "type": "forex"},
    "USD/JPY": {"spread": 0.009, "commission": 5.0, "type": "forex"},
    "USD/CAD": {"spread": 0.00006, "commission": 5.0, "type": "forex"},
    "USD/CHF": {"spread": 0.00005, "commission": 5.0, "type": "forex"},
    "AUD/USD": {"spread": 0.00004, "commission": 5.0, "type": "forex"},
    "NZD/USD": {"spread": 0.00006, "commission": 5.0, "type": "forex"},
    "XAU/USD": {"spread": 0.29, "commission": 11.6, "type": "forex"},
    "XAG/USD": {"spread": 0.047, "commission": 7.21, "type": "forex"},
    "BTC/USD": {"spread": 1.0, "commission": 113.86, "type": "forex"},
    "ETH/USD": {"spread": 0.6, "commission": 38.48, "type": "forex"},
    # Crypto pairs - taker fee as percentage of notional
    "BTCUSDT": {"fee_rate": 0.0005, "type": "crypto"},  # 0.05% taker fee
    "ETHUSDT": {"fee_rate": 0.0005, "type": "crypto"},
    "BTCUSD": {"fee_rate": 0.0005, "type": "crypto"},
    "ETHUSD": {"fee_rate": 0.0005, "type": "crypto"},
}

# Default crypto taker fee (0.05%)
DEFAULT_CRYPTO_FEE_RATE = 0.0005


# ═══════════════════════════════════════════════════════════════════════════════
# FEE MODEL
# ═══════════════════════════════════════════════════════════════════════════════
class FtmoFeeModel(FeeModel):
    """
    Multi-asset fee model supporting forex and crypto.

    Forex: Commission per 100k lot in USD.
    Crypto: Percentage of notional value in quote currency.
    """

    def get_commission(
        self,
        order: Order,
        fill_qty: Quantity,
        fill_px: Price,
        instrument: Instrument,
    ) -> Money:
        """Calculate commission for a fill."""
        symbol = str(instrument.id.symbol)
        fee_info = SYMBOL_FEES.get(symbol, {})
        fee_type = fee_info.get("type", "crypto" if symbol.endswith(("USDT", "USD")) and len(symbol) > 6 else "forex")

        if fee_type == "crypto":
            # Crypto: fee = notional_value * fee_rate
            fee_rate = fee_info.get("fee_rate", DEFAULT_CRYPTO_FEE_RATE)
            notional = float(fill_qty) * float(fill_px)
            total = notional * fee_rate
            
            # Return in quote currency
            quote_currency = instrument.quote_currency
            return Money(total, quote_currency)
        else:
            # Forex: fee = lots * commission_per_lot
            commission_per_lot = fee_info.get("commission", 5.0)
            lots = float(fill_qty) / 100_000
            total = lots * commission_per_lot
            return Money(total, USD)
