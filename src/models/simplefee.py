from nautilus_trader.backtest.models import FeeModel
from nautilus_trader.model import Money, Price, Quantity
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.orders import Order


class SimpleFeeModel(FeeModel):
    """
    Simple fee model: flat percentage of notional value.
    
    Default: 4 BPS (0.04%) per trade.
    """

    def __init__(self, fee_bps: float = 4.0):
        self.fee_rate = fee_bps / 10_000  # Convert BPS to decimal

    def get_commission(
        self,
        order: Order,
        fill_qty: Quantity,
        fill_px: Price,
        instrument: Instrument,
    ) -> Money:
        """Calculate commission as percentage of notional."""
        notional = float(fill_qty) * float(fill_px)
        commission = notional * self.fee_rate
        return Money(commission, instrument.quote_currency)
