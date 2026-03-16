def calculate_forex_position_size(
    account_equity: float,
    risk_pct: float,
    entry_price: float,
    stop_loss_price: float,
    min_stop_distance: float = 0.00001,
) -> float:
    """
    Calculate position size for Forex based on risk percentage and stop loss.

    Formula: Position Size = Risk Amount / Stop Distance
    Where Risk Amount = Account Equity * Risk Percentage

    Args:
        account_equity: Current account equity in quote currency (e.g., USD).
        risk_pct: Risk percentage as a decimal (e.g., 0.01 for 1%).
        entry_price: Entry price.
        stop_loss_price: Stop loss price.
        min_stop_distance: Minimum valid stop distance (default: 1 pip for 5-decimal pairs).

    Returns:
        Position size in units. Returns 0.0 if inputs are invalid.
    """
    if account_equity <= 0:
        return 0.0

    stop_distance = abs(entry_price - stop_loss_price)

    if stop_distance < min_stop_distance:
        return 0.0

    risk_amount = account_equity * risk_pct
    return risk_amount / stop_distance
