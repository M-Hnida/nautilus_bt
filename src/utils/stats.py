"""
Stats utility for NautTrader backtests.
Prints formatted output, calculates additional stats, and can plot returns distribution.
"""

from pathlib import Path
from nautilus_trader.backtest.engine import BacktestEngine
from nautilus_trader.model.objects import Currency
from nautilus_trader.analysis import (
    CAGR,
    CalmarRatio,
    MaxDrawdown,
    create_returns_distribution,
)


def print_stats(engine: BacktestEngine, currency: str | None = None):
    """
    Prints the performance summary using NautilusTrader's built-in formatters.
    Adds CAGR, MaxDrawdown, CalmarRatio, Skew, Kurtosis.
    """
    analyzer = engine.portfolio.analyzer  # type: ignore

    width = 60
    print("\n" + "=" * width)
    print(f"|{'BACKTEST PERFORMANCE SUMMARY':^{width - 2}}|")
    print("=" * width)

    # Total PnL
    if currency:
        ccy = Currency.from_str(currency)
        total = analyzer.total_pnl(ccy)
        pct = analyzer.total_pnl_percentage(ccy)
        print(f"\n  Total PnL ({currency}): {total:,.2f} ({pct:.2%})")

    # PnL Stats
    pnl_stats = analyzer.get_stats_pnls_formatted()
    if pnl_stats:
        print("\n ▶ PnL Statistics")
        print("  " + "─" * (width - 4))
        for line in pnl_stats:
            print(f"    {line}")

    # Returns Stats
    returns_stats = analyzer.get_stats_returns_formatted()
    if returns_stats:
        print("\n ▶ Returns Statistics")
        print("  " + "─" * (width - 4))
        for line in returns_stats:
            print(f"    {line}")

    # General Stats
    general_stats = analyzer.get_stats_general_formatted()
    if general_stats:
        print("\n ▶ General Statistics")
        print("  " + "─" * (width - 4))
        for line in general_stats:
            print(f"    {line}")

    # Additional stats from returns using NautilusTrader's stats classes
    returns = analyzer.returns()
    if returns is not None and len(returns) > 0:
        # Convert Series to dict[int, float] with nanosecond timestamps as keys
        # CAGR/MaxDrawdown/CalmarRatio expect {timestamp_ns: return_value}
        returns_dict = {int(k.value): v for k, v in returns.items()}

        cagr = CAGR().calculate_from_returns(returns_dict)
        max_dd = MaxDrawdown().calculate_from_returns(returns_dict)
        calmar = CalmarRatio().calculate_from_returns(returns_dict)

        print(f"    {'CAGR (252 days)':<36} {cagr:>15.4f}")
        print(f"    {'Max Drawdown':<36} {max_dd:>15.4f}")
        print(f"    {'Calmar Ratio':<36} {calmar:>15.4f}")

        # VaR and CVaR (Expected Shortfall) at 95% confidence
        var_95 = returns.quantile(0.05)  # 5th percentile = 95% VaR
        cvar_95 = returns[returns <= var_95].mean()  # Mean of tail losses
        print(f"    {'VaR (95%)':<36} {var_95:>15.4f}")
        print(f"    {'CVaR (95%)':<36} {cvar_95:>15.4f}")

        # Skew and Kurtosis (from pandas)
        skew = returns.skew()
        kurtosis = returns.kurtosis()
        print(f"    {'Skew':<36} {skew:>15.4f}")
        print(f"    {'Kurtosis':<36} {kurtosis:>15.4f}")

    print("\n" + "═" * width + "\n")


def plot_returns_histogram(
    engine: BacktestEngine,
    output_path: str | Path | None = None,
    title: str = "Returns Distribution",
):
    """
    Plots returns histogram with distribution curve.
    Uses NautilusTrader's built-in create_returns_distribution.

    Returns the Plotly figure (can be displayed with fig.show()).
    """
    analyzer = engine.portfolio.analyzer  # type: ignore
    returns = analyzer.returns()

    if returns is None or len(returns) == 0:
        print("No returns data available for plotting.")
        return None

    print(f"Returns Skew: {returns.skew():.4f}")
    print(f"Returns Kurtosis: {returns.kurtosis():.4f}")

    fig = create_returns_distribution(
        returns=returns,
        output_path=str(output_path) if output_path else None,
        title=title,
    )
    fig.update_layout(template="plotly_dark", height=None)
    return fig
