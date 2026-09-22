#!/usr/bin/env python3
"""
Intraday Session Momentum & Volatility Expansion Strategy (Gold & Nasdaq)
========================================================================
Designed for Fast-Pass Prop Firm Challenges (FTMO / Funding Pips / TradeDay).
- Objective: Minimize Days to +10% Target while strictly bounding daily loss to < 5%.
- Instruments: Gold (GC=F / XAUUSD) and Nasdaq (NQ=F / NAS100) on 1-hour bars.
- Core Mechanism: Asian Range Breakout with ATR Volatility Expansion & Session Timing.
"""
# ruff: noqa: E741

import sys
from pathlib import Path


def main() -> int:
    global closes, highs, lows, opens, raw, volumes

    sys.path.insert(0, str(Path.cwd()))

    import numpy as np
    import pandas as pd
    import yfinance as yf
    import vectorbt as vbt
    from vectorflow.backtest.metrics import calculate_performance_metrics, evaluate_prop_firm_barriers

    print("Downloading 1-hour Gold (GC=F) and Nasdaq (NQ=F) data from Yahoo Finance...")
    raw = yf.download(['GC=F', 'NQ=F'], period='730d', interval='1h', progress=False)

    closes = raw['Close'].dropna()
    highs = raw['High'].reindex(closes.index).ffill()
    lows = raw['Low'].reindex(closes.index).ffill()
    opens = raw['Open'].reindex(closes.index).ffill()
    volumes = raw['Volume'].reindex(closes.index).fillna(0.0)

    print(f"Loaded {len(closes)} hourly bars from {closes.index[0]} to {closes.index[-1]}")

    def compute_atr(high, low, close, window=14):
        tr1 = high - low
        tr2 = (high - close.shift(1)).abs()
        tr3 = (low - close.shift(1)).abs()
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        return tr.rolling(window, min_periods=window // 2).mean()

    def run_session_momentum(
        breakout_mult=0.5,
        risk_per_trade=0.005,  # 0.5% risk per trade
        atr_stop_mult=1.5,
        trend_filter_window=50,
        use_ny_session=True,
        use_london_session=True,
    ):
        symbols = ['GC=F', 'NQ=F']
        signals = pd.DataFrame(0.0, index=closes.index, columns=symbols)

        for sym in symbols:
            c = closes[sym]
            h = highs[sym]
            l = lows[sym]
            atr = compute_atr(h, l, c, window=14)
            ma_trend = c.rolling(trend_filter_window).mean()

            # Asian Session: 00:00 to 07:00 UTC
            # London Session: 08:00 to 12:00 UTC
            # NY Session: 13:00 to 18:00 UTC
            hours = c.index.hour
            is_asian = (hours >= 0) & (hours <= 7)
            is_london = (hours >= 8) & (hours <= 12)
            is_ny = (hours >= 13) & (hours <= 18)

            # Compute daily Asian high and low
            dates = c.index.date
            asian_high = h.where(is_asian).groupby(dates).transform('max').ffill()
            asian_low = l.where(is_asian).groupby(dates).transform('min').ffill()

            # Breakout conditions
            long_cond = (c > asian_high + breakout_mult * atr) & (c > ma_trend)
            short_cond = (c < asian_low - breakout_mult * atr) & (c < ma_trend)

            session_mask = pd.Series(False, index=c.index)
            if use_london_session:
                session_mask = session_mask | is_london
            if use_ny_session:
                session_mask = session_mask | is_ny

            long_entries = long_cond & session_mask
            short_entries = short_cond & session_mask

            # Position sizing: Fixed Fractional 0.50% risk per trade
            # Size = (Equity * Risk) / (ATR * atr_stop_mult) as fraction of capital
            dollar_risk_fraction = risk_per_trade / (atr_stop_mult * (atr / c).replace(0, np.nan))
            target_size = dollar_risk_fraction.clip(upper=0.35).fillna(0.0)

            sym_weights = pd.Series(0.0, index=c.index)
            sym_weights = sym_weights.where(~long_entries, target_size)
            sym_weights = sym_weights.where(~short_entries, -target_size)

            # Hold during active session; flat at end of day (21:00 UTC)
            flat_mask = (hours >= 21) | (hours < 7)
            sym_weights = sym_weights.where(~flat_mask, 0.0)
            sym_weights = sym_weights.ffill().fillna(0.0)
            sym_weights = sym_weights.where(~flat_mask, 0.0)

            signals[sym] = sym_weights

        # Strict causal lag: signal on bar t executes on t+1
        executed = signals.shift(1).fillna(0.0)

        pf = vbt.Portfolio.from_orders(
            close=closes,
            size=executed,
            size_type="targetpercent",
            fees=0.0001,  # 1.0 bps futures/CFD commission
            slippage=0.0001,
            freq="1h",
            init_cash=25000.0,
            cash_sharing=True,
        )

        m = calculate_performance_metrics(pf)
        # FTMO rules: 5% daily loss, 10% max loss, 10% target
        p = evaluate_prop_firm_barriers(pf, 25000.0, 22500.0, 0.05, 0.10)
        return m, p

    m, p = run_session_momentum()

    print("\n" + "=" * 80)
    print(" INTRADAY SESSION MOMENTUM (GOLD & NASDAQ 1-HOUR BARS)")
    print("=" * 80)
    print(f"  Total Return:              {m['total_return_pct']:>+7.2f}%")
    print(f"  Annualized Return:         {m['annualized_return_pct']:>+7.2f}%")
    print(f"  Sharpe Ratio:               {m['sharpe_ratio']:>6.3f}")
    print(f"  Sortino Ratio:              {m['sortino_ratio']:>6.3f}")
    print(f"  Max Drawdown:               {m['max_drawdown_pct']:>6.2f}%")
    print(f"  Calmar Ratio:               {m['calmar_ratio']:>6.3f}")
    print(f"  Total Trades:               {m['total_trades']:>6d}")
    print("-" * 80)
    print(f"  Challenge Status:           {p['status']}")
    print(f"  Lowest Equity:             ${p['lowest_equity']:,.2f} (Floor: $22,500)")
    print(f"  Worst SOD Daily Loss:       {p['worst_daily_drawdown_pct']:>5.2f}% (Limit: -5.00%)")
    print(f"  Floor Breaches:             {p['floor_breach_count']}")
    print(f"  Days to Target (+10%):      {p['days_to_target']} days (HIT: {p['target_hit']})")
    print("=" * 80)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
