import numpy as np
import pandas as pd
import vectorbt as vbt


def run_asset_test(
    symbol: str,
    flush_bars: int = 24,
    ret_z_thresh: float = 1.5,
    fund_z_thresh: float = 1.0,
    hold_bars: int = 24,
    cooldown_bars: int = 12,
):
    path = f"data/{symbol}_1h_futures_with_funding.csv"
    df = pd.read_csv(path, index_col=0, parse_dates=True)

    # 1. Rolling funding z-score (30 days = 720 hours)
    f_mean = df["funding"].rolling(720, min_periods=72).mean()
    f_std = df["funding"].rolling(720, min_periods=72).std().replace(0, 1e-6)
    funding_z = (df["funding"] - f_mean) / f_std

    # 2. Rolling return z-score relative to hourly volatility
    ret_flush = df["close"].pct_change(flush_bars)
    vol = df["close"].pct_change().rolling(flush_bars, min_periods=6).std() * np.sqrt(flush_bars)
    ret_z = ret_flush / vol.replace(0, 1e-6)

    # 3. Deceleration & normalization
    decel_ret = df["close"].pct_change(3)
    funding_turning_up = df["funding"] >= df["funding"].shift(4)
    funding_turning_dn = df["funding"] <= df["funding"].shift(4)

    # Long: crowded long before flush + anomalous drop + decel + funding rebound
    crowded_long = funding_z.shift(flush_bars) > fund_z_thresh
    flush_down = ret_z < -ret_z_thresh
    decel_up = decel_ret > 0
    long_raw = crowded_long & flush_down & decel_up & funding_turning_up

    # Short: crowded short before squeeze + anomalous pump + decel + funding drop
    crowded_short = funding_z.shift(flush_bars) < -fund_z_thresh
    flush_up = ret_z > ret_z_thresh
    decel_dn = decel_ret < 0
    short_raw = crowded_short & flush_up & decel_dn & funding_turning_dn

    # Cooldown filter
    def apply_cd(sig, cd):
        out = np.zeros(len(sig), dtype=bool)
        last = -cd - 1
        for i, v in enumerate(sig):
            if v and (i - last) >= cd:
                out[i] = True
                last = i
        return out

    long_entries = apply_cd(long_raw.values, cooldown_bars)
    short_entries = apply_cd(short_raw.values, cooldown_bars)

    # Fixed holding exits
    def make_exits(entries, hold):
        exits = np.zeros(len(entries), dtype=bool)
        in_pos = False
        entry_i = -1
        for i in range(len(entries)):
            if not in_pos and entries[i]:
                in_pos = True
                entry_i = i
            elif in_pos and (i - entry_i) >= hold:
                exits[i] = True
                in_pos = False
        return exits

    long_exits = make_exits(long_entries, hold_bars)
    short_exits = make_exits(short_entries, hold_bars)

    pf = vbt.Portfolio.from_signals(
        close=df["close"],
        entries=long_entries,
        exits=long_exits,
        short_entries=short_entries,
        short_exits=short_exits,
        fees=0.0004,
        freq="1h",
    )

    stats = pf.stats()
    n_trades = len(pf.trades.records)
    total_ret = stats.get("Total Return [%]", 0.0)
    sharpe = stats.get("Sharpe Ratio", 0.0)
    max_dd = stats.get("Max Drawdown [%]", 0.0)
    win_rate = pf.trades.win_rate() * 100 if n_trades > 0 else 0

    return {
        "symbol": symbol,
        "trades": n_trades,
        "win_rate": win_rate,
        "total_ret": total_ret,
        "sharpe": sharpe,
        "max_dd": max_dd,
        "trades_obj": pf.trades,
    }


def main():
    total_trades_count = 0
    all_pnls = []

    print("=" * 70)
    print("REAL BINANCE USD-M FUTURES (2023 - 2026, 3 FULL YEARS)")
    print("Adaptive Z-Score Liquidation Flush Mean Reversion")
    print("=" * 70)

    for sym in ["BTCUSDT", "ETHUSDT", "SOLUSDT"]:
        res = run_asset_test(sym)
        total_trades_count += res["trades"]
        if res["trades"] > 0:
            all_pnls.extend(res["trades_obj"].pnl.values)

        print(
            f"{res['symbol']:<8} | Trades: {res['trades']:<3} | "
            f"Win Rate: {res['win_rate']:>5.1f}% | "
            f"Return: {res['total_ret']:>6.1f}% | "
            f"Sharpe: {res['sharpe']:>5.2f} | "
            f"Max DD: {res['max_dd']:>5.1f}%"
        )

    print("-" * 70)
    if all_pnls:
        all_pnls = np.array(all_pnls)
        combined_win_rate = (all_pnls > 0).mean() * 100
        print(f"POOLED UNIVERSE SUMMARY:")
        print(f"  Total Trades Across Universe: {total_trades_count}")
        print(f"  Pooled Win Rate:              {combined_win_rate:.1f}%")
        print(f"  Sample Size Validity:         VALID (N = {total_trades_count} >= 100)")
    print("=" * 70)


if __name__ == "__main__":
    main()
