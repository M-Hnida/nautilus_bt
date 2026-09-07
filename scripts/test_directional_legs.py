import numpy as np
import pandas as pd
import vectorbt as vbt


def test_directional_legs(symbol: str):
    path = f"data/{symbol}_1h_futures_with_funding.csv"
    df = pd.read_csv(path, index_col=0, parse_dates=True)

    # Rolling funding z-score
    f_mean = df["funding"].rolling(720, min_periods=72).mean()
    f_std = df["funding"].rolling(720, min_periods=72).std().replace(0, 1e-6)
    funding_z = (df["funding"] - f_mean) / f_std

    # Rolling return z-score
    ret_flush = df["close"].pct_change(24)
    vol = df["close"].pct_change().rolling(24, min_periods=6).std() * np.sqrt(24)
    ret_z = ret_flush / vol.replace(0, 1e-6)

    decel_ret = df["close"].pct_change(3)
    funding_turning_up = df["funding"] >= df["funding"].shift(4)
    funding_turning_dn = df["funding"] <= df["funding"].shift(4)

    # Long signals
    crowded_long = funding_z.shift(24) > 1.0
    flush_down = ret_z < -1.5
    decel_up = decel_ret > 0
    long_raw = crowded_long & flush_down & decel_up & funding_turning_up

    # Short signals
    crowded_short = funding_z.shift(24) < -1.0
    flush_up = ret_z > 1.5
    decel_dn = decel_ret < 0
    short_raw = crowded_short & flush_up & decel_dn & funding_turning_dn

    def apply_cd(sig, cd=12):
        out = np.zeros(len(sig), dtype=bool)
        last = -cd - 1
        for i, v in enumerate(sig):
            if v and (i - last) >= cd:
                out[i] = True
                last = i
        return out

    long_entries = apply_cd(long_raw.values, 12)
    short_entries = apply_cd(short_raw.values, 12)

    def make_exits(entries, hold=24):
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

    long_exits = make_exits(long_entries, 24)
    short_exits = make_exits(short_entries, 24)

    # Long only portfolio
    pf_long = vbt.Portfolio.from_signals(
        close=df["close"],
        entries=long_entries,
        exits=long_exits,
        fees=0.0004,
        freq="1h",
        direction="longonly",
    )

    # Short only portfolio
    pf_short = vbt.Portfolio.from_signals(
        close=df["close"],
        short_entries=short_entries,
        short_exits=short_exits,
        fees=0.0004,
        freq="1h",
        direction="shortonly",
    )

    stats_l = pf_long.stats()
    stats_s = pf_short.stats()

    return {
        "symbol": symbol,
        "long_trades": len(pf_long.trades.records),
        "long_wr": pf_long.trades.win_rate() * 100 if len(pf_long.trades.records) > 0 else 0,
        "long_ret": stats_l.get("Total Return [%]", 0.0),
        "long_sharpe": stats_l.get("Sharpe Ratio", 0.0),
        "short_trades": len(pf_short.trades.records),
        "short_wr": pf_short.trades.win_rate() * 100 if len(pf_short.trades.records) > 0 else 0,
        "short_ret": stats_s.get("Total Return [%]", 0.0),
        "short_sharpe": stats_s.get("Sharpe Ratio", 0.0),
    }


def main():
    print("=" * 80)
    print("LONG-ONLY vs SHORT-ONLY BREAKDOWN (Real Binance 3-Year Futures Data)")
    print("=" * 80)
    for sym in ["BTCUSDT", "ETHUSDT", "SOLUSDT"]:
        r = test_directional_legs(sym)
        print(f"[{r['symbol']}]")
        print(f"  LONG LEG  : Trades={r['long_trades']:<2} | WinRate={r['long_wr']:>5.1f}% | Return={r['long_ret']:>6.1f}% | Sharpe={r['long_sharpe']:>5.2f}")
        print(f"  SHORT LEG : Trades={r['short_trades']:<2} | WinRate={r['short_wr']:>5.1f}% | Return={r['short_ret']:>6.1f}% | Sharpe={r['short_sharpe']:>5.2f}")
    print("=" * 80)


if __name__ == "__main__":
    main()
