"""Cross-engine control: identical SMA(20/50) long/flat on the SAME data/period
as the Jesse SmaCross run, via vectorbt. Causal (signals shifted by 1 bar)."""
import warnings

warnings.filterwarnings("ignore")
import pandas as pd
import vectorbt as vbt

from vectorflow.core.data_loader import load_symbol as _load_symbol

START, FINISH = "2024-01-01", "2026-06-30"
INIT_CASH = 10_000

df = _load_symbol("BTCUSDT")
df = df.loc[START:FINISH]
close = df["close"]

sma20 = close.rolling(20).mean()
sma50 = close.rolling(50).mean()
sig = (sma20 > sma50)

entries = sig.shift(1).fillna(False).astype(bool)
exits = (~sig).shift(1).fillna(False).astype(bool)

pf = vbt.Portfolio.from_signals(
    close, entries, exits, init_cash=INIT_CASH, fees=0.0, freq="1h"
)

print("=== VectorFlow / vectorbt SMA(20/50) BTC-USDT 1h ===")
print(f"period={START}..{FINISH}  bars={len(close)}")
print(f"Total Return: {pf.total_return()*100:.2f}%")
print(f"Sharpe Ratio: {pf.sharpe_ratio():.3f}")
print(f"Max Drawdown: {pf.max_drawdown()*100:.2f}%")
print(f"Total Trades: {int(pf.trades.count())}")
