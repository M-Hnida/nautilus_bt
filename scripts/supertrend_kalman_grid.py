#!/usr/bin/env python3
"""Research: supertrend grid with Kalman-smoothed regime + buy cap.

Compares grid variants on hourly BTC:
  A. baseline (raw supertrend regime)
  B. Kalman-smoothed supertrend regime (fewer whipsaw flips)
  C. B + wider ATR spacing (fewer, more meaningful fills)
  D. C + cap on consecutive buys (stop averaging down into dumps)
"""

import numpy as np
import pandas as pd
import vectorbt as vbt


def kalman_smooth(prices: np.ndarray, process_var: float = 1e-4,
                  measure_var: float = 1.0) -> np.ndarray:
    """1D random-walk Kalman smoother. Higher measure/process ratio = smoother."""
    n = len(prices)
    out = np.zeros(n)
    x_est, p_est = prices[0], 1.0
    for i in range(n):
        p_est += process_var
        gain = p_est / (p_est + measure_var)
        x_est += gain * (prices[i] - x_est)
        p_est *= (1.0 - gain)
        out[i] = x_est
    return out


def run_variant(data: pd.DataFrame, use_kalman: bool = False,
                atr_multiplier: float = 2.0, max_buys: int = 10,
                fee: float = 0.001, slippage: float = 0.0005) -> vbt.Portfolio:
    import pandas_ta as ta

    close = data["close"].astype(float)
    high = data["high"].astype(float)
    low = data["low"].astype(float)

    regime_input = close.copy()
    if use_kalman:
        regime_input = pd.Series(kalman_smooth(close.to_numpy()),
                                 index=close.index)
    st_frame = ta.supertrend(high, low, regime_input, length=10, multiplier=3.0)
    direction = st_frame[[c for c in st_frame.columns if "SUPERTd" in c][0]]
    direction = direction.fillna(-1).to_numpy()

    atr = ta.atr(high, low, close, length=14).fillna(0).to_numpy()
    closes, highs, lows = close.to_numpy(), high.to_numpy(), low.to_numpy()
    n = len(closes)
    grid_n = 10
    dollars = 10000.0 / grid_n

    sizes = np.zeros(n)
    grid = np.array([])
    pointer = -1
    inventory = 0.0
    buys_this_regime = 0

    for i in range(1, n):
        prev_bull = direction[i - 1] == 1
        bull = direction[i] == 1
        if bull and not prev_bull:
            spacing = float(np.clip(atr_multiplier * atr[i] / closes[i], 0.002, 0.05))
            half = grid_n // 2
            grid = np.array(sorted(closes[i] * (1 + k * spacing)
                                   for k in range(-half, half + 1) if k != 0))
            pointer = int(np.searchsorted(grid, closes[i]))
            inventory = 0.0
            buys_this_regime = 0
        elif not bull and prev_bull:
            if inventory > 0:
                sizes[i] = -inventory
                inventory = 0.0
            grid = np.array([])
            pointer = -1
        elif bull and len(grid):
            if pointer > 0 and lows[i] <= grid[pointer - 1]:
                while (pointer > 0 and lows[i] <= grid[pointer - 1]
                       and buys_this_regime < max_buys):
                    pointer -= 1
                    shares = dollars / closes[i]
                    sizes[i] += shares
                    inventory += shares
                    buys_this_regime += 1
            elif (inventory > 0 and pointer < len(grid)
                  and highs[i] >= grid[pointer]):
                while pointer < len(grid) and highs[i] >= grid[pointer]:
                    shares = min(dollars / closes[i], inventory)
                    if shares <= 0:
                        break
                    sizes[i] -= shares
                    inventory -= shares
                    pointer += 1

    return vbt.Portfolio.from_orders(
        close=data["close"],
        size=pd.Series(sizes, index=data.index),
        size_type="amount",
        init_cash=10000.0,
        fees=fee,
        slippage=slippage,
        freq="1h",
        direction="longonly",
    )


def run_short_variant(data: pd.DataFrame, use_kalman: bool = True,
                      atr_multiplier: float = 3.0, max_sells: int = 5,
                      fee: float = 0.001, slippage: float = 0.0005) -> vbt.Portfolio:
    """Mirror image: short rips in bearish regime, cover on dips.

    Thesis: down-moves are more violent and more mean-reverting than
    up-dips, so fading rips should have a fatter edge than fading dips.
    """
    import pandas_ta as ta

    close = data["close"].astype(float)
    high = data["high"].astype(float)
    low = data["low"].astype(float)

    regime_input = close.copy()
    if use_kalman:
        regime_input = pd.Series(kalman_smooth(close.to_numpy()),
                                 index=close.index)
    st_frame = ta.supertrend(high, low, regime_input, length=10, multiplier=3.0)
    direction = st_frame[[c for c in st_frame.columns if "SUPERTd" in c][0]]
    direction = direction.fillna(1).to_numpy()

    atr = ta.atr(high, low, close, length=14).fillna(0).to_numpy()
    closes, highs, lows = close.to_numpy(), high.to_numpy(), low.to_numpy()
    n = len(closes)
    grid_n = 10
    dollars = 10000.0 / grid_n

    sizes = np.zeros(n)
    grid = np.array([])
    pointer = -1
    short_inv = 0.0
    sells_this_regime = 0

    for i in range(1, n):
        prev_bear = direction[i - 1] == -1
        bear = direction[i] == -1
        if bear and not prev_bear:
            spacing = float(np.clip(atr_multiplier * atr[i] / closes[i], 0.002, 0.05))
            half = grid_n // 2
            grid = np.array(sorted(closes[i] * (1 + k * spacing)
                                   for k in range(-half, half + 1) if k != 0))
            pointer = int(np.searchsorted(grid, closes[i]))
            short_inv = 0.0
            sells_this_regime = 0
        elif not bear and prev_bear:
            if short_inv > 0:
                sizes[i] = short_inv
                short_inv = 0.0
            grid = np.array([])
            pointer = -1
        elif bear and len(grid):
            if pointer < len(grid) and highs[i] >= grid[pointer]:
                while (pointer < len(grid) and highs[i] >= grid[pointer]
                       and sells_this_regime < max_sells):
                    pointer += 1
                    shares = dollars / closes[i]
                    sizes[i] -= shares
                    short_inv += shares
                    sells_this_regime += 1
            elif (short_inv > 0 and pointer > 0
                  and lows[i] <= grid[pointer - 1]):
                while (pointer > 0 and lows[i] <= grid[pointer - 1]
                       and short_inv > 0):
                    shares = min(dollars / closes[i], short_inv)
                    if shares <= 0:
                        break
                    sizes[i] += shares
                    short_inv -= shares
                    pointer -= 1

    return vbt.Portfolio.from_orders(
        close=data["close"],
        size=pd.Series(sizes, index=data.index),
        size_type="amount",
        init_cash=10000.0,
        fees=fee,
        slippage=slippage,
        freq="1h",
        direction="shortonly",
    )


def summarize(tag: str, portfolio: vbt.Portfolio) -> None:
    stats = portfolio.stats()
    print(tag,
          "Ret", round(float(stats.get("Total Return [%]", 0)), 1),
          "Sharpe", round(float(stats.get("Sharpe Ratio", 0)), 2),
          "Sortino", round(float(stats.get("Sortino Ratio", 0)), 2),
          "DD", round(abs(float(stats.get("Max Drawdown [%]", 0))), 1),
          "Trades", int(stats.get("Total Trades", 0)),
          "WR", round(float(stats.get("Win Rate [%]", 0)), 1),
          "PF", round(float(stats.get("Profit Factor", 0)), 2))


if __name__ == "__main__":
    from vectorflow.core.data_loader import load_ohlc_csv

    frame = load_ohlc_csv("data/BTCUSDT_1h_2024-2026.csv")
    summarize("A baseline      ", run_variant(frame))
    summarize("B kalman regime ", run_variant(frame, use_kalman=True))
    summarize("C + wide spacing", run_variant(frame, use_kalman=True, atr_multiplier=3.0))
    summarize("D + buy cap 5   ", run_variant(frame, use_kalman=True,
                                              atr_multiplier=3.0, max_buys=5))
    summarize("E SHORT rips    ", run_short_variant(frame))
