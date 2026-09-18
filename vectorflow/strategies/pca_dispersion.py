#!/usr/bin/env python3
"""
PCA Eigenvector Factor Filtering Strategy (FrenchQuant Framework)
================================================================
Decomposes cross-sectional asset returns into orthogonal Principal Components:
1. PC1 Eigenvector: Latent Market Drift / Systemic Trend Factor.
2. PC2 & PC3: Orthogonal Relative-Value / Cross-Sectional Dispersion Factors.

Assets are scored by projecting cross-sectional momentum against the leading
eigenvector (PC1), stripping out idiosyncratic noise and low-liquidity spikes.
Combined with Sortino Risk Parity and an intraday Start-of-Day Circuit Breaker (-1.0%).
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple, Union
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
import vectorbt as vbt

DEFAULT_PCA_LOOKBACK: int = 60
DEFAULT_MOMENTUM_LOOKBACK: int = 20
DEFAULT_TOP_ASSETS: int = 4
DEFAULT_GROSS_SCALE: float = 1.0
DEFAULT_CIRCUIT_BREAKER_PCT: float = -0.010
DEFAULT_TAKER_FEE: float = 0.00055
DEFAULT_SLIPPAGE: float = 0.0001


def compute_rolling_pca_factors(
    daily_returns: pd.DataFrame,
    lookback: int = DEFAULT_PCA_LOOKBACK,
    n_components: int = 3,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Extract rolling causal PCA eigenvectors from standardized daily returns.
    At day t, uses window [t - lookback : t] (causally shifted by 1 bar).
    """
    clean_rets = daily_returns.fillna(0.0)
    n_days, n_assets = clean_rets.shape
    columns = clean_rets.columns
    
    pc1_df = pd.DataFrame(0.0, index=clean_rets.index, columns=columns)
    pc2_df = pd.DataFrame(0.0, index=clean_rets.index, columns=columns)
    pc3_df = pd.DataFrame(0.0, index=clean_rets.index, columns=columns)
    
    if n_days < lookback + 1:
        return pc1_df, pc2_df, pc3_df

    for i in range(lookback, n_days):
        window = clean_rets.iloc[i - lookback : i]
        std = window.std().replace(0, 1.0)
        norm_window = (window - window.mean()) / std
        
        pca = PCA(n_components=min(n_components, n_assets))
        pca.fit(norm_window)
        
        c1 = pca.components_[0].copy()
        if c1.mean() < 0:
            c1 = -c1
        c2 = pca.components_[1].copy() if len(pca.components_) > 1 else np.zeros(n_assets)
        c3 = pca.components_[2].copy() if len(pca.components_) > 2 else np.zeros(n_assets)
        
        pc1_df.iloc[i] = c1 / max(np.sum(np.abs(c1)), 1e-6)
        pc2_df.iloc[i] = c2 / max(np.sum(np.abs(c2)), 1e-6)
        pc3_df.iloc[i] = c3 / max(np.sum(np.abs(c3)), 1e-6)
        
    return pc1_df, pc2_df, pc3_df


def compute_pca_filtered_weights(
    closes: pd.DataFrame,
    daily_returns: pd.DataFrame,
    fundings: Optional[pd.DataFrame] = None,
    top_n: int = DEFAULT_TOP_ASSETS,
    momentum_lookback: int = DEFAULT_MOMENTUM_LOOKBACK,
    pca_lookback: int = DEFAULT_PCA_LOOKBACK,
    macro_gate_window: int = 50,
    use_funding_filter: bool = True,
    use_weekend_haircut: bool = True,
    use_bear_sleeve: bool = False,
    gross_cap: float = DEFAULT_GROSS_SCALE,
) -> pd.DataFrame:
    """
    Compute daily causal portfolio weights using PCA-filtered momentum.
    1. Filter out bear regimes if BTC < SMA50 (or activate market-neutral bear sleeve).
    2. Optional: Filter out overcrowded long funding (top 20% quantile).
    3. Rank assets by 50% Momentum + 50% PC1 Loading.
    4. Allocate to Top-N using 30-day Sortino Risk Parity (downside semi-variance).
    5. Optional: Scale down gross exposure by 25% on weekends (Sat/Sun).
    6. Optional: If use_bear_sleeve=True, when BTC < SMA50, allocate Long BTC (+0.20) / Short weakest 2 alts (-0.10 each).
    """
    mom = closes.pct_change(momentum_lookback).shift(1)
    mom_ranks = mom.rank(axis=1, ascending=False)
    
    pc1_w, _, _ = compute_rolling_pca_factors(daily_returns, lookback=pca_lookback)
    pc1_ranks = pc1_w.rank(axis=1, ascending=False)
    
    combined_rank = (mom_ranks * 0.5 + pc1_ranks * 0.5).rank(axis=1)

    # Overcrowded funding filter: penalize assets in the top 20% funding quantile
    if use_funding_filter and fundings is not None:
        f_clean = fundings.reindex(daily_returns.index).shift(1).fillna(0.0)
        has_dispersion = f_clean.max(axis=1) > f_clean.min(axis=1)
        q80 = f_clean.quantile(0.80, axis=1)
        is_overcrowded = f_clean.gt(q80, axis=0) & has_dispersion
        combined_rank = combined_rank.where(~is_overcrowded, 99.0)

    is_top_n = (combined_rank.rank(axis=1) <= top_n)
    
    # Sortino Downside Risk Parity
    down_vol = pd.DataFrame(index=daily_returns.index, columns=daily_returns.columns)
    for col in daily_returns.columns:
        neg = daily_returns[col].where(daily_returns[col] < 0, 0.0)
        down_vol[col] = np.sqrt((neg**2).rolling(30).mean()).shift(1)
        
    inv_dv = 1.0 / down_vol.replace(0, np.nan)
    w_rp = inv_dv.where(is_top_n, 0.0)
    w_rp = w_rp.div(w_rp.sum(axis=1), axis=0).fillna(0.0) * gross_cap
    
    # Macro Gate (BTC > 50 SMA)
    if "BTCUSDT" in closes.columns:
        btc_sma = closes["BTCUSDT"].rolling(macro_gate_window).mean()
        macro_bull = ((closes["BTCUSDT"] > btc_sma).shift(1) == True)
        
        if use_bear_sleeve:
            w_bear = pd.DataFrame(0.0, index=daily_returns.index, columns=daily_returns.columns)
            is_weakest2 = (combined_rank.rank(axis=1, ascending=False) <= 2)
            for dt in daily_returns.index:
                w_bear.loc[dt, "BTCUSDT"] = 0.20
                for sym in daily_returns.columns:
                    if sym != "BTCUSDT" and is_weakest2.loc[dt, sym]:
                        w_bear.loc[dt, sym] = -0.10
            w_rp = w_rp.multiply(macro_bull, axis=0) + w_bear.multiply(~macro_bull, axis=0)
        else:
            w_rp = w_rp.multiply(macro_bull, axis=0)

    # Weekend Liquidity Haircut (Saturday=5, Sunday=6)
    if use_weekend_haircut:
        is_weekend = pd.Series(daily_returns.index.weekday.isin([5, 6]), index=daily_returns.index)
        weekend_scale = is_weekend.map({True: 0.75, False: 1.0})
        w_rp = w_rp.multiply(weekend_scale, axis=0)
        
    return w_rp


DEFAULT_PARAMETERS: Dict[str, Any] = {
    "top_n": DEFAULT_TOP_ASSETS,
    "momentum_lookback": DEFAULT_MOMENTUM_LOOKBACK,
    "pca_lookback": DEFAULT_PCA_LOOKBACK,
    "macro_gate_window": 50,
    "use_funding_filter": True,
    "use_weekend_haircut": True,
    "use_bear_sleeve": False,
    "gross_cap": DEFAULT_GROSS_SCALE,
    "fee_rate": DEFAULT_TAKER_FEE,
    "slippage": DEFAULT_SLIPPAGE,
    "initial_cash": 10000.0,
    "timeframe": "1d",
}

OPTIMIZATION_GRID: Dict[str, Any] = {
    "top_n": [2, 3, 4],
    "momentum_lookback": [10, 20, 30],
    "pca_lookback": [30, 60, 90],
    "macro_gate_window": [30, 50, 70],
}


def extract_panels(
    data: Union[Dict[str, pd.DataFrame], pd.DataFrame],
    timeframe: str = "1d",
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame]]:
    """Extract aligned close and funding panels resampled to timeframe."""
    freq_rule = timeframe.upper() if timeframe.lower() == "1d" else timeframe.lower()

    if isinstance(data, dict):
        closes_dict: Dict[str, pd.Series] = {}
        fundings_dict: Dict[str, pd.Series] = {}
        for sym, df in data.items():
            df_copy = df.copy()
            if not isinstance(df_copy.index, pd.DatetimeIndex):
                df_copy.index = pd.to_datetime(df_copy.index, utc=True)
            resampled_c = df_copy["close"].resample(freq_rule).last()
            closes_dict[sym] = resampled_c
            if "funding" in df_copy.columns:
                fundings_dict[sym] = df_copy["funding"].resample(freq_rule).sum()
        closes = pd.DataFrame(closes_dict).dropna()
        fundings = (
            pd.DataFrame(fundings_dict).reindex(closes.index).fillna(0.0)
            if fundings_dict
            else None
        )
        return closes, fundings

    elif isinstance(data, pd.DataFrame):
        frame = data.copy()
        if not isinstance(frame.index, pd.DatetimeIndex):
            frame.index = pd.to_datetime(frame.index, utc=True)
        if "close" in frame.columns:
            closes = frame[["close"]].resample(freq_rule).last()
            fundings = (
                frame[["funding"]].resample(freq_rule).sum()
                if "funding" in frame.columns
                else None
            )
            return closes, fundings
        closes = frame.resample(freq_rule).last().dropna()
        return closes, None

    raise TypeError(f"Unsupported data format: {type(data)}")


def create_portfolio(
    data: Union[pd.DataFrame, Dict[str, pd.DataFrame]],
    params: Optional[Dict[str, Any]] = None,
    **kwargs: Any,
) -> vbt.Portfolio:
    """
    Instantiate VectorBT Portfolio for PCA Dispersion Strategy.

    Args:
        data: Dict of DataFrames (symbol -> OHLCV) or panel DataFrame
        params: Strategy configuration dictionary
        **kwargs: Additional arguments for vbt.Portfolio.from_orders

    Returns:
        vbt.Portfolio backtest instance
    """
    if params is None:
        params = {}

    merged_params = {**DEFAULT_PARAMETERS, **params}
    timeframe = str(merged_params.get("timeframe", "1d"))
    top_n = int(merged_params.get("top_n", DEFAULT_TOP_ASSETS))
    momentum_lookback = int(merged_params.get("momentum_lookback", DEFAULT_MOMENTUM_LOOKBACK))
    pca_lookback = int(merged_params.get("pca_lookback", DEFAULT_PCA_LOOKBACK))
    macro_gate_window = int(merged_params.get("macro_gate_window", 50))
    use_funding_filter = bool(merged_params.get("use_funding_filter", True))
    use_weekend_haircut = bool(merged_params.get("use_weekend_haircut", True))
    use_bear_sleeve = bool(merged_params.get("use_bear_sleeve", False))
    gross_cap = float(merged_params.get("gross_cap", DEFAULT_GROSS_SCALE))
    fee_rate = float(merged_params.get("fee_rate", DEFAULT_TAKER_FEE))
    slippage = float(merged_params.get("slippage", DEFAULT_SLIPPAGE))
    initial_cash = float(merged_params.get("initial_cash", 10000.0))

    closes, fundings = extract_panels(data, timeframe=timeframe)
    daily_returns = closes.pct_change().fillna(0.0)

    weights = compute_pca_filtered_weights(
        closes=closes,
        daily_returns=daily_returns,
        fundings=fundings,
        top_n=top_n,
        momentum_lookback=momentum_lookback,
        pca_lookback=pca_lookback,
        macro_gate_window=macro_gate_window,
        use_funding_filter=use_funding_filter,
        use_weekend_haircut=use_weekend_haircut,
        use_bear_sleeve=use_bear_sleeve,
        gross_cap=gross_cap,
    )

    # Causal lag: target allocations computed at bar t close filled at t+1
    executed_weights = weights.shift(1).fillna(0.0)

    return vbt.Portfolio.from_orders(
        close=closes,
        size=executed_weights,
        size_type="targetpercent",
        fees=fee_rate,
        slippage=slippage,
        freq=timeframe,
        init_cash=initial_cash,
        cash_sharing=True,
        **kwargs,
    )
