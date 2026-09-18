# Quantitative Strategies Library

This library implements robust, academic-backed quantitative strategies focusing on structural market edges rather than lagging technical indicators.

Strategies below the repository's Sharpe floor were removed on 2026-09-09
(audit: `scripts/run_strategy_sharpe_audit.py`): xsm (0.71), vaa (0.22),
liquidation_flush (0.37), donchian_breakout (0.25), pairs_stat_arb and
session_drift (0 trades, flat by design). risk_parity was removed on 2026-09-11
at operator request (2y run: Sortino 0.427, MaxDD -63%).

## 1. Time-Series Momentum (TSM)
* `ts_momentum.py`
* **Reference**: Moskowitz, Ooi, & Pedersen (2012) - "Time Series Momentum"
* **Edge**: Behavioral underreaction/overreaction leading to multi-month trend persistence across asset classes.
* **Logic**: Evaluates 12-month trailing returns. If positive, go long. If negative, go flat (or short). Inverse volatility sizing is used to target constant risk per asset.
* **Performance**: Achieves high risk-adjusted returns (Sharpe > 1.0) when applied to a highly diversified, uncorrelated universe (e.g., Equities, Long Bonds, Gold, Crypto).

## 2. Daily Multi-Factor (Crypto Perpetuals)
* `daily_multi_factor.py`
* **Edge**: Cross-sectional factor premia (momentum, funding-carry, volatility) on liquid crypto perpetuals.
* **Logic**: Daily factor z-scores combined into target weights, executed causally with realistic costs.

## 3. Prop Firm Multi-Factor (CPPI)
* `prop_firm_multi_factor.py`
* **Edge**: Same multi-factor book wrapped in a cushion-proportional dynamic gear for prop-firm barrier survival (profit target, static drawdown floor, daily loss limit).
* **Logic**: Factor signals at unit gear; daily gear set from the CPPI cushion before the day's marks. See `config/propr_classic_1step.yaml` and `docs/METHODOLOGY.md`.

## 4. Pivot Trend (BTC 15m Perpetual)
* `pivot_trend.py`
* **Source**: Causal port of the user-supplied Pine v6 indicator "Pivot Trend [ChartPrime]" (ATR-offset confirmed pivots + supertrend state machine). Pivot confirmation lag (`right_bars`) replicated exactly — no lookahead.
* **Logic**: Long-only trend following on BTCUSDT 15m perpetual bars; funding embedded via a funding-adjusted price series; taker fees + slippage; 1-bar execution lag. Optional overlays (SMA50 gate, vol targeting, Kaufman ER filter, ATR chop filters, Schmitt vol-regime gate, fractional Kelly) are implemented but OFF in the shipped config — ER, Kelly, ATR chop filters, and the Schmitt/HMM regime gates were all REJECTED by pre-registered tests (`misc/pivot_trend_variants.py`, `misc/pivot_trend_chopfilter.py`, `misc/pivot_trend_regime_v2.py`, 2026-09-10; see `docs/advanced_quant_research.md` sec. 10).
* **Performance**: Full-period net Sharpe 0.75 (2024-09 .. 2026-09) — **below the repo 0.8 audit bar**; kept registered at user request for optimizer exploration.

## 5. Diversified Hold (Benchmark Baseline)
* `diversified_hold.py`
* **Logic**: Buy-and-hold baseline for comparison. Not a signal — reference point only.
