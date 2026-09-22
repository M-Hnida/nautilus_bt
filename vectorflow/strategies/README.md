# Quantitative Strategies Library

This library implements robust, academic-backed quantitative strategies focusing on structural market edges rather than lagging technical indicators.

Strategies below the repository's Sharpe floor were removed on 2026-09-09
(audit: `scripts/research/run_strategy_sharpe_audit.py`): xsm (0.71), vaa (0.22),
liquidation_flush (0.37), donchian_breakout (0.25), pairs_stat_arb and
session_drift (0 trades, flat by design). risk_parity was removed on 2026-09-11
at operator request (2y run: Sortino 0.427, MaxDD -63%).

Retired 2026-09-19 on a 700-day / 10-asset measurement at identical costs
(METHODOLOGY.md §8.1.2): `pca_dispersion` (-57.2%, Sharpe -0.948), `pivot_trend`
(-36.0%, -1.212), `diversified_hold` (-26.6%, MaxDD 75%), `ts_momentum` (-25.2%),
`emerald_reversion` (-3.4%, -0.31). Their Nautilus twins
(`hyperbot/strategies/{emerald_reversion,pca_sprinter}.py`,
`hyperbot/backtest/pca_backtest.py`) were removed with them.

## 1. Daily Multi-Factor (Crypto Perpetuals)
* `daily_multi_factor.py`
* **Edge**: Cross-sectional factor premia (momentum, funding-carry, volatility) on liquid crypto perpetuals.
* **Logic**: Daily factor z-scores combined into target weights, executed causally with realistic costs.

## 2. Prop Firm Multi-Factor (CPPI)
* `prop_firm_multi_factor.py`
* **Edge**: Same multi-factor book wrapped in a cushion-proportional dynamic gear for prop-firm barrier survival (profit target, static drawdown floor, daily loss limit).
* **Logic**: Factor signals at unit gear; daily gear set from the CPPI cushion before the day's marks. See `config/propr_classic_1step.yaml` and `METHODOLOGY.md`.
