# Quantitative Strategies Library

This library implements robust, academic-backed quantitative strategies focusing on structural market edges rather than lagging technical indicators.

## 1. Time-Series Momentum (TSM)
* `ts_momentum.py`
* **Reference**: Moskowitz, Ooi, & Pedersen (2012) - "Time Series Momentum"
* **Edge**: Behavioral underreaction/overreaction leading to multi-month trend persistence across asset classes.
* **Logic**: Evaluates 12-month trailing returns. If positive, go long. If negative, go flat (or short). Inverse volatility sizing is used to target constant risk per asset.
* **Performance**: Achieves high risk-adjusted returns (Sharpe > 1.0) when applied to a highly diversified, uncorrelated universe (e.g., Equities, Long Bonds, Gold, Crypto).

## 2. Cross-Sectional Momentum (Relative Strength)
* `xsm.py`
* **Reference**: Jegadeesh & Titman (1993) - "Returns to Buying Winners and Selling Losers"
* **Edge**: Institutional herding and slow information diffusion.
* **Logic**: Ranks assets based on past 12-month return (excluding the most recent 1 month to avoid short-term mean reversion). Goes long the top `N` assets equally weighted.

## 3. Vigilant Asset Allocation (VAA) & Protective Asset Allocation (PAA)
* `vaa.py` and `paa.py`
* **Reference**: Wouter J. Keller & Jan Willem Keuning (2017, 2018)
* **Edge**: Dual momentum (Relative + Absolute) combined with hyper-reactive crash protection.
* **Logic**: Uses a weighted momentum score (`12*1M + 4*3M + 2*6M + 1*12M`). 
  - **VAA**: Binary 100% risk-on (top offensive asset) or 100% risk-off (top defensive asset).
  - **PAA**: Smoother equity curve. Calculates a "protection fraction" based on how many offensive assets have negative momentum, scaling smoothly into defense.

## 4. Risk Parity
* `risk_parity.py`
* **Edge**: Equal risk contribution across uncorrelated assets (the only "free lunch").
* **Logic**: Inverse-volatility weighting, rebalanced monthly. Highly volatile assets get smaller allocations.

## 5. Liquidation Flush (Pure OHLC)
* `liquidation_flush.py`
* **Edge**: Forced liquidation cascades on crypto (capitulation = forced selling, not drift).
* **Logic**: Sharp flush + volume spike vs 20-day average + parabolic acceleration of the pre-move + deceleration entry. No funding data required.

## 6. Diversified Hold (Benchmark Baseline)
* `diversified_hold.py`
* **Logic**: Buy-and-hold baseline for comparison. Not a signal — reference point only.
