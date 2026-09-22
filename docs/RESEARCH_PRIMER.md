# Quantitative Strategy Methodology

This document outlines the rigorous framework for developing, validating, and deploying quantitative trading strategies in this repository. 

**Rule #1: No Brute Forcing.** Never optimize parameters randomly. Every parameter must have an economic or structural rationale.
**Rule #2: No "Indicator Bullshit".** Avoid lagging retail indicators (MACD, RSI, ICT concepts). Rely on statistical properties (variance, correlation, cross-sectional ranks) and structural market mechanics.
**Rule #3: Falsifiable Hypotheses.** Every signal must be tied to a testable hypothesis about market behavior.
**Rule #4: Zero-Fabrication & Strict Code Provenance.** Every metric presented to a user, auditor, or external reviewer must be directly reproducible by running a single command against the active codebase. Never blend numbers from scratchpads into production reports. If a strategy produces 11% CAGR with -11% MaxDD, report 11% CAGR with -11% MaxDD without exception.

---

## 1. Research Pipeline (The Process)

A strategy must pass through distinct phases before deployment:

### 1.1 Hypothesis Formulation
- Articulate the hypothesis in natural language: "Asset class X outperforms in regime Y because Z"
- Define success criteria BEFORE collecting data
- Reject if hypothesis cannot be falsified

### 1.2 Data Collection
- Source from reputable providers (Binance API, Yahoo Finance, broker feeds)
- Never use repainted data
- Document data quality issues explicitly

### 1.3 Backtesting
- Test hypothesis on historical data
- Document ALL parameters before optimization
- Track optimization separately from validation

### 1.4 Walk-Forward Validation
- Divide history into rolling windows (e.g., 5-year train, 1-year test)
- Optimize on in-sample, validate on out-of-sample
- Strategy must pass minimum 10+ independent test periods
- See Section 5 for detailed framework

### 1.5 Paper Trading / Simulation
- Run on live market data with zero capital
- Compare execution quality to backtest assumptions
- Minimum 30 days of paper trading before capital deployment

### 1.6 Live Deployment
- Start with small capital (<10% of target)
- Monitor execution quality, slippage, and fees
- Re-validate performance against backtest regularly

---

## 2. Idea Generation (The "Why")
Before writing a single line of code, a strategy must have a clearly articulated structural edge.
- **Risk Premia**: Are we getting paid for taking a specific risk? (e.g., Volatility Risk Premium, Term Structure Carry)
- **Behavioral Bias**: Are market participants forced into sub-optimal decisions? (e.g., Slow reaction to earnings, forced liquidations)
- **Structural Constraints**: Do institutional rules create predictable flows? (e.g., Month-end rebalancing, options hedging)

*If the rationale is "Moving Average Crossover", the strategy is rejected.*

### Recommended Academic Sources
- SSRN (arxiv.org/ssrn)
- ScienceDirect
- arXiv q-fin (quantitative finance)
- Journal of Portfolio Management

---

## 3. Universe Selection (The "Where")
Strategies should aim to trade a diversified portfolio of uncorrelated assets.
Trading a single asset (e.g., only BTC) forces the strategy to rely entirely on timing, which is extremely difficult.
Trading a portfolio of uncorrelated assets (e.g., Equities, Long Bonds, Gold, Crypto) allows us to rely on **Diversification**, which structurally increases the Sharpe Ratio (the only "free lunch" in finance).

### Minimum Portfolio Size
- At least 5 uncorrelated assets for statistical robustness
- More assets = better diversification, but beware of liquidity constraints

---

## 4. Signal Generation (The "When")
Signals must be based on clean, normalized statistics.

### 4.1 Time Series Momentum (Trend)
Does an asset have positive expected returns based on its own past distribution?
- *Best Practice (Keller's VAA)*: Use a weighted momentum score to respond quickly to crashes: `Score = 12*(1M Return) + 4*(3M Return) + 2*(6M Return) + 1*(12M Return)`. This prevents the fatal flaw of 200-day MAs lagging during fast crashes.
- Volatility-adjusted returns: Divide returns by realized volatility for normalization

### 4.2 Cross-Sectional Momentum
Ranking assets relative to peers to buy winners and sell losers.
- Z-score normalization across the universe
- Re-rank at each rebalance

### 4.3 Dual Momentum
Combine absolute momentum (trend) with relative momentum (cross-sectional).
- Use absolute momentum to filter to "in-trend" assets
- Use relative momentum to select best performers within those

### 4.4 Mean Reversion
Trading Z-score deviations from a structural mean (usually only viable for cointegrated pairs or highly mean-reverting structures like volatility).

### 4.5 The Overnight Anomaly
Capturing structural premiums (e.g., SPY historically gains all its returns overnight due to market microstructure and overnight news processing, while intraday is flat).

### 4.6 Volatility Risk Premium
Selling volatility (e.g., writing options) when implied > realized.

---

## 5. Position Sizing & Risk Management (The "How Much")
Position sizing is more important than the signal itself.

### 5.1 Risk Parity Methods

| Method | Description | Best For |
|--------|-------------|----------|
| **Inverse Volatility** | Weight = 1 / (asset vol)^2 | Simple implementation |
| **Equal Risk Contribution (ERC)** | Each asset contributes equal marginal risk | Balanced risk contribution |
| **Risk Budgeting** | Assign target risk % to each asset | Custom views |

**Formula for Inverse Volatility:**
```
weight_i = (1 / σ_i²) / Σ(1 / σ_j²)
```

**Formula for ERC:** Use numerical optimization to solve for weights where ∂(portfolio vol)/∂w_i are equal across all i.

### 5.2 Target Volatility
The portfolio as a whole must target a constant level of volatility (e.g., 15% annualized) to survive market regime changes.

```
position_size = (target_vol / realized_vol) * signal
```

### 5.3 Turnover & Friction Management
Rebalancing must be constrained. Rebalancing daily destroys alpha via transaction costs and slippage.
- Rebalance monthly, or use a "tolerance band" (e.g., only rebalance if allocation drifts > 5%)
- Consider "partial rebalancing" to reduce turnover

### 5.4 Maximum Position Limits
- No single asset > 30% of portfolio
- No single sector > 50% of portfolio

---

## 6. Backtesting & Validation (The "Truth")
A backtest is an exercise in trying to break your strategy, not make it look good.

### 6.1 Walk-Forward Validation Framework

| Component | Requirement |
|-----------|-------------|
| **Train Window** | Minimum 3-5 years |
| **Test Window** | 6-12 months |
| **Independent Tests** | Minimum 10 rolling periods |
| **Walk-Forward Ratio** | At least 50% of data in train vs test |

**Process:**
1. Divide data: [1970-2000 train] → [2001 test]
2. Move forward: [1970-2001 train] → [2002 test]
3. Repeat until end of data
4. Aggregate all test periods for performance metrics

### 6.2 Transaction Costs

| Asset Class | Realistic Fee | Slippage Estimate |
|-------------|---------------|-------------------|
| Crypto Spot | 0.05-0.1% | 0.1-0.2% |
| Equities | 0.01-0.05% | 0.05% |
| Futures | 0.01-0.02% | 0.02% |
| Options | 0.1-0.3% | Variable |

**Always model:**
- Commission (per trade)
- Spread (bid-ask)
- Slippage (especially for large orders)
- Market impact (for liquidating large positions)

### 6.3 Common Biases to Avoid

| Bias | Description | Mitigation |
|------|-------------|-------------|
| **Look-ahead** | Using data not yet available | Timestamp validation |
| **Survivorship** | Only using surviving assets | Include delisted securities |
| **Overfitting** | Fitting to noise | Walk-forward, low parameter count |
| **Regime Selection** | Cherry-picking time periods | Full history + walk-forward |

### 6.4 Minimum Viable Metrics

| Metric | Target | Rationale |
|--------|--------|-----------|
| Sharpe Ratio | > 1.4 (net of fees) | Risk-free return premium |
| Max Drawdown | < 20% | Survival in worst case |
| Beta to S&P 500 | < 0.3 | True diversification |
| Calmar Ratio | > 1.0 | Return per unit drawdown |
| Win Rate | Context-dependent | Don't optimize win rate alone |
| Profit Factor | > 1.5 | Gross profit / gross loss |
| Recovery Time | < 12 months | Average time to recover DD |

### 6.5 Stress Testing

Test strategy under historical crisis scenarios:
- 2008 Financial Crisis
- 2020 COVID Crash
- 2022 Rate Shock (40-year high inflation)
- Flash crashes (e.g., 2010 Flash Crash, 2021 crypto crashes)

Strategy must demonstrate survival (not necessarily profitability) in all scenarios.

---

## 7. Key References

### Academic Papers
- Keller & Keuning (2017): "Breadth Momentum and Vigilant Asset Allocation"
- Keller & van Putten (2012): "Generalized Momentum and Flexible Asset Allocation"
- Keller, Butler & Kipnis (2015): "Momentum and Markowitz: A Golden Combination"
- DeMiguel et al. (2007): "Optimal Versus Naive Diversification"

### Key Concepts
- Risk Parity: ReSolve Asset Management research
- Walk-Forward Analysis: Arxiv 2512.12924 "Interpretable Hypothesis-Driven Trading"
- Time Series Momentum: Moskowitz, Ooi & Pedersen (2012)

---

## 8. Strategy Rejection Criteria

A strategy is rejected if any of these apply:
- [ ] No clear economic hypothesis
- [ ] Optimizes on < 3 years of in-sample data
- [ ] Fails walk-forward validation ( Sharpe < 1.0 in OOS)
- [ ] Max drawdown exceeds 30% in any test period
- [ ] Relies on single asset or highly correlated assets
- [ ] No paper trading phase completed
- [ ] Performance highly sensitive to small parameter changes

---

## 9. Quantitative Research Pipeline & Factor Practices

*Synthesized from institutional crypto research (0xTatara, Minara CoinFull Prime) and perpetual market microstructure.*

### 9.1 The Core Philosophy: "A Filtration System, Not a Prediction Engine"
Markets are overwhelmingly dominated by noise. A robust research pipeline does not seek a magical curve-fitted indicator; it operates as a multi-stage **filtration system** designed to prevent false discoveries and randomness from reaching capital:
```
Raw Data ➔ Falsifiable Hypothesis ➔ Direction Testing ➔ Cross-Sectional Normalization ➔ Regime Filter ➔ Sizing & Tolerance ➔ Frictional Simulation ➔ Production Loop
```

### 9.2 Essential Principles for Crypto Factor Strategies

1. **Cross-Sectional Standardization (Z-Scoring)**:
   Absolute returns cannot be compared directly across crypto assets because volatility varies by an order of magnitude between BTC and altcoins. Standardize factors cross-sectionally across the universe at each bar:
   $$Z_k(i, t) = \frac{X_k(i, t) - \mu_k(t)}{\sigma_k(t)}$$
   This guarantees unitless, scale-invariant rankings.

2. **Factor Ablation Testing**:
   When combining signals, test dropping one factor at a time. Prioritize factors with near-zero correlation with price momentum (e.g., perpetual funding rates). Low-correlation factors produce the highest marginal Sharpe enhancement.

3. **Raw vs. Flipped Directional Verification**:
   Backtest both raw ($+X$) and flipped ($-X$) versions of candidate signals. In crypto, factors often behave differently from textbook definitions (e.g., moving average distance can act as short-term momentum in bull runs, but mean-reversion during chop).

4. **Tolerance Bands & Friction Management**:
   Daily rebalancing without friction control destroys alpha through turnover fees. Enforce a buffer threshold (e.g., 5% to 8% target weight drift). If $|w_{\text{target}} - w_{\text{current}}| < \text{tolerance}$, execute zero orders.

5. **Macro Regime Gating**:
   Crypto altcoins possess heavy systemic beta to Bitcoin. Gating allocation based on Bitcoin's structural trend (e.g., $P_{\text{BTC}} > \text{SMA}_{50}$) cuts portfolio exposure to cash during bear cycles, dramatically suppressing max drawdown.

6. **Inverse-Volatility Risk Sizing (Risk Parity)**:
   Avoid equal-dollar weighting. Sizing positions inversely to realized volatility ($w_i \propto 1 / \sigma_{i, 20d}$) ensures high-beta assets do not dominate total portfolio variance over core anchors.

---

## 10. Composite Model-Selection Score (Q)

When comparing candidate configurations, rank by a single composite score with multiplicative (Cobb-Douglas) form so a near-zero component vetoes the candidate. Exponents sum to 1.0.

$$
\boxed{
Q =
So^{0.25}
\cdot
t^{0.20}
\cdot
IR^{0.15}
\cdot
EV^{0.10}
\cdot
N^{0.05}
\cdot
Stability^{0.10}
\cdot
Calmar^{0.15}
}
$$

All seven inputs are min-max normalized to $(0, 1]$ across the candidate set first (flat inputs map to 1.0; negatives clipped to epsilon — fractional exponents require non-negative bases). Sortino keeps the lead weight; Calmar takes the second voice from Sharpe/t/IR proportionally, since return-per-unit-tail is the binding prop-firm constraint.

| Variable | Definition |
|----------|------------|
| $So$ | Sortino ratio (downside deviation only — harder to inflate with upside spikes than Sharpe, hence the lead weight) |
| $t$ | t-stat of mean return ($\bar{r} / \sigma \cdot \sqrt{n}$) |
| $IR$ | Information ratio vs benchmark. For perps: $IR = IR_{BTC}$ (benchmark is BTC) |
| $EV$ | Net expected value, **including fees + slippage + funding** |
| $N$ | Number of trades |
| $Stability$ | OOS/IS Sortino ratio, clipped to $[0, 1]$ |
| $Calmar$ | CAGR / \|MaxDD\| (§6.4 targets > 1.0) |

### Hard constraints (reject regardless of Q)

$$
EV_{net} > 0, \quad N \ge N_{min}, \quad MaxDD \le DD_{max}, \quad Sortino \ge 2.0, \quad Calmar > 1.0
$$

Defaults: $N_{min} = 30$, $DD_{max} = 0.06$, $So_{min} = 2.0$ (Propr 1-Step calibration; the general-methodology ceiling in §6.4 remains 20%). The 2.0 Sortino bar is realistic in-sample for strategies with genuine downside control (reference: IS Sortino ~2.5 causal) but demanding out-of-sample — OOS evaluation reports pass/fail honestly rather than re-ranking. Sortino does not bound tail risk, so the $MaxDD$ constraint stays regardless.

### Protocol

Optimize (rank) on in-sample Q, then evaluate the same $Q$ formula out-of-sample for the winner — no OOS re-ranking. Implementation: `vectorflow/validation/q_score.py` (`compute_q_score`, `select_is_evaluate_oos`; pure functions, validation layer only).

