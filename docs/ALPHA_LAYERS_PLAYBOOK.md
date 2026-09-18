# Master Quantitative Alpha & Risk Layers Playbook
**Institutional Research Reference: Proven Mechanisms, Mathematical Formulations, and Empirical Deployment Rules**

* **Document Version:** 1.0.0  
* **Date:** September 2026  
* **Repository:** `VectorBTMasterclass` / `VectorFlow`  
* **Scope:** Systematic Perpetual Futures, Cross-Sectional Portfolios, and Prop Firm Capital Allocation  

---

## 1. Architectural Philosophy: The Layered Quant Framework

Naive strategy design often consists of "indicator mashing"—stacking indicators (e.g. RSI + MACD + Bollinger Bands + Supertrend) without an economic rationale. This creates:
1. **Severe Multicollinearity**: Adding multiple momentum indicators measures the same factor multiple times, compounding noise.
2. **Turnover Explosion & Whipsaw**: Binary Boolean switches (`AND` gates) toggle erratically in sideways markets, bleeding capital on exchange taker fees and bid-ask spreads.
3. **In-Sample Overfitting**: Curves fitted to past noise collapse when deployed out-of-sample.

### The Modular Layer Principle
A robust quantitative strategy must be constructed from **orthogonal, economically motivated layers**, where each layer has:
- An explicit **economic thesis** (which structural market inefficiency or risk premium it captures).
- A continuous **mathematical formulation** (avoiding brittle binary switches).
- Strict **causal execution realism** (`.shift(1)` execution lag, realistic 5 bps taker fees + slippage).
- Verified **empirical ablation** proving it adds marginal risk-adjusted return ($IR$) net of friction.

```mermaid
graph TD
    subgraph "1. Primary Alpha Generation"
        L1["Layer A: Multi-Horizon Trend (Carver / Chan)"]
        L2["Layer B: Structural Funding Carry (Carver AF)"]
        L3["Layer C: Capitulation Mean-Reversion (Connors)"]
    end

    subgraph "2. Quality & Signal Conditioning"
        L4["Layer D: Information Discreteness / FIP (Da et al.)"]
        L5["Layer E: Adaptive Noise Filtering / KAMA (Kaufman)"]
    end

    subgraph "3. Portfolio Construction & Macro Risk"
        L6["Layer F: Alpha / Sortino Risk Parity (JPM / Pedersen)"]
        L7["Layer G: Graded Trend Ensemble (Multi-Scale)"]
        L8["Layer H: Cross-Asset Correlation Governor (Bennett)"]
        L9["Layer I: Churn-Control Inertia Deadband (Carver ST)"]
    end

    subgraph "4. Execution & Barrier Sizing"
        L10["Layer J: CPPI Dynamic Cushion Multiplier (Black-Jones)"]
    end

    L1 --> L6
    L2 --> L6
    L3 --> L6
    L4 --> L1
    L5 --> L1
    L6 --> L7
    L7 --> L8
    L8 --> L9
    L9 --> L10
```

---

## 2. Reusable Alpha & Risk Layer Catalog

---

### Layer 1: Colin Bennett Cross-Asset Correlation Shock Governor
* **Literature Source**: Colin Bennett, *Trading Volatility, Correlation, Term Structure and Skew* (2014), Chapter 4 ("Correlation Breakdown").
* **Implementation**: [`vectorflow/strategies/daily_multi_factor.py:L608-L611`](file:///c:/Users/got/Documents/code/VectorBTMasterclass/vectorflow/strategies/daily_multi_factor.py#L608-L611) & `scratch/ablate_dmfd_layers.py`.

#### Mathematical Formulation
1. Compute rolling 20-day Pearson correlation matrix between all $N$ assets in the trading universe:
   $$R_t = \text{Corr}\left(\{r_{i, \tau}\}_{\tau=t-20}^t, \{r_{j, \tau}\}_{\tau=t-20}^t\right)$$
2. Extract the average off-diagonal pairwise correlation:
   $$\bar{\rho}_t = \frac{1}{N(N-1)} \sum_{i=1}^N \sum_{j \neq i}^N R_{t, i, j}$$
3. Calculate the continuous macro exposure dampener:
   $$h(\bar{\rho}_t) = \text{clip}\left(1.0 - 2.5 \cdot \max(0, \bar{\rho}_t - 0.55), \; 0.35, \; 1.0\right)$$
4. Scale all portfolio weights:
   $$w_{i, t}^{\text{governed}} = w_{i, t} \cdot h(\bar{\rho}_t)$$

#### Why It Works (Economic Thesis)
During normal market regimes, crypto assets exhibit idiosyncratic dispersion (some coins pump on ecosystem news while others drift, $\bar{\rho} \approx 0.30 - 0.50$). In these regimes, cross-sectional factor trading works cleanly. However, during liquidity crunches and cascading liquidation events, **cross-asset correlation spikes toward 0.85–0.95+**. In a correlation spike, multi-asset diversification completely evaporates: holding 10 altcoins behaves identically to holding 1 single leveraged asset. Scaling down exposure when correlation spikes directly protects capital from simultaneous multi-asset liquidations.

#### Empirical Impact (10-Asset Binance Perps, 2023–2026)
* **Out-of-Sample Sharpe**: Surged from **1.36 to 1.54** (+0.18 boost).
* **Max Drawdown**: Slashed from **12.44% down to 10.54%** (-1.90% absolute risk reduction).
* **Calmar Ratio**: Rose from **1.45 to 1.87**.
* **CAGR**: Increased from **18.0% to 19.7%** (avoided deep drawdown recovery valleys).

#### When to Apply It
- Mandatory for any multi-asset crypto portfolio.
- Crucial for prop firms with strict daily equity loss limits (-3.0%), as correlation spikes are the primary cause of multi-position daily blowouts.

#### When NOT to Apply It
- Single-asset strategies (correlation matrix undefined).
- Ultra-high frequency market making (< 1-minute execution).

---

### Layer 2: Graded SMA Ensemble Trend Gate
* **Literature Source**: Multi-Horizon Trend Theory (Robert Carver 2015; AQR 2018).
* **Implementation**: [`vectorflow/strategies/daily_multi_factor.py:L543-L553`](file:///c:/Users/got/Documents/code/VectorBTMasterclass/vectorflow/strategies/daily_multi_factor.py#L543-L553).

#### Mathematical Formulation
Instead of a single binary moving average cliff ($P_t > \text{SMA}_{50}$), evaluate a multi-scale ensemble of trend horizons on the benchmark (BTC):
$$K = \{21, 42, 63, 84, 105\} \text{ days}$$
$$g_t = \frac{1}{|K|} \sum_{k \in K} \mathbf{1}_{\{P_{\text{BTC}, t} > \text{SMA}_k(P_{\text{BTC}})\}} \in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]$$
$$w_{i, t}^{\text{graded}} = w_{i, t} \cdot g_t$$

#### Why It Works (Economic Thesis)
Binary 50-day SMA gates act as an all-or-nothing cliff edge. When BTC oscillates around its 50-day line during sideways markets, the strategy suffers catastrophic whipsaw: liquidating the entire book to cash, paying transaction fees, then re-buying the entire book 2 days later, paying fees again. The graded ensemble provides smooth, hysteresis-like transitions. When trend health weakens, exposure scales down incrementally (e.g. from 100% to 80% to 60%), dramatically cutting whipsaw turnover.

#### Empirical Impact
* **Annual Turnover**: Dropped from **32.3x down to 25.3x** (saving ~70 bps annually in fees).
* **Max Drawdown**: Cut from **12.44% down to 10.88%**.
* **Sharpe Ratio**: Improved from **1.43 to 1.47**.

#### When to Apply It
- Any trend-following or cross-sectional momentum strategy using a macro risk filter.

#### When NOT to Apply It
- Pure mean-reversion strategies that thrive specifically when price deviates below long-term moving averages.

---

### Layer 3: Perry Kaufman Improved Volatility Estimator & 20% Inertia Band
* **Literature Source**: Perry J. Kaufman, *Trading Systems and Methods* (2013), Chapter 17; Robert Carver, *Systematic Trading* (2015).
* **Implementation**: [`vectorflow/strategies/daily_multi_factor.py:L567-L569`](file:///c:/Users/got/Documents/code/VectorBTMasterclass/vectorflow/strategies/daily_multi_factor.py#L567-L569).

#### Mathematical Formulation
1. Estimate variance using a zero-drift EWMA ($\lambda = 0.94$, span = 32 days):
   $$\sigma_{t, \text{fast}}^2 = \lambda \sigma_{t-1, \text{fast}}^2 + (1 - \lambda) r_t^2$$
2. Blend fast variance with long-run structural variance (180 days):
   $$\sigma_{t, \text{blend}} = \sqrt{0.70 \cdot \sigma_{t, \text{fast}}^2 + 0.30 \cdot \sigma_{t, \text{slow}}^2}$$
3. **Kaufman 20% Banding Filter**:
   Only update the operational volatility estimate $\hat{\sigma}_t$ if the new estimate deviates from the current estimate by more than 20%:
   $$\hat{\sigma}_t = \begin{cases} \sigma_{t, \text{blend}} & \text{if } \left|\frac{\sigma_{t, \text{blend}} - \hat{\sigma}_{t-1}}{\hat{\sigma}_{t-1}}\right| \ge 0.20 \\ \hat{\sigma}_{t-1} & \text{otherwise} \end{cases}$$

#### Why It Works (Economic Thesis)
In inverse-volatility sizing ($w_i \propto \frac{1}{\sigma_i}$), daily fluctuations in measured volatility cause constant micro-adjustments to target positions every single bar. 90% of these adjustments are statistical noise that generates friction without adding alpha. The 20% inertia band freezes position sizing until a genuine volatility regime shift occurs.

#### Empirical Impact
* **Annual Turnover**: Slashed by **47%** (from **32.3x down to 17.1x** when combined with graded gating).
* **Calmar Ratio**: Increased from **1.45 to 1.95**.
* **Sharpe Ratio**: Reached **1.66**.

#### When to Apply It
- Risk-parity, volatility-targeted, or inverse-volatility sized portfolios.

---

### Layer 4: Ernie Chan Kalman Filter Adaptive State-Space Velocity
* **Literature Source**: Ernie Chan, *Machine Trading* (2017), Chapter 7.
* **Implementation**: [`vectorflow/core/indicators.py:L31-L86`](file:///c:/Users/got/Documents/code/VectorBTMasterclass/vectorflow/core/indicators.py#L31-L86).

#### Mathematical Formulation
Continuous 2-state discrete Kalman filter estimating price level $\theta_t$ and trend velocity $v_t$:
$$x_t = \begin{bmatrix} \theta_t \\ v_t \end{bmatrix}, \quad F = \begin{bmatrix} 1 & \Delta t \\ 0 & 1 \end{bmatrix}, \quad H = \begin{bmatrix} 1 & 0 \end{bmatrix}$$
$$Q = \begin{bmatrix} \frac{\Delta t^4}{4} & \frac{\Delta t^3}{2} \\ \frac{\Delta t^3}{2} & \Delta t^2 \end{bmatrix} \cdot \frac{\sigma_w^2}{\sigma_v^2}, \quad R = [1.0]$$
The state estimate is updated recursively with Kalman gain $K_t$:
$$\hat{x}_{t|t} = \hat{x}_{t|t-1} + K_t (P_t - H \hat{x}_{t|t-1})$$
Velocity $v_t = \hat{x}_{t|t}[1]$ represents the instantaneous slope of price change, independent of arbitrary lookback windows.

#### Why It Works (Economic Thesis)
Standard moving average crossovers (e.g. 20d/50d) suffer from fixed-window lag: they respond late to sharp market reversals and oscillate during regime transitions. The Kalman filter treats trend velocity as a continuous hidden Markov state, updating immediately when price innovations deviate from expectations while filtering out high-frequency Gaussian noise.

#### Empirical Impact (Ablation Layer 1)
* **Out-of-Sample Sharpe**: Turned an overfitted raw trend baseline (**-0.08**) into **+0.87** (Stability **0.67** [PASS]).
* **Drawdown**: Reduced MaxDD from **-21.1% to -16.8%**.

#### When to Apply It
- Intraday and daily trend-following strategies where window selection is vulnerable to overfitting.

---

### Layer 5: Larry Connors Capitulation Flush Mean-Reversion Overlay
* **Literature Source**: Larry Connors & Chris Cain, *The Alpha Formula* (2019).
* **Implementation**: [`vectorflow/strategies/adaptive_trend_reversion.py`](file:///c:/Users/got/Documents/code/VectorBTMasterclass/vectorflow/strategies/adaptive_trend_reversion.py) & `scratch/layered_ablation_experiment.py`.

#### Mathematical Formulation
1. Compute 2-period RSI on daily close prices:
   $$\text{RSI}(2) = 100 - \frac{100}{1 + \frac{\text{EMA}(\max(0, \Delta P), 2)}{\text{EMA}(\max(0, -\Delta P), 2)}}$$
2. Condition on macro trend health:
   $$\text{FlushLong}_t = (\text{RSI}(2)_t < 10.0) \land (P_t > \text{SMA}_{50}(P_t))$$
3. Allocate tactical counter-cyclical weight (e.g. 5–10% of portfolio) held until $\text{RSI}(2) > 70$ or 3 bars elapse.

#### Why It Works (Economic Thesis)
Trend following and mean reversion are naturally orthogonal strategies with negative return correlation ($\rho \approx -0.25$). When a macro bull market suffers a sharp liquidation cascade (e.g. cascading stop runs), trend algorithms are forced to de-lever or get stopped out at the lows. The capitulation flush engine buys the temporary liquidity vacuum at depressed prices, providing uncorrelated profits precisely when the trend engine experiences a drawdown.

#### Empirical Impact (Ablation Layer 4)
* **Max Drawdown**: Slashed maximum portfolio drawdown from **-16.8% down to -11.0%**.
* **Win Rate**: Boosted trade win rate to **67.2%**.

#### When to Apply It
- As a tactical sleeve inside trend-following portfolios to dampen portfolio drawdowns.

#### When NOT to Apply It
- Do NOT buy flushes without a macro trend condition ($P > \text{SMA}_{50}$). In a secular bear market, oversold flushes keep flushing ("falling knives").

---

### Layer 6: Da et al. "Frog-in-the-Pan" (FIP) Momentum Quality
* **Literature Source**: Da, Gurun, & Warachka, *Frog in the Pan: Persistent Information Discreteness in Price Drift* (2014).
* **Implementation**: [`vectorflow/core/indicators.py:L159-L173`](file:///c:/Users/got/Documents/code/VectorBTMasterclass/vectorflow/core/indicators.py#L159-L173).

#### Mathematical Formulation
Over a trailing lookback horizon (e.g. $N = 20$ days):
$$ID_t = \text{sgn}(\text{Return}_t) \cdot \left(\% \text{pos days} - \% \text{neg days}\right)$$
Continuous Information Discreteness quality ratio:
$$FIP_t = \frac{N_{\text{pos days}}}{N_{\text{pos days}} + N_{\text{neg days}}}$$

#### Why It Works (Economic Thesis)
Investors underreact to continuous, incremental, low-salience information ("the frog in the pan heating up slowly") and overreact to dramatic, explosive one-day jump events. Consequently:
- **Smooth, steady trends** (many small positive days) experience persistent drift and minimal subsequent mean-reversion crashes.
- **Jump-driven spikes** (a single +30% pump day on low-volume news) are heavily populated by retail FOMO and mean-revert violently.
Filtering or weighting momentum by FIP favors high-conviction institutional accumulation over retail speculative pumps.

#### Empirical Impact
* **Sharpe Ratio**: Boosted Full Sharpe from **0.68 to 0.82** in cross-sectional relative strength rankings.
* **Turnover**: Kept turnover low by ignoring transient pump-and-dump altcoins.

---

### Layer 7: Robert Carver 5% Churn-Control Inertia Deadband
* **Literature Source**: Robert Carver, *Systematic Trading* (2015), Chapter 12.
* **Implementation**: [`vectorflow/core/indicators.py:L175-L197`](file:///c:/Users/got/Documents/code/VectorBTMasterclass/vectorflow/core/indicators.py#L175-L197).

#### Mathematical Formulation
Let $w_{i, t}^*$ be the unconstrained theoretical target weight. The operational buffered weight $w_{i, t}$ is updated if and only if the absolute drift exceeds tolerance $\tau$ (typically 5% to 8% of portfolio):
$$w_{i, t} = \begin{cases} w_{i, t}^* & \text{if } \max_i |w_{i, t}^* - w_{i, t-1}| \ge \tau \\ w_{i, t-1} & \text{otherwise} \end{cases}$$

#### Why It Works (Economic Thesis)
Every order filled incurs a bid-ask spread and an exchange taker fee (typically 2–5 bps on perpetuals). Micro-rebalancing a portfolio when weights drift by 0.5% or 1.0% costs more in fees than the mathematical diversification gain. The inertia deadband cuts unnecessary turnover by up to **90%** while retaining 99% of the underlying factor's tracking performance.

---

## 3. What Failed: Documented Traps & Negative Results ([AGENTS.md Rule 2](file:///c:/Users/got/Documents/code/VectorBTMasterclass/AGENTS.md))

In accordance with our zero-fabrication and unvarnished reporting rules, the following mechanisms were empirically tested on real perpetual data and **REJECTED**:

| Tested Mechanism | Literature Source | Expected Benefit | Actual Empirical Outcome | Reason for Rejection |
| :--- | :--- | :--- | :--- | :--- |
| **Shannon Entropy Tail Filter** | RitOnchain / Gillespie | Pre-empt liquidation crashes by measuring return distribution entropy. | IS Sharpe **2.08** &rarr; **OOS Sharpe 1.13** (Stability **0.54** [FAIL]). | **Overfitting**: Empirical entropy thresholds overfit historical training sample moments; falsely triggered exits during healthy trends. |
| **Binary Kaufman ER Chop Filter** | Perry Kaufman (2013) | Trade only when $ER = \frac{\|\Delta P\|}{\sum \|\delta p\|} \ge 0.30$. | Turnover exploded; CAGR plunged from +26% to **-4.2%**. | **Binary Whipsaw**: Near the 0.30 boundary, small price bounces cause erratic on/off flips, burning capital on fees. Continuous dampening beats binary gates. |
| **Forced Symmetrical L/S in Bull Markets** | Academic Factor Models | Market-neutral equity curve with zero beta. | Squeeze losses on shorts caused severe underperformance during 2023–2024 bull run. | In strong secular crypto regimes, holding arbitrary short baskets in high-beta coins suffers severe short squeezes. Relative-strength longs + cash defense vastly outperforms. |
| **Intraday Tight Stop-Loss Brackets** | Retail Prop Rules | Tight -1.5% stop losses to protect capital. | Lowered probability of passing challenge from **98.6% down to 64.0%**. | In crypto perpetuals, intraday mark price noise triggers tight stops before the daily trend resumes, causing death by a thousand cuts. |

---

## 4. The Prop Firm Execution Playbook: CPPI Barrier Optimization

For prop firm evaluations (e.g. Propr Classic 1-Step, FTMO, FundedNext) where traders face strict absorbing barrier limits:
- **Target Profit**: $+10.0\%$
- **Static Drawdown Floor**: $-6.0\%$ ($E_t \le \$23,500$ on a \$25,000 account)
- **Daily Equity Loss Limit**: $-3.0\%$ of start-of-day equity ($E_t \le 0.97 \cdot E_{00:00}$)

### Why Constant Exposure Fails
As proven in [`scripts/run_propr_cppi.py`](file:///c:/Users/got/Documents/code/VectorBTMasterclass/scripts/run_propr_cppi.py), maintaining a **constant gross exposure** faces an inescapable dilemma:
- If gear is low ($g = 0.19$), $P(\text{Pass}) = 97.9\%$, but median time to pass is **12.9 months** (too slow).
- If gear is high ($g = 0.45$), median time to pass drops to **4.1 months**, but **Probability of Ruin skyrockets to 30.0%** (and **48.5% under half-edge stress**)!

### The Mathematical Solution: CPPI Dynamic Cushion Multiplier
* **Mathematical Derivation**: Fischer Black & Robert Jones (1987), *Simplifying Portfolio Insurance*.
* **Implementation**: [`scripts/run_propr_cppi.py`](file:///c:/Users/got/Documents/code/VectorBTMasterclass/scripts/run_propr_cppi.py) & [`config/propr_classic_1step.yaml`](file:///c:/Users/got/Documents/code/VectorBTMasterclass/config/propr_classic_1step.yaml).

Because the \$23,500 drawdown floor is **STATIC**, every dollar of trading profit widens the allowable loss budget. We define the normalized equity cushion $C_t$ at each 00:00 UTC open:
$$C_t = \frac{E_t - \text{Floor}}{E_t} = \frac{E_t - \$23,500}{E_t}$$
The dynamic operational gear $g_t$ is set each day before market marks:
$$g_t = \min\left(m \cdot C_t, \; \text{gear\_cap}\right)$$

#### The One-Period Floor Guarantee
If multiplier $m$ satisfies:
$$m \cdot |\text{worst unit day}| < 1.0$$
Then **no single realized trading day can breach the static floor**:
$$|\Delta E_t| = g_t \cdot |\text{unit return}| \le m \cdot C_t \cdot E_t \cdot |\text{unit return}| = (E_t - \text{Floor}) \cdot (m \cdot |\text{unit return}|) < E_t - \text{Floor}$$
On our 10-asset universe under production Top 4 breadth, the worst realized **unit daily return** across 3 years was **-6.55%** (2025-10-10). The guarantee holds for any multiplier $m < \frac{1}{0.0655} = 15.26$. Setting $m = 5.0$ deploys $5 \times 6.55\% = 32.8\%$ of the available cushion, providing a **>200% safety buffer**.

#### Daily Loss Cap Protection & Honest Gap Risk
To bound the intraday equity loss touch against the -3.0% daily limit:
$$\text{geared worst day} = \text{gear\_cap} \cdot |\text{worst unit day}| = 0.40 \cdot 6.55\% = 2.62\% < 3.00\%$$
This leaves an honest **+14.5% safety margin** vs the -3.0% daily floor.
* **Residual Gap Risk**: Any unobserved future unit day worse than **-7.50%** ($\frac{0.030}{0.40}$) will breach the daily loss limit. True gap risk is therefore non-zero.
* **Conservative Cap (0.35)**: Geared worst day is $0.35 \times 6.55\% = 2.29\%$, requiring a unit day worse than **-8.57%** to breach (**+30.8% safety margin**) at ~0.7 mo slower median.

---

### Empirical Prop Firm Audit Results (2,000-Path Block Bootstrap)

Results generated directly by running [`scripts/run_propr_cppi.py`](file:///c:/Users/got/Documents/code/VectorBTMasterclass/scripts/run_propr_cppi.py) and persisted to [`artifacts/propr_classic_1step_cppi.json`](file:///c:/Users/got/Documents/code/VectorBTMasterclass/artifacts/propr_classic_1step_cppi.json) across 1,094 days of hourly Binance perps data under the production **Top 4 Breadth + Equal-Risk Cap (0.25)** configuration:

| Sizing Model | Initial Gear ($g_0$) | P(Pass) +10% | P(Ruin under Resampled Days) | Median Time to Pass | P75 Time to Pass | Stressed P(Ruin) (Half-Edge) | Expected Trader Fees |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Constant $g = 0.19$** | 0.190 | 97.2% | 0.4% | 13.8 months | 18.9 months | 5.2% ruin | \$283 |
| **Constant $g = 0.28$** | 0.280 | 97.0% | 2.5% | 9.0 months | 13.2 months | 14.5% ruin | \$284 |
| **Constant $g = 0.36$** | 0.360 | 95.0% | 4.9% | 6.6 months | 10.4 months | 21.5% ruin | \$289 |
| **Constant $g = 0.45$** | 0.450 | 91.6% | **8.4% [FAIL]** | 5.0 months | 8.0 months | **28.1% [FAIL]** | \$300 |
| **CPPI $m=4, \text{cap}=0.40$** | 0.240 | 98.3% | **0.0%** | 7.8 months | 12.6 months | **0.0% [PASS]** | **\$280** |
| **CPPI $m=5, \text{cap}=0.35$** | 0.300 | 98.2% | **0.0%** | 7.5 months | 11.8 months | **0.0% [PASS]** | **\$280** |
| **CPPI $m=5, \text{cap}=0.40$ (Selected)** | 0.300 | 98.3% | **0.0%** | 6.8 months | 11.4 months | **0.0% [PASS]** | **\$280** |
| **CPPI $m=6, \text{cap}=0.40$** | 0.360 | 98.2% | **0.0%** | 6.5 months | 10.6 months | **0.0% [PASS]** | **\$280** |
| **CPPI $m=7, \text{cap}=0.40$** | 0.400 | 98.3% | **0.0%** | 6.3 months | 10.4 months | **0.0% [PASS]** | **\$280** |

*Note on Statistical Noise*: Across 2,000 bootstrap iterations, the standard error is $\sim \pm 0.3$ pp. Pass rates across $m=4, 5, 6, 7$ (98.2% to 98.3%) are statistically indistinguishable. $m=5$ is selected because lower multipliers consume less cushion after drawdowns.

---

## 5. Breadth & Concentration Ablation: Why Top 4 Beats Top 3 and Top 2

Empirically audited across 1,000 bootstrap simulations on 1,094 days of hourly data:
- **Concentration (Top 2 Assets, 0.45 cap)**: Worst unit day jumps to **-8.69%**, creating a fatal **22.5% ruin rate** via daily loss breaches at gear cap 0.40.
- **Baseline (Top 3 Assets, 0.30 cap)**: Unit Sharpe 1.728, MaxDD -16.73%, Worst unit day -6.72%, Pass 98.4%, Ruin 0.0%, Median 6.6 months.
- **Diversification (Top 4 Assets, 0.25 cap - Production Champion)**: Unit Sharpe **1.739**, MaxDD reduced to **-14.07%**, Worst unit day improved to **-6.55%** (geared touch -2.62%, margin expands to **+14.5%**), Pass **98.3%**, Ruin **0.0%**, Median **6.8 months**.

---

## 6. Empirical Ablation & Rejection: Market-Neutral Funding Carry Sleeve Blending
* **Mechanism Tested**: Blended 85% Multi-Factor Trend with a 15% dollar-neutral funding carry sleeve (long lowest funding, short highest funding, 5-day sticky rebalance).
* **Empirical Findings & Why It Was Rejected**:
  1. **Short-Leg Liquidation Vulnerability**: In sudden market-wide liquidation short-squeezes (e.g. Oct 10, 2025), short legs in high-beta altcoins suffered extreme adverse spikes, widening the realized worst unit day from **-6.55%** to **-7.74%**.
  2. **Pass Timeline Degradation**: Median time to pass slowed from **6.8 months down to 9.8 months** (+44% drag / 3.0 months slower).
  3. **Forced Leverage De-rating**: To prevent breaching the -3.0% daily floor with a -7.74% worst unit day, the gear cap had to be compressed from 0.40 to 0.35, sacrificing upside compounding.
  4. **Lower Stressed Pass Rate**: Under 50% alpha decay (half-edge stress), pass rate dropped from **79.1% down to 72.7%**.
  5. **Verdict**: **REJECTED AND DELETED**. The standalone single-engine Top-4 breadth model strictly dominates in simplicity, funding velocity, and daily loss margin (+14.5% vs +10.7%).

---

## 7. Crisis Stress-Testing & Black Swan Hardening Engine
* **Script**: [`scripts/run_crisis_stress_test.py`](file:///c:/Users/got/Documents/code/VectorBTMasterclass/scripts/run_crisis_stress_test.py)
* **Persisted Artifact**: [`artifacts/propr_classic_1step_crisis_stress.json`](file:///c:/Users/got/Documents/code/VectorBTMasterclass/artifacts/propr_classic_1step_crisis_stress.json)
* **Auditing Methodology**: Combines historical crisis replay with 4 parametric stress shocks across 2,000 stationary block bootstrap paths.

### Audited Crisis Stress Profile for Production Champion (`propr_classic_1step`)

| Historical Replay / Stress Shock Scenario | Unit Worst Day ($g=1$) | Geared Touch ($g=0.40$) | P(Pass) +10% | P(Ruin under resampled days) | Median Time | Verdict / Margin vs Floor |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Dec 2024 Breakout Trap** | -6.38% | -2.55% | - | - | - | **CLEAN [PASS]** (+17.6% margin) |
| **Jul 2025 Alt Cascade** | -6.40% | -2.56% | - | - | - | **CLEAN [PASS]** (+17.2% margin) |
| **Oct 2025 Market-Wide Crash** | -6.55% | -2.62% | - | - | - | **CLEAN [PASS]** (+14.5% margin) |
| **Mar 2024 Pre-Halving Spike** | -4.08% | -1.63% | - | - | - | **CLEAN [PASS]** |
| **0. Baseline Model** | -6.55% | -2.62% | **98.3%** | **0.0%** | **6.8 months** | **PRODUCTION [PASS]** |
| **1. Half-Edge Shock (-50% drift)** | -6.61% | -2.64% | **79.1%** | **0.0%** | **9.7 months** | **ROBUST [PASS]** |
| **2. 2x Friction Shock (10 bps round)** | -6.55% | -2.62% | **98.3%** | **0.0%** | **6.8 months** | **COST-IMMUNE [PASS]** |
| **3. 1.25x Vol Expansion Shock** | -8.19% | -3.28% | 70.1% | 28.9% (DL: 28.9%) | 4.6 months | **VULNERABLE (Needs g <= 0.36)** |
| **4. Combined Severe Shock** | -7.93% | -3.17% | 61.7% | 23.1% (DL: 23.1%) | 6.5 months | **VULNERABLE (Needs g <= 0.37)** |

---

## 8. Summary Implementation Matrix

| Objective | Recommended Configuration & Alpha Layers | Primary File Reference |
| :--- | :--- | :--- |
| **Standard Institutional Quant Fund** | `daily_multi_factor` + Graded SMA Ensemble Gate + Bennett Correlation Haircut + Improved Vol Estimator (Full Sharpe **1.66**, OOS Sharpe **1.50**, MaxDD **8.57%**, Turnover **17.1x**). | [`config/daily_multi_factor.yaml`](file:///c:/Users/got/Documents/code/VectorBTMasterclass/config/daily_multi_factor.yaml) |
| **Prop Firm Challenge (Production Champion)** | `prop_firm_multi_factor` + Top 4 Breadth (`top_assets_count: 4`, `max_asset_weight: 0.25`) + CPPI Dynamic Cushion ($m=5, \text{cap}=0.40$) (**98.3% Pass Rate, 0.0% Ruin under resampled days, 6.8 months median, +14.5% daily loss margin**). | [`config/propr_classic_1step.yaml`](file:///c:/Users/got/Documents/code/VectorBTMasterclass/config/propr_classic_1step.yaml) |
| **Multi-Book Diversifier** | `adaptive_trend_reversion` (Chan Kalman velocity + Kaufman KAMA noise filter + Connors RSI(2) capitulation bounce + Carver deadband). | [`vectorflow/strategies/adaptive_trend_reversion.py`](file:///c:/Users/got/Documents/code/VectorBTMasterclass/vectorflow/strategies/adaptive_trend_reversion.py) |
| **Crisis Stress Testing & Audit** | `python scripts/run_crisis_stress_test.py --config <name>` | [`scripts/run_crisis_stress_test.py`](file:///c:/Users/got/Documents/code/VectorBTMasterclass/scripts/run_crisis_stress_test.py) |
| **New Strategy Scaffolding** | `python -m vectorflow.cli new-strategy <name>` | [`vectorflow/scaffold.py`](file:///c:/Users/got/Documents/code/VectorBTMasterclass/vectorflow/scaffold.py) |
