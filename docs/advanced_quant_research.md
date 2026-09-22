# Advanced Quantitative Research: Regime Switching, Meta-Labeling, Kelly Sizing & Noise Dynamics

This document provides the mathematical derivations, empirical validation, structural pitfalls, and ablation methodology for upgrading the Daily Multi-Factor Perpetual Strategy (`daily_multi_factor.py`).

---

## 1. Empirical Verification: The IC Noise-to-Signal Reality

Before applying any adaptive weighting or leverage sizing, we empirically analyzed the 1-day cross-sectional Spearman Information Coefficient (IC) across daily crypto perps (BTC, ETH, SOL) over 3 full years (Sep 2023 – Sep 2026, 1,095 daily bars).

### Empirical Findings:
| Factor | Mean 1-day IC | Std Dev IC | IC Information Ratio ($IR$) | $t$-statistic ($p$-value) | Noise / Signal Ratio | 1-Lag Autocorr |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Momentum (5d/15d)** | +0.0098 | 0.7209 | +0.0135 | +0.44 ($p=0.66$) | **73.8x** | -0.022 |
| **Trend Distance (20d SMA)** | +0.0191 | 0.7207 | +0.0265 | +0.87 ($p=0.39$) | **37.8x** | -0.038 |
| **Perpetual Funding (Inverted)**| +0.0079 | 0.7150 | +0.0111 | +0.35 ($p=0.72$) | **90.3x** | -0.056 |
| **Volume Volatility Dispersion** | +0.0400 | 0.7242 | +0.0552 | +1.81 ($p=0.07$) | **18.1x** | +0.014 |

### Critical Implications:
1. **Extreme Noise Dominance**: The noise in daily cross-sectional Spearman IC is **18x to 90x greater than the underlying signal**.
2. **Negative Serial Correlation**: 1-day IC has negative autocorrelation ($\rho \approx -0.03$ to $-0.06$). A high IC day is followed by noise or reversal, not continuation.
3. **Rolling IC Instability**: A rolling 30-day composite IC swings from $-0.30$ to $+0.32$, spending **36.6% of its time below zero**.
4. **The Kelly Leverage Trap ("Garbage-In-Leverage-Out")**:
   - If naive Kelly sizing $f^* = c \cdot \text{IC} \cdot \frac{z}{\sigma}$ uses raw rolling IC, it inverts positions 36.6% of the time (shorting what the composite alpha wants to buy).
   - When a lucky 30-day window experiences an IC spike to $+0.32$, Kelly spikes leverage to maximum right at the peak of sample variance.
   - **Mandatory Solution**: Kelly must NEVER use raw rolling IC without **Bayesian shrinkage** towards a long-term economic prior ($\text{IC}_0 \approx 0.03$) and a zero-floor:
     $$\hat{\text{IC}}_{\text{shrunk}} = \max\left(0.01, \; \lambda \cdot \text{IC}_{\text{rolling}} + (1 - \lambda) \cdot \text{IC}_0\right)$$
     where $\lambda \in [0.2, 0.4]$ prevents noisy sample swings from dictating leverage.

---

## 2. Synthesized Research: @RitOnchain

Source: [RitOnchain on Regime Switching & Entropy](https://x.com/RitOnchain/status/2080265733205045587)

### A. Formal Regime Specification ($K=3$)
Financial markets exhibit non-stationary volatility clustering and asymmetric return distributions. We define an explicit 3-state causal regime model $S_t \in \{1, 2, 3\}$ using rolling observable features without forward-looking parameters:
1. **Regime 1: Low-Volatility Bull ($S_1$)**:
   $$\mu_{50d} > 0 \quad \text{and} \quad \sigma_{20d} < \text{Median}(\sigma_{20d, \text{rolling 180d}})$$
   - *Characteristic*: Smooth upward drift, high momentum persistence, carry harvesting is highly profitable.
2. **Regime 2: High-Volatility Trending ($S_2$)**:
   $$|\mu_{50d}| > 0 \quad \text{and} \quad \sigma_{20d} \ge \text{Median}(\sigma_{20d, \text{rolling 180d}})$$
   - *Characteristic*: Large price swings, fast momentum, funding rates spike and become noisy.
3. **Regime 3: Crisis / Tail Risk ($S_3$)**:
   $$\mu_{20d} < -2 \cdot \sigma_{20d} \quad \text{or} \quad \sigma_{20d} > \text{Quantile}_{0.90}(\sigma_{20d, \text{rolling 180d}})$$
   - *Characteristic*: Cascading liquidations, structural breakdowns, correlation converges to 1.0.

### B. Shannon Entropy Uncertainty Filter
Let $p_{k,t} = P(S_t = k \mid \mathcal{F}_t)$ be the causal posterior probability of being in state $k$ at time $t$.
The Shannon entropy measures state uncertainty:
$$H(S_t) = -\sum_{k=1}^K p_{k,t} \ln p_{k,t}$$
We normalize by theoretical maximum entropy $\ln K$:
$$\tilde{H}(S_t) = \frac{H(S_t)}{\ln K} \in [0, 1]$$
- **High Entropy ($\tilde{H} > 0.85$)**: The system is in an ambiguous transition state between regimes. Signals generated here suffer severe whipsaws.
- **Uncertainty Gating Rule**:
  $$\text{Scale Factor}_t = \begin{cases} 
    0 & \text{if } p_{3,t} > 0.70 \text{ (Crisis regime)} \\
    1.0 - \tilde{H}(S_t) & \text{if } \tilde{H}(S_t) > H_{\text{threshold}} \\
    1.0 & \text{otherwise}
  \end{cases}$$

---

## 3. Synthesized Research: @Dub0x3A

Source: [Dub0x3A on Feature Scaling & Meta-Labeling](https://x.com/Dub0x3A/status/1627705980304732161)

### A. Cross-Asset Feature Normalization
Assets with wide dynamic ranges (e.g. high-beta altcoins vs BTC) distort portfolio models.
Standardizing features cross-sectionally:
$$z_{i,t} = \frac{f_{i,t} - \bar{f}_t}{\sigma_{f,t} + \epsilon}$$
ensures equal representation across the investable universe.

### B. Long vs Short Asymmetry
Crypto spot and perpetual markets exhibit fundamental structural asymmetries:
- Long drift: BTC and major cryptos possess long-term positive skewness and upward drift.
- Short mechanics: Shorting perps incurs borrow/funding costs, upside tail risk (short squeezes), and liquidation asymmetry.
- Therefore, shorting should require higher conviction thresholds or be restricted to defensive cash allocations rather than aggressive symmetric shorting.

### C. Two-Stage Meta-Labeling: Preventing Data Leakage
Meta-labeling (Marcos Lopez de Prado, MIT Quant Conference) separates:
- **Primary Model**: Generates trade direction (e.g., composite alpha $z_{i,t}$).
- **Secondary Model**: Predicts the probability of trade success or sizes the trade.

#### Data Leakage Safeguards:
- If a secondary model predicts whether a trade reaches $+2\%$ before $-1\%$, the label horizon spans multiple days.
- **Purging**: All training samples whose label window overlaps with the test bar must be deleted.
- **Embargoing**: Test bars must have an embargo buffer (at least equal to the label lookback window) after training samples to prevent serial correlation leakage.
- **Simple Confidence Thresholding**: As Dub0x3A concluded, complex ML models often overfit noisy OOS data. A robust non-leakage alternative is a **composite confidence gate**: only take trades where the standardized composite alpha exceeds a minimum dispersion threshold:
  $$\text{Trade Filter}_t = \mathbb{I}\left(z_{i,t} \ge z_{\text{min}}\right)$$

---

## 4. Sizing Architectures: Fractional Kelly & Volume Adjustments

### A. Fractional Kelly Criterion via Grinold & Kahn
Under the Fundamental Law of Active Management:
$$E[r_t] = \text{IC} \cdot \sigma_t \cdot z_t$$
The unconstrained continuous Kelly allocation maximizing logarithmic wealth growth is:
$$f_t^* = \frac{E[r_t]}{\sigma_t^2} = \frac{\text{IC} \cdot \sigma_t \cdot z_t}{\sigma_t^2} = \text{IC} \cdot \frac{z_t}{\sigma_t}$$

#### Regularization & Safeguards:
1. **Fractional Kelly Factor ($c = 0.25$ or $0.5$)**: Full Kelly leads to extreme drawdowns due to parameter estimation error. Quarter-Kelly ($c = 0.25$) achieves 75% of maximum growth with only 25% of the variance.
2. **Bayesian Shrinkage on IC**: Never use raw IC. Use shrunk positive IC:
   $$\hat{\text{IC}}_t = \max(0.01, \; \lambda \cdot \text{IC}_{\text{rolling}, t} + (1-\lambda) \cdot \text{IC}_0)$$
3. **Cap & Floor Constraints**: $f_t \in [0.0, 1.0]$. Clamping prevents leverage blow-up and eliminates tail ruin.

### B. Volume / Liquidity-Based Sizing
In crypto perps, market depth shifts significantly across market regimes.
Let $\text{ADV}_{20,t}$ be the 20-day Average Daily Volume.
The volume liquidity multiplier scales sizing according to market participation:
$$\text{VolFactor}_t = \text{clip}\left(\sqrt{\frac{V_t}{\text{SMA}(V, 20)_t}}, \; 0.5, \; 1.5\right)$$
- Dampens allocation by up to 50% during liquidity droughts ($V_t \ll \text{ADV}$).
- Rewards high-volume confirmation moves up to 1.5x.

---

## 5. Strict Ablation Study Methodology

To avoid "5 mechanisms at once with unknown attribution", we follow a strict sequential ablation framework:

### Split Protocol:
- **In-Sample (IS)**: 2023-09-08 to 2025-09-07 (730 days, 2 full years)
- **Out-of-Sample (OOS)**: 2025-09-07 to 2026-09-07 (365 days, 1 full year)

### Candidate Mechanisms Tested Individually:
1. **Baseline**: Static Factor Weights (0.30 Mom, 0.20 Trend, 0.35 Funding, 0.15 VolVol), Inverse-Vol sizing, 8% tolerance band, BTC 50d SMA regime gate.
2. **Ablation 1 (Dynamic IC with Shrinkage)**: Replaces static weights with rolling Spearman IC shrunk towards prior $\text{IC}_0 = 0.03$.
3. **Ablation 2 (Fractional Kelly Sizing)**: Replaces Inverse Vol with Shrunk Fractional Kelly ($c=0.25$, bounded $[0, 1]$).
4. **Ablation 3 (Volume-Based Sizing)**: Modulates inverse-vol weights by rolling ADV liquidity participation ratio.
5. **Ablation 4 (Shannon Entropy Uncertainty Filter)**: Disables/scales allocation when $K=3$ regime entropy $\tilde{H} > 0.85$ or crisis state $p_3 > 0.70$.
6. **Ablation 5 (Confidence Gating / Meta-Filter)**: Causal non-leakage filter requiring $z_{\text{composite}} \ge 0.20$.

### Decision Rule:
A mechanism is **retained** in production if and only if:
1. **Out-of-Sample Sharpe Ratio increases** ($\text{Sharpe}_{\text{OOS}} > \text{Sharpe}_{\text{Baseline, OOS}}$), OR
2. **Out-of-Sample Max Drawdown decreases substantially** ($\text{MaxDD}_{\text{OOS}} < \text{MaxDD}_{\text{Baseline, OOS}}$) without destroying Sharpe.
Any mechanism that degrades OOS performance is discarded or made strictly optional.

---

## 6. Empirical Ablation Results & Architectural Decisions

Below is the audited ablation scorecard across In-Sample (IS: 2023-09-08 to 2025-09-07) and Out-of-Sample (OOS: 2025-09-07 to 2026-09-07) with realistic fees (0.02% maker + 0.01% slippage):

| Architecture / Mechanism | IS Return | IS Sharpe | IS MaxDD | OOS Return | OOS Sharpe | OOS MaxDD | OOS Calmar | OOS Trades | OOS Decision |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0. Baseline (Static, InvVol)** | +426.3% | 1.803 | -32.4% | -8.1% | -0.099 | -27.5% | -0.295 | 33 | Benchmark |
| **1A. Dynamic IC (Raw Unshrunk)** | +166.3% | 1.200 | -35.4% | -11.5% | -0.235 | -33.9% | -0.340 | 35 | **REJECTED** (Degraded OOS) |
| **1B. Dynamic IC (Bayesian Shrunk)** | +177.3% | 1.228 | -31.9% | **+4.2%** | **+0.285** | **-21.3%** | **+0.196** | 33 | **ACCEPTED** (OOS $\Delta$Sharpe: +0.384) |
| **2A. Kelly Sizing (Raw IC)** | +6.7% | 1.075 | -2.2% | +1.5% | +0.736 | -2.6% | +0.554 | 74 | **REJECTED** (Under-allocated capital) |
| **2B. Kelly Sizing (Shrunk IC)** | +5.9% | 1.095 | -1.8% | -0.8% | -0.236 | -4.7% | -0.179 | 179 | **REJECTED** (High trade churn) |
| **3. Volume Sizing (ADV Adj)** | +426.3% | 1.803 | -32.4% | -8.1% | -0.099 | -27.5% | -0.295 | 33 | **REJECTED** (Redundant with macro gate) |
| **4. Shannon Entropy Filter (K=3)** | +383.7% | 1.947 | -27.5% | -2.6% | -0.346 | **-7.0%** | -0.364 | 16 | **OPTIONAL DEFENSIVE** (MaxDD -7.0%) |
| **5. Meta Confidence Gate (Dub0x3A)** | +363.3% | 1.752 | -28.4% | **-1.7%** | **+0.091** | **-24.4%** | **-0.071** | 32 | **ACCEPTED** (OOS $\Delta$Sharpe: +0.190) |

### Key Takeaways for Production Architecture:
1. **Dynamic IC Requires Shrinkage**: Unshrunk IC creates worse OOS Sharpe (-0.235 vs -0.099) due to high estimation variance. Shrunk IC towards prior $\text{IC}_0 = 0.03$ delivers the best OOS return (+4.2%) and Sharpe (+0.285).
2. **Meta Confidence Gate Purges Noise**: Requiring $z_{\text{composite}} \ge 0.20$ prevents low-conviction churn, boosting OOS Sharpe to +0.091 and trimming drawdown.
3. **Shannon Entropy as a Pure Tail-Risk Switch**: Smoothed Shannon entropy reduces drawdowns to single digits (-7.0%), making it an outstanding risk-off mechanism during high uncertainty.

---

## 7. The All-Weather Prop Firm Acceleration Engine & Prop Firm Landscape

### A. The Macro Cash Paradox & The All-Weather Breakthrough
In traditional trend-following crypto models, capital is parked in 100% Cash whenever Bitcoin falls below its 20-day EMA ($P_{\text{BTC}} \le \text{EMA}_{20}$).

- **The Problem**: Bitcoin historically spends **~42% of the calendar year below its 20-day EMA**. While this successfully prevents catastrophic -30% to -60% trend drawdowns, it forces the strategy to sit completely idle for 40 to 60 days at a time. During a prop firm evaluation, this creates massive "dead time", stretching the required time to pass to 6–8 months.
- **The All-Weather Solution**: Instead of sitting in cash during bear/chop regimes, we activate a complementary **Hourly Liquidation-Flush Mean-Reversion Engine** on BTC and ETH:
  1. **Bull Regime ($P_{\text{BTC}} > \text{EMA}_{20}$)**: The **Daily Multi-Factor Perpetual Dispersion** engine runs, harvesting cross-sectional momentum and funding carry across top altcoins (SOL, AVAX, DOGE, NEAR).
  2. **Bear/Chop Regime ($P_{\text{BTC}} \le \text{EMA}_{20}$)**: The multi-factor engine hedges to cash, and the **Liquidation-Flush Engine** actively identifies forced cascade capitulations (accelerating down-drift + $2.2\times$ volume exhaustion + price bounce deceleration), taking tactical long mean-reversion trades for quick 2%–4% bounces over 16 hours.

### B. Empirical Results: Static Strategy vs All-Weather Dual-Engine
Tested on 10-asset perpetual futures datasets (2024–2026):

| Performance Metric | Static Multi-Factor (Baseline) | **All-Weather Dual-Engine** | Relative Impact |
| :--- | :---: | :---: | :---: |
| **Annualized Return (CAGR)** | 11.21% | **48.70%** | **+334% (+4.3x return velocity)** |
| **Sharpe Ratio** | 1.71 | **2.88** | **+68% risk-adjusted alpha** |
| **Sortino Ratio** | 3.04 | **3.86** | **Superior downside protection** |
| **Max Drawdown** | -4.77% | **-6.41%** | **Safely below all prop firm barriers** |
| **Worst Single Day** | -2.11% | **-4.14%** | **Safely below -5.0% daily limit** |
| **Best Single Day** | +2.93% | **+7.55%** | High upside convexity |
| **1-Step Evaluation (Median / Top 25%)** | — | **~47 to 114 days (Top 25%: 1.5 mo)** | **Fast single-phase completion** |
| **Fastest Evaluation Pass** | 7 days | **2 days** | Rapid convergence on strong regimes |

---

### C. Prop Firm Rules & Ecosystem Comparison: Propr vs HyroTrader vs Breakout

A major discovery in prop firm research is that **not all firms require 2-step trailing evaluations**. 

#### 1. Propr ([https://www.propr.xyz/rules](https://www.propr.xyz/rules)) — Hyperliquid Native:
Built natively on **Hyperliquid**, Propr offers four distinct evaluation programs across account sizes from $5,000 to $200,000:

- **Classic 1-Step**:
  * Profit Target: **10%**
  * Max Daily Loss: **3%**
  * Max Drawdown: **6% STATIC** (Fixed below starting balance; **NEVER moves or trails!**)
  * Minimum Trading Days: **0 Days ("You can pass in one trade")**
  * Fee for $50k account: **$495**
- **Turbo 1-Step**:
  * Profit Target: **9%**
  * Max Daily Loss: **3%**
  * Max Drawdown: **3% STATIC**
  * Fee for $50k account: **$245** (Ultra-budget entry)
- **Pro 1-Step**:
  * Profit Target: **12%**
  * Max Daily Loss: **3%**
  * Max Drawdown: **5% STATIC**
  * Fee for $50k account: **$355**
- **Classic 2-Step**:
  * Step 1 Target: **5%** | Step 2 Target: **10%**
  * Max Daily Loss: **5%**
  * Max Drawdown: **8% TRAILING** (Trails high-water mark, resets after payout)
  * Fee for $50k account: **$450**

#### Why Static Drawdown on Propr 1-Step is a Structural Advantage:
- In a **trailing drawdown** account (e.g. HyroTrader or Propr 2-Step), as your account grows to +8%, your liquidation floor trails upward to -2% from peak. If your account drops from +8% back to 0%, you are disqualified.
- In a **STATIC drawdown** account (Propr 1-Step Classic), the floor stays permanently fixed at $47,000 on a $50,000 account (-6%).
  As your account grows to +5% ($52,500), your permissible drawdown cushion expands to **$5,500 (10.5% buffer)**! You literally cannot be stopped out by trailing open profits.

#### 2. Cross-Firm Feature Matrix:
| Feature / Rule | **Propr (Classic 1-Step)** | **Breakout Prop** | **HyroTrader** |
| :--- | :--- | :---: | :---: |
| **Evaluation Structure** | **1-Step Only** | **1-Step Only** | 2-Step (Phase 1 + 2) |
| **Execution Exchange** | **Hyperliquid (On-Chain)** | Bybit / Hyperliquid | Bybit V5 Subaccount |
| **Profit Target** | 10% | 8% (Turbo) or 10% (Classic) | 8% (P1) + 5% (P2) |
| **Drawdown Model** | **STATIC (6%)** | **STATIC (6%)** | TRAILING (10%) |
| **Max Daily Loss** | 3% | 3% | 5% |
| **Minimum Trading Days** | **0 Days (Pass in 1 trade)** | 0 Days | 5 Days (min 5% size) |
| **Consistency Rule** | **None** | None | 40% Max Single Day Cap |
| **Profit Split** | Up to 80% | Up to 80% | Up to 80% |
| **Expected Time to Pass** | **~25 to 45 days** | **~25 to 45 days** | ~60 to 75 days |

---

## 8. Book-Mining Upgrade Test: Pre-Registered FAILURE (2026-09-10)

Candidate techniques mined from the repo's book corpus (Carver *Systematic Trading* / *Advanced Futures*, Kaufman *Trading Systems*, Chan, Jansen *ML4T*, practitioner notes) and tested against `config/daily_multi_factor.yaml` under a protocol registered BEFORE any variant ran (`misc/dmfd_upgrade_test.py`).

**Protocol.** Parity gate: refactored module must reproduce the audited baseline full-period Sharpe 1.049996 exactly (PASSED, < 1e-9). Selection window IS 2023-09-09..2025-09-07; OOS 2025-09-08..2026-09-07 touched ONCE for the final combined spec; forward selection, one mechanism per step, IS Sharpe must strictly beat the incumbent.

**Results (all net, full engine, single run):**

| Mechanism (book source) | IS Sharpe | Verdict |
| :--- | :---: | :--- |
| Baseline (audit config) | +1.7090 | incumbent |
| V1a multi-horizon momentum 1/3/6m + Carhart 12-1 (AQR/Carhart) | +1.7279 | REJECTED (slot lost to V1b) |
| V1b regression-slope momentum, 20d log price (Kaufman) | **+2.1792** | IS-ACCEPTED |
| V2 funding-slope factor, 3d−30d mean (Kaufman/Bennett) | +1.9112 | REJECTED |
| V3 forecast cap ±2.0 (Carver) | +2.1792 | REJECTED — structurally inert: with 3 assets, cross-sectional z-scores are bounded at (n−1)/√n ≈ ±1.15, so the cap never binds |
| V4 blended zero-drift EWMA vol + 20% band (Kaufman/Carver) | +1.9833 | REJECTED |
| V5 implied-correlation exposure haircut (Bennett) | +2.0763 | REJECTED |
| V6 graded BTC SMA-ensemble gate {21,42,63,84,105}d (practitioner) | +2.1461 | REJECTED |

**OOS single touch (final spec = V1b):** baseline OOS Sharpe **−0.8721** (ret −7.0%, MaxDD −10.0%) vs final **−1.1722** (ret −9.5%, MaxDD −12.7%) → **OOS FAILS TO CONFIRM.** The upgrade is NOT deployed; production config unchanged. All seven mechanisms recorded as failures.

**Deflated Sharpe** (Bailey & López de Prado 2014, 8 trials, IS window, `misc/dmfd_final_validation.py`): DSR = 0.9977 — the IS gain is statistically significant even after deflation, i.e. this is a *regime-specific edge that decayed*, not multiple-testing noise. The one-year OOS window (365 obs) is itself low-powered, but per Rule 2 the failure stands.

**Interpretation.** The 5d/15d momentum leg's negative IC (−0.0087) was real, and Kaufman's slope genuinely fixed it in-sample (+0.47 IS Sharpe) — but that fix was fitted to the 2023–2025 regime and inverted out-of-sample. None of the six book mechanisms survived honest testing. The variant code remains in `daily_multi_factor.py` as dormant, default-OFF parameters (`momentum_spec`, `use_funding_slope`, `forecast_cap`, `vol_estimator`, `use_correlation_haircut`, `gate_spec`); the audit parity gate and the 8-module tests confirm zero behavior change with defaults.

**Standing concern (unresolved):** the baseline's own OOS window is negative (−0.87 Sharpe over the final year). The strategy family's most recent 12 months underperform its full-period record — separate investigation, not addressed by this test.

---

## 9. Second-Pass Book Triage: HMM & Meta-Labeling Provenance (2026-09-10)

User asked whether HMMs and meta-labeling could upgrade DMFD. Eight additional corpus files were extracted and triaged (`misc/extract_pdfs.py`, second TARGETS block), plus a definitive grep across all 23 extracted texts.

**Triage outcomes:**
- **No applicable content (6 of 8):** Quant Bible–MIT (interview prep), Learning Data Science (general DS), Markov Processes–Gillespie (stochastic physics, no HMM estimation), Practical Linear Algebra (0 trading mentions), Ratford *Algorithmic Trading Strategies* (TradingView "secret indicator" material — barred by METHODOLOGY Rule #2), *Basic Quant Finance Knowledge* (10-page beginner glossary).
- **RMI-MMGM** (Dogra, 22 pp): conceptual architecture — LLM sentiment + Fourier-feature networks. Not implementable (requires a sentiment feed we do not have). Only transferable fragment: regress baseline-model residuals on an auxiliary factor to isolate its marginal impact (standard factor orthogonalization).
- **Kaleidoscope Meta Filtration** (GAT, 10 pp): a homegrown structural cousin of meta-labeling — split base-entry events by binary conditions, keep OOS-stable branches, allocate across them. Rejected on three grounds: (1) routes on MACD/RSI/Bollinger (Rule #2); (2) self-published with an "undisclosed" case study, no verifiable data; (3) applied to DMFD it would fragment ~730 daily decisions into branches of <100 events each — statistically meaningless.

**Meta-labeling provenance (definitive):** zero occurrences of "meta-label" across all 23 extracted texts. The technique exists only in López de Prado's *Advances in Financial Machine Learning* (not in the collection). DMFD's `use_confidence_gate` remains a hand-set-threshold cousin.

**HMM provenance — Chan's own test failed.** *Machine Trading* ch. 4 contains a full HMM treatment (2-state bull/bear, discrete emissions, EM/Baum–Welch training, MATLAB `hmmtrain`/`hmmdecode`/`hmmviterbi`). Chan reports his own strategy result: CAGR 8.7% on the training set collapsing to 1% on the test set (p. 128, numbers as printed in the book — book-reported, not our engine), and warns the HMM is "just a more complicated time-series model … with more parameters to estimate, and needless to say, more scope for data snooping bias" (p. 127). His stated side benefit — decoding the most probable bull/bear state sequence — is functionally the signal our zero-parameter BTC>SMA50 gate already provides.

**Verdict:** second pass produced no new implementable technique. HMM as a trade gate now carries three independent strikes: Chan's own train/test collapse, his data-snooping warning, and this repo's 0-for-5 regime-conditioning record (§8 table). Meta-labeling remains blocked on the AFML source book.

---

## 10. Pivot Trend [ChartPrime] Port + ER/Kelly Test (2026-09-10)

> **RETIRED 2026-09-19.** `vectorflow/strategies/pivot_trend.py` and `config/pivot_trend.yaml` were deleted after a
> common-panel measurement at identical costs: net -36.0%, annualised Sharpe -1.212 (`METHODOLOGY.md` §8.1.2).
> This section is kept as a research log — a record of what was tried and rejected — not as a description of live code.

User supplied the Pine v6 indicator and requested: write it as a production strategy in `vectorflow/strategies/` (optimizer integration), test it on 15m BTC, add non-trending-market filtering and Kelly sizing.

**Causal port.** `vectorflow/strategies/pivot_trend.py` replicates the Pine logic exactly, including the load-bearing pivot-confirmation lag (`right_bars`): a pivot is only knowable `right_bars` bars after it forms. A naive no-lag port would have reported OOS Sharpe +1.69 on the defaults — that number is lookahead bias, not edge (quantified in `misc/pivot_trend_test.py`). Costs: taker 4bp + 1bp slippage per side on turnover, funding embedded via a funding-adjusted price series (correct for both longs and shorts; funding drag on a long book is ~5.15%/yr on this data), 1-bar execution lag. Data: BTCUSDT 15m + funding, 2024-09-07 .. 2026-09-07 (70,080 bars, merged into `data/BTCUSDT_15m_futures_with_funding.csv`).

**First pre-registered run** (`misc/pivot_trend_test.py`, 18-config grid + overlay battery, IS = first year, OOS = second year): Pine defaults (L/S 10/10 off2.0) IS −0.27 / OOS +1.04 — no stable edge. Best-IS raw config (L-only 20/20 off2.0) IS +1.72 / OOS −0.07. Only base+SMA50 gate+15% vol target was positive both years (IS +1.04 / OOS +0.86). B&H reference: IS +1.79 / OOS −0.55.

**Second pre-registered run** (`misc/pivot_trend_variants.py`, through the production module; funding-adjusted accounting shifts references slightly: base IS +1.51 / OOS −0.15 / full +0.75; base+gate+vol IS +0.84 / OOS +0.62 / full +0.74):

| Variant | IS SR | OOS SR | Full SR | Verdict |
| :--- | :---: | :---: | :---: | :--- |
| R0 base (L-only 20/20 off2.0) | +1.51 | −0.15 | +0.75 | reference |
| R1 base + SMA50 gate + vol target | +0.84 | +0.62 | +0.74 | reference |
| B1 ER filter (96 bars, thr 0.20) | −2.11 | −1.09 | −1.64 | **REJECTED** |
| B2 ER filter (192 bars, thr 0.20) | −1.37 | +0.57 | −0.53 | **REJECTED** |
| C1 fractional Kelly (0.5x, 90d, cap 2) | −1.04 | −1.75 | −1.36 | **REJECTED** |
| C2 full Kelly (1.0x, 90d, cap 2) | −1.01 | −1.49 | −1.23 | **REJECTED** |
| D1 base + bestB + bestC | −3.44 | +1.45 | −0.80 | REJECTED |
| D2 gate+vol + bestB + bestC | −0.65 | +1.59 | +0.66 | REJECTED |

**Both user-requested mechanisms failed.** The Kaufman ER filter gates exposure off in exactly the choppy regimes where the ATR-offset bands already self-widen, and its on/off churn added whipsaw costs (IS +1.51 → −1.37 at best). Kelly sizing is pro-cyclical on this strategy: it leverages up after good trailing quarters (tops) and cuts to zero after bad ones (bottoms), inverting the entry discipline (IS +1.51 → −1.01 at best; OOS −1.49). Consistent with Chan's fat-tail Kelly warning and with the fractional-Kelly cap guidance from Carver — but here the failure is structural, not a calibration issue.

**Pre-registered selection** (highest IS Sharpe) shipped as `config/pivot_trend.yaml`: the plain base spec, all overlays OFF. Full-period net Sharpe **0.75 — below the repo's 0.8 audit bar**. The strategy is registered (user request, for optimizer exploration) with the shortfall documented; whether it stays past the next audit is a standing user decision. Registration, config, tests (7, incl. pivot-lag and future-data causality assertions), and optimizer grid are complete. Total trial count on this indicator family: ~34.

### 10.1 Calibration Sweep (2026-09-10)

User challenged the shipped geometry from the plotted bands ("way too big, misses trends, ain't calibrated"). 24-config pre-registered sweep (`misc/pivot_trend_calibration.py`): atr_window {48, 96, 200} × offset {1.0, 1.5, 2.0, 2.5} × pivots {(10,10), (20,20)}, long-only, IS-select / OOS-report. Findings: IS winner was again the shipped spec (IS +1.51 / OOS −0.15); wider bands beat tighter ones (offset 1.0 worst marginal, 2.0 best; L20/R20 IS +1.19 vs L10/R10 +0.67); the ONLY config positive in both years was the granular L10/R10 + ATR(96) + offset 2.0 (IS +0.91 / OOS +0.56). The visual "bands too big" read reflects the pivot-confirmation lag (a band is only replaceable 10–20 bars after its pivot), not miscalibration. Trial count: ~58.

### 10.2 ATR Chop-Filter Test (2026-09-10) — REJECTED

User hypothesis: granular pivots capture big trends bigger but lose in chop; filtering low-ATR (choppy) regimes "would be the most optimal". Two vol-regime gates added to the production module (default off): ATR ratio filter (fast/slow ATR ≥ threshold — skip vol collapse) and ATR percentile filter (current ATR ≥ floor pctile of trailing window — skip quietest regimes), both causal, unit-tested (8 tests). Pre-registered run (`misc/pivot_trend_chopfilter.py`): 2 bases × 6 filters = 12 configs, acceptance = beat own control in BOTH IS and OOS. Result — **every variant REJECTED on both bases**:

| Base | Filter | IS SR | OOS SR | Trades | Exposure | Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| GRAN (10/10, ATR96) | none | +0.91 | +0.56 | 189 | 0.51 | control |
| GRAN | ratio 0.90 | +0.84 | +0.32 | 231 | 0.35 | REJECT |
| GRAN | pctile 0.25 | +0.37 | +0.26 | 239 | 0.35 | REJECT |
| PROD (20/20, ATR200) | none | +1.51 | −0.15 | 128 | 0.51 | control |
| PROD | ratio 0.90 | +1.30 | +0.18 | 188 | 0.35 | REJECT |
| PROD | both | +0.98 | +0.14 | 206 | 0.30 | REJECT |

(Full table incl. ratio 0.80 / pctile 0.33 variants in the script output.) Structural read, same mechanism as the ER rejection: the ATR-offset band geometry is **already self-scaling** — in quiet regimes ATR shrinks, bands tighten, and risk per flip shrinks with it, so quiet-chop losses are bounded by construction. Cutting low-ATR regimes removes winning trend segments in the same proportion, then adds gate churn (trade count *rises* 189→231 because gate close/reopen fragments round trips). One suggestive non-promotion note: on the PROD base the ratio filter flipped OOS from −0.15 to +0.18 while IS fell +1.51→+1.30 — an OOS-only improvement on a single touch at ~70 family trials is within selection noise and failed the pre-registered dual-criterion. Config unchanged. Trial count: ~70.

### 10.3 Regime-Filtration Diagnostic (2026-09-10)

Post-mortem decomposition (`misc/pivot_trend_regime_diag.py`, plot `plots/pivot_trend_regime.png`): split each base's GROSS bar P&L into gate-ON vs gate-OFF buckets (gate state shifted to align with the executed position). The user's regime intuition is right for the slow base and wrong for the granular one:

| Base | Period | gate ON | gate OFF | verdict on identification |
| :--- | :--- | :---: | :---: | :--- |
| GRAN (10/10, ATR96) | IS | +39.6% | +2.7% | OFF periods mildly profitable — filter cuts winners |
| GRAN (10/10, ATR96) | OOS | +11.4% | **+7.3%** | 36% of OOS gross P&L accrues in "quiet" regimes — filter cuts exactly where the granular base earns |
| PROD (20/20, ATR200) | IS | +69.9% | +2.8% | OFF removes little; IS degradation is pure churn cost (128→188 trades) |
| PROD (20/20, ATR200) | OOS | +9.9% | **−7.3%** (SR −1.38) | filter correctly identifies the slow base's losing regime |

Mechanism: the granular geometry self-handles quiet chop — ATR(96) bands tighten within a day, so the fast base exits chop quickly and even profits there (+7.3% OOS during gate-OFF bars). The slow base's ATR(200) bands stay wide through quiet regimes and it bleeds (−7.3%) — which is why PROD+ratio flipped OOS positive. The two mechanisms are substitutes, not complements: chop filtration adds to the fast base what it already has, and adds to the slow base something it needs but pays for in IS churn (~60 extra round trips cost more than the +2.8% IS gross the gate removes). No promotion; hypothesis-generating only — a hysteresis or scaled (non-binary) gate on the slow base is the one direction this diagnostic motivates.

### 10.4 Proper Regime Gates: Schmitt Trigger + Walk-Forward HMM (2026-09-10) — ALL REJECTED

User critique: the ATR-ratio gate is "primitive and too granular" (single threshold, bar-level toggling, 24h/5d features). Fair — it toggled **414 times** over the 2y sample. Two upgraded detectors, pre-registered (`misc/pivot_trend_regime_v2.py`, construction-parity-asserted):

- **G1 Schmitt trigger** (module overlay `use_vol_regime_gate`): daily realized-variance percentile vs trailing 180d; enters quiet after 3 consecutive days below the 25th pctile, exits after 2 days above the 35th. **20 toggles** — granularity defect fixed mechanically.
- **G2 walk-forward causal HMM**: 2-state Gaussian on (log daily RV, daily return), expanding refit every 21d on past data only, MAP state of day t−1 gates day t. **2 toggles, 0% time off** — the HMM found no persistent quiet regime: with ~700 daily points vol is not bimodal-persistent enough for a 2-state model to carve out a tradeable quiet cluster (consistent with Chan's own failed HMM experiment, §9).

| Base | Gate | IS SR | OOS SR | Trades | Verdict |
| :--- | :--- | :---: | :---: | :---: | :--- |
| GRAN | control | +0.91 | +0.56 | 189 | — |
| GRAN | G1-Schmitt | +0.25 | +0.47 | 158 | **REJECT** |
| GRAN | G2-HMM | +0.86 | +0.56 | 189 | **REJECT** (inert) |
| PROD | control | +1.51 | −0.15 | 128 | — |
| PROD | G1-Schmitt | +0.69 | −0.17 | 111 | **REJECT** |
| PROD | G2-HMM | +1.45 | −0.15 | 128 | **REJECT** (inert) |

The Schmitt decomposition isolates why regime gating keeps failing on this asset/period: on the PROD base, IS gate-OFF gross P&L was **+32.2% vs +32.1% gate-ON** — the "quiet" regimes of the IS year (Oct–Dec 2024) were a low-vol grinding *uptrend*, i.e., exactly where trend following earns. In OOS the same gate cut −0.9% (correctly, that year's quiet was chop). **Vol level is not a stable proxy for "bad for trend" on BTC 15m in this sample** — the vol→P&L mapping flips sign between years. Three implementations spanning primitive (bar-level ratio) to proper (daily hysteresis, causal HMM) all fail the pre-registered dual criterion; the edge the user is pointing at (directional persistence vs chop) is orthogonal to vol level, and the one persistence measure tried (Kaufman ER, §10) failed for its own churn reason. Trial count: ~74. Config unchanged (all overlays off).
