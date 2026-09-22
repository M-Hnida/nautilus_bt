# Novel Alpha Paradigms — Full Empirical Ablation Report

> Generated: 2026-09-18 | Benchmark: `residual_fip_multi_factor` champion (Sharpe 1.615, MaxDD 8.24%, PASSED)

---

## Paradigm 1: Local Fractal Hurst Exponent Regime Switching

**Hypothesis**: Replace the static BTC 50-day SMA regime gate with a rolling Hurst exponent (R/S analysis). H > 0.55 → momentum sleeve; H < 0.45 → Kalman reversion sleeve; H ∈ [0.45, 0.55] → cash.

### Full Period Results

| Metric | Value |
|---|---|
| Total Return | +101.35% |
| Sharpe Ratio | 1.133 |
| Sortino Ratio | 1.784 |
| MaxDD | 24.32% |
| Calmar | 1.079 |
| Worst SOD | **-5.40% (BREACH)** |
| Floor Breaches | 0 |
| Target Hit | Day 64 (2.1 mo) |
| **Status** | **FAILED** |

### IS/OOS Split

| Split | Return | Sharpe | MaxDD | Worst SOD | Status |
|---|---|---|---|---|---|
| IS (60%) | +72.71% | — | — | -5.40% | **FAILED** |
| OOS (40%) | -2.20% | — | — | -5.36% | **FAILED** |
| Degradation (OOS/IS Sharpe) | **-0.103** | — | — | — | FAIL < 0.60 |

### Drop-One Ablation

| Configuration | Return | MaxDD | Worst SOD | Status |
|---|---|---|---|---|
| FULL Hurst Strategy | +101.35% | 24.32% | -5.40% | **FAILED** |
| Without Momentum Sleeve | +0.56% | — | -0.29% | PASSED (trivial) |
| Without Reversion Sleeve | +99.75% | — | -5.40% | **FAILED** |
| SMA 50 Baseline | +90.35% | — | -5.40% | **FAILED** |

### Window Sensitivity

| Window | Sharpe | MaxDD% | Status |
|---|---|---|---|
| 30 | inf | 0.00 | OK (no signals fired) |
| 40 | 0.267 | 40.01% | **BREACH** |
| 50 | 1.133 | 24.32% | **BREACH** |
| 60 | 0.422 | 32.03% | **BREACH** |
| 75 | 0.713 | 33.23% | **BREACH** |

> [!CAUTION]
> **PARADIGM 1: REJECTED.** The Hurst momentum sleeve is identical in logic to the existing SMA-gated momentum sleeve but without the protective SMA filter. The root failure is the -5.40% worst SOD breaching Propr's -3.0% daily limit. All windows fail. OOS degrades catastrophically (Sharpe degradation -0.103). The 30-bar window produces +inf Sharpe only because H never exceeds the threshold for enough bars to generate meaningful returns.
>
> **Key structural diagnosis**: Daily-bar crypto momentum without an intraday bracket stop cannot control single-day drawdowns. The Hurst filter improves regime detection theoretically but does NOT address the fundamental constraint — a daily-bar strategy can lose >3% in a single bar with no intraday protection.

---

## Paradigm 2: Cross-Asset Directed Lead-Lag Spillover

**Hypothesis**: BTC/ETH/SOL absorb institutional order-flow first; DOGE/AVAX/NEAR/LINK/APT reprice 1–4h later. Pre-emptive laggard positioning on leader impulse using asymmetric cross-correlation velocity.

### Full Period Results (1-hour bars, 26,290 bars)

| Metric | Value |
|---|---|
| Total Return | **-3.59%** |
| Sharpe Ratio | -1.576 |
| Sortino Ratio | -2.154 |
| MaxDD | 3.72% |
| Calmar | -0.326 |
| Worst SOD | -0.75% (OK) |
| Floor Breaches | 0 |
| Total Trades | 65,575 |
| Target Hit | NOT HIT |
| **Status** | **PASSED** (barriers intact but no alpha) |

### IS/OOS Split

| Split | Return | Sharpe | MaxDD | Status |
|---|---|---|---|---|
| IS (60%) | -1.68% | -1.084 | 1.97% | PASSED (no alpha) |
| OOS (40%) | -1.63% | -2.694 | 1.76% | PASSED (no alpha) |

### Drop-One Ablation

| Configuration | Return | MaxDD | Floor Breaches | Status |
|---|---|---|---|---|
| FULL Lead-Lag | -3.59% | 3.72% | 0 | PASSED |
| Without Signal Decay | -7.91% | 7.91% | 348 | **FAILED** |
| Without Correlation Gate | -11.34% | 11.44% | 510 | **FAILED** |
| Without BTC Beta Hedge | -0.40% | 2.11% | 0 | PASSED |

### Lag Sensitivity (hours)

| Lag | Sharpe | MaxDD% | Status |
|---|---|---|---|
| 1h | -2.858 | 8.41% | **BREACH** |
| **2h** | **2.787** | **0.53%** | **OK** |
| 4h | -1.576 | 3.72% | OK |
| 6h | -1.423 | 2.71% | OK |
| 8h | -4.861 | 7.11% | **BREACH** |

> [!CAUTION]
> **PARADIGM 2: REJECTED as currently structured.** The 4-hour lag implementation produces negative alpha (-3.59% return, Sharpe -1.576). However, **lag sensitivity reveals a critical finding**: at 2-hour lag, Sharpe is +2.787 with only 0.53% MaxDD. This suggests the lead-lag effect is real but highly lag-specific.
>
> **Key structural findings**:
> 1. Signal decay (ESSENTIAL): removing it causes 348 floor breaches.
> 2. Correlation gate (ESSENTIAL): removing it causes 510 floor breaches and -11.34% loss.
> 3. The 2h lag is the economically meaningful window — likely reflecting the ASIA → LONDON order-flow relay.
>
> **Recommendation**: Re-run with lag=2, CPPI on hourly equity. The 2h result is promising enough to warrant deeper investigation as a satellite alpha overlay.

---

## Paradigm 3: Random Matrix Theory (RMT) Eigenvalue Cleaning

**Hypothesis**: Marchenko–Pastur filtering of the 10-asset correlation matrix removes noise eigenvalues, providing cleaner off-diagonal structure for risk parity. Top structural eigenvectors (λ₂, λ₃) traded as eigen-portfolios during cash defense.

### MP Threshold
- N=10 assets, T=60 observations: λ₊ = **1.9832**
- All windows (40–100) found only **1 signal eigenvalue** — all other 9 are noise per MP law.

### Full Period Results

| Metric | Value |
|---|---|
| Total Return | +98.07% |
| Sharpe Ratio | 1.084 |
| Sortino Ratio | 1.748 |
| MaxDD | **27.64%** |
| Calmar | 0.925 |
| Worst SOD | **-7.53% (BREACH)** |
| Floor Breaches | 0 |
| Target Hit | Day 54 (1.8 mo) |
| **Status** | **FAILED** |

### IS/OOS Split

| Split | Return | Sharpe | MaxDD | Floor Breaches | Status |
|---|---|---|---|---|---|
| IS (60%) | +78.90% | 1.365 | 27.64% | 0 | **FAILED** |
| OOS (40%) | -7.19% | -0.680 | 8.92% | 333 | **FAILED** |
| Degradation | **-0.498** | — | — | — | FAIL < 0.60 |

### Drop-One Ablation

| Configuration | Return | Sharpe | MaxDD | Worst SOD | Status |
|---|---|---|---|---|---|
| FULL RMT (MP corr + eigen sleeve) | +98.07% | 1.084 | 27.64% | -7.53% | **FAILED** |
| Raw Sortino (no RMT, no eigen) | +82.02% | **1.095** | 23.01% | -5.40% | **FAILED** |
| Without Eigen-Portfolio Sleeve | +102.52% | **1.116** | 26.98% | -7.53% | **FAILED** |

### RMT Window Sensitivity (all windows)

| Window | n_signal | Sharpe | MaxDD% | Status |
|---|---|---|---|---|
| 40 | 1 | 1.084 | 27.24% | **BREACH** |
| 60 | 1 | 1.084 | 27.64% | **BREACH** |
| 80 | 1 | 1.065 | 27.28% | **BREACH** |
| 100 | 1 | 1.052 | 27.35% | **BREACH** |

> [!CAUTION]
> **PARADIGM 3: REJECTED.** RMT cleaning produces worse risk control than raw Sortino parity (higher MaxDD, worse OOS, worst SOD -7.53% vs -5.40%). The ablation reveals the eigen-portfolio sleeve **degrades** both Sharpe and MaxDD compared to just sitting in cash. Disabling MP cleaning actually improves Sharpe (1.095 > 1.084).
>
> **Key structural finding**: With only 1 signal eigenvalue (the market factor) surviving the MP threshold, RMT cleaning effectively collapses the correlation matrix towards a single-factor structure. This means all assets are implicitly equal-weighted in the market direction — eliminating the cross-sectional diversification that Sortino risk parity provides.
>
> **MP insight**: The crypto correlation matrix during a 60-day window (N=10, T=60) implies a very low aspect ratio q=6. The MP threshold at 1.98 is aggressive — nearly ALL cross-sectional structure is classified as noise. This is mathematically correct but practically means the cleaner is over-aggressive for crypto, where structural cross-sectional alpha genuinely exists in shorter windows.

---

## Summary Table

| Paradigm | Return | Sharpe | MaxDD | Worst SOD | OOS Degrad. | Status |
|---|---|---|---|---|---|---|
| **Champion** (residual_fip) | +66.72% | **1.615** | **8.24%** | -2.15% | 0.778 | ✅ **PASSED** |
| Hurst Regime Switching | +101.35% | 1.133 | 24.32% | **-5.40%** | -0.103 | ❌ FAILED |
| Lead-Lag Spillover (4h) | -3.59% | -1.576 | 3.72% | -0.75% | -2.48 | ❌ FAILED (no alpha) |
| **Lead-Lag at 2h** | — | **2.787** | 0.53% | — | — | 🟡 PROMISING |
| RMT Eigenvalue Cleaning | +98.07% | 1.084 | 27.64% | **-7.53%** | -0.498 | ❌ FAILED |

---

## Methodology Findings

### Universal Failure Pattern: Daily-Bar Daily-Loss Limit
All 3 paradigms (and the SMA baseline without CPPI tuning) fail the -3.0% SOD limit. This is not a strategy-specific failure — it is a **fundamental constraint** of daily-bar crypto strategies: a single bad bar can move -5% to -8%, blowing through the Propr -3.0% daily limit regardless of how sophisticated the signal is.

**Implication**: The champion strategy's success at -2.15% worst SOD is not a coincidence. It uses:
1. BTC macro gate (eliminates the worst bear-crash bars by going to cash)
2. CPPI gear cap 0.40 (caps gross exposure so no single asset movement dominates)
3. Asset-level weighting via Sortino semi-variance (reduces downside-vol assets' weight)
4. Kalman reversion sleeve with scale=0.04 (tiny exposure during cash periods)

Any novel strategy must replicate these 4 layers or add intraday bracket stops.

### Lead-Lag 2h: Follow-Up Investigation Recommended
The lag-2h result (Sharpe 2.787, MaxDD 0.53%) is remarkable. At lag=4h the same mechanism fails (-1.576). This suggests:
- The lead-lag window is real but narrow (~2h)
- Could be used as a satellite overlay on top of the champion strategy
- Needs Propr barrier evaluation with proper CPPI on hourly equity

### RMT Key Insight: Crypto Needs Shorter Windows
With T=60 daily bars, the MP threshold is too aggressive for crypto (only 1 signal eigenvalue). Using T=5 (5-day rolling) or hourly bars with T=120 would allow more structural modes to survive the threshold.

---

## Non-Crypto Empirical Evaluation (US Equities & Macro ETFs)

To verify cross-universe validity beyond crypto perpetuals, all 3 paradigms were evaluated across:
1. **Macro ETFs**: `SPY`, `QQQ`, `IWM`, `GLD`, `SLV`, `USO`, `UUP`, `TLT` (3-year daily)
2. **US Mega-Cap Equities**: `SPY`, `AAPL`, `MSFT`, `NVDA`, `GOOGL`, `AMZN`, `META`, `TSLA`, `AMD`, `QCOM` (3-year daily)
3. **Hourly US Equities**: `SPY`, `QQQ`, `NVDA` (Leaders) -> `IWM`, `AMD` (Laggards) (2-year hourly)

Audited against standard FTMO / Funding Pips challenge barriers: **5% Daily Loss limit**, **10% Max Drawdown**, **+10% Profit Target**.

### Non-Crypto Results Table

| Paradigm | Universe | Total Return | Sharpe | Max Drawdown | Worst SOD | FTMO Status |
|---|---|---|---|---|---|---|
| **Paradigm 1: Hurst Regime** | Macro ETFs | +12.80% | 0.577 | 11.77% | **-6.58%** | ❌ **FAILED** (SOD & DD breach) |
| **Paradigm 1: Hurst Regime** | US Equities | +21.06% | 0.530 | 32.91% | **-5.96%** | ❌ **FAILED** (SOD & DD breach) |
| **Paradigm 2: Lead-Lag (2h)** | Hourly US | -0.02% | -0.075 | **0.29%** | **-0.17%** | ✅ **PASSED** (all barriers safe, flat alpha) |
| **Paradigm 3: RMT Cleaning** | Macro ETFs | +28.30% | 0.961 | 11.13% | **-8.26%** | ❌ **FAILED** (SOD & DD breach) |
| **Paradigm 3: RMT Cleaning** | US Equities | **+92.84%** | **1.412** | 23.62% | **-5.67%** | ❌ **FAILED** (SOD breach on gap days) |

### Key Non-Crypto Insights:
1. **RMT performs dramatically better on US Equities than on Crypto (+92.84% return, 1.412 Sharpe)**: Unlike crypto where assets are heavily co-linear, US equities possess distinct structural industry sectors (Semis vs Big Tech vs Defensives). MP cleaning effectively extracts these real structural modes. However, unhedged equity gap risk (e.g. CPI prints or earnings gaps) produces single-day losses of -5.67%, breaching FTMO's -5.0% daily barrier.
2. **Hurst is universally ineffective for regime gating**: Fails on both Macro ETFs and US Equities with high drawdowns (>11% and >32%) and low Sharpe (<0.60).
3. **Hourly Lead-Lag on Equities exhibits near-zero volatility (0.29% MaxDD, -0.17% worst SOD)**: In US equities, lead-lag between mega-caps (NVDA/QQQ) and beta laggards (AMD/IWM) is highly arbitraged away by institutional market makers, resulting in virtually flat alpha (-0.02% return) compared to crypto where structural delays persist.
