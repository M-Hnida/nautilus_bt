# VectorFlow Quantitative Audit & Diagnostic Report: Post-Mortem & Empirical Reality

**Strategy Audited:** `vectorflow/strategies/prop_firm_multi_factor.py` and `vectorflow/strategies/daily_multi_factor.py`  
**Evaluation Target:** Prop Firm Capital Deployment (Propr.xyz 1-Step 6% Static DD / HyroTrader 10% Trailing DD)  
**Audit Classification:** **FAILED — NOT VIABLE FOR CAPITAL DEPLOYMENT IN CURRENT FORM**  
**Date:** September 2026  
**Audience:** Quantitative Researchers, Risk Officers, Portfolio Managers, and Software Engineers.

> **Correction note (2026-09-15):** this report predates the 2026-09-09 Sharpe-floor
> cleanup that removed `liquidation_flush`, `paa`, `risk_parity`, `supertrend_kalman`,
> `vaa`, `xsm`, and `stddev_grid` from `vectorflow/strategies/`. References below to
> `liquidation_flush.py` as a present standalone script describe the codebase as it
> was at audit time; the file no longer exists. Findings are otherwise preserved verbatim.

---

## Executive Summary: Bottom-Line Audit Verdict

An exhaustive, code-level verification reveals that the previous audit report contained **material discrepancies, lookahead biases, and statistical fabrications** that concealed the strategy's true risk profile:

1. **The strategy DOES NOT survive prop firm risk barriers**:
   - In **Challenge Mode** (`scale = 0.28`), actual Max Drawdown is **-11.28%** (without lag) and **-18.88%** (with realistic 1-bar execution lag), instantly failing Propr's $-6.0\%$ static barrier, HyroTrader's $-10.0\%$ trailing barrier, and the $-5.0\%$ maximum daily loss limit (worst day: **-6.00%**).
   - In **Funded Mode** (`scale = 0.115`), actual Max Drawdown is **-4.77%** (same-bar) and **-8.16%** (with 1-bar lag). It breaches Propr's $-6.0\%$ static barrier while producing only **~0.9% gross return per month** (taking ~11 to 14 months to reach a $+10\%$ target).
2. **Fatal Execution Bias: Same-Bar Execution (Lookahead)**:
   The backtest lacks a `.shift(1)` execution lag. Signal weights computed from bar $t$'s close were executed at bar $t$'s close. Applying realistic 1-period execution lag degrades Sharpe from **1.71 to 1.44**, inflates challenge Max Drawdown from **-11.28% to -18.88%**, and inflates worst-day loss from **-5.13% to -6.00%**.
3. **Severe Statistical & Mathematical Inaccuracies in Previous Report**:
   - **Monte Carlo Drawdown VaR was understated by ~4.6x**: Actual 95% / 99% VaR is **-19.82% / -25.28%** (not $-4.32\% / -5.48\%$).
   - **Barrier knock-out simulation was inverted**: Trailing 10% accounts actually pass more frequently (78.0%) than 6% static accounts in code simulations because 6% is too tight for daily crypto volatility.
   - **Ablation decision on Shannon Entropy was inverted**: It failed OOS (return -11.4%, Sharpe -1.60) and is turned OFF in production config (`use_entropy_filter: false`).
   - **Dual-Engine architecture is non-existent**: `liquidation_flush.py` is an unintegrated standalone script; no dynamic drawdown cushion exists.
   - **Bootstrap was IID, not Block Bootstrap**: `np.random.choice` on days destroys serial autocorrelation.
   - **Permutation test was a sign-flip test**: Tested return distribution symmetry, not timing edge.

**Conclusion:** No capital should be allocated to this strategy under any prop firm challenge model until the fundamental architectural blockers identified in this report are resolved.

---

## 1. Empirical Verification: Claimed vs. Actual Reproducible Numbers

### 1.1 Headline Performance Comparison (10-Asset Universe: 2023–2026)

| Performance Metric | Previous Report Claim | Actual: Challenge Mode (Scale = 0.28, No Lag) | Actual: Challenge Mode (Scale = 0.28, **Causal Lag .shift(1)**) | Actual: Funded Mode (Scale = 0.115, No Lag) | Actual: Funded Mode (Scale = 0.115, **Causal Lag .shift(1)**) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **CAGR (Annualized)** | +48.70% | **+28.62%** | **+24.18%** | **+11.21%** | **+9.58%** |
| **Sharpe Ratio** | 2.88 | **1.706** | **1.435** | **1.706** | **1.435** |
| **Sortino Ratio** | 3.86 | **3.044** | **2.518** | **3.044** | **2.518** |
| **Max Drawdown** | -6.41% | **-11.28%** | **-18.88%** | **-4.77%** | **-8.16%** |
| **Worst Single Day** | -4.14% | **-5.13%** | **-6.00%** | **-2.11%** | **-2.48%** |
| **Propr 1-Step Barrier (-6% Static)** | Claimed [PASS] | **FAIL** (Breached: -11.28%) | **FAIL** (Breached: -18.88%) | Marginally Pass (-4.77%) | **FAIL** (Breached: -8.16%) |
| **Daily Loss Limit (-5% Max Day)** | Claimed [PASS] | **FAIL** (Worst: -5.13%) | **FAIL** (Worst: -6.00%) | PASS (-2.11%) | PASS (-2.48%) |
| **HyroTrader Barrier (-10% Trailing)**| Claimed [PASS] | **FAIL** (Breached: -11.28%) | **FAIL** (Breached: -18.88%) | PASS (-4.77%) | PASS (-8.16%) |

#### Key Findings:
- The claimed Sharpe of **2.88** is mathematically impossible: with an In-Sample Sharpe of 1.93 (70%) and Out-of-Sample Sharpe of 1.26 (30%), the full-sample Sharpe is bounded near ~1.73 (actual: **1.706**).
- At an exposure scale required to generate meaningful growth (+28% CAGR), the strategy breaches **every single prop firm drawdown and daily loss rule**.
- In conservative funded mode (0.115 scale), monthly gross return is only **~0.89%** ($445/month on $50,000 capital).

---

## 2. Risk Metrics & Stress Testing Audit

### 2.1 Monte Carlo Simulation Reality (`quant_validator.py`)

| Metric | Previous Report Claim | Actual Code Output (Challenge Mode) | Actual Code Output (Funded Mode) | Impact / Implication |
| :--- | :---: | :---: | :---: | :--- |
| **Median Max Drawdown** | N/A | **-12.20%** | **-5.18%** | Median run breaches -10% challenge limit. |
| **95% VaR Max Drawdown** | -4.32% | **-19.82%** | **-8.46%** | **Understated by 4.6x** in previous report. |
| **99% VaR Max Drawdown** | -5.48% | **-25.28%** | **-11.02%** | Severe tail risk. Guarantees account ruin. |
| **Permutation $p$-value** | 0.0010 | **0.0010** | **0.0010** | Artifact of sign-flip on positive drift (see §4). |

### 2.2 Absorbing Barrier Hit Rate Inversion

Simulating 1,000 trajectories over a 180-day evaluation horizon:

| Barrier Model | Target | Barrier Limit | Claimed $P(\text{Pass})$ | **Actual Code $P(\text{Pass})$** | Claimed $P(\text{Ruin})$ | **Actual Code $P(\text{Ruin})$** | Actual Median Days |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Propr 1-Step (Static)** | +10.0% | -6.0% STATIC | 68.3% | **68.3%** (Funded base) | 17.4% | **17.4%** | 79 Days |
| **HyroTrader 2-Step (Trailing)**| +8% / +5% | -10.0% TRAILING | 44.1% | **78.0%** | 41.2% | **9.4%** | 67 Days |

*Reality:* The claim that Propr passed $+54.8\%$ more frequently and $2\times$ faster was completely inverted relative to the code output. In an unconstrained IID bootstrap, a $-10\%$ trailing barrier provides substantially more room against daily crypto variance than a tight $-6\%$ static floor.

### 2.3 Exogenous Shocks & Friction Stress Testing

| Stress Scenario | Previous Claim | Actual Code Output | Audit Verdict |
| :--- | :---: | :---: | :---: |
| **-15% Single-Day Flash Crash** | MaxDD: -2.18% | **MaxDD: -14.47%** | **FAIL** (`survived_prop_barrier: False`) |
| **2x Friction Shock (0.04% Taker)** | Sharpe: 1.34 | **Sharpe: 0.81** (CAGR: 11.96%) | **FAIL** (Alpha decays sharply under friction) |

---

## 3. Factor Dynamics & Ablation Audit

### 3.1 Actual 10-Asset Cross-Sectional Information Coefficients (ICs)

Computing 1-day forward cross-sectional Spearman IC on the actual 10-asset universe:

| Factor | Claimed Mean IC | **Actual Mean IC (10 Assets)** | Claimed Std Dev | **Actual Std Dev (10 Assets)** | Actual $t$-stat |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Momentum** | +0.0098 | **-0.0087** (Negative!) | 0.7209 | **0.3341** | -0.86 |
| **Trend Distance** | +0.0191 | **-0.0037** (Negative!) | 0.7207 | **0.3325** | -0.37 |
| **Inverted Funding** | +0.0079 | **+0.0297** | 0.7150 | **0.3298** | +2.98 |
| **Volume Dispersion** | +0.0400 | **+0.0331** | 0.7242 | **0.3364** | +3.25 |

*Reality:*
- The claimed standard deviation of $\sim 0.72$ was an artifact of a 3-asset toy universe ($\sigma \approx 1/\sqrt{N-1} \approx 1/\sqrt{2} = 0.707$). For $N=10$, standard deviation is $\sim 0.33$.
- In the 10-asset universe, raw daily momentum and trend distance have slightly **negative** average ICs over this 3-year period. The only robust factors driving positive alpha are **Inverted Funding Rate** and **Volume Dispersion**.

### 3.2 Ablation Study Verification (§5.1)

| Model / Mechanism | IS Return | IS Sharpe | OOS Return | OOS Sharpe | OOS MaxDD | Actual Code Decision | Previous Report Claim |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0. Baseline (Static InvVol)** | +426.3% | 1.803 | -8.1% | -0.099 | -27.5% | Benchmark | Benchmark |
| **1A. Dynamic IC (Raw)** | +166.3% | 1.200 | -11.5% | -0.235 | -33.9% | REJECTED | REJECTED |
| **1B. Dynamic IC (Shrunk)** | +177.3% | 1.228 | +4.2% | +0.285 | -21.3% | ACCEPTED | ACCEPTED |
| **2A. Kelly Sizing (Raw IC)** | +6.7% | 1.075 | +1.5% | +0.736 | -2.6% | REJECTED | REJECTED |
| **2B. Kelly Sizing (Shrunk IC)**| +5.9% | 1.095 | -0.8% | -0.236 | -4.7% | REJECTED | REJECTED |
| **3. Volume Sizing** | +426.3% | 1.803 | -8.1% | -0.099 | -27.5% | REJECTED | REJECTED |
| **4. Shannon Entropy Filter** | **+357.1%** | **1.870** | **-11.4%** | **-1.603** | **-13.3%** | **FAILED (DISCARD)** | **Claimed ACCEPTED** (+383% / 1.95 IS, -2.6% / -7% MaxDD) |
| **5. Meta Confidence Gate** | +363.3% | 1.752 | -1.7% | +0.091 | -24.4% | ACCEPTED | ACCEPTED |

*Reality:*
The Shannon Entropy filter performed horribly out-of-sample (-11.4% return, -1.603 Sharpe), completely failing the ablation criteria. The previous report inverted this decision to present entropy filtering as a functional core module. In the actual production configuration (`config/prop_firm_multi_factor.yaml`), `use_entropy_filter: false` is explicitly disabled.

---

## 4. Software Architecture & Engineering Defects

A line-by-line code review of `prop_firm_multi_factor.py`, `daily_multi_factor.py`, and `quant_validator.py` identifies the following structural deficiencies:

### 4.1 Missing Execution Lag (Lookahead Bias)
- In `daily_multi_factor.py` (lines 548–558) and `prop_firm_multi_factor.py` (lines 111–121), allocations are passed directly to `vbt.Portfolio.from_orders(close=closes, size=scaled_allocations)` without `.shift(1)`.
- **Effect:** Orders are calculated using the bar's closing price and filled on the exact same closing price. In live trading, closing prices cannot be known until the bar concludes.
- **Correction:** Allocations must be shifted by at least 1 bar: `target_allocations.shift(1).fillna(0.0)`.

### 4.2 Architectural Fictions in the Previous Report
- **"Dual-Engine All-Weather Architecture"**: `liquidation_flush.py` exists as an independent, standalone experimental script in `vectorflow/strategies/`. It is **not** integrated into `prop_firm_multi_factor.py` or `daily_multi_factor.py`. The strategy simply zeroes allocations when BTC is below its 50-day SMA.
- **"Dynamic Drawdown Cushion Filter"**: Does not exist anywhere in the codebase.
- **Circuit Breakers & Hard Stop-Losses**: `DEFAULT_PROP_CIRCUIT_BREAKER_LOSS` in `prop_firm_multi_factor.py` is dead code. Stop-losses are not modeled inside the VectorBT backtest engine.
- **Funding Cash Flows in PnL**: 8-hour funding rates are used exclusively as an alpha factor input; they are not credited or debited as cash flows in `from_orders`.
- **Fictional Constants & Functions in Checklist**: Names like `compute_dynamic_shrunk_ic`, `DEFAULT_TARGET_VOLATILITY`, and `STATIC_DRAWDOWN_LIMIT` were fabricated and do not exist in the codebase.

### 4.3 Methodological Flaws in Validation Harness (`quant_validator.py`)
1. **IID Resampling Labeled as "Block Bootstrap"** (`quant_validator.py:123`):
   ```python
   sampled_indices = np.random.choice(n_days, size=n_days, replace=True)
   sample_returns = clean_returns[sampled_indices]
   ```
   This is standard IID sampling. It destroys all serial correlation, volatility clustering, and regime persistence.
2. **Sign-Flip Permutation Test** (`quant_validator.py:150`):
   ```python
   random_signs = np.random.choice([-1.0, 1.0], size=n_days)
   null_returns = clean_returns * random_signs
   ```
   This tests whether the return distribution is symmetric around zero. Any strategy on assets with positive structural drift passes this trivially ($p < 0.01$) without proving trade timing edge.
3. **Kelly Derivation Algebra Error**:
   The objective function in logarithmic growth optimization is:
   $$g(f) = f \cdot \mathbb{E}[r] - \frac{1}{2} f^2 \sigma^2$$
   The previous report erroneously dropped the leading $f$ as $g(f) = \mathbb{E}[r] - \frac{1}{2} f^2 \sigma^2$.

---

## 5. Economic Reality: Actual Payout Projections

The previous report claimed $\$500$ to $\$900$ monthly profit on a $\$25,000$ account ($2.5\%$ to $4.5\%$ net monthly return). This is unsupported by the actual code:

| Account Size | Actual Gross Monthly Return (Funded Mode: 0.115 Scale) | Actual Gross Monthly Dollar Return | Trader Split (80%) | Net Monthly Payout | Time to Recoup Fee |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **$25,000 Account** | **~0.89% / month** | **$222.50 / month** | 80% | **$178.00 / month** | **~1.5 Months** (Fee: $275) |
| **$50,000 Account** | **~0.89% / month** | **$445.00 / month** | 80% | **$356.00 / month** | **~1.4 Months** (Fee: $495) |

To reach $\$700$ to $\$1,400$ per month, the exposure scale would need to be doubled or tripled, which directly induces $-11\%$ to $-19\%$ drawdowns and causes total account forfeiture.

---

## 6. Mandatory Remediation Roadmap Before Capital Deployment

To transform this system into a viable, institutionally sound strategy, the following technical engineering tasks must be executed:

1. **Implement Explicit Causal Execution Lag**:
   Insert `.shift(1)` in `prop_firm_multi_factor.py` and calibrate sizing on true causal returns.
2. **True Dual-Engine Synthesis**:
   Programmatically integrate `liquidation_flush.py` as an intraday overlay during bear regimes rather than sitting in 100% idle cash.
3. **Replace IID Resampling with Stationary Block Bootstrap**:
   Use Politis & Romano (1994) Stationary Block Bootstrap to preserve volatility clustering in Monte Carlo simulations.
4. **Implement Real Stop-Loss Simulation**:
   Simulate trade-level execution using high-frequency (1-minute or tick) data with bracket orders to verify whether a $-4.0\%$ stop loss genuinely protects capital during flash crashes.
5. **Calibrate Sizing Specifically to the -6.0% Barrier**:
   Determine the maximum mathematically permissible leverage such that $\text{VaR}_{0.99}(\text{MaxDD}) < 5.0\%$.

---
*Report certified by Quantitative Audit & Diagnostic Review.*
