# Master Quantitative Literature Research Index & Technology Taxonomy

This index organizes all **24 books, monographs, and institutional papers** in `artifacts/books_text/` into an actionable reference system. Each entry details the core quantitative edge, governing mathematical equations, empirical applicability to crypto perpetuals, known pitfalls/limitations, and direct file references for multi-step digging.

---

## 1. Functional Quantitative Taxonomy

```mermaid
graph TD
    subgraph "Core Alpha Generation"
        A1["1. Trend & Time-Series Momentum"]
        A2["2. Mean Reversion & Liquidation Flushes"]
    end
    subgraph "Regime Conditioning & Meta-Filtering"
        B1["3. Volatility Dynamics & Regimes"]
        B2["4. Machine Learning & Feature Stationarity"]
    end
    subgraph "Execution & Portfolio Survival"
        C1["5. Downside Sizing & Capital Preservation"]
        C2["6. Microstructure & Friction Realism"]
    end

    A1 --> C1
    A2 --> C1
    B1 --> A1
    B1 --> A2
    B2 --> A1
    C1 --> C2
```

### Domain Quick-Lookup Matrix
| Quantitative Domain | Primary Books & Papers | Key Mathematical Formulations | Crypto Relevance |
| :--- | :--- | :--- | :--- |
| **Trend & Momentum** | Carver (*Systematic Trading*, *Adv. Futures*), Kaufman (*Trading Systems*), Nomura, Paper (*Momentum Quality*) | Multi-horizon EWMA, continuous forecast scaling $z = \frac{\Delta\text{EWMA}}{\sigma \sqrt{\tau}}$, Kaufman ER $ER = \frac{\|\Delta P\|}{\sum \|\delta p\|}$ | High (needs cash buffer to avoid churn) |
| **Mean Reversion & Liquidation** | Chan (*Algorithmic Trading*), Connors (*Alpha Formula*, *Short Term*), Paper (*Bitcoin Stress*), Paper (*Adaptive Price Zone*) | Half-life of mean reversion $\tau = -\frac{\ln 2}{\theta}$, RSI(2) stretch, capitulation volume spikes ($> 2.5\times$ ADV) | Extreme in chop/bear regimes |
| **Volatility & Regimes** | Bennett (*Trading Volatility*), Gillespie (*Markov Processes*), Kaleidoscope | Term structure slope, Markov state transition matrices $P(S_t \mid S_{t-1})$, Shannon Entropy $H(S)$ | High (macro daily gates beat micro gates) |
| **Sizing & Capital Survival** | Carver, Chan, JPM (*Risk Premia*), Harris (*Profitability*), MIT Quant Bible | Shrunk Fractional Kelly $f^* = c \cdot \frac{\text{IC} \cdot z}{\sigma}$, Sortino Risk Parity $w_i \propto \frac{1}{\sigma_{d, i}^2}$, CPPI Dynamic Cushion | Mandatory for prop firm barrier options |
| **Machine Learning & Stationarity** | López de Prado (*AFML*), Jansen (*ML4T 2nd Ed*), Dogra (*RMI-MMGM*) | Fractional Differentiation $d \in (0, 1)$, Purged/Embargoed Cross-Validation, Triple Barrier Method | High for feature prep; low for raw ML entry |
| **Microstructure & Costs** | Harris (*Profitability*), Cohen (*Linear Algebra*) | Bid-ask spread bounce, Kyle's lambda, order book imbalance, friction drag | Crucial for realistic backtest auditing |

---

## 2. Comprehensive 24-Book Literature Catalog

---

### Category A: Trend Following, Momentum & Continuous Forecasting

#### 1. Robert Carver — *Systematic Trading* (2015)
- **File**: [`carver_systematic_trading.txt`](file:///c:/Users/got/Documents/code/VectorBTMasterclass/artifacts/books_text/carver_systematic_trading.txt) (600 KB, 326 pp.)
- **Core Thesis**: Systematic framework separating trade prediction (forecasts) from position sizing (volatility targeting) and portfolio construction.
- **Key Equations & Mechanisms**:
  - **Multi-Horizon Continuous Forecast (EWMAC)**:
    $$z_{t, \text{raw}} = \frac{\text{EWMA}(P, L_{\text{fast}}) - \text{EWMA}(P, L_{\text{slow}})}{\sigma_{t, \text{daily}} \cdot \sqrt{L_{\text{slow}}}}$$
    Bounded in $[-20, +20]$ (or $[-3, +3]$), combined across pairs: 8/32, 16/64, 32/128.
  - **Cash Buffer / Inertia Band**: Only execute trades when target weight deviates from current weight by more than a buffer threshold (e.g. 5–10% of target). Slashes turnover by up to 96%.
  - **Volatility Sizing**: Weight proportional to $\frac{\text{Target Volatility}}{\text{Instrument Volatility}}$.
- **Applicability in Crypto**: Essential foundation. Eliminates binary crossover whipsaw and turnover friction.

#### 2. Robert Carver — *Advanced Futures Trading Strategies* (2023)
- **File**: [`carver_advanced_futures.txt`](file:///c:/Users/got/Documents/code/VectorBTMasterclass/artifacts/books_text/carver_advanced_futures.txt) (1.0 MB, 540 pp.)
- **Core Thesis**: Granular execution, roll yield harvesting, multi-asset risk parity, and skewness management in futures markets.
- **Key Equations & Mechanisms**:
  - **Carry Harvesting**: Roll yield $C_t = \frac{P_{\text{near}} - P_{\text{far}}}{\text{Days}} \cdot \frac{365}{\sigma_t}$. In crypto, directly maps to perpetual funding rate carry.
  - **Cost-Optimized Rebalancing**: Trades are queued until the expected alpha exceeds round-trip execution drag ($2 \times (\text{fee} + \text{slippage})$).
- **Applicability in Crypto**: Perfect blueprint for perpetual funding arbitrage and basis trading.

#### 3. Perry J. Kaufman — *Trading Systems and Methods* (5th/6th Ed.)
- **File**: [`kaufman_trading_systems.txt`](file:///c:/Users/got/Documents/code/VectorBTMasterclass/artifacts/books_text/kaufman_trading_systems.txt) (2.4 MB, 1,200 pp.)
- **Core Thesis**: The ultimate technical encyclopaedia. Focuses on market noise measurement, adaptive smoothing, and regression slope momentum.
- **Key Equations & Mechanisms**:
  - **Kaufman Efficiency Ratio (KER)**:
    $$ER_t = \frac{|P_t - P_{t-n}|}{\sum_{i=0}^{n-1} |P_{t-i} - P_{t-i-1}|} \in [0, 1]$$
  - **Kaufman's Adaptive Moving Average (KAMA)**:
    $$\text{KAMA}_t = \text{KAMA}_{t-1} + c_t \cdot (P_t - \text{KAMA}_{t-1}), \quad c_t = \left(ER_t \cdot \left(\frac{2}{2+1} - \frac{2}{30+1}\right) + \frac{2}{30+1}\right)^2$$
- **Applicability in Crypto**:
  - *Caution*: Using ER as a hard binary gate creates severe turnover whipsaw (tested in `misc/pivot_trend_chopfilter.py`).
  - *Best Use*: Cross-sectional asset ranking or continuous smoothing modulation.

#### 4. Nomura Global Quantitative Research — *Cross-Asset Momentum and Carry* (2025)
- **File**: [`nomura_cross_asset.txt`](file:///c:/Users/got/Documents/code/VectorBTMasterclass/artifacts/books_text/nomura_cross_asset.txt) (23 KB)
- **Core Thesis**: Institutional multi-asset momentum and carry allocation across equities, rates, commodities, and FX.
- **Applicability in Crypto**: Shows that cross-asset diversification structurally suppresses portfolio drawdown.

#### 5. Institutional Research Paper — *Momentum and Quality (Frog-in-the-Pan)*
- **File**: [`paper_momentum_quality.txt`](file:///c:/Users/got/Documents/code/VectorBTMasterclass/artifacts/books_text/paper_momentum_quality.txt) (53 KB)
- **Core Thesis**: Momentum quality matters more than raw return magnitude. High-quality momentum characterized by smooth, continuous price increments (the "frog in the pan" heating up) persists far longer than jump-driven, explosive momentum.
- **Key Metric**: Information Discreteness ($ID = \text{sgn}(\text{Return}) \cdot (\% \text{pos days} - \% \text{neg days})$).

---

### Category B: Mean Reversion, Liquidation Cascades & Stress Events

#### 6. Ernie Chan — *Algorithmic Trading: Winning Strategies and Their Rationale* (2013)
- **File**: [`chan_algorithmic_trading.txt`](file:///c:/Users/got/Documents/code/VectorBTMasterclass/artifacts/books_text/chan_algorithmic_trading.txt) (431 KB, 220 pp.)
- **Core Thesis**: Rigorous econometric formulations for statistical arbitrage, cointegration, and mean reversion.
- **Key Equations & Mechanisms**:
  - **Ornstein-Uhlenbeck (OU) Mean Reversion Process**:
    $$dr_t = \theta (\mu - r_t) dt + \sigma dW_t$$
    Half-life of mean reversion: $\tau = \frac{\ln 2}{\theta}$, estimated via AR(1) regression: $r_t - r_{t-1} = \alpha + \beta r_{t-1} + \epsilon_t \implies \theta = -\frac{\ln(1+\beta)}{\Delta t}$.
  - **Johansen Cointegration Test & Bollinger Spread Trading**.
- **Applicability in Crypto**: Statistical pairs trading on high-beta perpetuals (e.g. SOL vs AVAX, BTC vs ETH).

#### 7. Ernie Chan — *Machine Trading: Deploying Computer Algorithms to Conquer the Markets* (2017)
- **File**: [`chan_machine_trading.txt`](file:///c:/Users/got/Documents/code/VectorBTMasterclass/artifacts/books_text/chan_machine_trading.txt) (484 KB, 270 pp.)
- **Core Thesis**: Advanced time series, Kalman filters for dynamic hedge ratios, HMMs, and Bitcoin trading (Chapter 7).
- **Key Findings**:
  - **Kalman Filter for Dynamic Hedge Ratio**: Adapts hedge ratios $\beta_t$ in real time without lookback window lag.
  - **HMM Warning**: Chan empirically tested 2-state HMMs and warned that test performance collapsed due to data snooping and non-bimodal volatility.
- **Applicability in Crypto**: Kalman filtering is exceptional for tracking dynamic beta between BTC and altcoins.

#### 8. Larry Connors & Cesar Alvarez — *Short Term Trading Strategies That Work* (2009)
- **File**: [`connors_short_term.txt`](file:///c:/Users/got/Documents/code/VectorBTMasterclass/artifacts/books_text/connors_short_term.txt) (146 KB, 140 pp.)
- **Core Thesis**: Empirical evidence that short-term mean-reversion with 2-period RSI outperforms standard oscillators when conditioned on long-term trend.
- **Key Rules**:
  - **RSI(2) Exhaustion**: Buy when $P > \text{SMA}_{200}$ and $\text{RSI}(2) < 5$ or $< 10$. Exit when $P > \text{SMA}_5$.
  - **Stops Hurt Rule**: Fixed tight stop-losses severely hurt mean-reversion win rates; time-based exits or volatility-scaled targets perform superiorly.

#### 9. Larry Connors & Chris Cain — *The Alpha Formula* (2019)
- **File**: [`connors_alpha_formula.txt`](file:///c:/Users/got/Documents/code/VectorBTMasterclass/artifacts/books_text/connors_alpha_formula.txt) (201 KB, 170 pp.)
- **Core Thesis**: Blending trend-following on broad indices with tactical mean-reversion on liquid constituents suppresses portfolio max drawdowns to single digits.
- **Applicability in Crypto**: The architectural basis for our **All-Weather Dual-Engine** (Trend on bull regimes + Mean reversion on bear/chop regimes).

#### 10. Research Paper — *Holding the Wolf by the Ears: Bitcoin Under Stress*
- **File**: [`paper_bitcoin_stress.txt`](file:///c:/Users/got/Documents/code/VectorBTMasterclass/artifacts/books_text/paper_bitcoin_stress.txt) (11 KB)
- **Core Thesis**: Analysis of liquidity cascades, forced liquidations, and order book thinness during flash crashes.
- **Key Insight**: Liquidations happen non-linearly; forced liquidation cascades overshoot fair value, creating predictable bounce opportunities once sell volume exhausts.

#### 11. Lee Leibfarth — *Trading With An Adaptive Price Zone (APZ)*
- **File**: [`paper_adaptive_price_zone.txt`](file:///c:/Users/got/Documents/code/VectorBTMasterclass/artifacts/books_text/paper_adaptive_price_zone.txt) (12 KB)
- **Core Thesis**: Double-smoothed exponential moving average envelope that expands and contracts based on recent price range.

---

### Category C: Volatility Modeling, Regimes & Meta-Filtering

#### 12. Colin Bennett — *Trading Volatility, Correlation, Term Structure and Skew* (2014)
- **File**: [`bennett_trading_volatility.txt`](file:///c:/Users/got/Documents/code/VectorBTMasterclass/artifacts/books_text/bennett_trading_volatility.txt) (561 KB, 450 pp.)
- **Core Thesis**: Mathematical and practical guide to volatility trading, implied vs realized volatility, variance risk premia (VRP), and correlation breakdowns.
- **Key Equations & Mechanisms**:
  - **Variance Risk Premium**: $\text{VRP} = \text{IV}^2 - \text{RV}^2 > 0$ in normal markets.
  - **Correlation Breakdown in Crashes**: Cross-asset correlations jump toward 1.0 during tail selloffs, nullifying naive diversification.

#### 13. Daniel T. Gillespie — *Markov Processes: An Introduction for Physical Scientists* (1992)
- **File**: [`markov_processes_gillespie.txt`](file:///c:/Users/got/Documents/code/VectorBTMasterclass/artifacts/books_text/markov_processes_gillespie.txt) (1.05 MB, 500 pp.)
- **Core Thesis**: Rigorous physics-grade foundation of Markov chains, Chapman-Kolmogorov equations, master equations, and Fokker-Planck continuous stochastic processes.
- **Applicability in Crypto**: Theoretical bedrock for regime transition modeling, state entropy, and continuous-time drift-diffusion models.

#### 14. GAT — *Kaleidoscope Meta Filtration Theory* (2025)
- **File**: [`kaleidoscope_meta_filtration.txt`](file:///c:/Users/got/Documents/code/VectorBTMasterclass/artifacts/books_text/kaleidoscope_meta_filtration.txt) (7 KB)
- **Core Thesis**: Binary structural decomposition of a base trading edge across independent macro filters.

---

### Category D: Portfolio Construction, Sizing & Capital Allocation

#### 15. J.P. Morgan Quantitative & Derivatives Strategy — *Cross-Asset Risk Premia* (2025)
- **File**: [`jpm_cross_asset_risk_premia.txt`](file:///c:/Users/got/Documents/code/VectorBTMasterclass/artifacts/books_text/jpm_cross_asset_risk_premia.txt) (14 KB)
- **Core Thesis**: Systematic multi-factor premia (Value, Momentum, Carry, Low Volatility) across institutional asset classes.
- **Key Insight**: Equal risk contribution across orthogonal factor styles is required to prevent single-factor cyclical drawdowns.

#### 16. Michael Harris — *Profitability and Systematic Trading* (2008)
- **File**: [`harris_profitability.txt`](file:///c:/Users/got/Documents/code/VectorBTMasterclass/artifacts/books_text/harris_profitability.txt) (380 KB, 200 pp.)
- **Core Thesis**: Mathematical limits of trading systems, zero-sum game mechanics, and the "Profitability Rule" linking win rate, payoff ratio, and trading frequency.

#### 17. MIT Sloan Quantitative Finance Club — *Quant Bible*
- **File**: [`quant_bible_mit.txt`](file:///c:/Users/got/Documents/code/VectorBTMasterclass/artifacts/books_text/quant_bible_mit.txt) (163 KB)
- **Core Thesis**: Interview preparation guide covering probability brainteasers, stochastic calculus, Black-Scholes, option greeks, and portfolio optimization.

#### 18. Spaghetti Rick — *Basic Quant Finance Knowledge* (2025)
- **File**: [`intro_quant_finance.txt`](file:///c:/Users/got/Documents/code/VectorBTMasterclass/artifacts/books_text/intro_quant_finance.txt) (22 KB)
- **Core Thesis**: Concise mathematical primer on fat-tailed returns, log-normal distributions, Sharpe, Sortino, and Value at Risk (VaR).

---

### Category E: Machine Learning, Non-Stationarity & Feature Engineering

#### 19. Marcos López de Prado — *Advances in Financial Machine Learning* (2018)
- **File**: [`lopez_de_prado_afml.txt`](file:///c:/Users/got/Documents/code/VectorBTMasterclass/artifacts/books_text/lopez_de_prado_afml.txt) (805 KB, 400 pp.)
- **Core Thesis**: The canonical textbook on avoiding standard ML traps in finance (data snooping, lookahead bias, non-stationarity).
- **Key Equations & Mechanisms**:
  - **Fractional Differentiation**: Preserves memory while achieving stationarity.
    $$(1-B)^d = \sum_{k=0}^\infty (-1)^k \binom{d}{k} B^k$$
  - **Triple Barrier Method**: Evaluates trades on profit take, stop loss, and time horizon barriers.
  - **Purged and Embargoed Walk-Forward Cross-Validation**: Eliminates serial correlation leakage between train and test sets.
  - **Meta-Labeling**: Secondary model predicts whether a primary model's signal will succeed ($P(\text{Win}) > \tau$).
  - **Deflated Sharpe Ratio (DSR)**: Adjusts observed Sharpe for multiple testing trials, skewness, and kurtosis.

#### 20. Stefan Jansen — *Machine Learning for Algorithmic Trading* (2nd Ed., 2020)
- **File**: [`ml4t_2nd_ed.txt`](file:///c:/Users/got/Documents/code/VectorBTMasterclass/artifacts/books_text/ml4t_2nd_ed.txt) (1.66 MB, 800 pp.)
- **Core Thesis**: Comprehensive practical implementation of ML techniques (LightGBM, Random Forests, LSTMs, CNNs) in systematic trading with Python.
- **Key Focus**: Alpha factor evaluation with Alphalens, Information Coefficient (IC) analysis, and SHAP feature importance.

#### 21. Madhav Dogra — *Recursive Market Intelligence (RMI-MMGM)* (2025)
- **File**: [`recursive_market_intelligence.txt`](file:///c:/Users/got/Documents/code/VectorBTMasterclass/artifacts/books_text/recursive_market_intelligence.txt) (63 KB)
- **Core Thesis**: Multi-Machine Geometric Modeling combining sentiment feeds, Fourier-feature networks, and residual factor orthogonalization.

#### 22. Field Cady — *Learning Data Science / Data Science Handbook* (2023)
- **File**: [`learning_data_science.txt`](file:///c:/Users/got/Documents/code/VectorBTMasterclass/artifacts/books_text/learning_data_science.txt) (995 KB, 450 pp.)
- **Core Thesis**: Practical guide to end-to-end data pipelines, statistical hypothesis testing, regularization, and model validation.

#### 23. Mike X Cohen — *Practical Linear Algebra for Data Science* (2022)
- **File**: [`practical_linear_algebra.txt`](file:///c:/Users/got/Documents/code/VectorBTMasterclass/artifacts/books_text/practical_linear_algebra.txt) (563 KB, 350 pp.)
- **Core Thesis**: Matrix decompositions (SVD, PCA, Eigendecomposition), pseudoinverse solutions, and quadratic forms essential for covariance shrinkage and portfolio optimization.

#### 24. David Ratford — *Algorithmic Trading Strategies* (2022)
- **File**: [`ratford_algo_strategies.txt`](file:///c:/Users/got/Documents/code/VectorBTMasterclass/artifacts/books_text/ratford_algo_strategies.txt) (45 KB)
- **Core Thesis**: Overview of retail indicator combinations (Supertrend, MACD, RSI) and TradingView bot setup. (Low institutional value; useful only for retail behavioral benchmarking).

---

## 3. Practical Usage Guide: How to Dig Multi-Step Across the Library

When researching a new trading mechanism or debugging an underperforming model, use this multi-step lookup workflow:

1. **Step 1: Identify the Failure Mode / Need**:
   - High turnover friction $\to$ Robert Carver (*Systematic Trading*, Cash Buffers)
   - False breakout whipsaws in chop $\to$ Perry Kaufman (*Trading Systems*, ER) & Larry Connors (*Alpha Formula*)
   - Sudden flash crashes blowing daily stop $\to$ *Bitcoin Under Stress* & Colin Bennett (*Trading Volatility*)
   - Overfitted ML model collapsing out-of-sample $\to$ Marcos López de Prado (*AFML*, Purging/Embargoing, DSR)
2. **Step 2: Read the Source File**:
   - Use `grep_search` or `view_file` directly on the target `.txt` file in `artifacts/books_text/`.
3. **Step 3: Pre-Register Empirical Test**:
   - Implement the causal version with `.shift(1)` lag and 5 bps friction in `misc/` or `scratch/`.
   - Never deploy without out-of-sample verification.
