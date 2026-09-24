# Quantitative Research & Capital Deployment Methodology

A rigorous, token-efficient framework for discovering, validating, ablating, and deploying institutional-grade systematic strategies across prop firm challenge barriers.

---

## 1. Core Invariants & Scientific Standard

All research must strictly adhere to the invariants defined in [AGENTS.md](file:///c:/Users/got/Documents/code/VectorBTMasterclass/AGENTS.md):
1. **Zero Fabrication**: Every reported metric must be directly produced by running the active codebase. Never cite unverified numbers.
2. **Unvarnished Reporting**: Empirical failures or barrier breaches must be reported plainly as failures. No narrative inversion.
3. **Strict Causal Realism**: All signals computed at bar $t$ must execute at $t+1$ (`.shift(1)`). Backtests without execution lag are invalid.
4. **Precise Statistical Labeling**: Never label IID resampling as block bootstrap, nor sign-flip as trade timing permutation tests.
5. **Token-Efficient Consolidation**: Research findings and specifications must be consolidated into canonical project documents.
6. **Fast-Pass Prop Firm Objective**: Engineer and validate strategies passing FTMO, Funding Pips, and Propr within daily and static barrier bounds.
7. **Mandatory Pre-Modification Validation Protocol**: Out-of-Sample (OOS $\ge 30\%$, $SR_{\text{OOS}}/SR_{\text{IS}} \ge 0.60$), 1,000+ run Stationary Block Bootstrap Monte Carlo ($\text{VaR}_{99} \le \text{Barrier}$, $P(\text{Ruin}) = 0\%$), and Walk-Forward Analysis (WFA) MUST pass before editing production code or configurations.

---

## 2. Empirical Research & Ablation Lifecycle

```
[Economic Hypothesis] 
       │
       ▼
[Vectorized Prototype] ──(Causal Lag .shift(1))──► [Baseline Backtest]
                                                          │
       ┌──────────────────────────────────────────────────┴──────────────────────────────────────────────────┐
       ▼                                                                                                     ▼
[Drop-One Feature Ablation]                                                                   [IS / OOS Validation Split]
(backtest.ablation.AblationEngine)                                                            (60% In-Sample / 40% Out-of-Sample)
  - Classify ESSENTIAL (ΔSharpe > 0.05 / ΔDD > 1pp)                                             - Strict parity gate across both regimes
  - Classify PRUNE_CANDIDATE (ΔSharpe ≤ 0 / ΔDD ≤ 0)                                            - Reject if OOS Sharpe collapses or floor breached
       │                                                                                                     │
       └──────────────────────────────────────────────────┬──────────────────────────────────────────────────┘
                                                          ▼
                                            [Parameter Sensitivity Sweep]
                                            (Identify convex stability vs cliff edges)
                                                          │
                                                          ▼
                                            [Production Config Lock & Verification]
```

### 2.1 Drop-One Feature Ablation Protocol
Strategies must not accumulate unchecked complexity. Every layer must justify its parameter burden via systematic "drop-one" testing:
- **Baseline ($S_{\text{full}}$)**: All layers active.
- **Ablated ($S_{-i}$)**: Feature $i$ disabled in isolation.
- **Decision Matrix**:
  - **`ESSENTIAL`**: Removing degrades Sharpe by $> 0.05$ or inflates Max DD by $> 1.0\text{pp}$ (e.g. Kalman bear sleeve $+15.7\%$ return contribution; correlation governor $+2.15\text{pp}$ DD protection).
  - **`PRUNE_CANDIDATE`**: Removing *improves* Sharpe or reduces Max DD (e.g. `use_asset_trend_gate` was pruned after proving $+0.083$ Sharpe gain and $-1.02\text{pp}$ DD reduction across both IS and OOS).

### 2.2 Sensitivity Sweeps & Barrier Cliffs
For continuous parameters (e.g. sleeve scaling, ATR multipliers, lookbacks):
- Test 1D/2D value progressions to find the Pareto frontier.
- Identify the exact cliff edge where barrier breaches occur (e.g. `bear_sleeve_scale = 0.04` passes, while `0.06` breaches the $-3.0\%$ daily SOD loss limit).

---

## 3. Barrier Option Risk Modeling & Sizing

Prop firms present an asymmetric barrier option: hitting the profit target pays a payout, while touching the static floor or daily loss limit results in complete capital termination.

### 3.1 Daily Multi-Asset Sizing: Dynamic CPPI Cushion
For daily rebalancing dispersion strategies:
$$g_t = \min\left(m \cdot \frac{E_t - \text{Floor}}{E_t}, \; \text{Gear}_{\text{cap}}\right)$$
- Multiplier $m = 5.0$, $\text{Gear}_{\text{cap}} = 0.40$.
- As equity approaches the floor, exposure smoothly scales to zero, mathematically preventing floor breach.

### 3.2 Intraday Sizing: Fixed Fractional ATR Risk Budgeting
For higher-frequency (1h / 15m) fast-pass strategies:
- Risk is budgeted on a per-trade basis: $\text{Risk} = 0.50\%$ of account equity ($\$125$ on $\$25,000$).
- Position size: $\text{Size} = \frac{\text{Account} \times 0.005}{k \times \text{ATR}_{14}}$.
- Max consecutive losses in a single day before circuit breaker: 3 trades ($-1.5\%$ daily drawdown, comfortably inside $-5.0\%$ or $-3.0\%$ daily limits).

---

## 4. Cross-Universe Strategy Generalization

The mathematical foundations of cross-sectional dispersion and residual momentum apply across any liquid asset universe:
1. **Beta-Purged Residual Momentum**: Purging market beta ($\epsilon_{i,t} = R_{i,t} - \beta_i R_{m,t}$) isolates true idiosyncratic strength.
   - Crypto: $R_m = \text{BTCUSDT}$
   - US Equities / Tech: $R_m = \text{SPY}$
   - CME Futures: $R_m = \text{MES}$ (Micro S&P 500)
2. **Frog-In-The-Pan (FIP) Continuity**: Penalizes discrete jump pumps and rewards smooth, continuous drift.
3. **Colin Bennett Correlation Governor**: Systematically scales down gross exposure when cross-asset correlation spikes above $0.60$.

---

## 5. Fast-Pass Prop Firm Architecture & Target Platforms

| Platform / Firm | Approved APIs | Risk Model | News & Swing Policy |
| :--- | :--- | :--- | :--- |
| **FTMO (Swing)** | **MetaTrader 5 Python Native** (`MetaTrader5`) | 5% Daily / 10% Static Max | **100% News allowed**, weekend holding allowed |
| **Funding Pips** | **cTrader Open API** (Protobuf WS / REST) | 5% Daily / 10% Static Max | News allowed during evaluation, EAs permitted |
| **Propr** | **Bybit V5 REST & WebSocket** | 3% Daily SOD / 6% Static Floor | 24/7 continuous crypto trading, 100% news allowed |

---

## 6. Novel Alpha Paradigm Empirical Findings (2026-09-18)

Three radical paradigms were fully implemented, backtested (IS/OOS), and ablated. All 3 **FAILED** to pass Propr barriers but produced important structural findings.

### 6.1 Universal Daily-Bar Failure Pattern

> **Key finding**: Any daily-bar strategy on crypto perpetuals that lacks intraday bracket stops CANNOT control the worst SOD daily loss to within -3.0%. A single bad daily bar can move -5% to -8%, breaching the Propr limit regardless of signal sophistication.

The champion strategy's -2.15% worst SOD is achieved by 4 concurrent protective mechanisms:
1. BTC 50-day SMA macro gate (goes to 0 weight in bear regime)
2. CPPI gear cap 0.40 (limits gross exposure per bar)
3. Sortino semi-variance weighting (reduces crash-risk assets)
4. Bear sleeve scale 0.04 (tiny exposure during cash periods)

Any novel paradigm must replicate all 4 or add intraday bracket stops.

### 6.2 Hurst Exponent (Paradigm 1): REJECTED

Hurst-adaptive regime switching (R/S analysis, window 50) produced Sharpe 1.133 but worst SOD -5.40% — fails Propr -3.0% limit. OOS Sharpe degradation ratio = -0.103 (catastrophic negative). All windows (30–75) fail. **Finding**: R/S Hurst is too slow to detect intraday regime transitions; 50-day SMA provides superior macro regime gating for daily-bar crypto.

### 6.3 Lead-Lag Spillover (Paradigm 2): FAILED at 4h, PROMISING at 2h

- 4h lag: Sharpe -1.576, MaxDD 3.72% — negative alpha. FAILED.
- **2h lag: Sharpe +2.787, MaxDD 0.53%, worst SOD -0.75% — barriers intact.**
- Signal decay and correlation gate are ESSENTIAL (removing either causes >300 floor breaches and -7% to -11% loss).
- Recommendation: The 2h lead-lag window corresponds to the ASIA→LONDON order-flow relay. Warrants investigation as a satellite overlay on hourly bars with proper Propr CPPI.

### 6.4 RMT Eigenvalue Cleaning (Paradigm 3): REJECTED — over-aggressive for crypto

- MP threshold (λ₊ = 1.98, N=10, T=60) classifies 9 of 10 eigenvalues as noise — only 1 signal eigenvalue survives.
- This collapses the correlation matrix to a single-factor structure, eliminating cross-sectional diversification.
- MaxDD 27.64%, worst SOD -7.53%. Eigen-portfolio sleeve is PRUNE_CANDIDATE (removing it: Sharpe 1.116 > 1.084).
- **Better approach**: Use T=5 daily bars or hourly bars (T=120) where more structural modes survive, or use cleaned matrix for covariance shrinkage only rather than full weight construction.

### 6.5 Ablation Invariant Confirmed

Drop-one ablation consistently identified barrier-critical components across all 3 paradigms, validating `AblationEngine` as a reliable tool for reducing strategy complexity without fabrication bias.

---

## 7. Execution Realism: Rebalance Churn, Deadband Engineering & Macro Intraday Findings (2026-09-18)

### 7.1 Constant-Mix Churn in Target-Percent Portfolios
In target-percent portfolio systems across both live execution and simulation, continuous asset price movements cause position values to drift relative to target allocations:
- **Live Execution**: Drift triggers frequent market orders for minor balance shifts, accumulating taker fees, crossing bid-ask spreads, and exceeding prop firm order frequency limits.
- **Simulation (VectorBT `size_type="targetpercent"`)**: Emitting floating weights every bar simulates continuous rebalancing, generating 9,196 orders and 49.55x annual turnover on the 26-asset universe over 1,094 days ($2,037.99 in fees, 10.89% fee drag).
- **Universal Mitigation**: Both environments enforce an inertia deadband:
  - Live ([`bybit_executor.py`](file:///c:/Users/got/Documents/code/VectorBTMasterclass/hyperbot/execution/venues/bybit_executor.py#L351-L356)): Execute only when `drift > rebalance_tolerance`.
  - Backtest (`residual_fip_multi_factor.py`): Emit `np.nan` when `drift < tolerance_band` to hold existing units without issuing orders.

### 7.2 The NaN Deadband Buffer Formulation
To eliminate artificial rebalancing without sacrificing downside risk gating, an inertia deadband must be applied to final CPPI-scaled allocations:

$$w_{i,t}^{\text{exec}} = \begin{cases} 
0.0 & \text{if } w_{i,t}^* = 0.0 \text{ and } w_{i, \text{prev}}^{\text{exec}} \neq 0.0 \quad \text{(Mandatory Exit)} \\ 
w_{i,t}^* & \text{if } |w_{i,t}^* - w_{i, \text{prev}}^{\text{exec}}| \ge \delta_{\text{deadband}} \quad \text{(Allocation Rebalance)} \\ 
\text{NaN} & \text{otherwise (Hold current position, emit ZERO orders)}
\end{cases}$$

#### Empirical Deadband Sweep (26 Crypto Assets, Full Period):
| Deadband ($\delta$) | Orders | Trades | Notional Turnover | Fee Drag | Net Return | Sharpe | MaxDD | Worst SOD |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0.0% (Baseline)** | 9,196 | 4,678 | $3,953,956 | $790.79 | +71.85% | 1.693 | 8.46% | -2.15% |
| **1.0% (Optimal)** | **4,077 (-55.7%)** | **2,143 (-54.2%)** | $3,840,982 | $768.20 | **+77.05%** | **1.731** | **8.51%** | **-2.16%** |
| **2.0%** | 1,404 (-84.7%) | 782 (-83.3%) | $2,283,096 | $456.62 | +55.90% | 1.513 | 11.24% | -2.31% |
| **5.0%** | 695 (-92.4%) | 394 (-91.6%) | $1,693,659 | $338.73 | +55.80% | 1.556 | 8.00% | -2.49% |

**Research Invariant**: A 1.0% deadband suppresses over half of all orders and micro-fills, directly saving fee drag and boosting Sharpe to **1.731** with zero barrier deterioration.

### 7.3 Continuous Position Telemetry & Fill Snapping
In multi-factor strategies where partial trims occur across multiple bars, plotting raw trade records produces a visual "fan of lines" from one entry to multiple exits.
- **Rule**: Trades must be grouped by `parent_id` (or `(col, parent_id)`) to collapse sub-trades into a single continuous position lifecycle.
- **Price Snapping**: Connector lines and markers must be snapped to chart bar prices (`close.iloc[idx]`) rather than internal execution fill prices to prevent visual disconnection on logarithmic/linear price charts.
- **Connector Geometry**: The connector thread must run horizontally at the entry bar price across the holding duration, clearly indicating holding tenure without crossing empty chart space.

### 7.4 Empirical Evaluation of Naive Macro Session Breakouts (FTMO Track)
Evaluating a naive Asian range breakout on hourly Gold (`GC=F`) and Nasdaq (`NQ=F`) over 730 days:
- **Total Return**: **-9.62%** | **Sharpe**: **-1.120** | **Max Drawdown**: **12.98%** (❌ Breached FTMO 10% barrier).
- **Core Finding**: Highly liquid macro assets exhibit intense mean-reversion during session opens. Naive price threshold breakouts suffer chronic whipsaw losses unless gated by an institutional volatility compression indicator (e.g. Squeeze Momentum / Bollinger inside Keltner / NR7 compression) and managed with predefined bracket stops.

---

## 8. Implementation Contracts: Strategy Registry & Validation Engine

Normative contracts for the code that produces every number above. Where a spec and the
code disagree, this section describes **what is actually implemented** -- code is the source
of truth, and any divergence is a documentation bug to fix here.

### 8.1 Single Canonical Strategy Registry
- **Single owner**: `vectorflow/strategies/__init__.py` owns exactly one registry, the
  `STRATEGIES: Dict[str, StrategyPortfolioFunction]` mapping, plus `get_strategy()` and
  `register_strategy()`.
- **No duplicate dictionary and no alias**: `vectorflow/core/portfolio_builder.py` does
  `from vectorflow.strategies import STRATEGIES` and binds that *same object*. There is
  deliberately **no** `STRATEGY_REGISTRY` symbol in either module -- one name, one dict, so
  registration cannot diverge between two copies.
- **Parity enforcement**: parity is asserted by the regression test
  `tests/test_validation_framework.py::test_strategy_registry_parity`, not by an import-time
  assertion. A startup assertion would be strictly weaker: it cannot observe runtime
  `register_strategy()` mutations, which is exactly the failure mode the contract guards.
- **Scaffolding**: `vectorflow/scaffold.py` must keep the canonical dict aligned when
  generating a new strategy.

#### 8.1.1 Single-Implementation Rule (VectorFlow research = Hyperbot verification)
Hyperbot runs NautilusTrader for both event-driven backtests and live execution *to verify
the vectorized research*. That verification is only meaningful if both engines call the
same code, so the following have exactly one implementation:

| Concern | Canonical module | Consumers |
| :--- | :--- | :--- |
| Causal execution lag (`target[t]` fills at `t+lag`, warmup zeroed) | `vectorflow/core/execution_lag.py::apply_execution_lag` | **all 4 registered strategies** + `scripts/run_prop_firm_strategy.py`. A strategy must never inline `.shift(1)`: a hard-coded shift ignores `execution_lag_bars`, which silently turns the latency gate into a no-op on that strategy. No exemption remains: the former constant-mix benchmark (`diversified_hold`) was retired on 2026-09-19 (§8.1.2). |
| Causality has two stages, and they are NOT interchangeable | (1) *selection*: the decision on bar t may only use information up to t-1; (2) *execution*: that decision fills at t+lag. Stage 1 must be applied at the decision point (e.g. before a monthly rebalance mask); stage 2 by `apply_execution_lag`. `execution_lag_bars=0` therefore means "causal selection, same-bar fill" (unrealistic), **never** "no lag at all". The only strategy that ever ran at a `lag=0` legacy baseline (`ts_momentum`) was retired on 2026-09-19 (§8.1.2); every registered strategy now runs at `lag=1`. |
| The lag contract is enforced by test | `tests/test_execution_lag.py` | Asserts the helper's shift/zero-warmup semantics and that every registered trading strategy produces a **different** equity path at `lag` and `lag+1`. An inline-`.shift(1)` regression (which would silently disable the latency gate) fails this test. |
| CPPI gear (`min(cap, m·cushion/equity)` + ratchet / vol-haircut overlays) | `vectorflow/core/cppi.py::compute_cppi_gear` | both `compute_propr_cppi_allocations`, `bybit_executor` |
| Annualised Sharpe / Sortino / peak-to-trough MaxDD | `vectorflow/utils/stats.py` (explicit `ddof`) | `vectorflow/validation/*`, `vectorflow/sim/policy.py`, `hyperbot/validation/verification.py` |
| Perpetual funding: rate aggregation + charge on the deployed notional | `vectorflow/validation/funding_ledger.py` (`aggregate_funding_rates`, `funding_adjusted_closes`) | all 4 registered strategies (through the execution price series), plus `compute_funding_pnl` callers (`quant_validator`, `q_score`) |
| OHLCV+funding panel extraction (resample, align, aggregate) | `vectorflow/core/data_loader.py::resample_panels` | all 4 registered strategies, through thin adapters (`extract_resampled_series`, `extract_aligned_panels`). The four per-strategy copies were where the funding factor-8 lived (§8.1.3). |
| Block sign-flip null (Politis-White block length) | `vectorflow/validation/quant_validator.py::block_sign_flip_null` | `run_bootstrap_monte_carlo`, `hyperbot.validation.verification.run_block_sign_flip_null_test` |
| Signal -> orders: sizing (fixed / CPPI), deadband, lot rounding, min notional, breaker, prop barriers, target | `vectorflow/sim/policy.py::ExecutionPolicy` | research simulator (`vectorflow/sim/simulator.py`) AND Nautilus (`hyperbot/strategies/target_weight.py`) -- see §9 |

#### 8.1.2 Retired Strategies (falsification record, 2026-09-19)
Five registered strategies were measured against each other over a common 700-day / 10-asset
panel at identical cost assumptions, then deleted (code, `config/*.yaml`, dedicated tests, and
for two of them their NautilusTrader twins). Their numbers are recorded here because the code
that produced them no longer exists in the working tree: they are reproducible only from git
history, and **no surviving configuration descends from them**.

| Retired strategy | Net return | Annualised Sharpe | Note |
| :--- | ---: | ---: | :--- |
| `pca_dispersion` | -57.2% | -0.948 | Insensitive to execution lag (±0.2 pt over lag 0..2) |
| `pivot_trend` | -36.0% | -1.212 | Already documented as below the repo's 0.8 Sharpe bar |
| `diversified_hold` | -26.6% | n/a | Passive benchmark, MaxDD 75% on the sampled panel |
| `ts_momentum` | -25.2% | n/a | Measured at its declared `lag=0` baseline |
| `emerald_reversion` | -3.4% | -0.31 | **Improved** as execution lag increased — an inverted latency profile, i.e. a red flag, not a quality |

Removed with them: `hyperbot/strategies/{emerald_reversion,pca_sprinter}.py` (both imported the
VectorFlow alpha core), `hyperbot/execution/nodes/` (empty afterwards) and
`hyperbot/backtest/pca_backtest.py`. Prop-firm barriers did **not** leave the repo with them:
`static_floor` and the SOD daily-loss breaker live in `vectorflow/sim/policy.py` (§9),
and the +10% profit-target lock-in lives one layer down in
`hyperbot/execution/venues/bybit_executor.py` (`target_profit_halt`) plus the monitoring account.
What was lost is the *strategy-level* profit halt inside the Nautilus strategy, which is why the
surviving dispersion strategies report `target_hit` as an observation rather than an enforced halt.

#### 8.1.3 Funding Cost Correctness (fixed 2026-09-19)
Two defects made every funding number in this repo wrong, in opposite directions.

**Defect 1 -- factor 8 in the aggregation.** The source files quote ONE rate per 8h funding
block and broadcast it to the 8 hours of that block (verified: 8 identical rows, changing only
at 00/08/16 UTC). Every aggregator summed the raw hourly rows with `resample(freq).sum()`,
counting each of the 3 daily settlements 8 times. BTC funding read **58.8%/yr instead of the
true 7.3%/yr** (ratio exactly 8.00 on every asset).

**Defect 2 -- funding was never charged.** `use_funding` was a keyword argument of
`create_portfolio`, not a config key, so the registry path (`STRATEGIES[name](data, params)`)
could never enable it; and the resulting `portfolio._funding_pnl` was consumed by **nothing**.
A config file could therefore set `use_funding: false` (and `config/propr_classic_1step.yaml`
did) while controlling exactly nothing.

Canonical fix: `aggregate_funding_rates` collapses each 8h block to its mean rate (absorbing
the 1-hour labelling jitter seen on ~29% of blocks) and sums the blocks inside the bar;
`funding_adjusted_closes` marks the execution price series down by the carry, so
`Portfolio.from_orders` charges it on the deployed notional and short legs receive it
automatically. Signals stay on the raw closes, so **the trading path is unchanged** (verified:
identical order counts for all 4 strategies with funding on and off).

Measured cost decomposition over the common 3-year panel (gross = no fees, no funding):

| Strategy | Gross | Fee drag | Funding drag | Net | Funding %/yr |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `adaptive_trend_reversion` | +54.6% | -8.83 pt | **-3.87 pt** | +41.9% | 1.29% |
| `daily_multi_factor` | +60.5% | -1.85 pt | **-1.93 pt** | +56.8% | 0.64% |
| `prop_firm_multi_factor` | +5.1% | -0.67 pt | **-0.61 pt** | +3.8% | 0.20% |
| `residual_fip_multi_factor` | +79.2% | -12.45 pt | **-1.12 pt** | +65.6% | 0.37% |

Artifact: `reports/realism_audit.json` (`scripts/research/realism_audit.py`). Regression net:
`tests/test_funding_costs.py` pins the aggregation semantics, the charge path, and a
source-level guard that no registered strategy can silently stop reading `use_funding`.

**Retraction (Rule 2).** Any funding figure, funding-ledger output, or strategy return quoted
before this date is void: funding-ledger numbers were 8x too large, and every strategy return
was gross of financing. Subtract the "Funding drag" column above from returns published before
2026-09-19 before citing them. A -38.6-pt drag figure reported for `prop_firm_multi_factor`
during the audit was wrong twice over (unit basket instead of deployed size, and the 8x factor)
and is retracted in favour of the measured **-0.61 pt**.

### 8.2 Validation Engine Semantics (`vectorflow/validation/`)
Every reported statistic obeys these rules. They exist because each was previously violated
in a way that produced believable but meaningless numbers.

| Engine | Contract |
| :--- | :--- |
| **PBO** (`multiple_testing`) | `is_overfitted` is decided by `DEFAULT_PBO_THRESHOLD = 0.50` (Bailey et al. 2016). The raw `probability_of_backtest_overfitting` and the `pbo_threshold` used are both returned, so a verdict is never a bare boolean. |
| **Friction breakeven** (`execution_sensitivity`) | The breakeven multiplier is interpolated **only** when the sweep grid brackets the zero-CAGR crossing. Otherwise `breakeven_multiplier` is `None` with `breakeven_reached=False`. Never extrapolate a sentinel. `survives_2x_costs` is read directly off the curve at exactly $2.0\times$. |
| **Regime attribution** (`regime_robustness`) | Regime contributions are additive **log-return** shares (`sum(log1p(r))` per regime / total), summing to $1.0$. Compounded sub-period returns are not additive and must never be divided by a compounded total. |
| **Friction shock** (`quant_validator`) | The shock drag is `cost_per_unit * daily_turnover` whenever `annual_turnover` is supplied, so the shock scales with capital actually traded. The flat per-day fee remains available but is labelled `drag_basis="flat_daily_fee"`; it silently encodes ~$1.0$ equity turnover per calendar day. |
| **Barrier verdicts** (`quant_validator`) | A static floor is measured from the **starting balance** (`equity - 1.0`); a trailing floor from the **high-water mark** (`(equity - peak) / peak`). Peak-to-trough Max Drawdown is reported separately as `max_drawdown_after_shock` and is never compared against a static floor. Mirrors `run_prop_barrier_monte_carlo`. |
| **Flash-crash scenario** (`quant_validator`) | The dump is scaled by the **measured signed net exposure entering the shocked bar** (`exposure_series`, `exposure_basis="measured_series"`); a scalar `exposure_scale` is an assumption and is labelled `assumed_scalar`. The shock is **additive** to the bar's realised return, and is **scanned across every bar**: the headline `survived_prop_barrier` is the worst-case placement, with `shock_day_breach_fraction` and the legacy `midpoint_*` scenario reported alongside. A gross-exposure variant (all legs dump together) is the conservative bound. |
| **Latency sweep** (`execution_sensitivity`) | `is_latency_robust` is decided on the **worst** Sharpe over every swept delay within `robustness_horizon_bars` (default $+2$), not on the single $+1$-bar point. The annualised Sharpe standard error (Mertens 2002 / Lo 2002, `sharpe_standard_error`) is returned and the full-grid spread is expressed in SE units: below $2$ SE the verdict is `INCONCLUSIVE_NOISE_DOMINATED` ("no evidence of fragility", not a certified property). `is_monotonic_decay=False` flags lag-dependent timing. If every lag reproduces the identical path the strategy ignores `execution_lag_bars`: `evidence_quality="LAG_PARAMETER_NOT_HONORED"` and the gate **fails closed**. |

### 8.3 Audit Artifacts
End-to-end execution of this stack on a live strategy is reproducible via
`scripts/run_validation_integration_audit.py`, which writes
`reports/validation_integration_audit.json` (CPCV paths, DSR, PBO, signal IC/placebo,
regime decomposition, parameter plateau, latency sweep, friction curve, stress shock).

---

## 9. Dual-Engine Architecture (`vectorflow/sim`, 2026-09-24)

One `RunSpec` (`config/runs/*.yaml`: strategy + params, universe, window, execution, sizing,
deadband, optional `prop`) drives both engines. Neither engine owns trading logic:

| Layer | Single implementation | Contract |
| :--- | :--- | :--- |
| Market panel | `sim/market.py::load_market` | Bars aligned on the universe intersection, quantized to the Nautilus fixed-point grid (bit-identical in both engines), stamped at bar CLOSE. Lots from `config/venues/bybit_linear.yaml` (`scripts/fetch_venue_specs.py`); unknown symbols get a derived step, flagged `spec_source="derived"`. Funding: 8h block mean, settled at block start on the PRE-trade position. |
| Signal | `sim/signals.py::SIGNALS` | `f(frames, params, signal_timeframe) -> unit weights` stamped at decision time; NaN row = hold. Must be prefix-invariant (`tests/test_sim_parity.py`). |
| Decisions | `sim/policy.py::policy_step` (Numba kernel; `ExecutionPolicy` wraps it per bar for Nautilus) | Per execution-bar close: intrabar-worst + close marks -> barrier audit (old day) -> breaker -> daily reset -> target -> execute decision due `execution_delay_bars` later. Fills at that bar's close; costs = (fee + slippage) x notional. |
| Research engine | `sim/simulator.py::run_simulation` | One compiled loop: funding -> `policy_step` -> NETTING `ledger_fill` (avg open px, realised PnL on reduce, fees + funding to balance). No fastmath; explicit left-to-right sums. CPPI arithmetic is `core/cppi.py::cppi_gear_kernel`, shared with the live executors. |
| Challenge evaluation | `sim/challenge.py::evaluate_challenge_starts` | Fresh attempt every N days on the real path, run to pass / fail / data end; rates are frequencies over OVERLAPPING windows, not independent probabilities. Scorecard: `scripts/research/challenge_scorecard.py`. |
| Event engine | `hyperbot/backtest/target_weight_harness.py::run_nautilus` | Same panel as Nautilus bars; costs as taker fee; funding via `FundingSettlementModule.pre_process` (before matching); strategy `target_weight.py` calls the same signal + policy (`precomputed` or `online`). |
| Screen | `sim/simulator.py::run_vectorbt_screen` | vectorbt `from_orders`, fixed gear, no rounding / deadband / breaker / barriers. Ranking only, never a result. |

Parity gate: `python -m hyperbot.validation.parity <spec>` -> `reports/parity_<spec>.json`; PASS requires
equity gap <= 1e-6 x capital on every bar, identical fills, identical prop verdict, zero rejected orders.
Measured on this tree: `ts_trend_4h` gap $1.0e-08 (302/302 fills); `propr_prop_firm_mf` gap $2.7e-07
(764/764 fills, CPPI + breaker + barriers active); online signal recomputation reproduces the precomputed run.
Numba port (2026-09-24) checked against the pure-Python reference on 3 workloads: identical fills and verdicts,
equity gap <= $1.5e-07, commission rounding <= $1e-08, 67-83x faster.

Nautilus fill semantics (verified in `nautilus_trader/backtest/engine.pyx`, v1.228): per data point the
exchange processes the bar, then strategies see it, then commands drain -- a market order submitted in
`on_bar` fills at that bar's close. A latency model does NOT give next-open fills (in-flight orders fill
against whichever instruments' bars were processed first), hence the decision/delay/fill design above.

Known limits: bar-close breaker (cannot react inside an execution bar; the intrabar-worst mark measures
that exposure); no margin model in the research ledger (Nautilus rejections are counted and fail parity);
no stop/limit orders yet; live executors (`bybit_executor`, `propr_executor`) still size through
`compute_propr_cppi_allocations`, not `ExecutionPolicy`.
