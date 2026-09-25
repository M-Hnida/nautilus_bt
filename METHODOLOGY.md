# Methodology: Engineering Contracts & Measured Evidence

What this file is: the contracts the code honours (§8, §9) and the evidence measured with it
(§10). What it is not: the research process -- that lives in the skill
`.claude/skills/quant-strategy-research/SKILL.md`. The invariants (zero fabrication, failures
reported as failures, causal execution, precise statistical labels, validation before
production) are `AGENTS.md`; firm rules are `AGENTS.md` Rule 6.

Sections 3-7 were retired on 2026-09-24: they restated the invariants, described a sizing and
ablation workflow now implemented in `vectorflow/sim`, and quoted numbers from engines that no
longer exist. Their durable lessons are kept below without the unreproducible figures.

---

## 1. Where Things Live

| Concern | Location |
| :--- | :--- |
| Research process, idea catalog, pitfalls | `.claude/skills/quant-strategy-research/SKILL.md` |
| Exact engine (signals, policy, simulator, research protocol) | `vectorflow/sim/` (§9) |
| NautilusTrader verification and live strategy | `hyperbot/strategies/target_weight.py`, `hyperbot/backtest/target_weight_harness.py` |
| Research trials (every evaluation) | `reports/research_ledger.jsonl` |
| Run specs (experimental) / venue lot specs | `config/runs/`, `config/venues/` |
| Production strategy configs (Rule 7 applies) | `config/*.yaml` |
| Live execution backlog | `TODO.MD` |

## 2. Historical Lessons (engines before 2026-09-24)

Qualitative lessons only; the figures behind them are not reproducible with the current code
(pre-funding-fix, vectorbt close fills, no intraday barriers) and must be re-measured before use.

- **Daily bars cannot control a daily loss limit on their own.** A single crypto day can move
  several times a 3% limit; every daily-bar design needed exposure caps, regime gating or an
  intraday breaker. Confirmed on the current engine: one intraday cascade (2025-10-10) causes most
  challenge failures (§10).
- **Hurst-exponent regime switching** (R/S, 50-bar window) reacted too slowly to be useful as a gate.
- **RMT eigenvalue cleaning** at T=60, N=10 left a single signal eigenvalue and destroyed
  diversification; usable at most as covariance shrinkage, not for weights.
- **Lead-lag spillover** looked promising at a 2h lag and negative at 4h -- untested on the
  current engine, and a lag that flips sign between neighbours is a stability warning.
- **Rebalance churn**: target-percent books drift every bar; a deadband is mandatory. Now the
  execution policy's `deadband` (§9).
- **Naive session breakouts** on hourly gold / Nasdaq lost money with a >10% drawdown.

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
| Annualised Sharpe / Sortino / peak-to-trough MaxDD | `vectorflow/utils/stats.py` (explicit `ddof`) | `vectorflow/validation/*` (research reporting uses vectorbt's returns accessor, AGENTS.md Rule 9) |
| Perpetual funding: rate aggregation + charge on the deployed notional | `vectorflow/validation/funding_ledger.py` (`aggregate_funding_rates`, `funding_adjusted_closes`) | all 4 registered strategies (through the execution price series), plus `compute_funding_pnl` callers (`quant_validator`, `q_score`) |
| OHLCV+funding panel extraction (resample, align, aggregate) | `vectorflow/core/data_loader.py::resample_panels` | all 4 registered strategies, through thin adapters (`extract_resampled_series`, `extract_aligned_panels`). The four per-strategy copies were where the funding factor-8 lived (§8.1.3). |
| Block sign-flip null (Politis-White block length) | `vectorflow/validation/quant_validator.py::block_sign_flip_null` | `run_bootstrap_monte_carlo` (the validation battery, both engines) |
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
| `adaptive_trend_reversion` (retired 2026-09-24) | +0.2% | 0.06 | Exact engine, CPPI m=5/cap 0.40, 2024-03-07 -> 2026-09-07 (`reports/challenge_scorecard.json`); the only strategy breaching the max-loss floor in rolling challenges |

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

### 8.3 Validation Battery (one entry point)
`vectorflow/validation/battery.py::run_battery` wires every Rule-7 test for ANY daily-return
series (vectorbt exploration, exact engine, Nautilus): vectorbt metrics, chronological OOS split
(stability >= 0.6), stationary block bootstrap (drawdown VaR95/99), prop-barrier Monte Carlo,
flash-crash and 2x-cost stress on measured exposure/turnover, deflated Sharpe over the ledger's
trial count, CPCV, regime split, and walk-forward selection over `--grid` candidates (efficiency
>= 0.5). CLI: `python -m vectorflow.validation <run_spec>` (exact engine) and
`python -m hyperbot.validation.verification <run_spec>` (NautilusTrader, same options; the two
produce identical statistics -- `tests/test_validation_cli.py`). Reading the holdout needs
`--open-holdout` and is recorded in the ledger. Outputs: `reports/validation/<spec>_<window>.json`
and `plots/<spec>_<window>_validation.html`.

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
| Challenge evaluation | `sim/research.py::evaluate_challenge_starts` | Fresh attempt every N days on the real path, run to pass / fail / data end; rates are frequencies over OVERLAPPING windows, not independent probabilities. Scorecard: `scripts/research/challenge_scorecard.py`. |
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

---

## 10. Research Log (current engine, research window 2024-03-07 -> 2025-11-30)

Protocol: `vectorflow/sim/research.py` (windows, rule sets, ledger, `evaluate_candidate`,
`ablate`); holdout from 2025-12-01 untouched. Challenges: new attempt every 14 days, breaches
judged on the pessimistic intrabar mark unless stated. 28 ledger trials as of 2026-09-24
(`scripts/research/research_round1.py`). Pass / fail rates below are Funding Pips phase 1;
the ledger holds all three rule sets.

| Candidate | Sharpe (SE) | Max DD | Pass / fail | Verdict |
| :--- | ---: | ---: | :---: | :--- |
| `prop_firm_multi_factor`, committed Propr config | 0.99 | 6.7% | 54% / 37% | Baseline |
| same, CPPI m=10 cap=0.8 | 0.93 (0.65) | 12.9% | 76% / 15% | Edge not distinguishable from 0; all four gates NEUTRAL in ablation |
| `residual_fip_multi_factor`, committed config | 0.84 | 7.9% | 41% / 50% | Baseline |
| `daily_multi_factor`, committed config | 1.06 | 3.4% | 39% / 0% (61% undecided) | Too slow |
| `ts_momentum_vol` (long; long/short) | <= 0.26; -0.51 | 12-17% | -- | FAILED (rejected) |
| `funding_carry`, 10 majors | -0.30 | 25.0% | -- | FAILED (rejected) |
| `funding_carry`, 26 perps, cap 0.3 | 1.97 | 3.3% | 87% / 2% (close mark: 87% / 0%) | Lead edge; median 189 days to pass |
| `funding_carry` neighbours (k 3/8, window 3/14) | 0.89-1.92 | 5.7-8.2% | 30-61% / 30-61% | Edge persists; default sits near the top |
| `blend` prop + carry (B) | 2.28 (0.61) | 4.4% | 74% / 17% | Both sleeves ESSENTIAL (carry +2.1 SE); failures only on 2025-10-10 under the pessimistic mark |

### Funding carry on a survivorship-free universe (2026-09-25)

Data: `scripts/download_binance_archive.py` -- every Binance USDT-M perp ever in the top 60 by 30d
quote volume since 2020 (490, 22 delisted); point-in-time eligibility (top 30 by trailing 30d quote
volume); archive holes are listed-but-not-quoted (no fills). Venue costs: Propr 7.5 bp + 1 bp.

- **Study 1** (`carry_study.py`, criteria committed before runs, frozen model, unseen
  2020-07 -> 2024-03, gross 0.5): Sharpe 1.33 (SE 0.52), annual +23.7%, max DD 20.3%, Calmar 1.16,
  2022 -5.1%. **FAILED** A2 (a losing year) and A4 (Calmar < 1.5); holdout not opened. The
  survivorship-free universe beat the fixed 26 perps (Sharpe 0.78), so survivorship was not
  flattering the result. Runs 5-11 were not completed (session restart); the verdict was already set.
- **Attribution** (`carry_attribution.py`): the drawdown comes from the long leg -- low/negative
  funding coins that kept falling (LUNA, SAND, CRV, DOT, GMT, 2021-22); beta to BTC ~0.
- **Study 2** (`carry_study2.py`, development window 2020-07 -> 2025-11, in-sample, Propr sizing
  CPPI m=5 cap 0.3): falling-knife long filter (close > 20-day mean) is the fix -- Sharpe 1.09 ->
  1.29, Calmar 0.99 -> 1.34, 2022 -2.6% -> +12.6%, every year positive. Carver z-score weights
  alone are HARMFUL here (Sharpe 0.53, worst day -16.5%: the top/bottom-k cut was acting as a risk
  limit). Ablation of all three: knife ESSENTIAL, vol target ESSENTIAL (+1.1 SE), z-score NEUTRAL ->
  dropped. Surviving model (knife + vol target, rank weights): Sharpe 1.52, max DD 14.2%, Calmar
  1.21, Propr pass 58% / fail 38% -- **FAILS** the Propr bar (>= 70% / <= 10%): failures fall on
  8-15 distinct days, i.e. its ordinary daily risk does not fit 3% daily / 6% static limits.

### Short-horizon market-neutral sleeves (2026-09-25, tier-1 vectorbt exploration)

`scripts/research/explore_short_horizon.py`: plain vectorbt, fills one bar after the decision,
7.5 + 1 bp per side, funding via adjusted prices, point-in-time top-30 universe; search 2020-07 ->
2023-12, check 2024-01 -> 2025-11. **Both FAILED in every cell of both splits**: funding_timing
(pre-settlement pressure, 15 cells) best Sharpe -1.4 / -7.9; residual_reversal (BTC-residual 4h
reversal, 9 cells) best -4.9 / -3.1; fees exceed starting equity. A full book turned over several
times a day cannot pay ~17 bp per round trip; the only consistent pattern is "slower is less bad".
Short horizons need maker execution (lower fees, a fill model) or a much larger edge per trade.
The round-3 exact-engine runs of these ideas were invalid (engine bug fixed in 6ccc778).

Ledger: 40 trials (tier-1 grids are not ledger entries; their grid sizes are printed per run).
Open before any candidate is accepted: the holdout (from 2025-12-01, unopened) and the §5 battery
of the skill. Nothing here is approved for production (AGENTS.md Rule 7).
