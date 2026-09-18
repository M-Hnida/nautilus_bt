# Hyperbot AI Alpha Research and Backtest Harness Plan

Status: working plan  
Last updated: 2026-08-04

## Current exploratory strategy work

- The one-command Nautilus runner now exposes three frozen hourly crypto presets:
  `crypto-serial-1h`, `crypto-periodic-16h`, and `crypto-volume-overreaction`.
- Each uses completed OHLCV bars, causally matured rolling-regression pairs, a next-bar intent,
  strict release-time edge/risk revalidation, exact reduce-only position closure, and native
  Nautilus orders, fills, fees, portfolio state, metrics, and tear sheets.
- The first literature sweep is recorded in
  `research/results/crypto_ohlcv_literature_sweep_v1.md`. It rejected all three families. The
  ETH 16-hour result is an exploratory lead only, not a survivor, because BTC contradicted it and
  ETH produced only one closed round trip plus one open position over 174 days.

## 1. Objective

Build a bounded AI research factory in which AI agents can propose and implement alpha
candidates, while a deterministic Hyperbot/NautilusTrader harness independently validates,
rejects, ranks, and reports them.

The target outcome is not an AI that declares strategies profitable. The target outcome is a
system that produces reproducible evidence and labels surviving candidates as potentially
interesting for further out-of-sample and paper evaluation.

## 2. Non-negotiable boundaries

- NautilusTrader owns market replay, clocks, cache, portfolio, order lifecycle, fills,
  execution simulation, account state, and backtesting.
- Hyperbot runtime ownership remains limited to features, models, cost estimates, strategy-level
  gating, order intent, journaling, attribution, and reports.
- This repository may contain bounded offline data preparation, experiment configuration, and
  orchestration scripts, but they must wrap NautilusTrader and the owned Hyperbot components;
  they must not become a custom trading framework or backtester.
- `AGENTS.md` explicitly permits bounded offline acquisition, validation, manifest, and
  catalog-ingestion utilities. That exception does not permit custom replay, execution,
  portfolio, or backtesting behavior.
- AI agents may write candidate features, signal models, strategy parameters, hypothesis specs,
  and candidate-specific tests.
- AI agents must not replace or weaken the locked evaluator, risk gate, execution layer, hidden
  tests, acceptance rules, sealed holdout, or paper/live promotion rules.
- No order may pass when `expected_edge_bps <= min_edge_bps`.
- No feature may use information unavailable at the decision timestamp.
- No candidate may be accepted on predictive metrics alone.
- Every scheduled decision, including every no-trade, must be journaled.
- All experiments, including failures, must be registered to control selection bias.
- Live promotion remains separate from research and requires an explicit human decision.

## 3. Target research flow

```text
AI proposes HypothesisSpec + candidate code
  -> schema and data-capability validation
  -> locked correctness and causality tests
  -> train/validation exploration within a declared trial budget
  -> freeze candidate artifact
  -> purged Nautilus walk-forward backtests
  -> execution, cost, parameter, and Monte Carlo stress tests
  -> realized-PnL reconciliation and attribution
  -> deterministic acceptance decision and report
  -> one-time sealed holdout evaluation
  -> paper candidate
  -> separately approved live candidate
```

The AI may report or recommend a candidate for human review. Only the locked evaluator may issue a
passing aggregate result, and only a human may transition it to paper candidacy or authorize live
use.

## 4. Candidate contract

Prefer a narrow candidate interface so an agent cannot bypass shared controls.

Candidate-owned components:

- Feature definitions or selection from an approved feature registry.
- A `SignalModel` implementation or configuration.
- Economic rationale and falsifiable hypothesis.
- Expected sign, horizon, universe, and regimes.
- Candidate model parameters and signal-generation parameters from an explicit harness allowlist.
- Candidate-specific unit tests.

Harness-owned components:

- Nautilus strategy wrapper and native order submission.
- Cost and expected-edge calculation.
- Strategy risk gate and position truth.
- Translation from bounded signal/target-position intent into entry/exit lifecycle primitives and
  order-state rules.
- Experiment splits, holdout access, execution scenarios, and acceptance policy.
- Decision/order/fill/position/PnL ledger.
- Reporting and promotion state.

Every candidate must supply a versioned `HypothesisSpec` containing at least. Harness policy IDs
are immutable inputs; a candidate may not override their contents:

```yaml
experiment:
  name: example
  family_id: example-family
  seed: 42
  family_budget_policy_id: locked-policy-id
data:
  snapshot_id: immutable-data-id
  instruments: []
  required_types: []
features:
  schema_id: canonical-schema-id
  decision_clock: closed_bar_or_event
  warmup: null
target:
  horizon: null
  reference_price: null
  availability_lag: null
  purge: null
walk_forward:
  train_days: 30
  validation_days: 7
  test_days: 7
  step_days: 7
strategy:
  signal_parameters: {}
  target_position_policy_id: locked-policy-id
cost_policy_id: locked-policy-id
risk_policy_id: locked-policy-id
backtest_scenario_set_id: locked-policy-id
robustness_policy_id: locked-policy-id
acceptance_policy_id: locked-policy-id
```

The candidate-tunable allowlist may contain feature choices, model hyperparameters, calibrated
signal thresholds, and bounded target-position parameters declared before the trial. It must
exclude `min_edge_bps`, risk limits, cost assumptions, execution/fill assumptions, robustness
tests, acceptance thresholds, trial budgets, holdout access, and promotion rules.

## 5. Historical data plan

### 5.1 Separation of environments

```text
Backtest: immutable historical data -> Nautilus ParquetDataCatalog -> BacktestNode
Live: platform adapter live data -> Nautilus TradingNode
                                      |
                         same event and feature contract
```

Live data does not need to come from the offline downloader. In v0 it must arrive through
NautilusTrader's Hyperliquid adapter, and live and historical events must normalize to the same
instrument identifiers, timestamp semantics, feature schema, and model inputs.

### 5.2 Backtest data tiers

- Tier 0, deterministic fixture: a small checked-in bar catalog for CI and end-to-end tests.
- Tier 1, bar research: Hyperliquid OHLCV, mark/index data, and funding for slower strategies.
- Tier 2, trade/BBO research: trades and quotes for event-driven signals and better fills.
- Tier 3, microstructure research: L2 snapshots/deltas, trades, funding, mark/index data, and
  cross-asset streams.

Bar data may validate bar-level candidates. It must not be presented as validation of
order-book, trade-flow, or queue-sensitive alpha.

### 5.3 Intended sources

- Hyperliquid official historical S3 archive for L2 snapshots, asset contexts, and available
  trade/fill data. Treat the archive as potentially delayed or incomplete and validate gaps.
- Hyperliquid API for historical funding and other available point queries.
- Continuous recording of official/platform streams for future trades, quotes, L2, funding,
  mark/index prices, and benchmark instruments.
- DefeatBeta's version-pinned daily equity/ETF data as optional cross-asset context only. Its
  date-only bars use a conservative next-UTC-midnight availability policy and cannot satisfy
  Hyperliquid venue, intraday, execution, or microstructure data requirements.
- `findatapy` may be consulted as a request-to-DataFrame API reference, but is not a core provider.
  The isolated 0.1.42 check found no Hyperliquid backend, broad unpinned dependencies, silent
  fallback of unsupported ISO date strings to the current time, and no uniform causal-availability
  or immutable provenance contract. Any useful provider idea must terminate at Hyperbot's strict
  artifact/manifest boundary and Nautilus catalog ingestion.
- Optional vendor history when official archive gaps or normalization cost justify it.

### 5.4 Required catalog metadata

Each immutable dataset snapshot must record:

- Source and retrieval request.
- Exchange, market type, instrument, and effective instrument metadata.
- `ts_event` and arrival/initialization timestamps in UTC nanoseconds.
- Data types, requested range, actual range, and coverage by symbol/day.
- Row/event counts, duplicates, gaps, out-of-order events, crossed books, and invalid values.
- Source file and normalized partition checksums.
- Downloader, CCXT, NautilusTrader, and schema versions.
- Git commit, dirty-state marker, and transformation configuration.

### 5.5 NautTrader reuse decision

Source inspected: `C:\Users\got\Documents\code\nauttrader`.

Copy and adapt:

- `scripts/download_crypto_period.py`: explicit UTC range, CCXT pagination, deduplication,
  ordering, and OHLCV CSV output.
- Selected loose-CSV normalization ideas from `scripts/import_forexsb_data.py`.
- The `BarDataWrangler` conversion pattern from `src/data.py`, adapted to write a
  `ParquetDataCatalog` rather than directly populate a low-level engine.

Reuse as design references only:

- `scripts/research_macd_enhancements.py`: next-period execution discipline, split reporting,
  and metric ideas.
- `scripts/sweep_coinquant_assumptions.py`: scenario-matrix construction.
- `scripts/compare_benchmark_strategies.py`: independent simple-replay versus Nautilus
  differential sanity checks.

Do not copy as authoritative backtesting code:

- The pandas replay loops in the research/sweep/benchmark scripts.
- Wall-clock `last N days` download behavior from `crypto_downloader.py`.
- The cwd-coupled and `sys.path`-mutating `download_data.py` wrapper.
- ForexSB and Dukascopy paths for the Hyperliquid scope.
- DefeatBeta as primary crypto, Hyperliquid venue, execution-calibration, intraday, or
  microstructure history. Its pinned daily equity/ETF rows may be adapted only as auxiliary
  cross-asset context with conservative availability timestamps.

Do not symlink code. The source checkout is dirty, several scripts are untracked, paths are
repository-relative, and installed Nautilus versions differ. Copy cleaned functions with a
provenance header and content checksum.

A configured read-only path or symlink to large raw data/catalog storage is acceptable if every
run records content hashes. Existing NautTrader Binance bars may be used as proxy baseline or CI
fixture data, but not as evidence for Hyperliquid microstructure alpha.

Before catalog integration, pin one exact Python/NautilusTrader environment. The inspected
NautTrader environments contain NautilusTrader 1.221.0 and 1.228.0, while Hyperbot has so far
been exercised through 1.222.0 and currently declares an open lower bound.

## 6. Current blockers to an honest backtest

### 6.1 Feature and label integrity

- Offline research features and runtime `FeatureSnapshot` features are different implementations
  with different names.
- Missing model inputs currently default to zero instead of failing closed.
- Multi-instrument batch shifts and rolling operations are not consistently grouped by symbol.
- Labels are created before the split, permitting label horizons to cross split boundaries.
- Train/validation/test splits need horizon-aware purge and embargo.
- Each test window needs feature warmup data with trading disabled during warmup.
- Historical/event data ordering must be validated; causal code alone is insufficient if input
  events arrive out of order.

### 6.2 Model artifact wiring

- Walk-forward code trains a Ridge model but does not inject it into the Nautilus strategy.
- The imported strategy constructs `DummySignalModel()` by default.
- Model, scaler, calibration, thresholds, feature order, schema hash, and training metadata are
  not packaged as one immutable artifact.
- Each backtest window must record and verify the exact artifact hash it loaded.

### 6.3 Strategy lifecycle

- There is no authoritative target-position, exit, reversal, maximum-hold, or final-flatten
  policy.
- Repeated accepted data events can create repeated same-direction orders.
- Cooldowns and working-order suppression are not wired from configuration.
- Partial fills, rejections, cancellations, and expirations are not completely journaled.
- `order_submitted` currently means an intent existed, not that Nautilus confirmed submission.

### 6.4 Risk and time

- Historical timestamps are compared against wall-clock time by the live data-lag kill switch.
- Journal timestamps use wall time rather than the Nautilus simulated/event clock.
- Portfolio and cache state are passed to the gate but ignored.
- Position sizing uses a separate map that fills do not synchronize.
- Fill events do not update strategy PnL, daily loss, or drawdown controls.
- Live-only health checks must be separated from historical strategy-risk checks.

### 6.5 Order units and execution

- Dollar notional is currently passed directly to `instrument.make_qty`; it must be converted to
  base quantity and rounded through instrument precision.
- The current backtest loads bars only and does not populate meaningful depth, funding, or
  trade-flow state.
- The venue configuration lacks explicit fill, latency, fee, queue, partial-fill, leverage,
  slippage, and liquidity-consumption scenarios.
- Hyperbot's estimated costs gate admission but are not reconciled with Nautilus fill/account
  debits.
- Funding must respect side, holding interval, payment/receipt sign, and actual settlement events.

### 6.6 Realized accounting and metrics

- Current PnL attribution defines net PnL from predicted return minus estimated costs.
- The outcome ledger must instead link decision -> order -> fills -> position -> funding ->
  realized/unrealized PnL.
- Commissions, slippage, funding, and position PnL must reconcile with Nautilus account and
  portfolio results within a declared tolerance.
- Window results must be stitched into a non-overlapping OOS equity curve before portfolio
  metrics are calculated.
- Missing metrics must fail closed rather than silently become zero.

### 6.7 Integration coverage

- The existing walk-forward smoke test disables the actual backtest.
- A real checked-in Nautilus fixture must cause an approval, order, fill, exit, account change,
  ledger entry, and report in CI.
- A scheduled no-trade fixture must prove that the decision is journaled with its rejection
  reason.
- Empty or skipped required windows must fail the experiment rather than produce a successful
  empty report.

## 7. Validation and robustness battery

### 7.1 Static and unit checks

- Formatting, lint, typing, import, and configuration validation.
- Feature numerical-domain and missing-value checks.
- Model artifact/schema compatibility checks.
- Deterministic seed and repeat-run checks.
- Risk invariant and order-unit tests.

### 7.2 Causality and leakage tests

- Changing future events cannot change earlier features or decisions.
- Offline materialization and Nautilus replay produce identical ordered feature values.
- No feature timestamp exceeds its decision timestamp after declared availability lag.
- No label interval crosses a fold boundary.
- Symbol boundaries do not contaminate shifts, rolling statistics, or labels.
- Test/holdout data cannot influence feature selection, parameter tuning, or acceptance rules.

### 7.3 Nautilus integration tests

- Load the intended model artifact, not `dummy_v0`.
- Warm features without trading before test start.
- Produce deterministic entry, fill, partial fill, rejection, exit, and final flatten scenarios.
- Verify notional-to-quantity conversion and instrument precision.
- Journal every scheduled decision, including no-trades.
- Reconcile ledger PnL, fees, and funding with Nautilus.

### 7.4 Walk-forward economic tests

- Compare with no-trade, buy/hold where appropriate, and simple rules-only baselines under the
  same costs.
- Require minimum folds, observations, trades, and filled notional.
- Measure net PnL, drawdown, turnover, fill rate, exposure, cost share, and capacity.
- Test stability across folds, symbols, hours, regimes, and expected-edge buckets.
- Reject candidates dominated by one period, symbol, regime, or small set of trades.
- Require higher predicted-edge buckets to improve realized net outcomes.
- Require versioned OOS economic attribution or retrained ablation for every admitted feature or
  declared feature group before paper eligibility.

### 7.5 Monte Carlo and stress tests

Monte Carlo is a suite, not a single shuffled-equity calculation.

- Block-bootstrap days or dependent trade clusters; do not independently shuffle correlated
  trades.
- Run multiple seeded Nautilus fill/queue/slippage scenarios.
- Stress latency, fees, spread, funding, slippage, and available size.
- Perturb strategy parameters around the selected point.
- Resample start dates, subperiods, symbols, and regimes.
- Run shuffled-label or null-signal experiments to estimate false discoveries.
- Track the number of related trials and apply a multiple-testing penalty.

Report at least:

- Median and 5th-percentile net result.
- Confidence interval or bootstrap distribution.
- Probability of positive after-cost PnL.
- Probability of breaching the drawdown limit.
- Worst fold, symbol, regime, and execution scenario.
- Parameter-neighborhood stability.
- Trial-family size and holdout reveal count.

## 8. Experiment registry and artifacts

Target immutable layout:

```text
artifacts/<experiment>/<run_id>/
  hypothesis.yaml
  resolved_config.yaml
  run.json
  data/manifest.json
  windows/000/
    split.json
    model.joblib
    model_manifest.json
    decisions.jsonl
    orders.jsonl
    fills.parquet
    positions.parquet
    equity.parquet
    nautilus_result.json
    metrics.json
  oos/trades.parquet
  oos/equity.parquet
  attribution.json
  robustness.json
  acceptance.json
  report.md
```

`run.json` must include:

- Run, parent, and trial-family IDs.
- Git commit and dirty-state fingerprint.
- Dependency lock and NautilusTrader version.
- Full resolved configuration and hash.
- Data snapshot and feature schema hashes.
- Split boundaries, model hashes, scenario hashes, and random seeds.
- Holdout reveal count.
- Artifact paths/checksums, status, and individual gate decisions.

The minimum registry and trust boundary must exist before iterative research begins, not only
when the AI-facing API is added. It includes an append-only run/failure record, family ID and
budget, frozen candidate and acceptance-policy hashes, separately controlled holdout storage,
family-level reveal counts, and post-reveal derivative rules. Distinguish `validation_passed`,
`holdout_passed`, and `paper_eligible` states.

Target CLI:

```text
hyperbot catalog download --config experiment.yaml
hyperbot catalog ingest --config experiment.yaml
hyperbot catalog validate --config experiment.yaml
hyperbot research run --config experiment.yaml [--resume]
hyperbot research status --run <run_id>
hyperbot research compare --runs <run_id>...
hyperbot research verify --run <run_id>
hyperbot research report --run <run_id>
hyperbot research freeze --run <run_id>
hyperbot research evaluate-holdout --candidate <candidate_id>
hyperbot research request-promotion --candidate <candidate_id> --stage paper
```

## 9. Implementation phases

### Phase 0: Reproducible data foundation

Deliverables:

- Pin the Python/Nautilus/ML/research environment.
- Adapt the explicit-period downloader into Hyperbot-owned code.
- Add raw-data and normalized-catalog manifests.
- Add CSV/event -> Nautilus catalog ingestion.
- Add strict data-quality validation.
- Add a fail-closed data-capability map from each candidate's required event types, timestamp
  semantics, warmup, and funding needs to actual catalog coverage.
- Add a small deterministic catalog fixture.
- Add the minimal append-only run/failure manifest and immutable experiment-family identifier.

Acceptance:

- Repeated ingestion of identical input produces identical partitions and hashes.
- Gaps, duplicates, invalid timestamps, invalid OHLC/books, and incomplete final bars are
  reported or rejected according to policy.
- The versioned harness policy gives an explicit pass/fail disposition for every supported data
  defect; candidates with missing required capabilities are rejected before training.
- A fixture catalog can be queried by `BacktestNode` in CI.

### Phase 1: Canonical research contract

Deliverables:

- One validated research configuration model.
- One versioned ordered feature schema shared by dataset construction and strategy inference.
- Point-in-time feature materialization and parity tests.
- Symbol-aware purged/embargoed walk-forward splits.
- Immutable model artifact format.
- A precise prediction/edge contract defining gross versus net output, bps units, horizon,
  calibration, price reference, and included cost components.
- A versioned harness-owned `EvaluationPolicy` containing exact reconciliation tolerances,
  minimum folds/trades/notional, bootstrap count and confidence level, scenario matrix,
  multiple-testing method, family budget, acceptance thresholds, and holdout reveal policy.
- Freeze records and separately controlled, read-only holdout access before any family starts.

Acceptance:

- Future perturbation, feature parity, and split-leakage tests pass.
- Missing or reordered features fail closed.
- Model schema, calibration, horizon, price reference, and cost-contract incompatibilities fail
  before any order can be submitted.
- The evaluation policy cannot change after the experiment family begins.

### Phase 2: One honest Nautilus backtest

Deliverables:

- Model artifact loading through `NautilusMicroMomentumConfig`.
- Full cost/risk/order configuration loading.
- Simulated clock usage.
- Correct notional conversion.
- Entry, exit, reversal, max-hold, cooldown, working-order, and final-flatten behavior.
- Unique per-run journals.

Acceptance:

- A real `BacktestNode` fixture loads the trained model hash and produces a complete closed trade.
- The same fixture schedule includes and journals explicit no-trade decisions.
- Edge below, exactly equal to, and above `min_edge_bps` are tested; below/equal, NaN, and invalid
  inputs produce zero orders.
- The number of scheduled decisions reconciles exactly to one decision record per schedule,
  including every no-trade.
- Ledger and Nautilus account results reconcile.
- No required window may silently skip or emit missing metrics as zero.

### Phase 3: Walk-forward realized economics

Deliverables:

- Train -> validate/select -> freeze -> untouched test flow per window.
- Stable Nautilus results adapter.
- Stitched OOS trade/equity ledger.
- Realized feature, regime, symbol, time, and edge attribution.
- Baseline and cost-sensitivity reports based on actual fills.

Acceptance:

- Every window records the artifact it trained and loaded.
- OOS results cannot affect model selection.
- Attribution totals reconcile with stitched OOS PnL.
- Every admitted feature or declared feature group passes the versioned OOS economic-attribution
  or retrained-ablation policy before the candidate can become paper-eligible.

### Phase 4: Robustness and Monte Carlo

Deliverables:

- Seeded Nautilus execution-scenario generator.
- Block-bootstrap engine over realized OOS outcomes.
- Cost/latency/funding/size and parameter-neighborhood stress tests.
- Null/permutation and trial-count controls.
- Structured robustness report.

Acceptance:

- Runs are reproducible from the manifest.
- Reports contain distributions and downside probabilities, not only point estimates.

### Phase 5: AI experiment factory

Deliverables:

- AI-facing use of the already-established `HypothesisSpec`, family budget, registry, and
  promotion-state models.
- Resumable orchestration and content-addressed caching.
- Agent API for submit, inspect validation, freeze, compare, evaluate holdout once, and request
  promotion.
- Locked evaluator and hidden/adversarial test separation.
- Read-only evaluator deployment, separately credentialed sealed storage, append-only audit
  records, family-level reveal limits, freeze hashes, and post-reveal derivative enforcement.

Acceptance:

- An agent cannot mutate evaluator rules, view sealed data during exploration, or promote itself.
- Failed and successful trials are retained under their family ID.
- Adversarial tests prove that candidate cloning cannot reset family budgets or reveal counts.

### Phase 6: Paper boundary

Deliverables:

- Load the exact registered artifact in paper mode.
- Verify feature, data-capability, and configuration hashes at startup.
- Preserve the existing minimum seven-day and 500-decision paper gate.
- Compare expected versus actual fills/costs and feed discrepancies back into research scenarios.

Acceptance:

- Paper startup verifies the exact registered model, feature schema, policy, and configuration
  hashes.
- The minimum duration and decision-count gate passes with complete decision/order/fill records.
- Expected-versus-actual cost and fill discrepancies are reported under the originating
  experiment ID.
- Paper eligibility never implies automatic live authorization.

Live configuration and authorization remain a separate workstream.

## 10. Strategy-authoring skill and checklist

Implemented repository-local skill: `skills/write-hyperbot-alpha`.

The skill now triggers whenever an AI proposes, implements, tunes, evaluates, or interprets an
alpha candidate. It requires a frozen falsifiable mechanism and novelty claim, exact causal data
requirements, bounded tunables, simple baselines, capacity assumptions, automatic rejection
conditions, registered trial-family usage, purged Nautilus walk-forward evidence, robustness
scenarios, realized economic attribution, and conservative reporting.

The packaged references are:

- `skills/write-hyperbot-alpha/references/hypothesis-template.yaml`
- `skills/write-hyperbot-alpha/references/rejection-checklist.md`

`AGENTS.md` requires strategy-writing agents to read and follow the skill. Candidate output remains
limited to approved features, models, parameters, and intent logic; an agent cannot alter the
wrapper, execution, order lifecycle, costs, risk policy, evaluator, holdout, or promotion rules.
The scaffold has passed the Codex skill validator. It has not yet been forward-tested on a diverse
set of unseen strategy prompts, so compliance quality is not yet proven.

Content areas reserved for user additions remain:

- Definition of "interesting" and "novel" for this project.
- Preferred alpha families and forbidden idea classes.
- Required economic/mechanistic reasoning.
- Minimum simplicity and interpretability standards.
- Capacity, turnover, liquidity, and holding-period preferences.
- Required baselines, ablations, falsification tests, and robustness thresholds.
- Anti-overfitting and multiple-testing rules.
- Minimum reporting format and ranking rules.
- Concrete examples of acceptable and unacceptable strategy proposals.

Future additions must become versioned locked checks. The next skill-specific task is independent
forward testing on unseen prompts, followed by revisions driven by the user's criteria and examples.

## 11. Immediate next slice

Do not begin with large-scale AI candidate generation. First prove one closed loop:

1. Pin the execution environment.
2. Adapt the explicit-period OHLCV downloader with provenance and manifests.
3. Ingest one deterministic dataset into a Nautilus catalog.
4. Add a small checked-in integration fixture.
5. Unify one bar-level feature schema and train one Ridge candidate.
6. Inject that exact artifact into `BacktestNode`.
7. Open and close one position with correct units and simulated time.
8. Reconcile realized PnL and produce one structured report.
9. Add initial execution scenarios and block-bootstrap output.

After this slice passes, the harness is credible enough to expose to AI strategy authors.

### Current implementation checkpoint (2026-07-13)

- Implemented: one source-neutral raw-bar schema with separate period and causal-availability
  timestamps, content-addressed artifacts, source snapshots, locked validation policies, and data
  capability labels.
- Implemented: explicit-period CCXT OHLCV acquisition, initially targeting public Hyperliquid
  bars, with provider-bounded pagination, closed-bar enforcement, and network-free tests.
- Implemented: revision- and checksum-pinned DefeatBeta daily equity/ETF acquisition for
  auxiliary cross-asset context only.
- Implemented: runtime-versioned, content-addressed conversion of a verified daily equity artifact
  into a Nautilus `ParquetDataCatalog`, with `available_at` used for both replay timestamps.
- Implemented: a causal online daily SMA plumbing baseline with strict expected-edge gating,
  whole-share sizing, full decision/no-trade journaling, and an empirically tested one-bar-delayed
  order intent so fills occur strictly after their originating decisions.
- Implemented: an actual `BacktestNode` QQQ/XNAS smoke and fail-closed JSON/Markdown report. The
  pinned NautilusTrader 1.228.0 run processed 1,761 bars, journaled 1,761 decisions, reconciled 3
  orders/fills, and passed all causal links. It remains explicitly `plumbing_only` and not alpha
  evidence because the DefeatBeta/Yahoo source is auxiliary, non-point-in-time, and has
  undocumented adjustment status.
- Implemented: one intentionally narrow `07_hyperliquid_bar_smoke.py` command which either
  downloads public CCXT bars or reuses an exact artifact, derives the instrument from its bound
  market snapshot, ingests it, and runs one native margin-account `BacktestNode`. The checked
  BTC/USDC perpetual run processed 2,184 hourly bars, journaled every decision, reconciled 48
  next-bar orders/fills, and finished flat. This closes the basic source-to-report plumbing loop,
  not the candidate-evaluation loop; its report is `plumbing_only` and `alpha_evidence=false`.
- Verified again: the isolated `findatapy` Yahoo request worked only with explicit `datetime`
  values, while ISO date strings silently selected the current time. Keep it out of the trusted
  acquisition path unless a bounded adapter corrects and tests those semantics.
- Implemented: one pure aggregate `EvaluationResult` over a human-locked manifest. It requires the
  exact fold x scenario matrix and baseline parameter neighbors, compounds stitched OOS returns,
  runs versioned deterministic block-bootstrap and a conservative family-wise Holm correction,
  reconciles realized attribution, requires positive retrained OOS feature-group ablations, checks
  locked comparators and coverage, and distinguishes sealed, failed, and passed holdouts.
  Its append-only registry path re-parses and recomputes results, verifies exact native experiment
  and local content-artifact links, forbids individual-run nomination, and keeps the actual
  paper-candidate transition human-only.
- Implemented: the native fold-results adapter reconstructs locked test membership and derives run
  evidence from the decision journal plus official Nautilus report. The registry re-derives those
  runs, comparator results, and realized retrained-ablation attribution during registration and
  integrity checks. The concrete one-use holdout-ledger verifier now binds a signed receipt to the
  exact sealed envelope and holdout run plan. Remaining executor work is operational: prove an
  official pre-fold-end flatten and capture the still-missing order lifecycle/account components;
  no included strategy yet supplies a complete admissible evaluation matrix.

## 12. Multi-broker consolidation and operator architecture

### 12.1 Repository decision

Consolidate Hyperbot and the local `C:\Users\got\Documents\code\nauttrader` project at the
workspace level, not through a literal Git merge or directory copy.

Reasons:

- Hyperbot is the canonical, tested alpha package with explicit ownership boundaries.
- NautTrader is currently an application-style prototype with a generic `src.*` namespace, no
  `pyproject.toml`, multiple local Nautilus environments, a dirty worktree, and unrelated Git
  history requiring `--allow-unrelated-histories` even against its own remote main branch.
- NautTrader's `run.py` is a low-level, single-simulation-venue `BacktestEngine` runner. Its CSV
  loaders, downloaders, optimizer, and ad-hoc research replays duplicate or weaken the locked
  Hyperbot/Nautilus research path.
- Combining the trees before freezing their current state would conflate user work, generated
  reports, historical data, and incompatible dependency assumptions.

Target workspace:

```text
trading-stack/
  pyproject.toml                 # one exact Python/Nautilus dependency lock
  packages/
    hyperbot/                    # features, models, costs, gates, journals, attribution
    legacy_strategies/           # optional migrated benchmark strategies only
  apps/
    runtime/                     # thin BacktestNode/TradingNode composition
    research/                    # experiment orchestration
    operator/                    # later control plane, API, dashboard, supervision
  configs/
    deployment.example.toml      # terse intent compiled to official adapter configs
    evaluator/                   # locked research/evaluation policies
  tests/
    contracts/
    integration/
```

The first migration may keep Hyperbot in its current path and install it as an editable package
from a thin Nautilus runtime application. Structural moves happen only after both worktrees are
independently snapshotted or committed.

### 12.2 Multi-broker boundary

NautilusTrader remains the broker abstraction and execution system. Hyperbot must not add a
custom `Broker`, order router, execution client, portfolio, cache, or reconciliation layer.

The runtime may own only typed composition:

- Direct construction of official Nautilus data-client and execution-client configs.
- Construction of `TradingNodeConfig.data_clients` and `exec_clients` for one or more venues.
- Registration by official config type to the corresponding official Nautilus factory.
- Instrument, environment, account-reference, and adapter-capability validation.
- Process lifecycle, immutable run specifications, heartbeat/lease state, restart policy, and
  graceful shutdown.

Nautilus natively routes execution by instrument venue and supports multiple client configs in one
`TradingNode`. Because multiple `TradingNode` instances in one process are unsupported, independent
accounts, users, or failure domains run as separate worker processes. Strategies, features, risk
gates, and journals must remain independent of the selected adapter.

Secrets are represented by credential references only. Workers resolve them from environment or a
secret store; raw credentials never appear in deployment TOML, process arguments, logs, journals,
manifests, or dashboard responses.

Adapter requirements are checked directly against official config types and the declared candidate
data/order requirements. A candidate requiring unsupported capabilities is rejected before node
construction; Hyperbot does not add a parallel broker/profile abstraction.

### 12.3 Auxobots reference decision

Reference reviewed: `aulekator/auxobots` at commit
`758c3fe319f1922dd5b8b5ddc26a8974f3d2d376`.

Use only these architectural ideas:

- A control plane records desired bot/deployment state.
- A supervisor reconciles desired state to isolated worker processes.
- Operators can start, stop, and observe runs through a dashboard.
- Indexed health events and logs are projected outside the trading process.

Do not copy its code. The repository currently has no license file, and its apparent exchange
selector is not a working multi-broker layer: live node construction, factories, instrument IDs,
strategy account lookup, and direct dashboard API calls are Binance-specific. It also mixes Django,
credentials, supervision, node construction, strategy configuration, and direct exchange reads.

Any future operator UI must consume Nautilus event/cache projections plus Hyperbot journals. It must
not create a second direct broker client for orders, positions, balances, or market data.

### 12.4 NautTrader migration disposition

Preserve as external reference until its dirty state and provenance are frozen:

- Strategy YAMLs, research reports, and historical source files.
- Git history and current uncommitted work.

Selectively migrate and rewrite:

- Benchmark strategies, only as benchmark/test candidates under edge gating, full-decision
  journaling, shared costs, and economic attribution.
- Fee examples as regression cases against one authoritative Hyperbot/Nautilus cost mapping.
- Config discovery if an interactive research CLI still needs it.
- Selected metrics as report test oracles.
- A future Dukascopy downloader behind the same validation/manifest contract as CCXT and
  DefeatBeta.

Do not migrate:

- `run.py`, `src/data.py`, the existing CCXT/DefeatBeta downloaders, or the generic `src` scaffold.
- Low-level `BacktestEngine` orchestration, vectorized replay scripts, or the existing optimizer.
- Duplicate risk, fee, tearsheet, or reporting truth.
- Virtual environments, generated reports, scrape caches, or temporary files.

### 12.5 Implementation order and acceptance

1. Snapshot both worktrees independently and create a file-level migration inventory with hashes.
2. Test Hyperbot against the Python 3.13/NautilusTrader 1.228.0 environment, then pin one exact
   compatible toolchain for the workspace.
3. Finish artifact-to-`ParquetDataCatalog` ingestion and one honest `BacktestNode` fixture.
4. Compile strict versioned deployment TOML directly into official Hyperliquid and Binance
   config/factory classes; do not connect during validation and do not add profile/router types.
5. Add a dry-run command which validates instrument IDs, artifact/capability requirements, public
   account references, and the exact redacted native config.
6. Prove one unchanged Hyperbot strategy import can be composed for both `BacktestNode` and
   `TradingNode`.
7. Validate Hyperliquid testnet/paper first, then add Binance testnet as the second venue proving
   adapter independence.
8. Add the operator/control-plane application only after run manifests, journals, health events,
   and graceful worker lifecycle are stable.

Required tests:

- Each official adapter config selects the expected official Nautilus factory type.
- A two-venue node configuration validates, while unknown venues/environments fail closed.
- Missing credentials, unsupported data/order capabilities, and venue/instrument mismatches fail
  before connection.
- A Hyperliquid-scoped candidate cannot silently execute on Binance.
- Secrets never serialize or reach logs/process arguments.
- A static guard rejects CCXT order methods and custom execution-client implementations.
- The deployment supervisor enforces one active `TradingNode` lease per worker process and binds a
  redacted account/failure-domain fingerprint.
- Backtest, paper, and live resolve the same strategy import and artifact hash.

Workspace construction does not authorize live trading. Live multi-broker execution remains
blocked until model-artifact loading, notional-to-base-quantity conversion, lifecycle behavior,
reconciliation, and paper gates pass the earlier phases of this plan.
