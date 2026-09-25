---
name: quant-strategy-research
description: How to research, build and validate systematic trading strategies in this repo so they are accurate and not overfit - hypothesis first, causal signals, the exact dual-engine simulator, systematic ablation, a locked holdout, a trial ledger, then the validation battery and Nautilus parity. Use whenever designing, testing, tuning, comparing or deploying a strategy (prop-firm or not).
---

# Quantitative Strategy Research

Goal: strategies whose edge is **real** (survives data it was not fitted on), **measured
accurately** (the backtest is what a live account would have experienced) and **as simple as the
evidence allows**. Prop-firm challenges are one objective among others; the process is the same.

The invariants in `AGENTS.md` (zero fabrication, failures reported as failures, causal
execution, precise statistical labels) apply to everything below.

## 1. Principles

1. **Economic hypothesis first.** "X predicts Y because Z" (risk premium, behavioural bias,
   structural flow). If the only rationale is a chart pattern or an indicator crossover, stop.
2. **Pre-register success criteria** before running anything: the metric, the threshold, the
   window. Criteria written after seeing results are rationalisation.
3. **Every evaluation is a trial.** Parameter tweaks, ablations and "quick checks" all count.
   The more trials behind a result, the more its Sharpe must be deflated.
4. **Simplicity wins ties.** A feature stays only if it beats noise (see §4). Fewer parameters,
   fewer ways to fit noise.
5. **Measure the real objective.** Sharpe is a means. For a prop challenge the objective is
   P(pass before breach) and time to pass; for a funded/own account it is net return per unit of
   drawdown after all costs.
6. **The holdout is opened once**, for the final candidate. Looking twice turns it into
   in-sample data.

## 2. Workflow: explore fast, validate once

**Tier 1 - exploration (minutes per idea, no registry, no ledger, no Nautilus).** One plain
vectorbt file per idea: load panels (`vectorflow.sim.load_market`), write or call the signal,
run `vbt.Portfolio.from_orders` / `from_signals` over parameter grids. Template:
`scripts/research/explore_short_horizon.py`. Rules:
- fills one bar after the decision (`.shift(1)` or next open); fees + slippage on every order;
  funding via `funding_adjusted_closes` when positions cross settlements;
- search on an early split only and read a later split side by side (`range_split` or explicit
  windows); the holdout (`HOLDOUT_START`) is never touched here;
- judge plateaus (a region good across neighbours), never the best cell; print the grid size;
- report stats from vectorbt itself (`pf.stats()`, `returns.vbt.returns(...).stats()`);
- validate a promising cell in place: `from vectorflow.validation import run_battery` then
  `run_battery(daily_returns, label=..., rules=..., n_trials=<grid size + ledger>)`; trade-path
  randomization plugs in with `vectorflow.validation.path_randomization.run_path_randomization_mc(pf)`.

**Tier 2 - validation (only for ideas that survive tier 1).**

| Step | What | How |
|---|---|---|
| 1 | Hypothesis + pre-registered criteria, committed before runs | Research script docstring |
| 2 | Signal | A function in `vectorflow/sim/signals.py`: `f(frames, params, signal_tf) -> unit weights` stamped at decision time (signal-bar close); NaN row = hold. Register in `SIGNALS`. Sleeves combine with `blend`. |
| 3 | Causality | `pytest tests/test_sim_parity.py` - prefix invariance catches any lookahead automatically |
| 4 | Exact evaluation | `vectorflow.sim.research.evaluate_candidate(label, hypothesis, spec)` - prop rules, lots, funding, rolling challenges, appended to `reports/research_ledger.jsonl` |
| 5 | Ablation (mandatory) | `vectorflow.sim.research.ablate(label, spec, variants)` - see §4 |
| 6 | Stability | Neighbouring parameter values; report the spread, not the best |
| 7 | Holdout, once | Final candidate only, on data from `HOLDOUT_START` |
| 8 | Validation battery | `python -m vectorflow.validation <run_spec> --grid key=v1,v2` (exact engine) and `python -m hyperbot.validation.verification <run_spec>` (Nautilus) -- §5 |
| 9 | Engine parity | `python -m hyperbot.validation.parity <run_spec>` must PASS |
| 10 | Paper, then small live | Reconcile live equity against the backtest (`hyperbot/validation/reconciliation.py`) |

Examples: `scripts/research/carry_study.py` (pre-registered), `scripts/research/carry_study2.py`.

## 3. Data, windows and sample size

- **Engine.** Research numbers come from the exact simulator (`vectorflow.sim`): quantized
  bars stamped at close, decision at signal-bar close, fill one execution bar later, fees +
  slippage on notional, funding settled on the pre-trade position, real lot steps
  (`config/venues/`). It reconciles with NautilusTrader to < $1e-6 per bar (`METHODOLOGY.md` §9).
- **Windows.** `vectorflow/sim/research.py` fixes `RESEARCH_START`, `RESEARCH_END` and
  `HOLDOUT_START`. Research never reads past `RESEARCH_END`. Holdout >= 30% of tradable history.
- **Sample size is the binding constraint.** Report the Sharpe standard error
  (`sharpe_standard_error`, Mertens 2002; carried as `full_period.sharpe_se`). Measured example:
  `prop_firm_multi_factor` over the 20-month research window has Sharpe 0.93 with SE 0.65 - not
  distinguishable from zero. Prefer more history over more
  tuning; prefer many assets / many independent bets over one long single-asset test.
- **Walk-forward** must fit the data: e.g. 12-month train / 3-month test, anchored or rolling.
  Report every fold; walk-forward efficiency = OOS / IS performance.
- **Rolling-start challenges overlap.** Attempts days apart share market events, so rates are
  frequencies, not independent probabilities. Always read `distinct_fail_days` next to the fail
  rate: 40 failures caused by one crash day is one event.

## 4. Systematic ablation

Every feature (gate, filter, overlay, sleeve) must earn its place, on the research window:

- Remove one feature at a time (`ablate`). Each variant is a ledger trial.
- **ESSENTIAL**: removing it costs > 1 SE of Sharpe, or raises the challenge fail rate > 10pp.
- **HARMFUL**: removing it gains > 1 SE of Sharpe without raising the fail rate - remove it.
- **NEUTRAL**: inside the noise - remove it unless it has a risk rationale you can state
  (simpler model wins ties).
- Drop-one misses interactions: for the two or three most important features, also test pairs.
- Ablation is model selection. Confirm the final, pruned model on the holdout; do not re-ablate
  on the holdout.

## 5. Validation battery (final candidate)

1. **Holdout**: SR_holdout / SR_research >= 0.6; drawdown inside the barrier.
2. **Deflated Sharpe** with the ledger trial count (`vectorflow/validation/multiple_testing.py`);
   PBO where several configurations were compared.
3. **Stationary block bootstrap** (Politis & Romano 1994; block length Politis & White 2004),
   1,000+ paths: drawdown VaR99 and barrier outcome rates with their Monte-Carlo error. Never IID.
   Note: resampling daily returns ignores path-dependent sizing (CPPI, breaker) - the
   rolling-start challenge on real paths is the primary prop measure.
4. **Walk-forward** folds (§3).
5. **Costs x2** (fees and slippage): must stay profitable.
6. **Stress**: worst historical crash days in the sample, plus a -15% single-bar shock on the
   measured exposure (`vectorflow/validation/quant_validator.py`).
7. **Barrier marking bracket** for prop verdicts: judge breaches with `intrabar_worst`
   (pessimistic) and `close` (optimistic). A candidate that only passes on `close` needs
   finer-resolution evidence for its failure hours before it is trusted.

A result is **accepted** only if every item passes; otherwise report it as FAILED with the
numbers (AGENTS.md Rule 2) and keep it out of production configs (Rule 7).

## 6. Objective metrics

- General: net Sharpe (with SE), Sortino, max drawdown, Calmar, worst day (close and
  intrabar), turnover, fee and funding drag, deflated Sharpe.
- Prop: from `evaluate_candidate` - pass / fail / undecided rates, median and p75 days to pass,
  fail reasons, distinct fail days. Rule sets live in `research.RULE_SETS` (firm rules:
  `AGENTS.md` Rule 6). Size against the firm's floor (CPPI `floor_pct` = max loss).
- `vectorflow/validation/q_score.py` combines Sortino, t-stat, IR, EV, trade count, stability
  and Calmar into one rank when many candidates must be ordered.

## 7. Idea catalog

Mechanisms with an economic rationale. Status reflects measurements on the exact engine
(`reports/research_ledger.jsonl`); "untested" means no current-engine evidence.

| Mechanism | Rationale | Status in this repo |
|---|---|---|
| Funding carry, cross-sectional, dollar-neutral (`funding_carry`) | Crowded leveraged longs pay funding and unwind | Strongest edge found: 26 perps Sharpe 1.97 (cap 0.3) / 1.93 (cap 0.5); neighbouring settings 0.89-1.92. Loses on 10 majors (little funding dispersion). Drives the prop+carry blend (Sharpe 2.28, SE 0.61; carry sleeve ESSENTIAL at +2.1 SE) |
| Multi-factor dispersion + regime gate (`prop_firm_multi_factor`) | Cross-sectional momentum / carry / volume factors, BTC trend gate | Sharpe 0.93-0.99, SE 0.65 (not distinguishable from 0); all four gates NEUTRAL in ablation (0.2-0.3 SE) |
| Residual momentum + frog-in-the-pan (`residual_fip_multi_factor`) | Beta-purged momentum; continuous information diffuses slowly (Da et al. 2014) | Sharpe 0.84; failures on 4 distinct crash days vs 1-2 for the others |
| Time-series momentum, vol-scaled (`ts_momentum_vol`) | Moskowitz, Ooi & Pedersen 2012 | Rejected on 10 majors (Sharpe <= 0.26; long/short negative) |
| Keller weighted momentum / dual momentum | Faster crash response (12/4/2/1 on 1/3/6/12m) | Untested |
| Volatility targeting / CPPI | Constant risk; cushion-proportional exposure near a floor | In the execution policy (`sizing`) |
| Correlation governor | Cut gross when cross-asset correlation spikes | Untested on current engine |
| Mean reversion | Only with structure (cointegration, liquidation flushes) | Earlier variants retired (METHODOLOGY §8.1.2) |

Useful references (local copies in `artifacts/books_text/`, not tracked): Carver *Systematic
Trading* and *Advanced Futures Trading Strategies* (forecast scaling, buffering), Chan
*Algorithmic Trading* (mean reversion, Kalman), Lopez de Prado (deflated Sharpe, PBO, purged CV),
Moskowitz-Ooi-Pedersen 2012 (TSMOM), Da-Gurun-Warachka 2014 (frog-in-the-pan).

## 8. Known pitfalls in this codebase

- **Same-bar fills.** `execution_delay_bars: 0` is labelled UNREALISTIC; never report it as a result.
- **Funding aggregation.** Source files broadcast one 8h rate across 8 hourly rows; summing rows
  overstated funding 8x before 2026-09-19. Use `aggregate_funding_rates` / the market panel.
- **The vectorbt screen overstates.** Measured: Sharpe 1.13 screen vs 0.76 exact on the same
  signal (no CPPI path, no breaker, no lot rounding).
- **Intrabar marking matters for crash days.** One cascade (2025-10-10) caused most challenge
  failures; the pessimistic mark is very harsh on market-neutral books.
- **IC noise.** Daily cross-sectional ICs of single crypto factors are tiny relative to their
  day-to-day dispersion, so rolling IC weights need shrinkage toward a prior. Re-measure with
  `scripts/research/measure_factor_ic.py` before relying on any IC figure.
- **Stale numbers.** Any figure not produced by the current engine (including older docs in git
  history) must be re-measured before it is cited.
