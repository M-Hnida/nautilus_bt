# Architecture Review — 2026-09-19

> **Superseded in part (2026-09-24):** the Nautilus CPPI path described below
> (`cppi_dispersion_base.py`, `cppi_harness.py`, per-strategy runners, `equity_recorder`) was
> replaced by the generic dual-engine stack in `vectorflow/sim` + `hyperbot/strategies/target_weight.py`
> and deleted. Current contract: `METHODOLOGY.md` §9.

Scope: `vectorflow/` (VectorBT research), `hyperbot/` (NautilusTrader event-driven
verification + live execution), `scripts/`, `tests/`, `config/`, docs. Every count
below was measured on the working tree at review time (`find`/`grep`/`pytest`); nothing
is quoted from memory.

## 1. Verdict in one paragraph

The two-tier design is sound and now enforced in code: **VectorFlow computes, Hyperbot
replays the same computation event-driven**. Dependencies flow one way
(`hyperbot → vectorflow`, zero imports the other way), the strategy registry has a
single owner, the validation stack has documented semantics (`METHODOLOGY.md` §8.2),
and the three things that most threatened the "same tools" promise — CPPI gear, return
statistics, and the Nautilus CPPI skeleton — each have exactly one implementation.
The remaining risk is not structural but **contractual**: the VectorFlow↔Hyperbot
interface is still an informal `Dict[str, float]` returned by strategy-specific
functions, and 5 of 9 registered research strategies ignore `execution_lag_bars`.

## 2. Layout after consolidation

```
vectorflow/                       research tier (VectorBT)
├── backtest/     1 059 LOC        BacktestRunner (single orchestration path), ablation, metrics
├── core/         1 513 LOC        registry binding, config, data loader, paths, cppi.py, contracts.py
├── strategies/   ~2 500 LOC      4 registered strategies (+ runnable template)
├── validation/   5 261 LOC        block bootstrap, purged CV/CPCV, DSR/PBO, regimes, latency/friction, brackets
├── utils/          352 LOC        stats.py (Sharpe/Sortino/MaxDD), portfolio metrics, config validator
└── visualization/ 2 189 LOC
hyperbot/                         verification + execution tier (NautilusTrader)
├── strategies/      ~600 LOC      cppi_dispersion_base.py + 2 strategies (both config + hook only)
├── backtest/       ~1 000 LOC     cppi_harness.py, 2 runners, engine, equity_recorder
├── execution/                     venues/ (Bybit V5, Propr); the live node died with its strategy
├── monitoring/     504 LOC
└── validation/   1 128 LOC        verification (reuses vectorflow.validation), reconciliation
scripts/          34 tools (flat)  runnable entry points; `scripts.<name>` import paths preserved
├── research/     32 files         one-shot experiments (ROOT = parents[2])
└── archive/       9 files         non-runnable: depend on deleted strategies (README explains)
tests/            16 files, 143 tests
config/           5 YAML           Pydantic fail-closed validation
reports/, plots/, artifacts/       tracked audits / generated (gitignored) outputs
docs/             specs, RESEARCH_PRIMER.md (generic), notes/
```

Changes made in this pass: `backtest/` → `vectorflow/backtest/` (was a root package
outside `pyproject` `packages.include`); `scripts/` triaged 78 → 34 + 32 + 9;
4 falsified strategies deleted (`carry_dispersion`, `slow_momentum_26`,
`spot_perp_basis`, `liquidation_flush_reversion`); `docs/METHODOLOGY.md` (generic
primer, 315 lines, unrelated to the root file) renamed `docs/RESEARCH_PRIMER.md` so only
one file carries the name the guardrails point to; AGENTS.MD executor path corrected
(`hyperbot/execution/venues/propr_executor.py`).

Second pass (later the same day): the 5 remaining falsified strategies deleted
(`emerald_reversion`, `pca_dispersion`, `pivot_trend`, `ts_momentum`, `diversified_hold`)
along with their Nautilus twins and `hyperbot/backtest/pca_backtest.py`; the funding cost
became correct and actually applied (METHODOLOGY §8.1.3).

## 3. What makes sense (keep)

| Decision | Why it is right | Evidence |
| :--- | :--- | :--- |
| One-way dependency `hyperbot → vectorflow` | Live/verification code can never redefine research math | `grep "from hyperbot" vectorflow/` = 0 hits |
| Single registry (`vectorflow.strategies.STRATEGIES`) bound, not copied, by `portfolio_builder` | Registration cannot diverge | `test_strategy_registry_parity`; 9 registered = 9 YAML-backed |
| `BacktestRunner` as the only orchestration path for `cli.py` and the validation audit | One place for data → params → portfolio → metrics | `cli.StrategyEngine` delegates; audit script uses `runner.strategy_function` |
| Canonical single implementations (METHODOLOGY §8.1.1) | Nautilus verification is only meaningful if it calls the same code | `core/cppi.py`, `utils/stats.py`, `quant_validator.block_sign_flip_null`, `cppi_dispersion_base.py`, `cppi_harness.py` |
| Fail-closed everywhere in validation | A gate that cannot run must not pass | `LAG_PARAMETER_NOT_HONORED`, `exposure_series` NaN → `ValueError`, `breakeven_reached=False` instead of a sentinel |
| Pydantic config schemas | Bad YAML fails at load, not mid-backtest | `utils/config_validator.py` |
| `scripts/` flat tools vs `research/` vs `archive/` | Entry points stay importable as `scripts.<name>` (tests depend on it); experiments are visibly second-class | `tests/test_shared_primitives.py` imports `scripts.run_ablation_study`, `scripts.research.audit_all_cash_mr_variants` |

## 4. What does not make sense yet (ranked)

### 🔴 1. The VectorFlow↔Hyperbot contract exists only on paper
`vectorflow/core/contracts.py` (`StrategyExecutionManifest`, `TargetAllocation`) has
**0 consumers** outside its own tests. Hyperbot strategies call
`compute_propr_cppi_allocations(...) -> Dict[str, float]` directly. The function even
has the **same name in two modules** (`prop_firm_multi_factor`,
`residual_fip_multi_factor`) with different alphas — the harness disambiguates by
import path, nothing else. Fix: make `CppiDispersionStrategyBase._compute_target_weights`
return a `TargetAllocation`, and have each research strategy expose one
`build_manifest()`; then `CppiBacktestSpec` can be derived from the manifest instead of
hand-written per runner.

### 🔴 2. `execution_lag_bars` is honoured by 4 of 9 registered strategies
`adaptive_trend_reversion`, `emerald_reversion`, `pca_dispersion`, `ts_momentum`,
`diversified_hold` hard-code `.shift(1)`. Any tool that sweeps the parameter
(latency gate, plateau audit) is a silent no-op on them. The gate now fails closed, but
the cause is the absence of a shared `apply_execution_lag(weights, params)` helper in
`vectorflow/core`. This is a 5-file mechanical change.

### 🟠 3. `scripts/` is still the largest body of code
Tools 7 206 LOC + research 8 705 LOC vs `vectorflow/` ≈ 13.8k. 19 scripts build
portfolios with `vbt.Portfolio.from_*` directly instead of `BacktestRunner`, so their
numbers are not guaranteed to share the runner's cost/lag semantics. Six research
scripts (`test_macro_multi_factor`, `test_oos_and_windows`, `test_equities_universe`,
`test_intraday_gold_nasdaq`, `test_macro_gearing`, `sortino_compare`) have **no
`if __name__ == "__main__"` guard** and run a full backtest at import — one of them was
observed printing results during a plain `importlib.import_module` check. Rule: a
research script that cannot be imported without side effects cannot be tested.

### ✅ 4. `hyperbot/backtest/pca_backtest.py` — resolved by deletion
The file was never migrated onto the shared harness (different skeleton, different config
class, unresolved volume-scaling question), and its strategy was then falsified. It was
deleted with `pca_sprinter` on 2026-09-19 instead of being retro-fitted; the harness is now
the only Nautilus backtest path. Remaining duplication worth collapsing:
`load_propr_bars` vs `engine.load_nautilus_bars` (same code, only `VOLUME_SCALE` differs) →
one loader with a `volume_scale` argument.

### 🟠 5. God-modules
`validation/quant_validator.py` (~900 LOC, 14 public functions spanning OOS split,
bootstrap, barriers, certification, stress) and `visualization/plotters.py` (1 343 LOC).
Split candidates: `quant_validator` → `bootstrap.py`, `barriers.py`, `stress.py`.

### 🟡 6. Residual inconsistencies
- `utils/portfolio_metrics.get_annualization_factor` uses `sqrt(365)`; everything else
  uses `365.25`. One convention (`utils/stats.DEFAULT_PERIODS_PER_YEAR`) should win.
- `config/propr_classic_1step.yaml` has no strategy of that name in the registry; it is
  the Propr-program parameterisation of `prop_firm_multi_factor`, consumed by 6 scripts.
  Either rename to make the parent strategy explicit or add a `strategy:` key the
  loader resolves.
- `hyperbot/validation/__init__.py` re-exports `vectorflow.validation` wholesale —
  harmless but it hides which validators Hyperbot actually uses.
- Pre-existing ruff findings in files not touched here: `hyperbot/validation/verification.py`
  (6), `hyperbot/strategies/emerald_reversion.py` (2), `hyperbot/strategies/pca_sprinter.py`
  (3, incl. an undefined `Any` in an annotation — inert under
  `from __future__ import annotations`, but wrong).
- `.venv/` lacks `pip`, `pydantic`, `nautilus_trader`; all verification in this review
  ran on the system interpreter. `uv sync` is required before the repo venv is usable.

## 5. Error check performed on this tree

| Check | Result |
| :--- | :--- |
| `py_compile` on every moved/edited module (`scripts/**`, `vectorflow/backtest`, `cli.py`, `main.py`) | clean |
| Stale `from backtest` / deleted-strategy imports outside `scripts/archive/` | 0 |
| Import smoke: `vectorflow.backtest`, `vectorflow.strategies`, `hyperbot.strategies`, both CPPI runners, `hyperbot.validation.verification`, `scripts.run_ablation_study`, `scripts.research.*` | all import; 9 strategies registered |
| `ruff check` on new/edited modules | clean (`vectorflow/backtest` auto-fixed 9 unused imports) |
| `pytest tests/` (full suite) | **160 passed**, 0 failed, 46 s |

One regression was introduced and fixed during the move:
`tests/test_shared_primitives.py::test_per_script_loaders_are_thin_delegators` referenced
`scripts.audit_all_cash_mr_variants`, now `scripts.research.audit_all_cash_mr_variants`.

Disclosed behaviour change (Rule 2): `hyperbot/backtest/propr_backtest.py` now samples
equity via `DailyEquityRecorder` (daily net liquidation) instead of the sparse
cash-balance `account_report`; previously published Propr Nautilus numbers are not
comparable and must be regenerated before being cited.

## 5b. Fixes applied (2026-09-19, same day)

| Item from §4 | Status | What changed |
| :--- | :--- | :--- |
| §4.2 `execution_lag_bars` ignored by 5 strategies | **FIXED** | New canonical `vectorflow/core/execution_lag.py` (`apply_execution_lag`, `resolve_execution_lag_bars`, `DEFAULT_EXECUTION_LAG_BARS`). All 9 registered strategies now honour `execution_lag_bars` (was 4/9). Inline `.shift(1)` removed from `adaptive_trend_reversion`, `emerald_reversion`, `pca_dispersion`, `ts_momentum` and replaced by the shared helper; `daily_multi_factor`, `pivot_trend`, `prop_firm_multi_factor`, `residual_fip_multi_factor`, `scripts/run_prop_firm_strategy.py` migrated to the same helper. `diversified_hold` carries a documented exemption (zero-signal constant mix: there is no bar-t decision to lag). |
| §4.6 split annualisation convention | **FIXED** | `utils/portfolio_metrics.get_annualization_factor` now derives every timeframe from `utils/stats.DEFAULT_PERIODS_PER_YEAR` (365.25) instead of a private 365. |
| §4.6 dead/broken code found while fixing | **FIXED** | `vectorflow/cli.py` used `np.nanmean` without importing numpy (latent `NameError` in the optimization summary path); `hyperbot/monitoring/account.py` used `List`/`Optional` with no `typing` import (latent `NameError` when a snapshot dataclass is built); `hyperbot/strategies/pca_sprinter.py` used `Any` with no import (raised on instantiation). All three now import what they use. |
| §4.6 lint debt | **REDUCED** | `vectorflow/`, `hyperbot/` and `tests/` are ruff-clean. `scripts/` residuals (E402 after the `sys.path` bootstrap, and legacy unused locals in one-shot research scripts) are suppressed with a per-file `# ruff: noqa` directive rather than left as noise; that directive is a marker of accepted legacy debt, not a fix. |
| §4.3 six research scripts executed at import | **FIXED** | `test_macro_multi_factor`, `test_macro_gearing`, `test_oos_and_windows`, `test_equities_universe`, `test_intraday_gold_nasdaq`, `sortino_compare` now expose `main()` behind a `__main__` guard. Verified: importing each of them now emits **no output** (previously one printed a full backtest summary at import). `test_macro_gearing` builds the macro panels on demand instead of relying on import side effects. |
| §4.3 scripts bypassing `BacktestRunner` | **OPEN** | 19 scripts still call `vbt.Portfolio.from_*` directly. Not touched: each is a one-shot experiment whose numbers would change under the runner's cost/lag semantics, so they must be migrated one at a time with a before/after comparison. |
| §4.1 `TargetAllocation` / manifest with 0 consumers | **OPEN** | Deliberately deferred. Wiring it changes the Hyperbot strategy contract and the `CppiBacktestSpec` shape; it needs the same before/after parity evidence as the loader unification. |
| §4.4 `pca_backtest` not on the shared harness | **OPEN — decision** | Not migrated. `PcaSprinterStrategy` has a different skeleton (target-profit halt, optional 1H bars, continuous mode) and a different config class; the harness's hard-wired CPPI fields (`top_assets_count`, `max_asset_weight`) do not exist on `PcaSprinterConfig`. The volume difference alone is provably inert (PCA never reads volume), but the harness would have to become config-agnostic first, and the result could only be verified by running the Nautilus backtest. Per Rule 1 it stays as is until that evidence exists. |
| §4.5 god-modules | **OPEN** | `quant_validator.py` and `plotters.py` unchanged. |

### Realism disclosure (Rule 2)

Making `execution_lag_bars` real turned out to be a **behavioural change for exactly one
strategy**, not five. Measured on the same 400-day 10-asset window, old code vs new code
at the strategy default:

| Strategy | Legacy default | New default | Same numbers? |
| :--- | :--- | :--- | :--- |
| `emerald_reversion` | −3.33% / Sharpe −0.610 / 694 trades | −3.33% / −0.610 / 694 | **yes — pure refactor** |
| `pca_dispersion` | −28.58% / −0.984 / 294 | −28.58% / −0.984 / 294 | **yes — pure refactor** |
| `ts_momentum` | 11.96% / 0.097 / 44506 | 9.26% / 0.083 / 44485 at `lag=1` | **no — see below** |

The `pca_dispersion` claim in an earlier revision of this review ("the executed book is one
bar later than before") was **wrong**: its pre-existing shifts were fully redundant with the
execution shift, and reverting the redundant ones left the default path bit-identical. That
was verified, not assumed.

`ts_momentum` needed a real correction, and the first attempt at it was a **bug I
introduced and then found**: removing the shift from the momentum signal made the monthly
selection use a decision bar whose own return is part of the traded month, i.e. lookahead.
It raised the reported return from 11.96% to 4.08% looking *worse*, but the direction was
not the point — the decision surface had become non-causal. The fix keeps the two stages
explicit:

- **stage 1 (selection)**: `final_weights.shift(1)` before the monthly mask — the month-end
decision uses information up to the *previous* bar;
- **stage 2 (execution)**: `apply_execution_lag` after the forward-fill.

Its declared baseline is therefore `execution_lag_bars = 0` ("causal selection, same-bar
fill"), which reproduces the legacy numbers **exactly** (11.96% / 0.097 / 44506). That is a
comparability placeholder, not a validated choice: the honest configuration is `lag=1`
(9.26% / 0.083 / 44485), and this strategy's alpha must not be quoted until it has been
re-validated at the realistic fill.

**No other strategy's default numbers moved.** `tests/test_execution_lag.py` now locks both
halves of the rule: the helper's shift/zero-warmup behaviour, and that every registered
trading strategy produces a *different* equity path at `lag` and `lag+1` (an ignoring
strategy would make the latency gate a no-op again).

### Verification of this fix pass

- `ruff check vectorflow/ hyperbot/ tests/ scripts/` → **All checks passed**.
- `py_compile` over every `.py` in `vectorflow/ hyperbot/ scripts/ tests/` → clean.
- `pytest tests/` → **160 passed**, 0 failed.
- `tests/test_residual_fip_multi_factor.py::test_causal_lag_integrity` was rewritten: it previously asserted only that a portfolio existed and had positive equity, i.e. it never tested the lag it was named after. It now asserts row 0 of the lagged allocation is exactly zero, that row 1 equals the unlagged row 0, and that lag 0 does not shift.
- `tests/test_execution_lag.py` (new): locks the helper contract and the sweepability invariant across every registered strategy.

## 5c. Realism audit of the surviving four (measured 2026-09-19)

Tool: `scripts/research/realism_audit.py`, artifact `reports/realism_audit.json`. Cost
decomposition over the common 3-year panel, each strategy on its own production config:

| Strategy | Gross (no costs) | Fee drag | Funding drag | **Net** | Funding %/yr | MaxDD | Turnover |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `adaptive_trend_reversion` | +54.6% | -8.83 pt | -3.87 pt | **+41.9%** | 1.29% | 14.2% | 30.2x |
| `daily_multi_factor` | +60.5% | -1.85 pt | -1.93 pt | **+56.8%** | 0.64% | 8.5% | 12.9x |
| `prop_firm_multi_factor` | +5.1% | -0.67 pt | -0.61 pt | **+3.8%** | 0.20% | 1.9% | 3.3x |
| `residual_fip_multi_factor` | +79.2% | -12.45 pt | -1.12 pt | **+65.6%** | 0.37% | 8.0% | 37.3x |

Findings, including the unflattering ones:

1. **Fees dominate, funding is secondary.** Fee drag is 1.85-12.45 pt over three years
   against 0.61-3.87 pt of funding, because these books deploy a small fraction of equity
   (1.8-17.8% gross). A high-turnover book pays for its churn: `residual_fip` turns 37x/yr.
2. **No strategy's Sharpe is statistically distinguishable from the others** on this sample.
   The canonical latency gate returns `INCONCLUSIVE_NOISE_DOMINATED` for all four (baseline
   Sharpe standard error 0.55-0.57): `daily_multi_factor` 1.62 and `residual_fip` 1.60 sit at
   roughly 2.8-2.9 SE, `adaptive_trend_reversion` 1.14 at ~2.0 SE, and
   `prop_firm_multi_factor` 0.76 at ~1.4 SE — i.e. **not significant at 2 SE**. The gate's
   `is_latency_robust=True` for two of them therefore means "no evidence of fragility", not a
   certified property.
3. **The lag gate now measures something.** All four honour `execution_lag_bars`
   (`lag_honored=True`), so the swept surface is real. `adaptive_trend_reversion` loses 58% of
   its baseline Sharpe at +1 bar and `pca_dispersion` (deleted) used to *improve* with lag —
   both are symptoms of timing fragility rather than robustness.
4. **Cost survival is unambiguous**: all four stay profitable at 2x fees+slippage, and the
   breakeven sits above the 3x grid ceiling (`unmeasured` — the tool refuses to extrapolate).
5. **Still unrealistic, and now stated rather than implied**: the vectorised engine fills at
   the close and cannot model intraday stops (the `prop_firm_multi_factor` module says so
   itself); prop-firm barriers are audited **post-hoc** on the equity path by
   `evaluate_prop_firm_barriers`, never enforced inside the engine (Rule 3); funding is
   charged on the close-to-close mark rather than at the three intraday settlement stamps;
   and the data is a Binance USDT-perp proxy while execution targets Bybit/Hyperliquid.
6. **The two funding defects this audit uncovered** (factor 8 in the aggregation, and a
   `use_funding` flag that was read as a kwarg so it controlled nothing) are fixed, with a
   regression test — see METHODOLOGY §8.1.3 for the numbers and the retraction notice.

## 6. Recommended order of work (revised)

1. ~~`execution_lag` helper + 5 strategies~~ — **done**; next: add a regression test that
   runs the latency gate on each strategy and asserts `lag_parameter_honored is True`,
   so the invariant cannot silently regress again.
2. ~~`__main__` guards on the 6 research scripts~~ — **done**; next: migrate the 19
   `Portfolio.from_*` scripts onto `BacktestRunner` one at a time, recording the
   before/after metric delta for each.
3. Wire `TargetAllocation` through `CppiDispersionStrategyBase` and derive
   `CppiBacktestSpec` from a strategy manifest (§4.1).
4. **Simplify** (operator request, 2026-09-19): delete dead code (below), collapse the two
   near-duplicate funding/price extractors into one, and split the two god-modules (§4.5).
   Nothing here changes a result — it is maintainability only.
5. **Real venue data** (deferred by the operator): keep Binance for research, then add a
   per-venue loader (Bybit V5 klines+funding for Propr, Hyperliquid for the Nautilus venue)
   plus a reconciliation window against the Binance proxy, so the gap is measured instead of
   assumed. Do this before any capital decision, not before the next code change.
6. Run one end-to-end latency-gate assertion per strategy in CI (item 1) so
   `lag_parameter_honored` cannot silently regress a third time.

### Dead-code triage (re-verified 2026-09-19 -- earlier counts were wrong)

The first version of this table undercounted because the grep excluded `tests/`. Corrected:

| Item | Verified consumers | Decision |
| :--- | :--- | :--- |
| `scripts/run_nautilus_hyperliquid_node.py` | none; it raises `NotImplementedError` by construction | **deleted** |
| `vectorflow/core/contracts.py` | **1 test** (`test_validation_framework.py::test_strategy_execution_contracts`); 0 at runtime | **kept** -- it is the only codified VectorFlow-Hyperbot contract and item 3 of the order of work says *wire* it, not delete it. Say the word and it goes. |
| `vectorflow/validation/reconciliation.py` | 2 -- `hyperbot/validation/__init__.py` re-export plus a README usage example, with a working argparse CLI | **kept** -- a documented, runnable tool is not dead code |
| `scripts/run_propr_nautilus_backtest.py` | none; 14 lines that re-insert the repo root on `sys.path` and call `propr_backtest.main()` | **deleted** -- exact duplicate of `python -m hyperbot.backtest.propr_backtest` |
| `scripts/run_residual_fip_nautilus_backtest.py` | none; same 14-line pattern | **deleted** -- exact duplicate of `python -m hyperbot.backtest.residual_fip_backtest` |

### Stale provenance paths (found while auditing the scripts, 2026-09-19)

The script tree was reorganised into `scripts/research/` and `scripts/archive/`, but the paths
*cited as provenance* were never updated. Following the citation in a production config gave
`file not found` -- a live Rule 1 defect, independent of any deletion:

- `config/propr_classic_1step.yaml` `description` credits the committed gear to
  `scripts/run_propr_calibration.py`, which does not resolve (real: `scripts/research/...`).
- `config/prop_firm_multi_factor.yaml:14` cites `scripts/run_survival_calibration.py` for
  "10 symbols, 1094 hourly-bracketed UTC" -- same problem. Both configs also cite the rejected
  breadth sweep (`run_propr_breadth.py`) under a path that does not resolve.

**Fixed**: 12 relocated paths rewritten across **18 files** (configs, scripts, `docs/`),
`README.md`, METHODOLOGY, TODO. Re-verified: configs still parse, `ruff` clean.

**Left as-is (reported, not rewritten)**: `docs/AI_ALPHA_RESEARCH_PLAN.md` and
`docs/WALKFORWARD_ANALYSIS.md` reference 7 scripts from the pre-restructure tree under an explicit
"reuse as design references only" heading. They are dated design notes, not provenance for a
committed number, so the historical record stands.

### Extractor consolidation (same pass)

`extract_resampled_series` (65 lines) and `extract_aligned_panels` (47 lines) each reimplemented
the same resampling, and those four copies are exactly where the funding factor-8 hid. Both are
now thin adapters over a single `core.data_loader.resample_panels`. **Verified neutral**: same
order counts and returns before/after for all four strategies (2609 / 2632 / 814 / 9330 orders;
+41.89% / +56.77% / +3.80% / +65.60%), 143 tests green. One latent bug fell out of the merge:
the single-asset path named its funding column `funding` while the closes column was `close`, so
`funding_adjusted_closes` matched no columns and charged nothing there; every panel now carries
the close's column names.
4. One bar loader with `volume_scale`, then make `CppiBacktestSpec` config-agnostic and
   migrate `pca_backtest`, asserting `ending_equity` equality (§4.4).
5. Split `quant_validator.py` (§4.5).
