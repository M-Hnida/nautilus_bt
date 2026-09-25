# VectorFlow & Hyperbot

Systematic crypto-perpetual research and execution, built so that a backtest number means what a
live account would have experienced. **VectorFlow** is the research tier (vectorbt exploration, an
exact event-accurate simulator, the validation battery); **Hyperbot** is the NautilusTrader tier
(event-driven verification of the same logic, and live execution).

> Rules for every contributor and agent: [`AGENTS.md`](AGENTS.md) (zero fabrication, failures
> reported as failures, causal execution, precise statistics, validation before production, lean
> code). Research process: [`.claude/skills/quant-strategy-research/SKILL.md`](.claude/skills/quant-strategy-research/SKILL.md).
> Engineering contracts and measured evidence: [`METHODOLOGY.md`](METHODOLOGY.md).

## Architecture

```text
 data/ (hourly OHLCV + funding)          config/runs/*.yaml (RunSpec)      config/venues/*.yaml (lot specs)
            │                                        │                                 │
            └──────────────► vectorflow.sim.market.load_market ◄───────────────────────┘
                              canonical panel: quantized bars stamped at close, point-in-time
                              listing (tradable / quoted / forced exit), exact funding schedule
                                             │
                     strategy signal: f(frames, params, timeframe) -> unit weights (causal)
                                             │
             ┌───────────────────────────────┼────────────────────────────────┐
             ▼                               ▼                                ▼
   vectorbt screen / tier-1        exact research engine              NautilusTrader engine
   (fast, idealised)               vectorflow.sim.simulator           hyperbot.backtest.target_weight_harness
                                   Numba loop + NETTING ledger        TargetWeightStrategy + funding module
                                             │                                │
                                             └──── same policy_step kernel ───┘
                                   (sizing: fixed / CPPI, deadband, lot rounding, min notional,
                                    daily-loss breaker, prop barriers, profit target, delistings)
                                             │
                        parity audit (every bar, every fill)  ·  validation battery  ·  live node
```

**One implementation of every decision.** The signal function and the compiled
`vectorflow.sim.policy.policy_step` kernel are shared by the research engine, the Nautilus backtest
and the live strategy. The engines can only disagree on accounting, and
`python -m hyperbot.validation.parity <spec>` checks that: equity gap ≤ 1e-6 × capital on every
bar, identical fills, identical prop verdict, no rejected orders.

**Execution realism.** Decisions are taken at the signal-bar close and fill one execution bar
later (same-bar fills are labelled UNREALISTIC). Fees + slippage are charged on traded notional;
perpetual funding settles on the pre-trade position (4h and 8h intervals); orders respect venue lot
steps and minimum notional; symbols trade only while listed, are frozen on missing bars (no fills at
invented prices) and are force-closed on delisting.

### Layers

| Layer | Where | Role |
| :--- | :--- | :--- |
| Run specification | `vectorflow/sim/spec.py`, `config/runs/*.yaml` | Strategy + params, universe, window, execution (timeframes, delay, costs, funding), sizing, deadband, optional prop rules |
| Market panel | `vectorflow/sim/market.py` | Loads `data/` (or `data/<source>/`), aligns, quantizes to Nautilus precision, listing masks, funding settlements |
| Signals | `vectorflow/sim/signals.py` (`SIGNALS`) | Causal unit-weight functions; `blend` combines sleeves |
| Policy | `vectorflow/sim/policy.py` | Numba `policy_step`: every order decision, both engines |
| Research engine | `vectorflow/sim/simulator.py` | Compiled bar loop, NETTING ledger; `run_vectorbt_screen` for the idealised screen |
| Research protocol | `vectorflow/sim/research.py` | Research window / locked holdout, rolling prop challenges, drop-one `ablate`, trial ledger (`reports/research_ledger.jsonl`) |
| Validation battery | `vectorflow/validation/battery.py`, `cli.py` | OOS split, stationary block bootstrap, prop barrier MC, stress, deflated Sharpe, CPCV, regimes, walk-forward -- any daily-return series, either engine |
| Nautilus tier | `hyperbot/strategies/target_weight.py`, `hyperbot/backtest/target_weight_harness.py` | Same signal + policy inside NautilusTrader; funding booked to the cash ledger |
| Live | `hyperbot/execution/venues/` | Bybit V5 and Propr executors (see `TODO.MD` for the live backlog) |
| Legacy vectorbt strategies | `vectorflow/strategies/*.py`, `vectorflow/backtest/` | `create_portfolio(data, params)` strategies with `config/<name>.yaml`; still runnable via `python -m vectorflow.backtest` |

Dependency direction is one-way: `hyperbot → vectorflow`. vectorflow never imports hyperbot (the
validation CLI takes the engine as a parameter).

## Research workflow

**Tier 1 -- explore** (minutes per idea): one plain vectorbt file, parameter grids, fills one bar
after the decision, fees + slippage, search on an early split and read a later split; judge plateaus,
not the best cell. Template: `scripts/research/explore_short_horizon.py`. Validate a promising cell
in place with `from vectorflow.validation import run_battery`.

**Tier 2 -- validate** (survivors only):

```bash
python -m vectorflow.sim <spec> --screen                      # exact engine (+ vectorbt screen)
python -m vectorflow.validation <spec> --grid key=v1,v2        # battery + walk-forward, research window
python -m hyperbot.validation.parity <spec>                    # Nautilus must reconcile
python -m hyperbot.validation.verification <spec>              # battery on Nautilus (same numbers)
python -m vectorflow.validation <spec> --window holdout --open-holdout   # once, final candidate
```

Rolling prop-challenge pass/fail rates on real paths: `vectorflow.sim.research.evaluate_candidate`.
Every evaluation is appended to the trial ledger; the deflated Sharpe charges for all of them.

### Adding a strategy (current)

1. Signal function in `vectorflow/sim/signals.py`, added to `SIGNALS`; add its params to the
   prefix-invariance test in `tests/test_sim_parity.py` (catches lookahead).
2. Run spec: copy `config/runs/ts_trend_4h.yaml`, set `strategy:`; add a `prop:` block for a challenge.
3. Run the tier-2 commands above.

**In progress:** moving to *one file per strategy* in `vectorflow/strategies/` (signal and/or
`create_portfolio`, defaults, grid, universe), discovered automatically and validated with
`python -m vectorflow.validation <strategy>` / `--all`. Until that lands, the steps above apply.

## Data

```bash
python scripts/download_binance_archive.py --start 2020-01 --top 60   # survivorship-free Binance USDT-M perps -> data/binance_um/
python scripts/fetch_venue_specs.py                                  # Bybit lot steps -> config/venues/bybit_linear.yaml
```

The archive download includes delisted perps (point-in-time universes) and exact funding
settlements. `data/` is not tracked.

## Install and test

Python ≥ 3.12. `pip install -e .` (NautilusTrader: `pip install -e .[nautilus]`). `plotly` must stay
`< 6` (vectorbt's theme registration).

```bash
pytest -q                                                   # full suite
pytest tests/test_sim_parity.py tests/test_validation_cli.py -q   # engines, causality, battery
```

## Repository layout

```text
vectorflow/  sim/ (spec, market, signals, policy, simulator, research)   validation/ (battery, cli, primitives)
             strategies/ (legacy vectorbt strategies)   backtest/ (legacy runner, ablation)   core/   utils/   visualization/
hyperbot/    strategies/target_weight.py   backtest/target_weight_harness.py   validation/ (parity, verification,
             reconciliation)   execution/venues/   monitoring/
config/      runs/ (run specs)   venues/ (lot specs)   <strategy>.yaml (legacy strategy configs; AGENTS.md Rule 7)
scripts/     download_* / fetch_*   research/ (studies, explorations; one-shot)
reports/     research_ledger.jsonl, validation/, parity_*.json, challenge scorecards
```

## License

MIT
