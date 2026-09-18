# Nautilus-native Hyperbot architecture

Hyperbot is an alpha research layer inside NautilusTrader, not a trading
platform beside it. The installed runtime is pinned to NautilusTrader 1.228.0;
the tagged API and examples are authoritative when newer docs differ.

## One runtime shape

```text
ResearchRunConfig (Hyperbot provenance only)
  - exact native node config JSON + ID
  - hypothesis / evaluator policy
  - code / dirty-state / dataset / catalog / model / cost / risk / seed IDs
                         |
              +----------+----------+
              |                     |
      BacktestRunConfig       TradingNodeConfig
              |                     |
         BacktestNode       TradingNode + official factories
              +----------+----------+
                         |
       same strategy import + locked candidate identity
       exact ImportableStrategyConfig IDs retained per run
                         |
       DataEngine / Cache / Portfolio / RiskEngine /
       ExecutionEngine / MessageBus / native reports
                         |
       Hyperbot decision data and economic attribution
```

Nautilus owns:

- typed node, strategy, data-client, execution-client, venue, fill, latency,
  fee, risk-engine, cache, portfolio, and persistence configuration;
- data replay, clocks, cache, portfolio/accounting, order lifecycle, matching,
  execution reconciliation, and standard reports;
- adapter routing and client IDs, subject to each adapter's constraints;
- the live node lifecycle, with at most one `TradingNode` per worker process.

Hyperbot owns only:

- causal features and trained/calibrated model artifacts;
- expected costs, alpha-specific risk gates, and order intent policy;
- decision/no-trade data, research provenance, experiment governance,
  robustness gates, attribution, and promotion authorization.

## Canonical configuration

The runtime uses native frozen, unknown-field-rejecting configuration objects
directly:

- `BacktestRunConfig` for replay;
- `TradingNodeConfig` for venue testnet/demo and production;
- one stable strategy import plus locked candidate/artifact/policy identities
  across environments;
- the native `NautilusConfig.id` as the exact per-run node/strategy-config
  identity.

Operators do not hand-write those verbose objects. A bounded Hyperbot TOML is
an operator input schema containing strategy-owned intent and public deployment
references. It is verified and deterministically compiled into the sole native
runtime configuration above; it does not become a broker, router, execution
client, portfolio, or parallel runtime model.

`hyperbot.runtime.nautilus.ResearchRunConfig` is the only additional run
envelope. It retains the exact native node-config JSON, verifies it against the
native config ID, and references research artifacts; it does not re-model
dates, venues, capital, execution assumptions, or client settings.
`candidate_strategy_id` is the environment-invariant governance identity;
`strategy_config_ids` retain the exact importable configs used by an individual
run and can legitimately vary with windows, paths, and deployment context.

`BacktestRunConfig` JSON is reparsed natively and checked against its native
ID. In NautilusTrader 1.228.0, `TradingNodeConfig.parse()` cannot reconstruct
concrete adapter configs from its `Any`-typed client maps. Hyperbot therefore
hash-binds the exact trading JSON, parses and verifies its strategy configs,
and validates the original typed `TradingNodeConfig` plus every concrete
client config before building the node.

Paper has two explicit Nautilus meanings:

1. simulated paper: `Environment.SANDBOX` with a Nautilus sandbox execution
   client;
2. venue testnet/demo: `Environment.LIVE` with the official adapter configured
   for `TESTNET` or `DEMO`.

Do not label a venue testnet client as a SANDBOX node. Production also uses the
LIVE node context, with the adapter selecting mainnet/live. The native bridge
enforces this pairing, normalizes suffixed client IDs exactly as Nautilus's
node builder does, and rejects colliding normalized IDs before construction.

## Data

Raw-source code may download and validate bounded files, but it must convert
them to native Nautilus objects and write them with `ParquetDataCatalog`.
Prefer the installed wranglers for `Bar`, `QuoteTick`, `TradeTick`, and
`OrderBookDelta`. Databento DBN should use `DatabentoDataLoader` directly.

The small Hyperbot data gate remains responsible only for facts Nautilus does
not prove: source/content identity, `ts_event <= ts_init`, point-in-time
availability, expected cadence/gaps, corporate-action correctness, and exchange
calendar provenance.

## Runtime state, risk, and evidence

- Query `self.portfolio` and `self.cache`; do not reconstruct a shadow broker
  portfolio.
- Put structural order/rate limits in `LiveRiskEngineConfig`; feed the same
  locked risk policy to the Hyperbot alpha gate.
- Keep `LiveExecEngineConfig.reconciliation=True`; use its continuous order and
  position checks instead of a second reconciliation service.
- Use native order tags to attach a decision ID.
- Emit decisions/no-trades as immutable Nautilus custom data and persist them
  with `StreamingConfig`; do not synchronously append files from callbacks.
- Use `engine.trader.generate_*_report()`, `ReportProvider`, and
  `BacktestResult` for execution/PnL truth. Hyperbot reports add only economic
  attribution and research disposition.
- Treat an individual successful `BacktestResult` as one execution attempt,
  never an acceptance result. Paper candidacy requires a content-addressed
  aggregate evaluator result covering the locked folds, stresses, attribution,
  reconciliation, and holdout disposition.

### Risk-policy boundary in NautilusTrader 1.228.0

`HyperbotRiskPolicy` is a frozen `NautilusConfig`, so its native `id` commits
every limit. Pass that object directly to `StrategyRiskGate`, and call
`to_live_risk_engine_config(exact_instrument_ids)` for the node's official
`LiveRiskEngineConfig`. The complete policy is embedded in the compiled
`TradingNodeConfig`. Future native human authorization must bind that exact
config and policy; legacy authorization is not launch authority for this path.
There is no separate live checklist or unbound `max_leverage` switch.

The native risk-engine boundary is deliberately narrow:

- Nautilus 1.228.0 supports submit/modify rates and a per-order notional map
  keyed by exact instrument ID. It has no wildcard, and its config types each
  notional value as an integer.
- Native notionals are in each instrument's quote currency. A deployment must
  reject mixed or unverified quote currencies before node construction.
- Aggregate gross/net/position/concentration/participation, daily loss,
  drawdown, edge, spread, and freshness limits remain Hyperbot strategy-gate
  checks against official Nautilus `PortfolioFacade`/`CacheFacade` projections.
- Kill-switch activation blocks new risk. Flattening is not advertised as a
  policy switch until an official Nautilus reduce-only order workflow exists
  and is verified end to end.
- The deployment compiler already installs the derived native risk config and
  injects the exact same policy into every strategy config. Launch remains
  blocked until authoritative quote-currency verification and native evidence,
  authorization, leasing, and supervision are implemented.



## Primary references

- [Nautilus 1.228.0 backtest examples](https://github.com/nautechsystems/nautilus_trader/tree/v1.228.0/examples/backtest)
- [Nautilus 1.228.0 live examples](https://github.com/nautechsystems/nautilus_trader/tree/v1.228.0/examples/live)
- [High-level BacktestNode guide](https://nautilustrader.io/docs/latest/getting_started/backtest_high_level/)
- [Typed configuration concepts](https://nautilustrader.io/docs/latest/concepts/configuration/)
- [Execution and native risk-engine checks](https://nautilustrader.io/docs/latest/concepts/execution/)
- [Risk Python API](https://nautilustrader.io/docs/python-api-latest/risk.html)
- [Data and ParquetDataCatalog](https://nautilustrader.io/docs/latest/concepts/data/)
- [Backtesting data/fill semantics](https://nautilustrader.io/docs/latest/concepts/backtesting/)
- [TradingNode configuration and reconciliation](https://nautilustrader.io/docs/latest/how_to/configure_live_trading/)
- [Strategies](https://nautilustrader.io/docs/latest/concepts/strategies/)
- [Portfolio](https://nautilustrader.io/docs/latest/concepts/portfolio/)
- [Reports](https://nautilustrader.io/docs/latest/concepts/reports/)
- [Databento integration](https://nautilustrader.io/docs/latest/integrations/databento/)

Do not adopt the nightly event-store API yet: it is not present in the pinned
1.228.0 Python package. Use `CacheConfig`, `MessageBusConfig`, and
`StreamingConfig` until a deliberate Nautilus upgrade is tested.
