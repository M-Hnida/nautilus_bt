# VectorFlow TODO & Implementation Notes

Last updated: 2026-09-15

---

## 🔴 BLOCKING — Propr Classic 1-Step Live Execution

**Context:** Propr (propr.xyz) is **Hyperliquid perps via Propr's own REST API**. Automated
trading is explicitly permitted — rules §14: *"EA / Bot restrictions | None. Automated trading
is permitted."* No time limit, no consistency rule, no overnight/news ban for the Classic
1-step. **You cannot connect a Bybit/Binance API key** — the current live path
(`hyperbot/execution/venues/bybit_executor.py`, CCXT) is the *wrong venue* for Propr.

### Verified API facts (probed live 2026-09-15)

| Item | Value |
|---|---|
| Beta REST | `https://api.beta.propr.xyz/v1` — **confirmed** `200 {"status":"OK"}` |
| Beta WS | `wss://api.beta.propr.xyz/ws` |
| Live REST | `https://api.propr.xyz/v1` — `200 {"status":"OK"}` |
| Live health/services | `{"gateway":"OK","core":"OK"}` |
| Auth | header `X-API-Key: pk_live_...` |
| Rate limit | 1,200 requests/min · 1 key per user |
| Endpoints | `GET /users/me` · `GET /accounts/{id}/orders` · `POST /accounts/{id}/orders` · `POST /accounts/{id}/orders/{orderId}/cancel` · `GET /accounts/{id}/positions` |
| Health (no auth) | `GET /health`, `GET /health/services` |
| Auth probe result | all protected endpoints return **401** with no key *and* with a bogus key |
| No OpenAPI | `/v1`, `/v1/openapi.json`, `/openapi.json` → 404; endpoint list comes from docs only |
| Docs | `propr.xyz/developers` · `github.com/XBorgLabs/propr-docs` |
| Leverage | **BTC/ETH 5x, everything else 2x** per verified `/leverage-limits/effective` (`defaultMax: 2`, overrides `BTC/ETH: 5`) — the earlier "SOL 10x" claim from the rules page is superseded; endpoint wins. Our gears ≤0.40 fit comfortably under all of these |
| Payouts | flat 80%, on-demand, min $20, <24h, USDC on-chain, flat positions first |

### Build

- [x] **P1 — Propr REST adapter** `hyperbot/execution/venues/propr_executor.py` — BUILT then
  REBUILT on the official contract 2026-09-15 (`propr.xyz/openapi.json` + `docs/api.md` + official
  `propr_sdk.py` + quickstart; the first version was built on guessed schemas and was wrong)
  - Real contract: bare symbols (`BTC`, not `BTCUSDT`), quote `USDC`, ULID `intentId` idempotency,
    `positionSide` separate from `side`, batch `orderGroupId` rules, cancel 201/200 ok + 400 benign,
    equity = `balance + totalUnrealizedPnl + isolatedPositionMargin`, positions filtered `quantity != "0"`,
    account discovery via `challenge-attempts`, leverage assertion vs `/leverage-limits/effective`
    (BTC/ETH 5x, else 2x), `Decimal` money math
  - Same `compute_propr_cppi_allocations` signal; breaker; drift-gated rebalance; per-symbol error
    isolation; never-flat-on-failure; JSON session state w/ same-date refusal; dry-run default ON
  - 25 mocked tests pass; smoke test refuses without a key; `test_propr_cppi_nautilus` still passes
  - Remaining (needs your key): confirm `GET /accounts/{id}` body (SDK-attested, absent from
    OpenAPI) and min quantities for NEAR/BNB/ADA/APT via `scripts/propr_smoke_test.py` raw dumps
- [ ] **P1 — Beta smoke test first** (never place a live order blind)
  - Done: `GET /health` on beta → 200; guard refuses without key; read-only probe scripted
  - TODO (needs your key): `GET /users/me`, `GET /accounts/{id}/positions`, confirm the two open items;
    finally one `POST /accounts/{id}/orders` → `cancel` round-trip on beta
- [x] **P1 — Re-certified Strategy A at Propr's real fee (7.5bp)** — DONE 2026-09-15.
  Full: Sharpe 1.671, close MaxDD −6.01% (floor breaches 0 — the −6% line is peak-to-trough,
  the rule is absolute $23,500), worst SOD −2.62% (0 breaches), bootstrap 97.5% pass / 0.0% ruin,
  median 7.3mo. IS→OOS Sharpe 1.782→1.310, stability 0.735 (bar 0.60) → PASS. OOS bootstrap 40.4%
  pass / 0% ruin (horizon artifact: 329-day window vs ~7mo median pass). Still passing, mildly worse —
  as expected.
- [ ] **P1 — Persistent session state** (currently in-memory only → restart loses everything)
  - Persist: start-of-day equity, current gear, breaker-triggered flag, `last_rebalance_date`
  - Restart currently re-measures SOD baseline from restart-time equity (wrong) and resets the breaker
- [ ] **P1 — Startup position reconciliation**
  - Fetch live positions before acting; today the executor never looks at the book on startup
- [ ] **P1 — Scheduled 00:00 UTC rebalance + once-per-day guard**
  - No scheduler exists; daemons poll the breaker only, rebalance is manual-invocation-only
  - Restart can currently re-rebalance the same day (no `last_rebalance_date` guard)
- [ ] **P1 — Per-symbol error handling + retry**
  - `create_order` is unwrapped → one exchange error aborts the whole rebalance (partial book)
- [ ] **P1 — Fix silent zeroed-book fallback** in `fetch_current_positions`
  - On read failure it returns an all-zero map → next rebalance opens at full size (**double-up path**)
- [ ] **P2 — Durable file logging** (console-only today → no outage forensics)
  - Persist order IDs, fills, session state for post-mortem
- [ ] **P2 — Process supervisor + heartbeat + alerting** (none exists → silent death)
- [ ] **P2 — Wire live monitoring** to real account
  - `hyperbot/monitoring/account.py` is synthetic-only (hardcoded equity, fabricated curve)
- [ ] **P2 — Wire backtest-vs-live reconciliation** to a persisted equity log
  - `hyperbot/validation/reconciliation.py` engine is real; only caller is `--demo` synthetic
- [ ] **P2 — Align live vs validated params**
  - Live executor uses `m=6.0`; validated/researched config is `m=5.0`
  - Live attaches 4% SL / 10% TP brackets; the validated model has brackets OFF — reconcile or justify
- [ ] **P3 — Payout/withdrawal handling** (USDC on-chain, flat positions first)

---

## 📚 LITERATURE REVIEW — primary sources, adversarial (DONE 2026-09-15)
Full citations + numbers in session record. Headline findings:
- Liu–Tsyvinski–Wu (JF 2022): 3 crypto factors price the cross-section — but Li & Zhu (2026)
  re-test shows **size died OOS**; only short-horizon momentum survived. Our decay is consistent, not a bug.
- Mercik et al. (2025): EW Sharpe 1.54 → **VW 1.06**; edge lives in small/illiquid coins, unharvestable
  at 7.5bp / 2x / no borrow desk.
- Bianchi/Babiak IPCA: predictive R² 0.3–2.95% (≈IC 0.05–0.17) — on factor portfolios/EW gross,
  not tradeable single-name net.
- OFI (Cont-Kukanov-Stoikov): R² 65% *contemporaneous*; predictive IC 0.002–0.03 gross → **net −1.7**
  in walk-forward. Requires L1/L2; a market-making signal, not a taker signal.
- VPIN: contested since Andersen-Bondarenko (2014); no tradeable Sharpe; risk throttle at most.
- Gu-Kelly-Xiu + crypto successors: ML doubles Sharpe *in equities*; in crypto, trees beat NNs,
  1-day lag dominates, EW 1.95 → **capital-weighted 0.27** (the honest number).
- He et al. carry: BTC Sharpe 1.8–3.9 pre-2024; Schmeling carry 6.45 → 4.06 → **negative in 2025**.
  Funding compressed to 2–4%. Dispersion (not level) is the residue.
- Cascades: branching multiplier subcritical throughout (ρ=0.725); exogenous-shock type
  unpredictable by construction. **Our naive flush-MR kill is consistent with the literature.**
- Rough vol: structurally misaligned in crypto; no options venue anyway. Stat-arb: 0.5–1.0 honest
  → negative at 7.5bp. On-chain: no verified Sharpe, vendor marketing. DeepLOB/TransLOB: accuracy
  ≠ profit. TSFMs: lose to GBMs.
- **The cost arithmetic that matters:** 7.5bp × 2 = 15bp round-trip hurdle vs ~3bp per-trade edge
  (IC 0.03 × 1% daily vol). Break-even needs ≥5-day holds or passive fills. Explains OOS decay
  better than any factor paper.
- **Honest bottom line:** the frontier does NOT beat IC 0.02–0.03 for retail-taker daily net.
  Our measured numbers *are* the volume-weighted truth. Tradable residue: carry/dispersion +
  slow momentum + flush reaction + cost discipline.

## 🔬 RESEARCH TRACK — prop-viable strategy search

**Method** (applies to every row): frozen spec written before running → pre-registered ≤6-config grid
→ IS-only selection → **one** OOS touch → barriers on the hourly path → 7.5bp taker + funding ledger
ON → `Q_prop` scored. A documented KILL is a valid result. **Full numbers live in `artifacts/*.json`;
this list is status only — do not paste results here.**

**Status**

| # | Candidate / step | Status | Artifact |
|---|---|---|---|
| 0 | Production factor IC re-measure (Phase 0) | DONE — funding is the only live daily factor; momentum + trend are noise; funding decayed OOS | `factor_ic_production.json` |
| 1 | Liquidation-flush mean reversion (BTC/ETH 1h) | **KILLED** — negative net of costs | `run_liquidation_flush_falsification.py` |
| 2 | Carry dispersion (x-sec funding spread, 26 assets) | **KILLED** — signal real + persists, tail breaches floor | `carry_dispersion_falsification.json` |
| 2a | Tail: t-copula gap-together diagnostic | **NO-GO** — joint dependence is not the killer | `copula_gap_diagnostic.json` |
| 2b | Tail: EVT beyond-sample estimate | **HEAVY** — Hill/POT conflict resolved conservative | `evt_tail_estimate.json` |
| 2c | Tail: constrained scenario sizing | **FAIL** — edge real but unshapable; multi-day accumulation beats single-day ES control | `carry_sized_book.json` |
| 3 | Spot–perp basis (10 assets) | **KILLED** — edge negative *before* costs; also not Propr-executable (needs spot leg) | `spot_perp_basis_falsification.json` |
| 4 | Slow/low-turnover momentum (26 assets) | **KILLED** — horizon was not the fix; tail still breaches | `slow_momentum_26_falsification.json` |

**Open queue**
- [ ] **Venue probe (HIGHEST VALUE — blocked on `PROPR_API_KEY`).** Read-only: `GET /leverage-limits/effective`
  + authenticated per-asset `GET /accounts/{id}/margin-config/{asset}`. Gates the **HIP-3 axis**
  (gold/silver/oil/stocks on the same account) — the only structural break from crypto beta we have
  not been able to test. Run `scripts/propr_smoke_test.py`.
- [ ] **Hyperliquid 1h top-coin history download** (cheap, same venue; unlocks cross-venue lead-lag).
- [ ] **Execution-as-edge study** — maker vs taker, venue choice, toxicity stand-down; a multiplier on
  any passer, not a standalone strategy.
- [ ] **Beta-stripped funding-carry hedge** — must state delta vs the already-deleted blend or it is a
  barred retest.
- [x] **Candidate #3 — spot–perp basis carry** → **KILLED** 2026-09-15.
  Frozen 6-config grid (carry spread + perp-only timing × 1.0/1.5σ × 5d/10d), IS-select, one OOS touch,
  gear 0.30, 7.5bp + funding ON. ALL 6 IS configs had Sharpe ≤ 0 (best −0.065).
  OOS: net −8.63%, Sharpe −0.610, worst_touch −2.985%, maxDD_touch **−21.16%**,
  bootstrap P(pass)=14.9% < 50%, P(ruin)=78.2% > 5%. KILL on all four criteria.
  Notably the edge is negative BEFORE costs (double-leg drag quantified but not the killer).
  Venue caveat recorded: needs a spot leg → not executable on perp-only Propr
  (HyroTrader spot+perp only).
- [ ] **Candidate #3 — beta-stripped funding-carry hedge** (sequential after #2; must state delta vs deleted blend).
- [ ] **Data acquisition** — Hyperliquid 1h top-coin history in parallel (cheap, same venue, unlocks #4 lead-lag).

## 🔴 HIGH PRIORITY (next steps)

### 1. Add trade direction lines to portfolio plots ⏳ IN PROGRESS
**Status:** attempted previously, file corruption occurred — never finished
**Goal:** lines connecting entry/exit, colored by P&L (green win / red loss), backtesting.py style
**Location:** `vectorflow/visualization/plotters.py` → `_plot_single_portfolio()`
**Effort:** ~30min

### 2. Fix multi-timeframe data loading for single-TF strategies
**Problem:** strategies needing only `primary_timeframe` still load every timeframe
**Impact:** large performance hit (1m/5m/15m/30m/1h/4h/1d/1w loaded needlessly)
**Solution:** check `strategy.needs_multi_timeframe()`; load primary only when false
**Location:** `vectorflow/cli.py` → `load_data()`
**Effort:** ~1h

### 3. Validate Path Monte Carlo actually uses the path method
**Issue:** user observed "Parameter Monte Carlo" output when selecting "Path Randomization Monte Carlo"
**Check:**
  - confirm `run_path_randomization_mc()` is called (not `run_monte_carlo_analysis()`)
  - confirm the plot shows equity paths, not parameter distributions
  - test with an existing strategy
**Effort:** ~30min testing

### 4. Buy-and-hold benchmark in the summary output
**Why:** users need automatic comparison to know whether the strategy beats B&H
**Note:** a hold benchmark exists in `vectorflow/validation/walk_forward.py:186` (WF-window comparison),
but there is no B&H line in the main backtest summary.
**Location:** summary printer in `vectorflow/cli.py`
**Effort:** ~15min

---

## 🟡 MEDIUM PRIORITY

### 5. Interactive validation checklist CLI
**Status:** partially superseded — `vectorflow/validation/__main__.py` now provides a validation CLI,
and `quant_validator.py` implements OOS split, block-bootstrap MC, barrier MC and stress tests.
**Remaining:** a guided pre-flight checklist across data quality / logic / optimization / robustness
**Effort:** ~3h

### 6. Dashboard UI
**Status:** still open — `vectorflow/visualization/dashboard.py` does not exist.
**Note:** a synthetic live-account HTML export lives in `hyperbot/monitoring/account.py` (not real data).
**Goal:** Streamlit/Dash with live portfolio monitoring + interactive parameter tuning
**Effort:** ~8-10h

---

## 🟢 LOW PRIORITY

### 7. Documentation expansion
- quickstart guide in README
- strategy development tutorial
- working `examples/` demos
**Effort:** ~3-4h

---

## 🧹 CLEANUP / STALE

### hyperbot
- [ ] `hyperbot/execution/venues/bybit_executor.py` — correct venue for **HyroTrader** (own Bybit account,
      API + bots welcome), **wrong venue for Propr**. Document the venue boundary or split it out.
- [ ] `artifacts/live_monitoring_dashboard.html` — labelled "live" but is synthetic; relabel or delete
- [ ] `artifacts/backtest_vs_live_reconciliation.html` — same: `--demo` synthetic, relabel
- [x] ~~`hyperbot/execution/nodes/pca_sprinter_node.py`~~ — resolved 2026-09-19: the node, its
      `pca_sprinter` strategy and the `pca_dispersion` alpha it wrapped were deleted (METHODOLOGY §8.1.2)
- [x] ~~`scripts/run_nautilus_hyperliquid_node.py`~~ — resolved 2026-09-19: dead launcher (raises
      `NotImplementedError` by construction), deleted (ARCHITECTURE_REVIEW §5d)
- [ ] `scripts/generate_nautilus_tearsheet.py:183` — mislabels a vectorized simulation as
      `ProprCppiDispersionStrategy`; the Nautilus class is never executed there
- [ ] `plots/propr_classic_1step_validation.png` — generated ad-hoc, no committed generator script

### vectorflow
- [ ] `setup.py` **exists**; reconcile it with `pyproject.toml` (duplicate packaging config)
- [ ] Remove dead references to deleted strategies in docs/README
      (removed: `liquidation_flush`, `paa`, `risk_parity`, `supertrend_kalman`, `vaa`, `xsm`, `stddev_grid`)
- [ ] Consolidate the two CPPI wrapper implementations
      (`compute_propr_cppi_allocations` vs `dynamic_gear_walk`) — asymmetric tolerance-band handling
      is a backtest/live drift hazard

### repo
- [ ] `tmp_oos_check.py` at repo root — stray scratch file, confirm and remove

---

## ✅ COMPLETED

### 2026-09-15 — correctness + honesty pass (all verified by execution)
- [x] Corrected Propr 1-Step defaults (`prop_firm_multi_factor.py`): 6% static / 3% daily / 10% target / $25k
- [x] Corrected `PROP_DAILY_LOSS_DEFAULT` 0.05 → 0.03 in `quant_validator.py`
- [x] Real Bybit VIP-0 taker fee applied codebase-wide: `0.0004` → `0.00055` (slippage untouched)
- [x] Closed the auto-CPPI footgun — `use_cppi` is now explicit opt-in; config declares `use_cppi: true`
- [x] Fixed cost-propagation bug in `intraday_brackets.py` — fees now actually reduce equity
      (fee sweep is monotonic: 206% → 184% → 164% → 46% across 0×/1×/2×/10× cost)
- [x] Corrected the funding comment: measured **−25.7%/3y (≈−9.4%/yr)** at unit gross — excluding
      funding is *optimistic*, not conservative
- [x] Built a clean Nautilus backtest of the actual Propr strategy
      (`hyperbot/backtest/propr_backtest.py`; the 14-line launcher
      `scripts/run_propr_nautilus_backtest.py` was **deleted 2026-09-19** as an exact duplicate --
      use `python -m hyperbot.backtest.propr_backtest`)
- [x] Restructured `hyperbot/` into layers:
      `strategies/` · `execution/{venues,nodes}/` · `backtest/` · `validation/` · `monitoring/`
- [x] Verified Propr beta endpoint reachable + characterized auth surface (401 on all protected routes)

### 2025-11-30
- [x] Path Monte Carlo integration into CLI
- [x] Data loading fix — only config-specified CSVs are loaded
- [x] Import fixes — walk-forward moved from `optimization` to `validation`

### Earlier
- [x] Project restructuring (Google conventions)
- [x] Portfolio builder auto-discovery
- [x] Grid search optimization
- [x] Parameter Monte Carlo sensitivity analysis
- [x] Comprehensive visualization system
- [x] Validation engine: OOS split, stationary block bootstrap, prop barrier MC, stress tests
      (`vectorflow/validation/quant_validator.py`)

---

## 📝 NOTES

### Monte Carlo naming
- **Parameter sensitivity**: vectorbt parameter grids in tier-1 files + `--grid` walk-forward in the battery
- **Path MC** (`vectorflow/validation/path_randomization.py`) — sequence dependency

### Data loading order
1. `config.csv_path` (root)
2. `config.parameters.csv_path` (fallback)
3. auto-discover `data/*.csv` (last resort)

### Venue boundary (important)
| Firm | Venue | API | Bot policy |
|---|---|---|---|
| **Propr** | Hyperliquid (A/B book) | Propr REST + WS, `pk_live_` | Explicitly allowed (§14) |
| **HyroTrader** | own Bybit account | Bybit API | Bots welcome |
| Breakout (Kraken) | proprietary terminal | no public API | — |

`bybit_executor.py` serves HyroTrader. Propr needs its own adapter.
