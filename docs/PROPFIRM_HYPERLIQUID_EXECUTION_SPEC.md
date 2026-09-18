# Technical Specification: Nautilus-Native Prop Firm Execution Bridge
**Integrating `VectorBTMasterclass` Alpha with `hyperbot_skeleton` Runtime**

* **Document Version:** 1.0.0  
* **Date:** September 2026  
* **Target Environment:** Hyperliquid L1 Perps / Propr Classic 1-Step ($25,000 / $50,000)  
* **Audience:** Quantitative Researchers, Execution Engineers, Risk Officers.

---

## 1. Executive Summary & Zero-Duplication Policy

This specification unifies the quantitative alpha research in **`VectorBTMasterclass`** with the production execution architecture in **`hyperbot_skeleton`** without duplicating code, clients, or risk state.

### Core Architectural Principle
```
┌────────────────────────────────────────────────────────┐
│             VectorBTMasterclass (Research Lab)         │
│                                                        │
│  • Historical 1h/1d datasets & funding rates           │
│  • Cross-sectional Bayesian Shrunk IC pipeline         │
│  • Sortino Downside Semi-Variance Risk Parity          │
│  • CPPI Dynamic Gearing calibration & barrier models   │
│  • Stationary Block Bootstrap validation (Politis)     │
│  • Parametric configuration: config/propr_classic_1step│
└───────────────────────────┬────────────────────────────┘
                            │ Exports pure functional logic
                            │ (no execution code)
                            ▼
┌────────────────────────────────────────────────────────┐
│            hyperbot_skeleton (Execution Runtime)       │
│                                                        │
│  • NautilusTrader 1.228.0 Rust-native Hyperliquid SDK │
│  • Agent Wallet authentication & transaction signing  │
│  • Real-time WebSocket streaming (allMids, fills)     │
│  • StrategyRiskGate & pre-emptive KillSwitch           │
│  • DecisionJournal immutable audit logging             │
│  • Preflight verification, paper & live TradingNode   │
└────────────────────────────────────────────────────────┘
```

### Anti-Duplication Pledge
1. **No custom Hyperliquid client**: We do NOT write a separate REST or WebSocket client in `VectorBTMasterclass`. We use `hyperbot_skeleton`'s official NautilusTrader Rust-backed Hyperliquid adapter.
2. **No shadow portfolio ledger**: Position state, margin, equity, and order fills are authoritative only inside Nautilus's `self.portfolio` and `self.cache`.
3. **No dual risk engines**: Propr's 6% static floor and 3% daily limit are enforced directly through `hyperbot_skeleton`'s `StrategyRiskGate` and `KillSwitch`.

---

## 2. Architectural Ideas Borrowed from `hyperbot_skeleton`

A code review of `hyperbot_skeleton` identifies five institutional design patterns that directly solve our execution and compliance requirements:

### Pattern 1: Strategy-Risk Separation (`StrategyRiskGate`)
* **Reference**: `hyperbot_skeleton/src/hyperbot/risk/strategy_gate.py`
* **Mechanism**: Alpha strategies never submit orders directly. A strategy emits a pure `Signal`. The `StrategyRiskGate` intercepts the signal and checks it against an official `ExposureSnapshot` projected from Nautilus's verified portfolio state before any order is constructed.

### Pattern 2: Causal Intent vs Order Lifecycle
* **Reference**: `hyperbot_skeleton/src/hyperbot/strategies/causal_daily_sma.py`
* **Mechanism**: Decisions made at bar $t$'s close remain `_PendingIntent` objects until the exact open of bar $t+1$. This guarantees that simulated fills in backtests match live order submission with zero lookahead bias.

### Pattern 3: Immutable Decision Journaling (`DecisionJournal`)
* **Reference**: `hyperbot_skeleton/src/hyperbot/storage/decision_journal.py`
* **Mechanism**: Every decision—whether executed, skipped due to deadband drift, or blocked by the risk gate—is appended to an immutable JSONL journal (`DecisionRecord`). This provides complete provenance for every trading tick and prop firm compliance audit.

### Pattern 4: Pre-Emptive Kill Switch & Breaker
* **Reference**: `hyperbot_skeleton/src/hyperbot/risk/kill_switch.py`
* **Mechanism**: Real-time evaluation of `daily_loss_limit_bps` and `intraday_drawdown_limit_bps`. It operates with in-memory thresholds that pre-empt exchange-level liquidations.

### Pattern 5: Strict Preflight & Hash-Locked Configuration
* **Reference**: `hyperbot_skeleton/src/hyperbot/live/preflight.py`
* **Mechanism**: Before any node can run in paper or live mode, preflight checks verify the SHA-256 hash of the strategy parameters, ensuring that uncommitted code or untested parameter changes cannot execute with capital.

---

## 3. Mapping Propr Classic 1-Step to `hyperbot_skeleton` Risk Gates

The Propr Classic 1-Step rules map directly into `hyperbot.risk.policy.RiskConfig`:

| Propr Rule | Rule Specification | `hyperbot_skeleton` Configuration | Implementation Behavior |
| :--- | :--- | :--- | :--- |
| **Static Floor** | -6.0% fixed floor ($23,500 on $25k) | `cppi_floor = 23500.0`, `cushion_multiplier = 5.0`, `gear_cap = 0.40` | Handled at 00:00 UTC rebalance: exposure scales down as $(E_d - \$23,500)/E_d \to 0$. Single-day loss cannot touch the floor. |
| **Daily Loss Limit** | -3.0% of start-of-day balance (equity touch) | `daily_loss_limit_bps = 220` (-2.20%) | **Pre-emptive Breaker**: Leaves an **80 bps safety buffer**. If equity drops -2.20% from 00:00 UTC, the kill switch trips and flattens all positions via IOC. |
| **Flash Crash Buffer** | Rapid intraday liquidation cascades | `intraday_drawdown_limit_bps = 250` (-2.50%) | Secondary hard stop. If mark price spikes trigger a -2.50% drop within any rolling intraday window, all trading halts immediately. |
| **Data Freshness** | Stale price / WebSocket disconnect | `max_data_lag_seconds = 60` | If no tick is received for > 60 seconds, new orders are blocked and an alert is dispatched. |
| **Execution Friction** | Turnover churn control | `rebalance_tolerance = 0.05` (5.0%) | Deadband filter: positions are adjusted if and only if $|w_{\text{target}} - w_{\text{current}}| > 5.0\%$. |

---

## 4. The Unified Execution Contract

### 4.1 Interface Between Projects

To prevent code duplication, `VectorBTMasterclass` will expose a clean, zero-dependency functional module:

```python
# File: vectorflow/strategies/prop_firm_multi_factor.py
def generate_propr_cppi_allocations(
    closes_panel: pd.DataFrame,          # (T, 10) daily close prices
    funding_panel: pd.DataFrame,         # (T, 10) 8h funding rates
    current_equity: float,               # Live floating equity E_d
    sod_equity: float,                   # Equity at 00:00 UTC open
    params: dict,                        # Calibrated parameters from config
) -> dict[str, float]:
    """
    Pure functional allocation generator.
    Calculates CPPI dynamic gear g_d and Sortino risk parity target weights.
    Returns: dict mapping symbol -> target_percent (e.g. {'BTCUSDT': 0.08, 'SOLUSDT': 0.12})
    """
```

### 4.2 Nautilus Strategy Wrapper in `hyperbot_skeleton`

In `hyperbot_skeleton/src/hyperbot/strategies/propr_cppi_dispersion.py`, we implement a standard Nautilus `Strategy`:

```python
from nautilus_trader.trading.strategy import Strategy
from nautilus_trader.model.data import Bar, BarType, QuoteTick
from nautilus_trader.model.enums import OrderSide, TimeInForce
from hyperbot.risk.strategy_gate import StrategyRiskGate
from hyperbot.storage.decision_journal import DecisionJournal

class ProprCppiDispersionStrategy(Strategy):
    """
    Nautilus strategy wrapper executing VectorFlow's DMFD + CPPI book.
    """
    def __init__(self, config: ProprStrategyConfig):
        super().__init__(config)
        self.risk_gate = StrategyRiskGate(config.risk_policy)
        self.journal = DecisionJournal(config.journal_path)
        self.sod_equity: float = 0.0

    def on_start(self):
        # Subscribe to daily bars and real-time tick quotes
        for instrument_id in self.config.instrument_ids:
            self.subscribe_bars(BarType.from_str(f"{instrument_id}-1-DAY-LAST-EXTERNAL"))
            self.subscribe_quote_ticks(instrument_id)
        
        self.sod_equity = float(self.portfolio.account(self.config.venue).balance_total())

    def on_bar(self, bar: Bar):
        """Fires at 00:00:05 UTC when the daily bar concludes."""
        # 1. Update SOD baseline
        current_equity = float(self.portfolio.account(self.config.venue).balance_total())
        self.sod_equity = current_equity

        # 2. Call VectorFlow pure allocation engine
        target_weights = generate_propr_cppi_allocations(
            closes_panel=self.get_historical_closes(),
            funding_panel=self.get_historical_funding(),
            current_equity=current_equity,
            sod_equity=self.sod_equity,
            params=self.config.vectorflow_params,
        )

        # 3. Apply 5% deadband tolerance band
        current_weights = self.get_current_portfolio_weights()
        rebalance_deltas = self.calculate_deltas(current_weights, target_weights, tolerance=0.05)

        # 4. Route orders through StrategyRiskGate
        for instrument_id, delta_notional in rebalance_deltas.items():
            decision = self.risk_gate.evaluate(...)
            self.journal.log_decision(...)
            if decision.allowed:
                self.submit_rebalance_order(instrument_id, delta_notional)

    def on_quote_tick(self, tick: QuoteTick):
        """
        HIGH-FREQUENCY RISK DAEMON (< 1ms reaction time).
        Continuously monitors mark equity against the 3.0% SOD daily limit.
        """
        current_equity = float(self.portfolio.account(self.config.venue).equity())
        sod_drawdown_bps = ((current_equity - self.sod_equity) / self.sod_equity) * 10_000.0

        if sod_drawdown_bps <= -self.config.risk_policy.daily_loss_limit_bps:
            # -2.20% SOD DRAWDOWN REACHED: EMERGENCY PRE-EMPTIVE FLATTEN
            self.emergency_flatten_book(reason=f"SOD drawdown breach: {sod_drawdown_bps:.1f} bps")
```

---

## 5. Reactivity & Execution Guarantees

By utilizing `hyperbot_skeleton`'s Nautilus architecture:

1. **Sub-Millisecond Risk Evaluation**:
   * `on_quote_tick` executes directly in memory inside the Nautilus event loop.
   * There is **zero HTTP polling latency**. Equity is recalculated on every price update received over the WebSocket.
2. **Atomic Flattening**:
   * `self.emergency_flatten_book()` issues batch IOC market orders with `reduce_only=True` and cancels all working orders in a single asynchronous batch request.
3. **Authoritative Accounting**:
   * Nautilus reconciles WebSocket fills against venue positions continuously (`LiveExecEngineConfig.reconciliation = True`).
   * No position state desynchronization can occur between our code and Hyperliquid.

---

## 6. Implementation Roadmap

```
Step 1: Export Strategy Adapter (in VectorBTMasterclass)
  └── Clean and export `generate_propr_cppi_allocations` in `vectorflow/strategies/prop_firm_multi_factor.py`.

Step 2: Implement Strategy in hyperbot_skeleton
  └── Create `src/hyperbot/strategies/propr_cppi_dispersion.py` importing the pure allocation logic.

Step 3: Configure Deployment TOML (in hyperbot_skeleton)
  └── Create `configs/propr_classic_1step.toml` with:
      - Capital: $25,000 / $50,000
      - Daily loss limit: 220 bps (-2.2%)
      - Static floor: $23,500
      - Cushion multiplier: 5.0, Gear Cap: 0.40

Step 4: Verification in Nautilus Sandbox & Hyperliquid Testnet
  └── Run `python -m hyperbot.live.run_paper --config configs/propr_classic_1step.toml`.
  └── Verify that the 00:00 UTC daily rebalance and real-time tick breaker function properly.

Step 5: Live Production Deployment on Propr / Hyperliquid
  └── Launch with Agent Wallet credentials on Hyperliquid Mainnet.
```

---
*Specification approved for execution architecture alignment between VectorBTMasterclass and hyperbot_skeleton.*
