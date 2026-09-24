# VectorFlow & Hyperbot

Plateforme quantitative institutionnelle en architecture découplée à deux tiers pour la recherche d'alpha, l'optimisation paramétrique et le déploiement en direct avec contrôle des barrières de risque.

> [!IMPORTANT]
> **Garde-fous & Invariants** — Tout agent et contributeur doit respecter strictement [`AGENTS.md`](AGENTS.md) et [`METHODOLOGY.md`](METHODOLOGY.md).  
> Invariants non négociables :
> 1. **Zéro fabrication** : Chaque métrique, ratio de Sharpe ou valeur de drawdown rapportée doit provenir directement de l'exécution active du code.
> 2. **Rapport d'échec direct** : Tout échec de stress test, ablation ou rupture de barrière doit être reporté comme un échec (aucune inversion narrative).
> 3. **Réalisme d'exécution & Lag causal** : Tout signal exécuté doit inclure un lag réaliste (`.shift(1)` ou fill sur `open[t+1]`). Une protection (stop-loss, circuit breaker, CPPI) ne peut être annoncée que si elle est activement simulée dans le moteur.
> 4. **Précision statistique** : Ne pas confondre IID bootstrap et Block Bootstrap stationnaire (Politis & Romano 1994).

---

## Architecture à Deux Tiers

Le projet sépare rigoureusement la recherche d'alpha vectorisée du moteur d'exécution événementielle et de vérification institutionnelle :

```mermaid
graph TD
    A[Données Historiques & Live CCXT / Hyperliquid] --> B[Tier 1: VectorFlow Research Lab]
    B -->|Hypothèses & Paramètres Éprouvés| C[Tier 2: Hyperbot Execution & Verification]
    B --> D[VectorBT: Grilles, Facteurs, Sweeps 40+ Actifs]
    C --> E[NautilusTrader: Moteur Événementiel Sub-Seconde]
    C --> F[Live Gateways: Bybit V5 & Hyperliquid L1]
    C --> G[Reconciliation: Écart Live vs Backtest]
```

### 1. Tier 1 : `vectorflow` (Laboratoire de Recherche VectorBT)
- **Rôle** : Exploration de facteurs, criblage cross-sectionnel haute largeur ($40+$ actifs), balayage paramétrique et validation statistique rapide.
- **Moteur** : **VectorBT**.
- **Sémantique d'exécution** : Remplissage vectorisé au niveau barre avec décalage causal strict (`.shift(1)`), friction modélisée proportionnellement aux transactions (`fee_rate + slippage`).
- **Structure** :
  ```
  vectorflow/
  ├── backtest/      # BacktestRunner canonique (`python -m vectorflow.backtest`), ablation, métriques
  ├── core/          # Configuration, data loader, registre statique, chemins, CPPI canonique (cppi.py), contrats
  ├── strategies/    # 4 stratégies enregistrées avec signatures vbt.Portfolio
  ├── optimization/  # Grid search exhaustif et Monte Carlo paramétrique
  ├── validation/    # Block-bootstrap stationnaire, purged CV / CPCV, DSR / PBO, régimes, latence & friction, brackets intraday
  ├── visualization/ # Indicateurs graphiques et tracés Plotly
  └── utils/         # stats.py (Sharpe/Sortino/MaxDD canoniques), métriques de portefeuille, validateur de config
  ```

### 2. Tier 2 : `hyperbot` (Exécution & Vérification Institutionnelle NautilusTrader)
- **Rôle** : Nœud de trading live sous contraintes de prop firm, disjoncteurs Start-of-Day (SOD) en temps réel, simulation d'ordres réalistes et audit de réconciliation balance live.
- **Moteur** : **NautilusTrader** (C-level event-driven engine, voir [`docs/NAUTILUS_NATIVE_ARCHITECTURE.md`](docs/NAUTILUS_NATIVE_ARCHITECTURE.md)).
- **Sémantique d'exécution** : Fills événementiels au tick/barre, ordres limites/IOC, modélisation fine du carnet d'ordres, disjoncteur SOD (-80 bps à -220 bps de l'équité à 00:00 UTC), et barrière statique absorbante (arrêt immédiat sur plancher $23,500).
- **Structure** :
  ```
  hyperbot/
  ├── strategies/    # target_weight.py : stratégie Nautilus générique (signal + ExecutionPolicy partagés)
  ├── backtest/      # target_weight_harness.py : backtest Nautilus de n'importe quel RunSpec
  ├── execution/     # Nœuds live (nodes/), venues Bybit V5 / Propr (venues/)
  ├── monitoring/    # Snapshot de compte, payout / risque de ruine
  └── validation/    # Vérification statistique des sorties Nautilus, réconciliation balance live
  ```

### 3. Périphérie
  ```
  config/            # YAML par stratégie (validation Pydantic fail-closed)
  scripts/           # Outils exécutables (à plat) ; research/ = expériences one-shot ; archive/ = non exécutables (modules supprimés)
  tests/             # Suite pytest
  reports/           # Artefacts d'audit trackés (JSON / MD)
  plots/, artifacts/ # Sorties générées (gitignorées sauf plots/signal_composite.json)
  docs/              # Spécifications, primer de recherche, notes
  ```

---

## Comparaison des Moteurs & Sémantique

| Propriété | Tier 1 : VectorBT (`vectorflow`) | Tier 2 : NautilusTrader (`hyperbot`) |
|---|---|---|
| **Objectif principal** | Génération d'hypothèses, tri factoriel, grilles d'optimisation | Exécution temps réel, barrières prop firm, vérification institutionnelle |
| **Résolution temporelle** | Barres discrètes (1h, 1d) vectorisées en matrices NumPy | Événements asynchrones sub-milliseconde, ticks & barres OHLCV |
| **Exécution & Fills** | `from_orders(..., size_type="targetpercent")` décalé de 1 barre | Machine à états d'ordres (Submitted, Accepted, Filled), slippage IOC |
| **Gestion des barrières** | Simulation de trajectoires post-hoc (Monte Carlo) | Disjoncteur actif au sein de la boucle de trading (`on_quote_tick`) |
| **Friction & Coûts** | Modèle linéaire sur notionnel tradé (0.04% fee + 0.01% slip) | Tiers de frais maker/taker d'échange, slippage empirique au tick |
| **Source de Vérité** | Équité théorique de recherche | Balance réelle de compte et réconciliation post-session |

---

## Installation

Prérequis : **Python ≥ 3.12**.

```bash
pip install -e .
# ou
pip install -r requirements.txt
```

> [!WARNING]
> **Contrainte Plotly** : `plotly` doit impérativement rester en `< 6`. VectorBT enregistre un thème interne qui référence `scattermapbox`, retiré dans Plotly 7. La contrainte est fixée dans `pyproject.toml` et `requirements.txt`.

---

## Démarrage Rapide

### Nouvelle stratégie en 3 étapes (moteur exact `vectorflow.sim`, METHODOLOGY §9)

1. Écrire une fonction signal causale dans `vectorflow/sim/signals.py` (modèle : `ts_trend_signal`) et l'ajouter à `SIGNALS`.
2. Copier `config/runs/ts_trend_4h.yaml`, pointer `strategy:` dessus ; ajouter un bloc `prop:` pour un challenge.
3. `python -m vectorflow.sim <run> --screen` (itérer avec `--set clé=valeur`), puis `python -m hyperbot.validation.parity <run>`.

### Recherche & Backtest VectorFlow (Tier 1)

```bash
# Lancement interactif (sélection de la stratégie et de l'horizon)
python main.py

# Backtest rapide d'une stratégie
python main.py daily_multi_factor
python main.py adaptive_trend_reversion --demo

# Pipeline de validation quantitative complet (OOS + Monte Carlo + Walk-Forward)
python main.py daily_multi_factor --full

# Validation quantitative institutionnelle
python -m vectorflow.validation residual_fip_multi_factor --simulations 1000
```

### Exécution & Monitoring Hyperbot (Tier 2)

```bash
# Dashboard de monitoring live en mode console (Rich TUI)
python -m hyperbot.monitoring.account --equity 29715.35

# Parité recherche vs NautilusTrader sur un RunSpec (config/runs/*.yaml)
python -m hyperbot.validation.parity propr_prop_firm_mf
# Suite de vérification (bootstrap stationnaire, OOS, null test) sur Nautilus
python -m hyperbot.validation.verification propr_prop_firm_mf

# Réconciliation live vs backtest théorique
python -m hyperbot.validation.reconciliation --demo
```

---

## Stratégies Enregistrées

Toutes les stratégies VectorFlow sont enregistrées statiquement dans le registre canonique unique [`vectorflow/strategies/__init__.py`](vectorflow/strategies/__init__.py) (`STRATEGIES`). [`vectorflow/core/portfolio_builder.py`](vectorflow/core/portfolio_builder.py) lie ce **même objet** — il n'existe aucun dictionnaire dupliqué ni alias `STRATEGY_REGISTRY` (contrat détaillé : [`METHODOLOGY.md`](METHODOLOGY.md) §8.1).

| Identifiant | Fichier Source | Thème & Logique Quantitative |
|---|---|---|
| `adaptive_trend_reversion` | [`vectorflow/strategies/adaptive_trend_reversion.py`](vectorflow/strategies/adaptive_trend_reversion.py) | Vitesse de Kalman (Ernie Chan) + KAMA + Connors Flush RSI(2) + Carry |
| `daily_multi_factor` | [`vectorflow/strategies/daily_multi_factor.py`](vectorflow/strategies/daily_multi_factor.py) | Facteurs cross-sectionnels (momentum, funding slope, vol) sur 10 perps |
| `prop_firm_multi_factor` | [`vectorflow/strategies/prop_firm_multi_factor.py`](vectorflow/strategies/prop_firm_multi_factor.py) | Multi-facteurs + dimensionnement dynamique CPPI pour barrières prop firm |
| `residual_fip_multi_factor` | [`vectorflow/strategies/residual_fip_multi_factor.py`](vectorflow/strategies/residual_fip_multi_factor.py) | Momentum résiduel purgé du bêta + filtre Frog-In-The-Pan + gouvernance de corrélation + deadband d'inertie |

Cinq stratégies (`emerald_reversion`, `pca_dispersion`, `pivot_trend`, `ts_momentum`, `diversified_hold`) ont été **retirées** du registre après mesure : voir [`METHODOLOGY.md`](METHODOLOGY.md) §8.1.2 pour les chiffres de falsification et les artefacts concernés.

Côté NautilusTrader, une seule stratégie générique ([`hyperbot/strategies/target_weight.py`](hyperbot/strategies/target_weight.py)) exécute n'importe quel signal de `vectorflow/sim/signals.py`.

---

## Configuration

Toutes les configurations sont centralisées dans le dossier unique [`config/`](config/) :

```
config/
├── adaptive_trend_reversion.yaml
├── daily_multi_factor.yaml
├── propr_classic_1step.yaml
├── prop_firm_multi_factor.yaml
└── residual_fip_multi_factor.yaml
```

Guide détaillé des hyperparamètres : [`config/CONFIG_GUIDE.md`](config/CONFIG_GUIDE.md).

---

## Tests & Régression

Exécution de la suite de tests complète :

```bash
pytest -q
```

Tests ciblés :
```bash
# Validation du laboratoire VectorFlow
pytest tests/test_daily_multi_factor.py tests/test_residual_fip_multi_factor.py -q

# Validation du moteur NautilusTrader & Live
pytest tests/test_propr_cppi_nautilus.py tests/test_nautilus_verification.py tests/test_propr_executor.py -q

# Validation du registre et de la résolution de configuration
pytest tests/test_refactored_core.py -q
```

---

## Documentation de Référence

- [`AGENTS.md`](AGENTS.md) — Règles fondamentales, invariants et protocole zéro fabrication.
- [`METHODOLOGY.md`](METHODOLOGY.md) — Méthodologie quantitative, critères d'ablation et contrats d'implémentation (§8).
- [`ARCHITECTURE_REVIEW.md`](ARCHITECTURE_REVIEW.md) — Revue d'architecture et état de la dette technique.
- [`docs/RESEARCH_PRIMER.md`](docs/RESEARCH_PRIMER.md) — Primer générique de recherche quantitative (pipeline, signaux, sizing).
- [`docs/NAUTILUS_NATIVE_ARCHITECTURE.md`](docs/NAUTILUS_NATIVE_ARCHITECTURE.md) — Spécification d'architecture native NautilusTrader & Hyperbot.
- [`docs/QUANTITATIVE_AUDIT_REPORT.md`](docs/QUANTITATIVE_AUDIT_REPORT.md) — Rapport d'audit quantitatif et de robustesse.
- [`docs/PROPFIRM_HYPERLIQUID_EXECUTION_SPEC.md`](docs/PROPFIRM_HYPERLIQUID_EXECUTION_SPEC.md) — Spécification d'exécution institutionnelle Hyperliquid.
- [`TODO.MD`](TODO.MD) — Feuille de route et suivi des développements.

---

## Licence

MIT (voir [`pyproject.toml`](pyproject.toml)).
