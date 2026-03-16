# NautTrader

Un framework de trading algorithmique haute performance basé sur [NautilusTrader](https://nautilustrader.io/) pour le backtesting et le trading en direct de stratégies avec une gestion des risques de qualité institutionnelle.

## Vue d'ensemble

NautTrader est un système de trading modulaire et piloté par la configuration, conçu pour :
- **Développement de stratégies** : Implémenter des stratégies de trading avec une séparation claire des responsabilités
- **Backtesting** : Backtesting piloté par des événements avec des modèles de remplissage réalistes et des structures de frais
- **Gestion des risques** : Contrôles des risques conformes FTMO (limites de perte journalière, drawdown maximum)
- **Analyse de portefeuille** : Métriques de performance complètes et génération de tearsheets
- **Optimisation** : Optimisation bayésienne des hyperparamètres avec Optuna

## Architecture

```
nauttrader/
├── src/
│   ├── strategies/          # Implémentations des stratégies de trading
│   │   ├── bollinger_keltner_squeeze.py  # Breakout de compression de volatilité
│   │   ├── stoch_rsi_ftmo.py             # StochRSI avec risque FTMO
│   │   └── volatility_breakout.py        # Dimensionnement Kelly + ciblage vol
│   ├── models/              # Modèles de frais et définitions d'instruments
│   │   ├── ftmofee.py       # Modèle de frais multi-actifs (forex/crypto)
│   │   └── simplefee.py     # Modèle de frais en pourcentage plat
│   ├── utils/               # Utilitaires et aides
│   │   ├── stats.py         # Statistiques de performance et traçage
│   │   ├── conversion.py    # Conversions de format de données
│   │   └── risk.py          # Calculs de dimensionnement de position
│   └── data.py              # Chargement des données et manipulation CSV
├── config/
│   ├── strategies/          # Configurations YAML spécifiques aux stratégies
│   └── defaults.yaml        # Valeurs de configuration par défaut
├── scripts/                 # Utilitaires de téléchargement de données
├── run.py                   # Script principal de backtesting
└── optimize.py              # Optimisation des hyperparamètres
```

## Fonctionnalités

### Stratégies implémentées

1. **Bollinger-Keltner Squeeze**
   - Détecte la compression de volatilité (BB à l'intérieur de KC)
   - Entre en breakout avec dimensionnement de position basé sur l'ATR
   - Gestion des risques conforme FTMO (5% journalier, 10% total)
   - Sortie partielle à 1.5x ATR comme objectif de profit

2. **StochRSI avec risque FTMO**
   - Signaux de croisement StochRSI
   - Trading basé sur les sessions (8:00-20:00 UTC)
   - Filtrage des weekends
   - Stops loss basés sur l'ATR

3. **Volatility Breakout (Optimisé pour prop-firm)**
   - Dimensionnement de position par critère de Kelly (fractionnel)
   - Ciblage de volatilité et détection de régime
   - Sorties basées sur le temps
   - Limites compatibles prop-firm (0.5%/trade, 1%/jour)

### Gestion des risques

- **Limite de perte journalière** : 5% max de perte journalière (standard FTMO)
- **Drawdown total** : 10% max de drawdown total
- **Dimensionnement de position** : Dimensionnement basé sur le risque avec stops ATR
- **Filtres de session** : Trader uniquement pendant les heures liquides
- **Support des instruments** : Forex, crypto, matières premières

### Modèles de frais

- **Modèle de frais FTMO** : Spreads et commissions réalistes par symbole
- **Modèle de frais simple** : Pourcentage plat configurable
- Support multi-actifs (paires forex, perps crypto)

## Démarrage rapide

### Prérequis

```bash
pip install -r requirements.txt
```

### Lancer un backtest

```bash
python run.py config/strategies/squeeze.yaml
```

### Optimiser les paramètres de stratégie

```bash
python optimize.py config/strategies/volatility_breakout.yaml --n-trials 100
```

## Configuration

Les stratégies sont configurées via des fichiers YAML :

```yaml
# config/strategies/my_strategy.yaml
strategy:
  module: src.strategies.my_strategy
  class: MyStrategy
  config_class: MyStrategyConfig
  params:
    risk_per_trade: 0.01
    max_daily_loss_pct: 0.05

instruments:
  - symbol: BTCUSDT
    timeframe: 15m
    data: data/BTCUSDT_15m.csv
    autodownload:
      market: crypto
      symbol: BTC/USDT
      days: 90
      exchange: binance

venues:
  - name: SIM
    type: hedging
    balance: 100000.0
    currency: USDT
```

Si `data` est manquant et `autodownload` est présent, le runner appellera automatiquement les téléchargeurs existants :

- `market: crypto` utilise le téléchargeur CCXT (`exchange` par défaut à `binance`)
- `market: forex` utilise le téléchargeur Dukascopy
- `timeframe` par défaut au timeframe de l'instrument
- `output` peut remplacer le répertoire où le CSV est écrit

## Philosophie de structure du projet

- **Modularité** : Chaque module a une seule responsabilité
- **Piloté par la configuration** : Configs YAML pour stratégies, instruments, venues
- **Chargement dynamique** : Stratégies importées à runtime via les chemins de modules
- **Fail fast** : Pas de fallbacks avec des données mock, les erreurs se propagent immédiatement
- **Template Method** : Les classes de base définissent la structure, les sous-classes implémentent la logique

## Dépendances

- **NautilusTrader** : Framework de trading haute performance
- **Pandas** : Manipulation et analyse de données
- **NumPy** : Calculs numériques
- **PyYAML** : Parsing des fichiers de configuration
- **Optuna** : Optimisation bayésienne des hyperparamètres

## Licence

Licence MIT - Voir le fichier LICENSE pour les détails

## Avertissement

Ce logiciel est uniquement à des fins éducatives et de recherche. Le trading d'instruments financiers comporte un risque significatif. Les performances passées ne garantissent pas les résultats futurs.
