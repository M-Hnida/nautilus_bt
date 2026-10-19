# VectorFlow & Hyperbot

Framework de recherche quantitative et moteur d'exécution événementiel pour cryptomonnaies (contrats perpétuels). Conçu pour éliminer le surapprentissage (*overfitting*) et garantir que les performances simulées se traduisent fidèlement en conditions réelles.

---

## Vue d'ensemble

La majorité des backtests échouent en production à cause du biais d'anticipation (*lookahead bias*), de frais d'échange sous-estimés, de l'absence de gestion des taux de financement (*funding rates*) et d'écarts d'exécution.

Ce projet résout cette problématique grâce à une **architecture à double moteur** partageant un même noyau de décision causal :

1. **VectorFlow (Tier Recherche) :** Criblage vectorisé haute performance via VectorBT couplé à un simulateur événementiel compilé avec Numba (JIT) pour l'exploration rapide des stratégies et la validation statistique.
2. **Hyperbot (Tier Exécution) :** Simulation événementielle sous NautilusTrader garantissant une parité comptable stricte (écart de capital ≤ 1e-6), une réconciliation ordre par ordre et une compatibilité directe avec l'exécution en direct.

---

## Points clés & Réalisme d'exécution

* **Parité double moteur :** La logique de signal et les décisions d'ordres (`policy_step`) s'exécutent sur le même algorithme compilé, assurant la cohérence exacte entre la recherche et la production.
* **Modélisation réaliste du marché :**
  * **Causalité stricte :** Les signaux sont évalués à la clôture de la barre et exécutés à la barre suivante ($t+1$). Aucun ordre exécuté sur la même barre.
  * **Financements perpétuels :** Décomptes exacts du *funding* (intervalles de 4h et 8h) appliqués sur la position pré-trade.
  * **Contraintes d'échange :** Prise en compte dynamique des frais maker/taker, modèles de glissement de prix (*slippage*), arrondis aux tailles de lots imposées et notionnels minimaux.
  * **Sans biais du survivant :** Données historiques intégrant les actifs délistés et filtrage temporel dynamique (*point-in-time*).
* **Batterie de validation statistique :**
  * Validation croisée combinatoire purgée (CPCV) pour prévenir le surapprentissage.
  * Ratio de Sharpe déflaté (DSR) pénalisant le nombre d'essais multiples.
  * Rééchantillonnage par blocs stationnaires (*bootstrap*) et simulations Monte Carlo calibrées sur les contraintes de gestion du risque (drawdown max, perte journalière).
  * Vérification sur période hors-échantillon (*Out-of-Sample*) verrouillée.

---

## Cycle de travail

1. **Exploration (Tier 1) :** Balayage rapide de grilles de paramètres et combinaisons d'actifs via VectorBT.
2. **Validation (Tier 2) :** Simulation exacte intégrant la mécanique complète de marché et la batterie de tests statistiques.
3. **Audit de parité :** Réconciliation automatique ordre par ordre entre VectorFlow et NautilusTrader pour valider le passage en production.

---

## Démarrage rapide

### Prérequis et installation

Nécessite **Python 3.12+** :

```bash
# Cloner le dépôt et se placer dans le dossier
git clone https://github.com/M-Hnida/nautilus_bt.git
cd nautilus_bt

# Installer les dépendances de recherche
pip install -e .

# Installer avec le support complet NautilusTrader
pip install -e .[nautilus]
```

### Commandes principales

```bash
# 1. Lancer le simulateur de recherche avec affichage écran
python -m vectorflow.sim config/runs/ts_trend_4h.yaml --screen

# 2. Exécuter la batterie de validation statistique (bootstrap, CPCV, Sharpe déflaté)
python -m vectorflow.validation config/runs/ts_trend_4h.yaml

# 3. Vérifier la parité exacte avec le moteur NautilusTrader
python -m hyperbot.validation.parity config/runs/ts_trend_4h.yaml

# 4. Lancer la suite de tests automatisés
pytest -q
```

---

## Technologies utilisées

* **Cœur de calcul :** Python 3.12+, Numba (compilation JIT), NumPy, Polars, Pandas
* **Moteurs de simulation :** VectorBT, NautilusTrader
* **Optimisation & Statistiques :** Optuna (optimisation bayésienne), SciPy, Statsmodels
* **Qualité & Tests :** Pytest, Ruff

---

## Licence

MIT
