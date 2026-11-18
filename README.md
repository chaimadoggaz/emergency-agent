# Agent IA pour les urgences hospitalières

Projet universitaire d’agent IA intégré pour la gestion des urgences hospitalières.
Le système fonctionne sur des données simulées afin d’aider à la décision et ne
constitue pas un outil de diagnostic médical réel.

## Organisation du projet

```text
emergency-agent/
├── README.md
├── requirements.txt
├── contracts.md
├── .gitignore
├── data/                 # Données de simulation
│   ├── scenarios/
│   ├── tabular/
│   └── timeseries/
├── environment/          # M1 : modèle de données, état, événements
├── logic/                # M2 : base de connaissances, unification, résolution
├── ml/                   # M3 : Machine Learning
├── dl/                   # M4 : Deep Learning
├── search/               # M5 : recherche
├── planning/             # M5 : planificateur
├── agent/                # M1 : intégration et boucle principale
├── tests/
├── demo/
└── report/
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
# Windows :
# .venv\Scripts\activate
pip install -r requirements.txt
```

## Lancer l'interface minimale

Depuis la racine du projet :

```bash
python -m agent data/scenarios/scenario1.json
```

Pour appliquer un événement JSON après le chargement du scénario :

```bash
python -m agent data/scenarios/scenario1.json --event event.json
```

L'interface affiche le temps courant et les faits générés. Les modules ML/DL,
la base de connaissances, la recherche et le planning seront branchés dans la
boucle d'intégration au fur et à mesure de leur implémentation.

## Interface visuelle

L'interface Streamlit accepte n'importe quel fichier `.json` respectant le
format décrit dans [contracts.md](contracts.md), et pas uniquement les
scénarios inclus dans `data/scenarios/`.

```bash
streamlit run app.py
```

## Règles Git

- La branche `main` doit toujours rester fonctionnelle.
- Chaque membre travaille sur sa propre branche :
  `m1-env`, `m2-logic`, `m3-ml`, `m4-dl`, `m5-search`.
- Toute fusion se fait via une Pull Request.
- Les commits restent petits et leurs messages sont clairs.
- Avant de commencer à travailler, exécuter `git pull origin main`.
- Propriétaires des dossiers : M1 (`environment/`, `agent/`), M2 (`logic/`),
  M3 (`ml/`), M4 (`dl/`), M5 (`search/`, `planning/`).