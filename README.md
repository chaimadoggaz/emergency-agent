# Agent IA pour les urgences hospitalières

Projet universitaire d’agent IA intégré pour la gestion des urgences hospitalières.
Le système fonctionne sur des données simulées afin d’aider à la décision et ne
constitue pas un outil de diagnostic médical réel.

## Organisation du projet

```text
emergency-agent/
├── README.md
├── requirements.txt
├── PREDICATES.md
├── INTERFACES.md
├── .gitignore
├── data/                 # Données de simulation
│   ├── scenarios/
│   ├── tabular/
│   └── timeseries/
├── env/                  # M1 : modèle de données, état, événements
├── logic/                # M2 : base de connaissances, unification, résolution
├── ml/                   # M3 : Machine Learning
├── dl/                   # M4 : Deep Learning
├── planning/             # M5 : search.py et planner.py
├── agent/                # Intégration : agent.py et boucle principale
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

## Règles Git

- La branche `main` doit toujours rester fonctionnelle.
- Chaque membre travaille sur sa propre branche :
  `m1-env`, `m2-logic`, `m3-ml`, `m4-dl`, `m5-search`.
- Toute fusion se fait via une Pull Request.
- Les commits restent petits et leurs messages sont clairs.
- Avant de commencer à travailler, exécuter `git pull origin main`.
- Chaque membre ne modifie que le dossier qui lui est attribué.