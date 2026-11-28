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
├── data/                 # Données d'entraînement ML/DL
│   ├── labeled_data_for_ml/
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
├── demo/                 # Entrées de démonstration
│   ├── scenarios/        # États initiaux de l'hôpital
│   └── events/           # Événements JSON pour la CLI (--event)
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
python -m agent demo/scenarios/three_patients_one_critical.json
```

Pour appliquer un événement JSON après le chargement du scénario :

```bash
python -m agent demo/scenarios/three_patients_one_critical.json --event demo/events/new_critical_patient_p4.json
```

Les scénarios, les événements compatibles et leur format sont décrits dans
[demo/README.md](demo/README.md). Dans l'interface, un événement se saisit via
**Événements** (formulaires ou onglet **Importer JSON**).

## Interface visuelle

L'interface Streamlit accepte n'importe quel fichier `.json` respectant le
format décrit dans [contracts.md](contracts.md), et pas uniquement les
scénarios inclus dans `demo/scenarios/`.

```bash
streamlit run app.py
```

Pour tester le scénario C dans l'interface, importer
`demo/scenarios/single_patient_deterioration.json`, ouvrir **Événements**, choisir
**Mise à jour des constantes** pour `P2`, puis saisir FC `110`, TA `95` et
SpO2 `91`. Le nouveau plan doit transférer P2 vers `ICU1`.

Avec `full_hospital_12_patients.json`, les ressources du cycle initial sont occupées ou
indisponibles. Pour obtenir une nouvelle allocation après la détérioration de
P2, appliquer dans cet ordre, en revenant à **Événements** entre chaque action :

1. **Constantes** : P2, FC `110`, TA `95`, SpO2 `91`.
2. **Rendre disponible** : catégorie **Lits**, ressource `ICU2`.
3. **Sortie patient** : P12, ce qui libère le médecin D3.

L'agent peut alors exécuter le nouveau plan et affecter P2 à D3 et ICU2.
Si tu veux utiliser D7 à la place, rends d'abord ICU2 disponible, puis D7.
Si D7 a déjà été affecté à P3, rends ICU2 disponible puis fais sortir P3 :
cela libère D7 et permet à P2, prioritaire et maintenant allouable, de recevoir
D7 et ICU2.

## Règles Git

- La branche `main` doit toujours rester fonctionnelle.
- Chaque membre travaille sur sa propre branche :
  `m1-env`, `m2-logic`, `m3-ml`, `m4-dl`, `m5-search`.
- Toute fusion se fait via une Pull Request.
- Les commits restent petits et leurs messages sont clairs.
- Avant de commencer à travailler, exécuter `git pull origin main`.
- Propriétaires des dossiers : M1 (`environment/`, `agent/`), M2 (`logic/`),
  M3 (`ml/`), M4 (`dl/`), M5 (`search/`, `planning/`).