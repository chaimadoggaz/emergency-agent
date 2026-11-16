# Interfaces partagées

## M1 — Environnement (`env/`)

```python
load_scenario(path: str) -> State
apply_event(state: State, event: dict) -> State
state_to_facts(state: State) -> list[str]
```

Types d'événements supportés : `NEW_PATIENT`, `RESOURCE_UNAVAILABLE`,
`RESOURCE_AVAILABLE`, `VITALS_UPDATE`.

Exemple :

```python
{"type": "RESOURCE_UNAVAILABLE", "resource_id": "ICU1"}
```

## M3 — Machine Learning (`ml/`)

```python
ml_predict(features: dict) -> tuple[str, float]
```

Exemple de retour : `("High", 0.87)`

## M4 — Deep Learning (`dl/`)

```python
dl_predict(sequence: list) -> tuple[str, float]
```

Exemple de séquence :

```python
sequence = [[t, heart_rate, bp, spo2], ...]
```

Exemple de retour : `("Critical", 0.91)`

## M2 — Logique (`logic/`)

```python
kb.add_fact(fact: str)
kb.run_inference()
kb.query(goal: str) -> tuple[bool, list[str]]
kb.get_requirements() -> dict
```

Exemple de retour de `query` : `(résultat, trace)`.

Format de `requirements` :

```python
{"P1": {"bed": "ICU", "doctor": "Cardiology", "priority": 1}}
```

## M5 — Planification (`planning/`)

```python
search(
    requirements: dict,
    state: State,
    method: str = "astar",
) -> dict
make_plan(allocation: dict, state: State) -> list[str]
```

La première fonction retourne une allocation. Format :

```python
{"P1": {"doctor": "D1", "bed": "ICU1"}, "P2": {...}}
```

## Agent (`agent/agent.py`)

La boucle d'intégration suit le flux :

```text
événement -> M1 met à jour l'état -> faits -> ML/DL -> KB
-> inférence -> requirements -> search -> plan
```

Chaque nouvel événement relance la boucle afin de permettre la replanification.
