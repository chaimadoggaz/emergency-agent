# search/ : recherche et allocation de ressources (M5)

Ce module choisit **quelle allocation** de médecins, de lits et de salles donner aux patients en attente. Il implémente UCS et A* sur un problème d'allocation avec ressources limitées.

## Utilisation

```python
from environment.loader import load_scenario
from search import search

state = load_scenario("demo/scenarios/three_patients_one_critical.json")

# requirements vient de kb.get_requirements() (M2)
allocation = search(requirements, state, method="astar")   # ou "ucs"
```

### Entrées

- `requirements` : dictionnaire `{patient: besoins}`. Clés utilisées : `icu`, `bed` (`"ICU"`, `"ER"` ou `None`), `specialty`, `specialties`, `room` (`"Exam"`, `"Radiology"` ou `None`), `urgent`, `waiting`, `priority`.
- `state` : état de l'environnement (M1). Seuls les patients dont le statut est `waiting` sont pris en compte.
- `method` : `"astar"` (par défaut) ou `"ucs"`.

### Sortie

```python
{
  "P1": {"doctor": "D1", "bed": "ICU1"},
  "P3": {"doctor": "D2", "bed": None, "room": "EXAM1"},
  "unallocated": ["P2"],      # patients restés en attente
  "cost": 1026,
  "expanded": 5,
  "duration_ms": 0.12,
  "method": "astar",
}
```

Un patient non servi n'apparaît pas comme clé : il figure seulement dans `unallocated`. La clé `room` n'existe que si une salle est requise.

## Formulation du problème

| Élément | Définition |
|---|---|
| **État** | Index du prochain patient + patients servis + médecins, lits et salles déjà utilisés |
| **Ordre de traitement** | Priorité décroissante, ce qui supprime les permutations équivalentes |
| **Actions** | Pour le patient courant : une affectation `(médecin, lit, salle)` compatible avec ses besoins, ou l'option « sauter » |
| **Transition** | Les ressources choisies deviennent utilisées pour la suite |
| **Test de but** | Tous les patients ont été traités (servis ou sautés) |
| **Contraintes dures** | Une ressource n'est affectée qu'à un patient ; seules les ressources disponibles sont utilisables (un patient peut garder sa ressource actuelle lors d'un re-planning) ; un patient qui requiert l'ICU n'a que des lits ICU |

## Fonction de coût

| Cas | Coût |
|---|---|
| Prise en charge d'un patient | `max(1, priorité // 2)` |
| Médecin dont la spécialité ne correspond pas | `+20` |
| Patient non servi (saut) | `priorité × 1000 + 25 × nombre de ressources requises` |

Le coût de saut est volontairement très supérieur aux autres : servir un patient prioritaire passe toujours avant d'éviter une pénalité de spécialité. À priorité égale, un patient qui a plus d'exigences (salle, spécialité, urgence) est servi avant les autres.

## Heuristique de A*

`h(n)` est la somme, pour chaque patient restant, du minimum entre son coût individuel minimal (meilleure affectation possible) et sa pénalité de saut, **sans tenir compte des conflits de ressources entre patients**.

**Admissibilité.** Relâcher les conflits ne peut que diminuer le coût : `h(n)` est donc inférieure ou égale au coût réel restant. Elle est aussi cohérente, car chaque pas coûte au moins le minimum individuel du patient traité. A* trouve donc le même coût optimal qu'UCS, avec moins d'états explorés.

## Limites connues

- Un patient ne peut être pris en charge sans médecin libre.
- Si aucun lit ICU n'est libre, un patient critique est sauté et non placé en lit ER.
- Le coût de prise en charge ne modélise pas le temps d'attente réel.

## Tests

```bash
python -m pytest tests/ -v
```