# search/: search and resource allocation (M5)

This module decides **which allocation** of doctors, beds and rooms to give to waiting patients. It implements UCS and A* on an allocation problem with limited resources.

## Usage

```python
from environment.loader import load_scenario
from search import search

state = load_scenario("demo/scenarios/three_patients_one_critical.json")

# requirements comes from kb.get_requirements() (M2)
allocation = search(requirements, state, method="astar")   # or "ucs"
```

### Inputs

- `requirements`: dictionary `{patient: needs}`. Keys used: `icu`, `bed` (`"ICU"`, `"ER"` or `None`), `specialty`, `specialties`, `room` (`"Exam"`, `"Radiology"` or `None`), `urgent`, `waiting`, `priority`.
- `state`: environment state (M1). Only patients whose status is `waiting` are considered.
- `method`: `"astar"` (default) or `"ucs"`.

### Output

```python
{
  "P1": {"doctor": "D1", "bed": "ICU1"},
  "P3": {"doctor": "D2", "bed": None, "room": "EXAM1"},
  "unallocated": ["P2"],      # patients still waiting
  "cost": 1026,
  "expanded": 5,
  "duration_ms": 0.12,
  "method": "astar",
}
```

A patient who is not served does not appear as a key: they are only listed in `unallocated`. The `room` key exists only if a room is required.

## Problem formulation

| Element | Definition |
|---|---|
| **State** | Index of the next patient + served patients + doctors, beds and rooms already used |
| **Processing order** | Decreasing priority, which removes equivalent permutations |
| **Actions** | For the current patient: an assignment `(doctor, bed, room)` compatible with their needs, or the "skip" option |
| **Transition** | The chosen resources become used for the rest of the search |
| **Goal test** | Every patient has been processed (served or skipped) |
| **Hard constraints** | A resource is assigned to at most one patient; only available resources can be used (a patient may keep their current resource during replanning); a patient who requires the ICU only gets ICU beds |

## Cost function

| Case | Cost |
|---|---|
| Serving a patient | `max(1, priority // 2)` |
| Doctor whose specialty does not match | `+20` |
| Unserved patient (skip) | `priority × 1000 + 25 × number of required resources` |

The skip cost is deliberately much higher than the others: serving a high-priority patient always comes before avoiding a specialty penalty. At equal priority, a patient with more requirements (room, specialty, urgency) is served before the others.

## A* heuristic

`h(n)` is the sum, over each remaining patient, of the minimum between their individual minimum cost (best possible assignment) and their skip penalty, **ignoring resource conflicts between patients**.

**Admissibility.** Relaxing conflicts can only lower the cost, so `h(n)` is less than or equal to the true remaining cost. It is also consistent, because each step costs at least the individual minimum of the patient being processed. A* therefore finds the same optimal cost as UCS, while exploring fewer states.

## Known limitations

- A patient cannot be served without a free doctor.
- If no ICU bed is free, a critical patient is skipped rather than placed in an ER bed.
- The serving cost does not model actual waiting time.

## Tests

```bash
python -m pytest tests/ -v
```
