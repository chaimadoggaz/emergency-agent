# planning/: action planning (M5)

This module turns an allocation into an **ordered sequence of actions** and checks that it is valid. Search decides *which* configuration to reach; the planner decides *how* to get there while respecting preconditions.

## Usage

```python
from planning import make_plan, validate_plan

plan = make_plan(allocation, state)          # list of strings
ok, reason = validate_plan(plan, state)      # (True, "Plan is valid") or (False, reason)
```

`allocation` is the output of `search()`. Keys that are not patients (`cost`, `expanded`, `duration_ms`, `method`, `unallocated`) are ignored. Patients who were not served get no actions.

### Example plan

```
AssignDoctor(P1,D1)
ReserveICUBed(P1,ICU1)
UrgentEvaluation(P1)
TransferToICU(P1)
StartMonitoring(P1)
AssignDoctor(P3,D2)
AssignRoom(P3,EXAM1)
UrgentEvaluation(P3)
```

## Actions

| Action | Preconditions | Effects |
|---|---|---|
| `AssignDoctor(p,d)` | Patient waiting, `d` is an available doctor, `p` has no doctor yet | `DoctorAssigned(p,d)`, `d` unavailable |
| `ReserveICUBed(p,b)` | Patient waiting, `b` is an available ICU bed | `BedAssigned(p,b)`, `PatientAssignedToICU(p)`, `b` unavailable |
| `ReserveBed(p,b)` | Patient waiting, `b` is an available bed | `BedAssigned(p,b)`, `b` unavailable |
| `AssignRoom(p,s)` | Patient waiting, `s` is an available room | `RoomAssigned(p,s)`, `s` unavailable |
| `UrgentEvaluation(p)` | Patient waiting, doctor assigned | `Evaluated(p)` |
| `TransferToICU(p)` | ICU bed reserved, patient evaluated | `InICU(p)`, status `transferred` |
| `StartMonitoring(p)` | Bed reserved, patient evaluated | `Monitored(p)` |
| `CancelReservation(p,r)` | `r` is currently reserved for `p` | `r` becomes available again |

The full schemas are in `actions.py`; `python -m planning.actions` generates the table in Markdown.
After a successful validation, the M1 agent executes the actions on a copy of
the state and keeps the assignments as well as the availability changes.

## Building the plan (`make_plan`)

1. **Cancellations first**: for each waiting patient who holds a resource different from the one in the new allocation, a `CancelReservation` is emitted (the replanning case after a change).
2. **Then, patient by patient** (by decreasing priority): assign the doctor, reserve the bed (ICU or not) and the room, evaluate, transfer to ICU if needed, monitor.
3. A resource **already held** by the patient is not reserved a second time.
4. A patient without a bed gets no bed reservation, no transfer and no monitoring.

## Validation (`validate_plan`)

The plan is replayed on a **copy** of the state. The first action whose precondition fails is rejected with the reason: unknown patient or resource, unavailable resource, wrong resource type (doctor, bed, room, ICU bed), patient not waiting, resource already assigned, cancelling a reservation that does not exist, transfer or monitoring before evaluation, evaluation without a doctor.

## Known limitations

- `make_plan` does not receive the patient's needs (signature fixed in `contracts.md`), so `UrgentEvaluation` is emitted for every served patient.
- The `CriticalRisk(p)` precondition of `ReserveICUBed` is not checked here. It is guaranteed upstream, because search only offers an ICU bed to patients who require one.
- `RoomAssigned` and `Evaluated` are predicates internal to the planner: they do not appear in `contracts.md`.

## Tests

```bash
python -m pytest tests/ -v
```
