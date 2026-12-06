"""Explanations and indicators built from the simulation state (no Streamlit).

* ``waiting_reasons`` explains why each waiting patient has not been treated.
* ``plan_diff`` describes what changed between two states (after an event or
  a configuration change).
* ``new_timeline`` / ``record_snapshot`` / ``wait_rows`` keep the history used
  by the KPI dashboard.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

RISK_RANK = {"Critical": 4, "High": 3, "Medium": 2, "Low": 1}

STATUS_LABELS = {
    "waiting": "Waiting",
    "under_treatment": "Under treatment",
    "transferred": "Transferred to ICU",
    "discharged": "Discharged",
}

_KIND_NAMES = {
    "doctor": "doctor",
    "bed": "bed",
    "room": "room",
}


def _holders(state: Any) -> Dict[str, str]:
    """resource id -> patient id currently holding it."""
    return {
        resource_id: patient_id
        for patient_id, assignment in state.assignments.items()
        for resource_id in assignment.values()
        if resource_id
    }


def _pool(state: Any, kind: str, resource_type: Optional[str]) -> list:
    if kind == "doctor":
        return list(state.doctors.values())
    resources = state.beds if kind == "bed" else state.rooms
    return [r for r in resources.values() if r.type == resource_type]


def _slot(state: Any, requirements: dict, kind: str, resource_type: Optional[str],
          label: str) -> dict:
    """Free / in-use / out-of-service breakdown of the resources a need can use."""
    holders = _holders(state)
    free, in_use, out_of_service = [], [], []
    for resource in _pool(state, kind, resource_type):
        holder = holders.get(resource.id)
        if holder is not None:
            in_use.append(
                {
                    "resource": resource.id,
                    "patient": holder,
                    "risk": requirements.get(holder, {}).get("risk", "-"),
                }
            )
        elif resource.available:
            free.append(resource.id)
        else:
            out_of_service.append(resource.id)
    total = len(free) + len(in_use) + len(out_of_service)
    return {
        "kind": kind,
        "type": resource_type,
        "label": label,
        "free": free,
        "in_use": in_use,
        "out_of_service": out_of_service,
        "total": total,
        "blocked": not free,
    }


def _blocker_sentence(slot: dict) -> str:
    label = slot["label"]
    if slot["total"] == 0:
        return f"the hospital has no {label} at all"
    parts = []
    if slot["in_use"]:
        parts.append(
            "in use: " + ", ".join(f"{u['resource']} → {u['patient']}" for u in slot["in_use"])
        )
    if slot["out_of_service"]:
        parts.append("out of service: " + ", ".join(slot["out_of_service"]))
    return f"no free {label} ({'; '.join(parts)})"


def _a(noun: str) -> str:
    return ("an " if noun[:1].upper() in "AEIOU" else "a ") + noun


def _fixes(slot: dict, patient_risk: str) -> List[str]:
    label = slot["label"]
    if slot["total"] == 0:
        return [f"Add {_a(label)} in Update → Resources."]
    fixes = []
    if slot["out_of_service"]:
        ids = ", ".join(slot["out_of_service"])
        fixes.append(f"Bring {ids} back into service in Update → Resources.")
    rank = RISK_RANK.get(patient_risk, 0)
    lower = [u for u in slot["in_use"] if RISK_RANK.get(u["risk"], 0) < rank]
    if lower:
        holders = ", ".join(f"{u['patient']} ({u['risk']}, holds {u['resource']})" for u in lower)
        fixes.append(
            f"Lower-risk patients hold {_a(label)}: {holders}. Discharging one frees it — "
            "the agent never takes resources from a patient already being treated."
        )
    elif slot["in_use"]:
        fixes.append(
            f"Discharge a patient holding {_a(label)} (Update → Patient), "
            "or add one in Update → Resources."
        )
    return fixes


def waiting_reasons(state: Any, requirements: dict) -> Dict[str, dict]:
    """For each waiting patient: the resources needed, what blocks them, how to unblock.

    Mirrors the search rules: a patient is allocated a doctor plus the bed and
    room they need *together* or nothing; any free doctor is acceptable (the
    matching specialty is only preferred); resources already held are never
    taken back.
    """
    reasons: Dict[str, dict] = {}
    for patient in state.patients.values():
        if patient.status != "waiting":
            continue
        need = requirements.get(patient.id, {})
        risk = need.get("risk", "-")
        specialty = need.get("specialty") or "General"
        slots = [_slot(state, requirements, "doctor", None, "doctor")]
        slots[0]["preferred"] = specialty
        bed_type = "ICU" if need.get("icu") else need.get("bed")
        if bed_type:
            slots.append(_slot(state, requirements, "bed", bed_type, f"{bed_type} bed"))
        room_type = need.get("room")
        if room_type:
            slots.append(_slot(state, requirements, "room", room_type, f"{room_type} room"))

        needs = []
        for slot in slots:
            if slot["kind"] == "doctor":
                needs.append(
                    "a doctor" if specialty == "General" else f"a doctor (ideally {specialty})"
                )
            else:
                needs.append(_a(slot["label"]))

        blockers = [slot for slot in slots if slot["blocked"]]
        if blockers:
            summary = "Waiting because there is " + "; and ".join(
                _blocker_sentence(slot) for slot in blockers
            ) + "."
            fixes: List[str] = []
            for slot in blockers:
                fixes.extend(_fixes(slot, risk))
        else:
            summary = (
                "Every resource this patient needs has a free unit; the agent will "
                "allocate them at the next decision cycle."
            )
            fixes = []
        reasons[patient.id] = {
            "risk": risk,
            "needs": needs,
            "slots": slots,
            "blockers": [slot["label"] for slot in blockers],
            "summary": summary,
            "fixes": fixes,
        }
    return reasons


def plan_diff(old_state: Any, new_state: Any) -> dict:
    """What changed for each patient and which resources changed hands."""
    rows = []
    for patient_id, patient in new_state.patients.items():
        before = old_state.patients.get(patient_id)
        old_assignment = {
            k: v for k, v in old_state.assignments.get(patient_id, {}).items() if v
        }
        new_assignment = {
            k: v for k, v in new_state.assignments.get(patient_id, {}).items() if v
        }
        gained = [v for k, v in new_assignment.items() if old_assignment.get(k) != v]
        released = [v for k, v in old_assignment.items() if new_assignment.get(k) != v]
        new_status = STATUS_LABELS.get(patient.status, patient.status)
        if before is None:
            status = f"New arrival → {new_status}"
        elif before.status != patient.status:
            status = f"{STATUS_LABELS.get(before.status, before.status)} → {new_status}"
        else:
            status = None
        if status is None and not gained and not released:
            continue
        rows.append(
            {
                "Patient": patient_id,
                "Status": status or new_status,
                "Assigned": ", ".join(gained) or "-",
                "Released": ", ".join(released) or "-",
            }
        )

    old_holders = _holders(old_state)
    new_holders = _holders(new_state)
    handoffs = []
    for resource_id in sorted(set(old_holders) | set(new_holders)):
        before, after = old_holders.get(resource_id), new_holders.get(resource_id)
        if before == after:
            continue
        if before and after:
            handoffs.append(f"{resource_id}: {before} → {after}")
        elif after:
            handoffs.append(f"{resource_id}: free → {after}")
        else:
            handoffs.append(f"{resource_id}: {before} → free")
    return {"patients": rows, "handoffs": handoffs}


# ---------------------------------------------------------------- KPI history


def new_timeline() -> dict:
    return {"arrivals": {}, "started": {}, "snapshots": []}


def _occupancy(resources: list, holders: Dict[str, str]) -> Optional[float]:
    """Share of in-service units that are in use, in % (None if none in service)."""
    in_use = sum(r.id in holders for r in resources)
    in_service = sum(r.id in holders or r.available for r in resources)
    return round(100 * in_use / in_service, 1) if in_service else None


def record_snapshot(timeline: dict, state: Any, requirements: dict, label: str) -> dict:
    """Updates arrival/treatment times and appends the indicators of ``state``."""
    now = state.time
    arrivals, started = timeline["arrivals"], timeline["started"]
    for patient in state.patients.values():
        arrivals.setdefault(patient.id, now)
        if patient.status in {"under_treatment", "transferred"}:
            started.setdefault(patient.id, now)

    waiting = [p for p in state.patients.values() if p.status == "waiting"]
    holders = _holders(state)
    treated_waits = [started[pid] - arrivals[pid] for pid in started]
    current_waits = [now - arrivals[p.id] for p in waiting]
    counts = {
        label_: sum(p.status == status for p in state.patients.values())
        for status, label_ in STATUS_LABELS.items()
    }
    snapshot = {
        "step": len(timeline["snapshots"]),
        "time": now,
        "event": label,
        **counts,
        "urgent_waiting": sum(
            requirements.get(p.id, {}).get("risk") in {"Critical", "High"} for p in waiting
        ),
        "avg_wait": round(sum(treated_waits) / len(treated_waits), 2) if treated_waits else 0.0,
        "longest_wait": max(current_waits, default=0),
        "ICU beds": _occupancy([b for b in state.beds.values() if b.type == "ICU"], holders),
        "ER beds": _occupancy([b for b in state.beds.values() if b.type == "ER"], holders),
        "Doctors": _occupancy(list(state.doctors.values()), holders),
        "Rooms": _occupancy(list(state.rooms.values()), holders),
    }
    timeline["snapshots"].append(snapshot)
    return snapshot


def wait_rows(timeline: dict, state: Any, requirements: dict) -> List[dict]:
    """Wait per patient: until treatment started, or so far if still waiting."""
    rows = []
    for patient in state.patients.values():
        arrived = timeline["arrivals"].get(patient.id, state.time)
        if patient.id in timeline["started"]:
            wait, phase = timeline["started"][patient.id] - arrived, "Treated"
        elif patient.status == "waiting":
            wait, phase = state.time - arrived, "Still waiting"
        else:
            continue  # discharged without ever being treated
        rows.append(
            {
                "Patient": patient.id,
                "Risk": requirements.get(patient.id, {}).get("risk", "-"),
                "Wait": wait,
                "Phase": phase,
            }
        )
    return rows
