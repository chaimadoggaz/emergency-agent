"""Edit the hospital's resources (Update → Resources view) without breaking assignments.

Pure functions: ``config_from_state`` produces editable rows, ``apply_config``
validates edited rows and returns a new state plus a summary of the changes.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from environment.models import Bed, Doctor, Equipment, Nurse, Room, State


SPECIALTIES = [
    "Cardiology",
    "Pulmonology",
    "Neurology",
    "Surgery",
    "Orthopedics",
    "General",
]

# Order matters: it is the tab order in the Update → Resources view.
CATEGORIES: Dict[str, Dict[str, Any]] = {
    "doctors": {"label": "Doctors", "kind_label": "Specialty", "choices": SPECIALTIES},
    "nurses": {"label": "Nurses", "kind_label": None, "choices": None},
    "beds": {"label": "Beds", "kind_label": "Bed type", "choices": ["ICU", "ER"]},
    "rooms": {"label": "Rooms", "kind_label": "Room type", "choices": ["Exam", "Radiology"]},
    "equipment": {"label": "Equipment", "kind_label": "Equipment type", "choices": None},
}

_ID_PREFIX = {
    ("doctors", None): "D",
    ("nurses", None): "N",
    ("beds", "ICU"): "ICU",
    ("beds", "ER"): "ER",
    ("rooms", "Exam"): "EXAM",
    ("rooms", "Radiology"): "XR",
    ("equipment", None): "EQ",
}

# IDs and types end up inside logic facts such as Specialty(D1,Cardiology),
# so they must not contain commas, parentheses or spaces.
_SAFE_NAME = re.compile(r"^[A-Za-z0-9_-]+$")


@dataclass
class ConfigReport:
    added: List[str] = field(default_factory=list)
    removed: List[str] = field(default_factory=list)
    changed: List[str] = field(default_factory=list)
    released: List[Tuple[str, str]] = field(default_factory=list)  # (patient, resource)

    @property
    def has_changes(self) -> bool:
        return bool(self.added or self.removed or self.changed)


def holders(state: State) -> Dict[str, str]:
    """Resource ID -> ID of the patient holding it."""
    return {
        resource_id: patient_id
        for patient_id, assignment in state.assignments.items()
        for resource_id in assignment.values()
        if resource_id
    }


def _kind(resource: Any) -> Optional[str]:
    return getattr(resource, "specialty", getattr(resource, "type", None))


def kind_choices(state: State, category: str) -> Optional[List[str]]:
    """Allowed types for a category: the standard list plus any type the scenario already uses."""
    choices = CATEGORIES[category]["choices"]
    if choices is None:
        return None
    extra = sorted(
        {_kind(r) for r in getattr(state, category).values()} - set(choices) - {None}
    )
    return list(choices) + extra


def config_from_state(state: State) -> Dict[str, List[dict]]:
    """Editable rows per category.

    ``in_service`` is True for free resources *and* for resources in use by a
    patient (in the state both of the latter are ``available=False``).
    """
    held = holders(state)
    config: Dict[str, List[dict]] = {}
    for category in CATEGORIES:
        config[category] = [
            {
                "id": resource.id,
                "kind": _kind(resource),
                "in_service": resource.available or resource.id in held,
                "held_by": held.get(resource.id),
            }
            for resource in getattr(state, category).values()
        ]
    return config


def _blank(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return isinstance(value, str) and not value.strip()


def _text(value: Any) -> str:
    return "" if _blank(value) else str(value).strip()


def _flag(value: Any) -> bool:
    return True if _blank(value) else bool(value)


def _next_id(prefix: str, used: set) -> str:
    number = 1
    while f"{prefix}{number}" in used:
        number += 1
    return f"{prefix}{number}"


def apply_config(state: State, config: Dict[str, List[dict]]) -> Tuple[State, ConfigReport]:
    """Validate edited rows and build the new state.

    Raises ``ValueError`` with a user-facing message if the rows are invalid.
    Patients holding a resource that is removed, taken out of service or
    changes type lose that resource and go back to the waiting queue, exactly
    like a RESOURCE_UNAVAILABLE event.
    """
    cleaned: Dict[str, List[dict]] = {}
    explicit_ids: List[str] = []
    for category, spec in CATEGORIES.items():
        rows = []
        choices = kind_choices(state, category)
        for index, row in enumerate(config.get(category, []), start=1):
            resource_id = _text(row.get("id"))
            kind = _text(row.get("kind")) if spec["kind_label"] else None
            if not resource_id and not kind and spec["kind_label"]:
                continue  # empty row added by mistake
            if spec["kind_label"] and not kind:
                raise ValueError(
                    f"{spec['label']}: row {index} needs a {spec['kind_label'].lower()}."
                )
            if choices and kind not in choices:
                raise ValueError(
                    f"{spec['label']}: '{kind}' is not a valid "
                    f"{spec['kind_label'].lower()} ({', '.join(choices)})."
                )
            if kind and not _SAFE_NAME.match(kind):
                raise ValueError(
                    f"{spec['label']}: type '{kind}' may only contain letters, "
                    "digits, '-' and '_'."
                )
            if resource_id:
                if not _SAFE_NAME.match(resource_id):
                    raise ValueError(
                        f"ID '{resource_id}' may only contain letters, digits, '-' and '_'."
                    )
                if resource_id in state.patients:
                    raise ValueError(f"ID '{resource_id}' is already used by a patient.")
                explicit_ids.append(resource_id)
            rows.append(
                {"id": resource_id, "kind": kind, "in_service": _flag(row.get("in_service"))}
            )
        cleaned[category] = rows

    duplicates = sorted({rid for rid in explicit_ids if explicit_ids.count(rid) > 1})
    if duplicates:
        raise ValueError(f"Duplicate resource IDs: {', '.join(duplicates)}.")

    used = set(explicit_ids)
    for category, rows in cleaned.items():
        for row in rows:
            if not row["id"]:
                prefix = _ID_PREFIX.get((category, row["kind"])) or _ID_PREFIX[(category, None)]
                row["id"] = _next_id(prefix, used)
                used.add(row["id"])

    new_state = state.copy()
    held = holders(state)
    report = ConfigReport()
    lost: set = set()  # resources a patient can no longer keep

    for category, rows in cleaned.items():
        old_items = getattr(state, category)
        new_items: Dict[str, Any] = {}
        for row in rows:
            resource_id, kind, in_service = row["id"], row["kind"], row["in_service"]
            old = old_items.get(resource_id)
            if old is None:
                report.added.append(resource_id)
            else:
                old_in_service = old.available or resource_id in held
                if _kind(old) != kind or old_in_service != in_service:
                    report.changed.append(resource_id)
                if resource_id in held and (_kind(old) != kind or not in_service):
                    lost.add(resource_id)

            still_held = resource_id in held and resource_id not in lost and old is not None
            available = in_service and not still_held
            if category == "doctors":
                new_items[resource_id] = Doctor(id=resource_id, specialty=kind, available=available)
            elif category == "nurses":
                new_items[resource_id] = Nurse(id=resource_id, available=available)
            elif category == "beds":
                new_items[resource_id] = Bed(id=resource_id, type=kind, available=available)
            elif category == "rooms":
                new_items[resource_id] = Room(id=resource_id, type=kind, available=available)
            else:
                new_items[resource_id] = Equipment(id=resource_id, type=kind, available=available)

        for resource_id in old_items:
            if resource_id not in new_items:
                report.removed.append(resource_id)
                if resource_id in held:
                    lost.add(resource_id)
        setattr(new_state, category, new_items)

    for patient_id, assignment in list(new_state.assignments.items()):
        dropped = [kind for kind, rid in assignment.items() if rid in lost]
        if not dropped:
            continue
        for kind in dropped:
            report.released.append((patient_id, assignment.pop(kind)))
        if not assignment:
            new_state.assignments.pop(patient_id)
        new_state.patients[patient_id].status = "waiting"

    return new_state, report


def state_to_scenario(state: State) -> Dict[str, Any]:
    """Export the current hospital in the scenario format read by ``load_scenario_data``.

    Assignments are not part of that format, so resources held by a patient
    are exported as available; the agent re-allocates them on load.
    """
    held = holders(state)
    in_service = lambda resource: resource.available or resource.id in held  # noqa: E731
    return {
        "patients": [
            {
                "id": p.id,
                "age": p.age,
                "hr": p.hr,
                "bp": p.bp,
                "spo2": p.spo2,
                "temp": p.temp,
                "resp_rate": p.resp_rate,
                "symptoms": list(p.symptoms),
                "vitals_history": [list(r) for r in p.vitals_history],
            }
            for p in state.patients.values()
            if p.status != "discharged"
        ],
        "doctors": [
            {"id": d.id, "specialty": d.specialty, "available": in_service(d)}
            for d in state.doctors.values()
        ],
        "nurses": [{"id": n.id, "available": in_service(n)} for n in state.nurses.values()],
        "beds": [
            {"id": b.id, "type": b.type, "available": in_service(b)} for b in state.beds.values()
        ],
        "equipment": [
            {"id": e.id, "type": e.type, "available": in_service(e)}
            for e in state.equipment.values()
        ],
        "rooms": [
            {"id": r.id, "type": r.type, "available": in_service(r)} for r in state.rooms.values()
        ],
    }


def describe_report(report: ConfigReport) -> List[str]:
    lines = []
    if report.added:
        lines.append("Added: " + ", ".join(report.added))
    if report.removed:
        lines.append("Removed: " + ", ".join(report.removed))
    if report.changed:
        lines.append("Changed: " + ", ".join(report.changed))
    for patient_id, resource_id in report.released:
        lines.append(f"{patient_id} loses {resource_id} and returns to the waiting queue")
    return lines
