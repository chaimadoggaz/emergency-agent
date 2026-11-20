"""STRIPS-style action plans for emergency resource allocations."""

from __future__ import annotations

import re
from copy import deepcopy
from typing import Dict, List, Tuple

from environment.models import State


def make_plan(allocation: dict, state: State) -> List[str]:
    """Build an ordered action sequence for an allocation."""
    plan: List[str] = []
    for pid, assigned in state.assignments.items():
        target = allocation.get(pid, {})
        if not isinstance(target, dict):
            continue
        for kind in ("doctor", "bed", "room"):
            old = assigned.get(kind)
            new = target.get(kind)
            if old and old != new:
                plan.append(f"CancelReservation({pid},{old})")

    for pid, assigned in allocation.items():
        if pid in {"cost", "expanded"} or not isinstance(assigned, dict):
            continue
        patient = state.patients.get(pid)
        if patient is None or patient.status != "waiting":
            continue

        doctor = assigned.get("doctor")
        bed = assigned.get("bed")
        room = assigned.get("room")

        if doctor:
            plan.append(f"AssignDoctor({pid},{doctor})")
        if bed:
            bed_obj = state.beds.get(bed)
            if bed_obj is not None and bed_obj.type == "ICU":
                plan.append(f"ReserveICUBed({pid},{bed})")
            else:
                plan.append(f"ReserveBed({pid},{bed})")
        if room:
            plan.append(f"AssignRoom({pid},{room})")
        plan.append(f"UrgentEvaluation({pid})")
        if bed:
            bed_obj = state.beds.get(bed)
            if bed_obj is not None and bed_obj.type == "ICU":
                plan.append(f"TransferToICU({pid})")
        if bed:
            plan.append(f"StartMonitoring({pid})")
    return plan


_PATIENT_RESOURCE = re.compile(
    r"^(AssignDoctor|ReserveICUBed|ReserveBed|AssignBed|AssignRoom|CancelReservation)"
    r"\(([^,]+),([^)]+)\)$"
)
_ONE_PATIENT = re.compile(r"^(UrgentEvaluation|TransferToICU|StartMonitoring)\(([^)]+)\)$")


def validate_plan(plan: List[str], state: State) -> Tuple[bool, str]:
    """Simulate a plan and reject any action whose preconditions fail."""
    if not isinstance(plan, list):
        return False, "Le plan doit être une liste d'actions."

    current = deepcopy(state)
    for action in plan:
        if not isinstance(action, str):
            return False, "Une action du plan n'est pas une chaîne."

        match = _PATIENT_RESOURCE.match(action)
        if match:
            verb, pid, resource_id = match.groups()
            if pid not in current.patients:
                return False, f"Patient inconnu : {pid}"
            if verb == "CancelReservation":
                assignment = current.assignments.get(pid, {})
                if not assignment:
                    continue
                for kind, old_id in list(assignment.items()):
                    if old_id == resource_id:
                        assignment.pop(kind)
                        resource = current.get_resource(resource_id)
                        if resource is not None:
                            resource.available = True
                continue

            resource = current.get_resource(resource_id)
            if resource is None:
                return False, f"Ressource inconnue : {resource_id}"
            if hasattr(resource, "available") and not resource.available:
                return False, f"Ressource indisponible : {resource_id}"

            if verb == "AssignDoctor":
                if current.patients[pid].status != "waiting":
                    return False, f"Patient non en attente : {pid}"
                current.assignments.setdefault(pid, {})["doctor"] = resource_id
                resource.available = False
            elif verb in {"ReserveICUBed", "ReserveBed", "AssignBed"}:
                bed_kind = resource.type if hasattr(resource, "type") else None
                if verb == "ReserveICUBed" and bed_kind != "ICU":
                    return False, f"{resource_id} n'est pas un lit ICU"
                current.assignments.setdefault(pid, {})["bed"] = resource_id
                resource.available = False
            elif verb == "AssignRoom":
                current.assignments.setdefault(pid, {})["room"] = resource_id
                resource.available = False
            continue

        match = _ONE_PATIENT.match(action)
        if not match:
            return False, f"Action inconnue : {action}"
        verb, pid = match.groups()
        if pid not in current.patients:
            return False, f"Patient inconnu : {pid}"
        assignment = current.assignments.setdefault(pid, {})

        if verb == "UrgentEvaluation":
            if current.patients[pid].status != "waiting":
                return False, f"Patient non en attente : {pid}"
        elif verb == "TransferToICU":
            bed_id = assignment.get("bed")
            bed = current.beds.get(bed_id) if bed_id else None
            if bed is None or bed.type != "ICU":
                return False, f"Lit ICU non réservé pour {pid}"
            current.patients[pid].status = "transferred"
        elif verb == "StartMonitoring":
            if "bed" not in assignment:
                return False, f"Lit non affecté à {pid}"

    return True, "Plan valide"
