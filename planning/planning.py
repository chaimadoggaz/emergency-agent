"""STRIPS-style action plans for emergency resource allocations."""

from __future__ import annotations

import re
from copy import deepcopy
from typing import List, Tuple

from environment.models import State

# Metadata keys returned by search() that are not patients.
_RESERVED_KEYS = {"cost", "expanded", "duration_ms", "method", "unallocated"}


def make_plan(allocation: dict, state: State) -> List[str]:
    """Build an ordered action sequence for an allocation."""
    plan: List[str] = []

    # 1. Cancellations first (only for patients still waiting).
    for pid, assigned in state.assignments.items():
        patient = state.patients.get(pid)
        if patient is None or patient.status != "waiting":
            continue
        target = allocation.get(pid, {})
        if not isinstance(target, dict):
            continue
        for kind in ("doctor", "bed", "room"):
            old = assigned.get(kind)
            new = target.get(kind)
            if old and old != new:
                plan.append(f"CancelReservation({pid},{old})")

    # 2. New actions, patient by patient.
    for pid, assigned in allocation.items():
        if pid in _RESERVED_KEYS or not isinstance(assigned, dict):
            continue
        patient = state.patients.get(pid)
        if patient is None or patient.status != "waiting":
            continue

        doctor = assigned.get("doctor")
        bed = assigned.get("bed")
        room = assigned.get("room")
        held = state.assignments.get(pid, {})  # resources already held

        if doctor and held.get("doctor") != doctor:
            plan.append(f"AssignDoctor({pid},{doctor})")
        if bed and held.get("bed") != bed:
            bed_obj = state.beds.get(bed)
            if bed_obj is not None and bed_obj.type == "ICU":
                plan.append(f"ReserveICUBed({pid},{bed})")
            else:
                plan.append(f"ReserveBed({pid},{bed})")
        if room and held.get("room") != room:
            plan.append(f"AssignRoom({pid},{room})")
        plan.append(f"UrgentEvaluation({pid})")
        if bed:
            bed_obj = state.beds.get(bed)
            if bed_obj is not None and bed_obj.type == "ICU":
                plan.append(f"TransferToICU({pid})")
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
    evaluated = set()  # patients who went through UrgentEvaluation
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
                kind = next((k for k, v in assignment.items() if v == resource_id), None)
                if kind is None:
                    return False, f"Réservation inexistante : {pid}/{resource_id}"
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
            if current.patients[pid].status != "waiting":
                return False, f"Patient non en attente : {pid}"
            assignment = current.assignments.setdefault(pid, {})

            if verb == "AssignDoctor":
                if resource_id not in current.doctors:
                    return False, f"{resource_id} n'est pas un médecin"
                if "doctor" in assignment:
                    return False, f"Médecin déjà affecté à {pid}"
                assignment["doctor"] = resource_id
                resource.available = False
            elif verb in {"ReserveICUBed", "ReserveBed", "AssignBed"}:
                if resource_id not in current.beds:
                    return False, f"{resource_id} n'est pas un lit"
                if verb == "ReserveICUBed" and resource.type != "ICU":
                    return False, f"{resource_id} n'est pas un lit ICU"
                if "bed" in assignment:
                    return False, f"Lit déjà affecté à {pid}"
                assignment["bed"] = resource_id
                resource.available = False
            elif verb == "AssignRoom":
                if resource_id not in current.rooms:
                    return False, f"{resource_id} n'est pas une salle"
                if "room" in assignment:
                    return False, f"Salle déjà affectée à {pid}"
                assignment["room"] = resource_id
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
            if "doctor" not in assignment:
                return False, f"Aucun médecin affecté à {pid}"
            evaluated.add(pid)
        elif verb == "TransferToICU":
            bed_id = assignment.get("bed")
            bed = current.beds.get(bed_id) if bed_id else None
            if bed is None or bed.type != "ICU":
                return False, f"Lit ICU non réservé pour {pid}"
            if pid not in evaluated:
                return False, f"{pid} doit être évalué avant le transfert"
            current.patients[pid].status = "transferred"
        elif verb == "StartMonitoring":
            if "bed" not in assignment:
                return False, f"Lit non affecté à {pid}"
            if pid not in evaluated:
                return False, f"{pid} doit être évalué avant la surveillance"

    return True, "Plan valide"