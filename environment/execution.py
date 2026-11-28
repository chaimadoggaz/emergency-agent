"""Application d'un plan validé à l'état de simulation."""

import re
from typing import List

from .models import State


_RESOURCE_ACTION = re.compile(
    r"^(AssignDoctor|ReserveICUBed|ReserveBed|AssignBed|AssignRoom|"
    r"CancelReservation)\(([^,]+),([^)]+)\)$"
)
_PATIENT_ACTION = re.compile(
    r"^(UrgentEvaluation|TransferToICU|StartMonitoring)\(([^)]+)\)$"
)


def execute_plan(state: State, plan: List[str]) -> State:
    """Applique les effets d'un plan déjà validé et retourne un nouvel état."""
    if not isinstance(plan, list):
        raise ValueError("The plan must be a list of actions.")

    updated = state.copy()
    evaluated = set()

    for action in plan:
        if not isinstance(action, str):
            raise ValueError("A plan action is not a string.")

        match = _RESOURCE_ACTION.fullmatch(action)
        if match:
            verb, patient_id, resource_id = match.groups()
            patient = updated.patients.get(patient_id)
            if patient is None:
                raise ValueError(f"Unknown patient: {patient_id}")

            if verb == "CancelReservation":
                assignment = updated.assignments.get(patient_id, {})
                kind = next(
                    (
                        key
                        for key, assigned_id in assignment.items()
                        if assigned_id == resource_id
                    ),
                    None,
                )
                resource = updated.get_resource(resource_id)
                if kind is None or resource is None:
                    raise ValueError(
                        f"No such reservation: {patient_id}/{resource_id}"
                    )
                assignment.pop(kind)
                if not assignment:
                    updated.assignments.pop(patient_id)
                resource.available = True
                continue

            if patient.status != "waiting":
                raise ValueError(f"Patient is not waiting: {patient_id}")
            resource = updated.get_resource(resource_id)
            if resource is None:
                raise ValueError(f"Unknown resource: {resource_id}")
            if not resource.available:
                raise ValueError(f"Resource unavailable: {resource_id}")

            assignment = updated.assignments.setdefault(patient_id, {})
            if verb == "AssignDoctor":
                if resource_id not in updated.doctors:
                    raise ValueError(f"{resource_id} is not a doctor")
                kind = "doctor"
            elif verb in {"ReserveICUBed", "ReserveBed", "AssignBed"}:
                if resource_id not in updated.beds:
                    raise ValueError(f"{resource_id} is not a bed")
                if verb == "ReserveICUBed" and resource.type != "ICU":
                    raise ValueError(f"{resource_id} is not an ICU bed")
                kind = "bed"
            else:
                if resource_id not in updated.rooms:
                    raise ValueError(f"{resource_id} is not a room")
                kind = "room"

            if kind in assignment:
                raise ValueError(f"{kind} already assigned to {patient_id}")
            assignment[kind] = resource_id
            resource.available = False
            continue

        match = _PATIENT_ACTION.fullmatch(action)
        if not match:
            raise ValueError(f"Unknown action: {action}")
        verb, patient_id = match.groups()
        patient = updated.patients.get(patient_id)
        if patient is None:
            raise ValueError(f"Unknown patient: {patient_id}")
        assignment = updated.assignments.get(patient_id, {})

        if verb == "UrgentEvaluation":
            if patient.status != "waiting" or not assignment.get("doctor"):
                raise ValueError(
                    f"Cannot evaluate patient {patient_id}"
                )
            evaluated.add(patient_id)
            patient.status = "under_treatment"
        elif verb == "TransferToICU":
            bed_id = assignment.get("bed")
            bed = updated.beds.get(bed_id) if bed_id else None
            if bed is None or bed.type != "ICU" or patient_id not in evaluated:
                raise ValueError(f"Cannot transfer {patient_id} to ICU")
            patient.status = "transferred"
        else:
            if not assignment.get("bed") or patient_id not in evaluated:
                raise ValueError(f"Cannot start monitoring for {patient_id}")
            patient.monitored = True

    return updated
