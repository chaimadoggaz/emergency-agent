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
        raise ValueError("Le plan doit être une liste d'actions.")

    updated = state.copy()
    evaluated = set()

    for action in plan:
        if not isinstance(action, str):
            raise ValueError("Une action du plan n'est pas une chaîne.")

        match = _RESOURCE_ACTION.fullmatch(action)
        if match:
            verb, patient_id, resource_id = match.groups()
            patient = updated.patients.get(patient_id)
            if patient is None:
                raise ValueError(f"Patient inconnu : {patient_id}")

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
                        f"Réservation inexistante : {patient_id}/{resource_id}"
                    )
                assignment.pop(kind)
                if not assignment:
                    updated.assignments.pop(patient_id)
                resource.available = True
                continue

            if patient.status != "waiting":
                raise ValueError(f"Patient non en attente : {patient_id}")
            resource = updated.get_resource(resource_id)
            if resource is None:
                raise ValueError(f"Ressource inconnue : {resource_id}")
            if not resource.available:
                raise ValueError(f"Ressource indisponible : {resource_id}")

            assignment = updated.assignments.setdefault(patient_id, {})
            if verb == "AssignDoctor":
                if resource_id not in updated.doctors:
                    raise ValueError(f"{resource_id} n'est pas un médecin")
                kind = "doctor"
            elif verb in {"ReserveICUBed", "ReserveBed", "AssignBed"}:
                if resource_id not in updated.beds:
                    raise ValueError(f"{resource_id} n'est pas un lit")
                if verb == "ReserveICUBed" and resource.type != "ICU":
                    raise ValueError(f"{resource_id} n'est pas un lit ICU")
                kind = "bed"
            else:
                if resource_id not in updated.rooms:
                    raise ValueError(f"{resource_id} n'est pas une salle")
                kind = "room"

            if kind in assignment:
                raise ValueError(f"{kind} déjà affecté à {patient_id}")
            assignment[kind] = resource_id
            resource.available = False
            continue

        match = _PATIENT_ACTION.fullmatch(action)
        if not match:
            raise ValueError(f"Action inconnue : {action}")
        verb, patient_id = match.groups()
        patient = updated.patients.get(patient_id)
        if patient is None:
            raise ValueError(f"Patient inconnu : {patient_id}")
        assignment = updated.assignments.get(patient_id, {})

        if verb == "UrgentEvaluation":
            if patient.status != "waiting" or not assignment.get("doctor"):
                raise ValueError(
                    f"Évaluation impossible pour le patient {patient_id}"
                )
            evaluated.add(patient_id)
            patient.status = "under_treatment"
        elif verb == "TransferToICU":
            bed_id = assignment.get("bed")
            bed = updated.beds.get(bed_id) if bed_id else None
            if bed is None or bed.type != "ICU" or patient_id not in evaluated:
                raise ValueError(f"Transfert ICU impossible pour {patient_id}")
            patient.status = "transferred"
        else:
            if not assignment.get("bed") or patient_id not in evaluated:
                raise ValueError(f"Surveillance impossible pour {patient_id}")
            patient.monitored = True

    return updated
