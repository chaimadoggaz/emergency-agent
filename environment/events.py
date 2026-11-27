"""Mise à jour de l'état et validation des changements d'environnement."""

import re
from typing import Any, Dict, List, Optional

from .models import Patient, State


def apply_event(state: State, event: Dict[str, Any]) -> State:
    """Applique un événement et retourne un nouvel état indépendant."""
    event_type = event.get("type")
    if not isinstance(event_type, str):
        raise ValueError("L'événement doit contenir un type valide.")
    if "time" not in event:
        raise ValueError("L'événement doit contenir un temps.")
    payload = event.get("payload")
    if not isinstance(payload, dict):
        raise ValueError("L'événement doit contenir un payload objet.")

    updated = state.copy()
    updated.time = event["time"]

    if event_type == "NEW_PATIENT":
        _add_patient(updated, payload)
    elif event_type in {"RESOURCE_UNAVAILABLE", "RESOURCE_AVAILABLE"}:
        _set_resource_availability(
            updated,
            payload,
            available=event_type == "RESOURCE_AVAILABLE",
        )
    elif event_type == "VITALS_UPDATE":
        _update_vitals(updated, payload)
    elif event_type == "PATIENT_DISCHARGED":
        _discharge_patient(updated, payload)
    else:
        raise ValueError(f"Type d'événement inconnu : {event_type}")

    return updated


def detect_changes(old_state: State, new_state: State) -> List[str]:
    """Retourne les catégories de changements entre deux états."""
    changes: List[str] = []

    if set(old_state.patients) != set(new_state.patients):
        changes.append("patients_changed")
    for patient_id in set(old_state.patients) & set(new_state.patients):
        old_patient = old_state.patients[patient_id]
        new_patient = new_state.patients[patient_id]
        if (
            old_patient.hr != new_patient.hr
            or old_patient.bp != new_patient.bp
            or old_patient.spo2 != new_patient.spo2
            or old_patient.temp != new_patient.temp
            or old_patient.resp_rate != new_patient.resp_rate
            or old_patient.vitals_history != new_patient.vitals_history
        ):
            changes.append("vitals_updated")
        if old_patient.status != new_patient.status:
            changes.append("patient_status_changed")
        if old_patient.monitored != new_patient.monitored:
            changes.append("patient_monitoring_changed")

    for resources in (
        (old_state.doctors, new_state.doctors),
        (old_state.nurses, new_state.nurses),
        (old_state.beds, new_state.beds),
        (old_state.equipment, new_state.equipment),
        (old_state.rooms, new_state.rooms),
    ):
        old_resources, new_resources = resources
        if set(old_resources) != set(new_resources):
            changes.append("resources_changed")
        for resource_id in set(old_resources) & set(new_resources):
            if old_resources[resource_id].available != (
                new_resources[resource_id].available
            ):
                changes.append("resource_availability_changed")

    if old_state.assignments != new_state.assignments:
        changes.append("assignments_changed")
    if old_state.time != new_state.time:
        changes.append("time_changed")

    return list(dict.fromkeys(changes))


def plan_still_valid(plan: Any, state: State) -> bool:
    """Vérifie que les ressources référencées par un plan sont disponibles."""
    if isinstance(plan, dict):
        for patient_id, allocation in plan.items():
            if patient_id in {"cost", "expanded"}:
                continue
            if patient_id not in state.patients:
                return False
            if not isinstance(allocation, dict):
                return False
            for key in ("doctor", "bed", "room"):
                resource_id = allocation.get(key)
                if resource_id is not None and not _resource_available(
                    state, resource_id
                ):
                    return False
        return True

    if not isinstance(plan, list):
        return False

    action_patterns = (
        (
            re.compile(r"^(AssignDoctor)\(([^,]+),([^)]+)\)$"),
            "doctor",
        ),
        (
            re.compile(r"^(ReserveICUBed|ReserveBed|AssignBed)\(([^,]+),([^)]+)\)$"),
            "bed",
        ),
        (
            re.compile(r"^(AssignRoom)\(([^,]+),([^)]+)\)$"),
            "room",
        ),
    )
    for action in plan:
        if not isinstance(action, str):
            return False
        for pattern, resource_kind in action_patterns:
            match = pattern.match(action)
            if match:
                verb, patient_id, resource_id = match.groups()
                if patient_id not in state.patients:
                    return False
                if not _resource_available(state, resource_id):
                    return False
                if resource_kind == "bed":
                    bed = state.beds.get(resource_id)
                    if bed is None or (
                        verb == "ReserveICUBed" and bed.type != "ICU"
                    ):
                        return False
                elif resource_kind == "doctor" and resource_id not in state.doctors:
                    return False
                elif resource_kind == "room" and resource_id not in state.rooms:
                    return False
                break
    return True


def _add_patient(state: State, payload: Dict[str, Any]) -> None:
    patient_data = payload.get("patient")
    if not isinstance(patient_data, dict):
        raise ValueError("NEW_PATIENT.payload.patient doit être un objet.")
    patient_id = patient_data.get("id")
    if not isinstance(patient_id, str) or not patient_id:
        raise ValueError("Le nouveau patient doit avoir un identifiant.")
    if patient_id in state.patients:
        raise ValueError(f"Le patient existe déjà : {patient_id}")

    state.patients[patient_id] = Patient(
        id=patient_id,
        age=patient_data["age"],
        hr=patient_data["hr"],
        bp=patient_data["bp"],
        spo2=patient_data["spo2"],
        temp=patient_data["temp"],
        resp_rate=patient_data.get("resp_rate", 16),
        symptoms=patient_data.get("symptoms", []),
        status="waiting",
        vitals_history=patient_data.get("vitals_history", []),
    )


def _set_resource_availability(
    state: State,
    payload: Dict[str, Any],
    available: bool,
) -> None:
    resource_id = payload.get("resource")
    if not isinstance(resource_id, str) or not resource_id:
        raise ValueError("Le payload doit contenir resource.")
    resource = state.get_resource(resource_id)
    if resource is None:
        raise ValueError(f"Ressource inconnue : {resource_id}")
    if available:
        for assignment in state.assignments.values():
            if resource_id in assignment.values():
                raise ValueError(
                    f"La ressource est encore affectée : {resource_id}"
                )
    else:
        for patient_id, assignment in list(state.assignments.items()):
            assigned_kinds = [
                kind
                for kind, assigned_id in assignment.items()
                if assigned_id == resource_id
            ]
            if assigned_kinds:
                for kind in assigned_kinds:
                    assignment.pop(kind)
                if not assignment:
                    state.assignments.pop(patient_id)
                state.patients[patient_id].status = "waiting"
    resource.available = available


def _update_vitals(state: State, payload: Dict[str, Any]) -> None:
    patient_id = payload.get("patient_id")
    if not isinstance(patient_id, str) or patient_id not in state.patients:
        raise ValueError(f"Patient inconnu : {patient_id}")
    patient = state.patients[patient_id]
    required = ("hr", "bp", "spo2")
    if any(key not in payload for key in required):
        raise ValueError("VITALS_UPDATE doit contenir hr, bp et spo2.")
    if patient.status == "discharged":
        raise ValueError(
            f"Impossible de mettre à jour les constantes du patient sorti : "
            f"{patient_id}"
        )
    patient.hr = payload["hr"]
    patient.bp = payload["bp"]
    patient.spo2 = payload["spo2"]
    if "temp" in payload:
        patient.temp = payload["temp"]
    if "resp_rate" in payload:
        patient.resp_rate = payload["resp_rate"]
    patient.vitals_history.append([patient.hr, patient.bp, patient.spo2])
    patient.status = "waiting"


def _discharge_patient(state: State, payload: Dict[str, Any]) -> None:
    patient_id = payload.get("patient_id")
    if not isinstance(patient_id, str) or patient_id not in state.patients:
        raise ValueError(f"Patient inconnu : {patient_id}")
    state.patients[patient_id].status = "discharged"
    state.patients[patient_id].monitored = False
    assignment = state.assignments.pop(patient_id, None)
    if assignment is None:
        return
    for resource_id in assignment.values():
        if resource_id is None:
            continue
        resource = state.get_resource(resource_id)
        if resource is not None:
            resource.available = True


def _resource_available(state: State, resource_id: str) -> bool:
    resource = state.get_resource(resource_id)
    return resource is not None and resource.available
