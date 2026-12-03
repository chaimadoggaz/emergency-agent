"""Turn the agent's state and cycle result into JSON for the animated views.

Everything here is pure (no Streamlit), so it can be unit-tested.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Optional

from environment.models import State


_PREDICTION = re.compile(r"^(ML|DL)_Risk\(([^,]+),([^,]+),([^)]+)\)$")

STATUS_LABELS = {
    "waiting": "Waiting",
    "under_treatment": "Under treatment",
    "transferred": "Transferred to ICU",
    "discharged": "Discharged",
}


def parse_predictions(predictions: list) -> Dict[str, Dict[str, dict]]:
    """``["ML_Risk(P1,High,0.87)", ...]`` -> ``{"P1": {"ml": {...}, "dl": {...}}}``."""
    parsed: Dict[str, Dict[str, dict]] = {}
    for fact in predictions or []:
        match = _PREDICTION.match(str(fact).strip())
        if not match:
            continue
        source, patient_id, label, probability = match.groups()
        try:
            value = float(probability)
        except ValueError:
            continue
        parsed.setdefault(patient_id, {})[source.lower()] = {
            "label": label,
            "p": value,
        }
    return parsed


def patient_location(state: State, patient_id: str) -> dict:
    """Where the patient physically is: bed, room, treatment area, waiting area or gone."""
    patient = state.patients[patient_id]
    if patient.status == "discharged":
        return {"kind": "exit"}
    assignment = state.assignments.get(patient_id, {})
    if assignment.get("bed"):
        return {"kind": "bed", "id": assignment["bed"]}
    if assignment.get("room"):
        return {"kind": "room", "id": assignment["room"]}
    if patient.status in {"under_treatment", "transferred"}:
        return {"kind": "treatment"}
    return {"kind": "waiting"}


def doctor_location(state: State, doctor_id: str) -> dict:
    """With the patient they are assigned to, at the station, or off duty."""
    for patient_id, assignment in state.assignments.items():
        if assignment.get("doctor") == doctor_id:
            return {"kind": "with", "patient": patient_id}
    if state.doctors[doctor_id].available:
        return {"kind": "station"}
    return {"kind": "off"}


def entity_locations(state: State) -> dict:
    """Snapshot used to animate the transition after the next event."""
    return {
        "patients": {
            patient_id: patient_location(state, patient_id)
            for patient_id in state.patients
        },
        "doctors": {
            doctor_id: doctor_location(state, doctor_id)
            for doctor_id in state.doctors
        },
    }


def location_label(location: dict) -> str:
    kind = location.get("kind")
    if kind == "bed":
        return f"Bed {location['id']}"
    if kind == "room":
        return f"Room {location['id']}"
    if kind == "treatment":
        return "Treatment area"
    if kind == "exit":
        return "Discharged"
    return "Waiting area"


def _holders(state: State) -> Dict[str, str]:
    return {
        resource_id: patient_id
        for patient_id, assignment in state.assignments.items()
        for resource_id in assignment.values()
        if resource_id
    }


def build_hospital_payload(
    state: State,
    result: dict,
    previous_locations: Optional[dict] = None,
) -> Dict[str, Any]:
    """Everything the 3D hospital and the monitor wall need, JSON-serialisable."""
    requirements = result.get("requirements") or {}
    predictions = parse_predictions(result.get("predictions") or [])
    holders = _holders(state)
    previous_locations = previous_locations or {}
    previous_patients = previous_locations.get("patients", {})
    previous_doctors = previous_locations.get("doctors", {})

    patients = []
    for patient in state.patients.values():
        need = requirements.get(patient.id, {})
        prediction = predictions.get(patient.id, {})
        risk = need.get("risk") or prediction.get("ml", {}).get("label") or "Low"
        location = patient_location(state, patient.id)
        patients.append(
            {
                "id": patient.id,
                "age": patient.age,
                "status": patient.status,
                "status_label": STATUS_LABELS.get(patient.status, patient.status),
                "risk": risk,
                "priority": need.get("priority"),
                "urgent": bool(need.get("urgent")),
                "needs": {
                    "bed": need.get("bed"),
                    "room": need.get("room"),
                    "specialty": need.get("specialty"),
                },
                "hr": patient.hr,
                "bp": patient.bp,
                "spo2": patient.spo2,
                "temp": patient.temp,
                "resp_rate": patient.resp_rate,
                "symptoms": list(patient.symptoms),
                "history": [list(reading) for reading in patient.vitals_history],
                "monitored": patient.monitored,
                "ml": prediction.get("ml"),
                "dl": prediction.get("dl"),
                "assignment": dict(state.assignments.get(patient.id, {})),
                "location": location,
                "location_label": location_label(location),
                "previous_location": previous_patients.get(patient.id),
            }
        )

    def resources(items: dict, kind_attr: Optional[str]) -> list:
        return [
            {
                "id": item.id,
                "kind": getattr(item, kind_attr) if kind_attr else "Nurse",
                "available": item.available,
                "holder": holders.get(item.id),
            }
            for item in items.values()
        ]

    doctors = resources(state.doctors, "specialty")
    for doctor in doctors:
        doctor["location"] = doctor_location(state, doctor["id"])
        doctor["previous_location"] = previous_doctors.get(doctor["id"])

    return {
        "time": state.time,
        "patients": patients,
        "doctors": doctors,
        "nurses": resources(state.nurses, None),
        "beds": resources(state.beds, "type"),
        "rooms": resources(state.rooms, "type"),
        "equipment": resources(state.equipment, "type"),
        "animate": bool(previous_locations),
    }
