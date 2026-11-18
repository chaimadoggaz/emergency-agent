"""Tests de l'environnement et de ses formats de faits."""

from pathlib import Path

import pytest

from environment.events import apply_event, detect_changes, plan_still_valid
from environment.facts import state_to_facts
from environment.loader import load_scenario


SCENARIO_PATH = (
    Path(__file__).parents[1] / "data" / "scenarios" / "scenario1.json"
)


def test_load_scenario1_counts_resources() -> None:
    """Le scénario de référence contient les ressources attendues."""
    state = load_scenario(str(SCENARIO_PATH))

    assert len(state.patients) == 3
    assert len(state.doctors) == 2
    assert len(state.beds) == 3
    assert all(patient.status == "waiting" for patient in state.patients.values())
    assert state.assignments == {}


def test_state_to_facts_marks_only_low_blood_pressure_patients() -> None:
    """Le seuil de tension basse est appliqué strictement."""
    facts = state_to_facts(load_scenario(str(SCENARIO_PATH)))

    assert "LowBloodPressure(P1)" in facts
    assert "LowBloodPressure(P2)" not in facts


def test_state_to_facts_marks_available_icu() -> None:
    """Les ressources disponibles produisent un fait Available."""
    facts = state_to_facts(load_scenario(str(SCENARIO_PATH)))

    assert "Available(ICU1)" in facts


def test_scenario1_loads_typed_rooms_without_room_type_facts() -> None:
    """Les salles sont typées dans l'état, sans prédicat Type pour les salles."""
    state = load_scenario(str(SCENARIO_PATH))
    facts = state_to_facts(state)

    assert state.rooms["XR1"].type == "Radiology"
    assert state.rooms["EXAM1"].type == "Exam"
    assert "Room(XR1)" in facts
    assert "Available(XR1)" in facts
    assert "Type(XR1,Radiology)" not in facts


def test_state_copy_is_independent() -> None:
    """La copie profonde ne modifie pas l'état original."""
    state = load_scenario(str(SCENARIO_PATH))
    copied = state.copy()

    copied.patients["P1"].symptoms.append("Dizziness")
    copied.doctors["D1"].available = False
    copied.assignments["P1"] = {"doctor": "D1", "bed": "ICU1"}

    assert "Dizziness" not in state.patients["P1"].symptoms
    assert state.doctors["D1"].available is True
    assert state.assignments == {}


def test_new_patient_event_does_not_mutate_original_state() -> None:
    """L'arrivée d'un patient produit un nouvel état."""
    state = load_scenario(str(SCENARIO_PATH))
    event = {
        "type": "NEW_PATIENT",
        "time": 5,
        "payload": {
            "patient": {
                "id": "P4",
                "age": 50,
                "hr": 90,
                "bp": 115,
                "spo2": 98,
                "temp": 37.1,
                "symptoms": ["Headache"],
            }
        },
    }

    updated = apply_event(state, event)

    assert "P4" not in state.patients
    assert updated.patients["P4"].status == "waiting"
    assert updated.time == 5


def test_resource_event_and_vitals_update_are_detected() -> None:
    """Les changements de ressource et de constantes sont détectés."""
    state = load_scenario(str(SCENARIO_PATH))
    unavailable = apply_event(
        state,
        {
            "type": "RESOURCE_UNAVAILABLE",
            "time": 12,
            "payload": {"resource": "ICU1"},
        },
    )
    updated = apply_event(
        unavailable,
        {
            "type": "VITALS_UPDATE",
            "time": 13,
            "payload": {
                "patient_id": "P2",
                "hr": 110,
                "bp": 88,
                "spo2": 90,
            },
        },
    )

    changes = detect_changes(state, updated)
    assert updated.beds["ICU1"].available is False
    assert updated.patients["P2"].vitals_history[-1] == [110, 88, 90]
    assert "resource_availability_changed" in changes
    assert "vitals_updated" in changes


def test_discharge_releases_assigned_resources() -> None:
    """La sortie d'un patient libère le médecin et le lit affectés."""
    state = load_scenario(str(SCENARIO_PATH))
    state.assignments["P1"] = {"doctor": "D1", "bed": "ICU1"}
    state.doctors["D1"].available = False
    state.beds["ICU1"].available = False

    updated = apply_event(
        state,
        {
            "type": "PATIENT_DISCHARGED",
            "time": 20,
            "payload": {"patient_id": "P1"},
        },
    )

    assert updated.patients["P1"].status == "discharged"
    assert "P1" not in updated.assignments
    assert updated.doctors["D1"].available is True
    assert updated.beds["ICU1"].available is True


def test_plan_becomes_invalid_when_icu_is_unavailable() -> None:
    """Un plan qui référence une ressource indisponible est invalidé."""
    state = load_scenario(str(SCENARIO_PATH))
    plan = {"P1": {"doctor": "D1", "bed": "ICU1"}}
    assert plan_still_valid(plan, state) is True

    updated = apply_event(
        state,
        {
            "type": "RESOURCE_UNAVAILABLE",
            "time": 12,
            "payload": {"resource": "ICU1"},
        },
    )
    assert plan_still_valid(plan, updated) is False


def test_unknown_event_or_resource_is_rejected() -> None:
    """Les événements invalides produisent une erreur explicite."""
    state = load_scenario(str(SCENARIO_PATH))

    with pytest.raises(ValueError, match="Type d'événement inconnu"):
        apply_event(state, {"type": "UNKNOWN", "time": 1, "payload": {}})
    with pytest.raises(ValueError, match="Ressource inconnue"):
        apply_event(
            state,
            {
                "type": "RESOURCE_UNAVAILABLE",
                "time": 1,
                "payload": {"resource": "NOPE"},
            },
        )
