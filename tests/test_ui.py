import pytest

from environment.models import Bed, Doctor, Patient, Room, State
from ui.hospital_config import apply_config, config_from_state
from ui.payload import (
    build_hospital_payload,
    entity_locations,
    parse_predictions,
    patient_location,
)


def _state() -> State:
    state = State(
        patients={
            "P1": Patient(id="P1", age=72, hr=125, bp=84, spo2=88, temp=39.0,
                          vitals_history=[[110, 100, 93], [125, 84, 88]]),
            "P2": Patient(id="P2", age=45, hr=85, bp=120, spo2=97, temp=38.2),
        },
        doctors={
            "D1": Doctor(id="D1", specialty="Cardiology", available=False),
            "D2": Doctor(id="D2", specialty="General"),
        },
        beds={
            "ICU1": Bed(id="ICU1", type="ICU", available=False),
            "ER1": Bed(id="ER1", type="ER"),
        },
        rooms={"EXAM1": Room(id="EXAM1", type="Exam")},
    )
    state.assignments["P1"] = {"doctor": "D1", "bed": "ICU1"}
    state.patients["P1"].status = "transferred"
    return state


def test_parse_predictions_groups_ml_and_dl_by_patient():
    parsed = parse_predictions(
        ["ML_Risk(P1,High,0.87)", "DL_Risk(P1,Critical,0.99)", "ML_Risk(P2,Low,0.6)", "noise"]
    )
    assert parsed["P1"]["ml"] == {"label": "High", "p": 0.87}
    assert parsed["P1"]["dl"] == {"label": "Critical", "p": 0.99}
    assert "dl" not in parsed["P2"]


def test_locations_follow_assignments_and_status():
    state = _state()
    assert patient_location(state, "P1") == {"kind": "bed", "id": "ICU1"}
    assert patient_location(state, "P2") == {"kind": "waiting"}
    state.patients["P2"].status = "discharged"
    assert patient_location(state, "P2") == {"kind": "exit"}
    locations = entity_locations(state)
    assert locations["doctors"] == {
        "D1": {"kind": "with", "patient": "P1"},
        "D2": {"kind": "station"},
    }


def test_payload_uses_requirements_risk_and_previous_locations():
    state = _state()
    previous = {"patients": {"P1": {"kind": "waiting"}}, "doctors": {}}
    result = {
        "requirements": {"P1": {"risk": "Critical", "priority": 10, "urgent": True}},
        "predictions": ["ML_Risk(P1,High,0.87)", "ML_Risk(P2,Low,0.7)"],
    }
    payload = build_hospital_payload(state, result, previous)
    by_id = {p["id"]: p for p in payload["patients"]}
    assert by_id["P1"]["risk"] == "Critical"
    assert by_id["P1"]["previous_location"] == {"kind": "waiting"}
    assert by_id["P2"]["risk"] == "Low"  # falls back to the ML label
    assert payload["animate"] is True
    assert {b["id"]: b["holder"] for b in payload["beds"]} == {"ICU1": "P1", "ER1": None}


def test_config_round_trip_changes_nothing():
    state = _state()
    new_state, report = apply_config(state, config_from_state(state))
    assert not report.has_changes
    assert new_state.assignments == state.assignments
    assert new_state.beds["ICU1"].available is False  # still in use by P1


def test_new_rows_get_automatic_ids():
    state = _state()
    config = config_from_state(state)
    config["beds"].append({"id": None, "kind": "ICU", "in_service": None})
    config["beds"].append({"id": "", "kind": "ICU", "in_service": True})
    new_state, report = apply_config(state, config)
    assert report.added == ["ICU2", "ICU3"]
    assert new_state.beds["ICU2"].available is True


def test_removing_a_held_resource_returns_patient_to_queue():
    state = _state()
    config = config_from_state(state)
    config["beds"] = [row for row in config["beds"] if row["id"] != "ICU1"]
    new_state, report = apply_config(state, config)
    assert report.removed == ["ICU1"]
    assert report.released == [("P1", "ICU1")]
    assert new_state.assignments["P1"] == {"doctor": "D1"}
    assert new_state.patients["P1"].status == "waiting"
    assert state.patients["P1"].status == "transferred"  # original untouched


def test_taking_a_held_resource_out_of_service_releases_it():
    state = _state()
    config = config_from_state(state)
    for row in config["doctors"]:
        if row["id"] == "D1":
            row["in_service"] = False
    new_state, report = apply_config(state, config)
    assert report.released == [("P1", "D1")]
    assert new_state.doctors["D1"].available is False
    assert "doctor" not in new_state.assignments["P1"]


def test_exported_scenario_reloads_to_the_same_hospital():
    from environment.loader import load_scenario_data
    from ui.hospital_config import state_to_scenario

    state = _state()
    reloaded = load_scenario_data(state_to_scenario(state))
    assert set(reloaded.patients) == {"P1", "P2"}
    assert reloaded.patients["P1"].vitals_history == [[110, 100, 93], [125, 84, 88]]
    assert reloaded.beds["ICU1"].available is True  # held, so in service
    assert reloaded.doctors["D1"].specialty == "Cardiology"


def test_types_already_in_the_scenario_stay_valid():
    state = _state()
    state.doctors["D3"] = Doctor(id="D3", specialty="Emergency")
    _, report = apply_config(state, config_from_state(state))
    assert not report.has_changes


@pytest.mark.parametrize(
    "category,row,message",
    [
        ("beds", {"id": "ER1", "kind": "ER"}, "Duplicate"),
        ("beds", {"id": "B9", "kind": "Ward"}, "not a valid"),
        ("doctors", {"id": "D 9", "kind": "General"}, "letters"),
        ("rooms", {"id": "P1", "kind": "Exam"}, "patient"),
    ],
)
def test_invalid_rows_are_rejected(category, row, message):
    state = _state()
    config = config_from_state(state)
    config[category].append(row)
    with pytest.raises(ValueError, match=message):
        apply_config(state, config)
