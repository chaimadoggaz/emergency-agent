from environment.models import Bed, Doctor, Patient, Room, State
from ui.insights import (
    new_timeline,
    plan_diff,
    record_snapshot,
    wait_rows,
    waiting_reasons,
)


def _state() -> State:
    """P1 (Low) holds D1 + ICU1; ICU2 is out of service; P2 (Critical) waits for an ICU bed."""
    state = State(
        patients={
            "P1": Patient(id="P1", age=40, hr=80, bp=120, spo2=98, temp=37.0,
                          status="transferred"),
            "P2": Patient(id="P2", age=80, hr=140, bp=80, spo2=85, temp=39.5),
        },
        doctors={
            "D1": Doctor(id="D1", specialty="General", available=False),
            "D2": Doctor(id="D2", specialty="Surgery"),
        },
        beds={
            "ICU1": Bed(id="ICU1", type="ICU", available=False),
            "ICU2": Bed(id="ICU2", type="ICU", available=False),
            "ER1": Bed(id="ER1", type="ER"),
        },
        rooms={"EXAM1": Room(id="EXAM1", type="Exam")},
    )
    state.assignments["P1"] = {"doctor": "D1", "bed": "ICU1"}
    return state


REQUIREMENTS = {
    "P1": {"risk": "Low", "icu": True, "bed": "ICU"},
    "P2": {"risk": "Critical", "icu": True, "bed": "ICU", "specialty": "Cardiology"},
}


def test_waiting_reason_names_the_missing_bed_and_how_to_free_one():
    reason = waiting_reasons(_state(), REQUIREMENTS)["P2"]
    assert reason["blockers"] == ["ICU bed"]
    assert "ICU1 → P1" in reason["summary"]
    assert "out of service: ICU2" in reason["summary"]
    fixes = " ".join(reason["fixes"])
    assert "Bring ICU2 back into service" in fixes
    assert "P1 (Low, holds ICU1)" in fixes


def test_doctor_of_another_specialty_does_not_block():
    # D2 (Surgery) is free: the search accepts any free doctor.
    reason = waiting_reasons(_state(), REQUIREMENTS)["P2"]
    assert "doctor" not in reason["blockers"]
    assert reason["needs"][0] == "a doctor (ideally Cardiology)"


def test_missing_resource_type_suggests_adding_one():
    requirements = {"P2": {"risk": "High", "room": "Radiology"}}
    reason = waiting_reasons(_state(), requirements)["P2"]
    assert "no Radiology room at all" in reason["summary"]
    assert reason["fixes"] == ["Add a Radiology room in Update → Resources."]


def test_only_waiting_patients_are_explained():
    assert set(waiting_reasons(_state(), REQUIREMENTS)) == {"P2"}


def test_plan_diff_reports_status_changes_and_handoffs():
    old = _state()
    new = old.copy()
    new.patients["P1"].status = "discharged"
    new.patients["P2"].status = "transferred"
    new.assignments = {"P2": {"doctor": "D1", "bed": "ICU1"}}
    diff = plan_diff(old, new)
    assert diff["handoffs"] == ["D1: P1 → P2", "ICU1: P1 → P2"]
    rows = {row["Patient"]: row for row in diff["patients"]}
    assert rows["P1"]["Status"] == "Transferred to ICU → Discharged"
    assert rows["P1"]["Released"] == "D1, ICU1"
    assert rows["P2"]["Assigned"] == "D1, ICU1"


def test_snapshots_track_waits_and_occupancy():
    state = _state()
    timeline = new_timeline()
    first = record_snapshot(timeline, state, REQUIREMENTS, "Scenario loaded")
    assert first["Waiting"] == 1 and first["urgent_waiting"] == 1
    assert first["ICU beds"] == 100.0  # ICU2 is out of service, not counted
    assert first["Doctors"] == 50.0

    state = state.copy()
    state.time = 3
    state.patients["P2"].status = "under_treatment"
    state.assignments["P2"] = {"doctor": "D2"}
    state.doctors["D2"].available = False
    second = record_snapshot(timeline, state, REQUIREMENTS, "Doctor freed")
    assert second["step"] == 1
    assert second["avg_wait"] == 1.5  # P1: 0, P2: 3
    rows = {row["Patient"]: row for row in wait_rows(timeline, state, REQUIREMENTS)}
    assert rows["P2"] == {"Patient": "P2", "Risk": "Critical", "Wait": 3, "Phase": "Treated"}
