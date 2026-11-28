from app import _missing_resources
from environment.models import Bed, Doctor, Patient, Room, State


def test_missing_resources_show_required_types_and_free_counts() -> None:
    state = State(
        patients={
            "P1": Patient(
                id="P1",
                age=45,
                hr=90,
                bp=120,
                spo2=98,
                temp=37.0,
            )
        },
        doctors={
            "D1": Doctor(id="D1", specialty="Cardiology"),
            "D2": Doctor(id="D2", specialty="General"),
        },
        beds={"ICU1": Bed(id="ICU1", type="ICU", available=False)},
        rooms={"R1": Room(id="R1", type="Exam")},
    )
    requirements = {
        "specialty": "Cardiology",
        "bed": "ICU",
        "room": "Exam",
    }

    assert _missing_resources(state, "P1", requirements) == [
        "Cardiology doctor — 1 free; other specialties: 1 free doctor",
        "ICU bed — 0 free",
        "Exam room — 1 free",
    ]

    state.assignments["P1"] = {
        "doctor": "D1",
        "room": "R1",
    }
    assert _missing_resources(state, "P1", requirements) == [
        "ICU bed — 0 free",
    ]
