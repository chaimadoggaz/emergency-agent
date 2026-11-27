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
        "Médecin Cardiologie — 1 libre; autres spécialités : 1 médecin libre",
        "Lit soins intensifs — 0 libres",
        "Salle Examen — 1 libre",
    ]

    state.assignments["P1"] = {
        "doctor": "D1",
        "room": "R1",
    }
    assert _missing_resources(state, "P1", requirements) == [
        "Lit soins intensifs — 0 libres",
    ]
