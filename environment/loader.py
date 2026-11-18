"""Chargement des scénarios JSON de l'environnement."""

import json
from pathlib import Path
from typing import Any, Dict, Mapping

from .models import Bed, Doctor, Equipment, Nurse, Patient, Room, State


def load_scenario(path: str) -> State:
    """Charge un scénario JSON et construit un état initial."""
    with Path(path).open("r", encoding="utf-8") as scenario_file:
        data: Dict[str, Any] = json.load(scenario_file)
    return load_scenario_data(data)


def load_scenario_data(data: Mapping[str, Any]) -> State:
    """Construit un état à partir d'un objet scénario déjà décodé."""
    patients = {
        item["id"]: Patient(
            id=item["id"],
            age=item["age"],
            hr=item["hr"],
            bp=item["bp"],
            spo2=item["spo2"],
            temp=item["temp"],
            resp_rate=item.get("resp_rate", 16),
            symptoms=item.get("symptoms", []),
            status="waiting",
            vitals_history=item.get("vitals_history", []),
        )
        for item in data.get("patients", [])
    }
    doctors = {
        item["id"]: Doctor(
            id=item["id"],
            specialty=item["specialty"],
            available=item.get("available", True),
        )
        for item in data.get("doctors", [])
    }
    nurses = {
        item["id"]: Nurse(
            id=item["id"],
            available=item.get("available", True),
        )
        for item in data.get("nurses", [])
    }
    beds = {
        item["id"]: Bed(
            id=item["id"],
            type=item["type"],
            available=item.get("available", True),
        )
        for item in data.get("beds", [])
    }
    equipment = {
        item["id"]: Equipment(
            id=item["id"],
            type=item["type"],
            available=item.get("available", True),
        )
        for item in data.get("equipment", [])
    }
    rooms = {
        item["id"]: Room(
            id=item["id"],
            type=item["type"],
            available=item.get("available", True),
        )
        for item in data.get("rooms", [])
    }

    return State(
        patients=patients,
        doctors=doctors,
        nurses=nurses,
        beds=beds,
        equipment=equipment,
        rooms=rooms,
        assignments={},
        time=0,
    )
