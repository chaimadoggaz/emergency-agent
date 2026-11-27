"""Conversion de l'état de simulation en faits de la logique."""

from typing import List

from .models import State


def state_to_facts(state: State) -> List[str]:
    """Convertit l'état courant en faits sans espaces."""
    facts: List[str] = []

    for patient in state.patients.values():
        facts.extend(
            [
                f"Patient({patient.id})",
                f"Age({patient.id},{patient.age})",
                f"HeartRate({patient.id},{patient.hr})",
                f"OxygenSaturation({patient.id},{patient.spo2})",
                f"Temperature({patient.id},{patient.temp:g})",
                f"RespRate({patient.id},{patient.resp_rate})",
            ]
        )
        if patient.low_bp():
            facts.append(f"LowBloodPressure({patient.id})")
        for symptom in patient.symptoms:
            facts.append(f"HasSymptom({patient.id},{symptom})")
        if patient.status == "waiting":
            facts.append(f"PatientWaiting({patient.id})")
        if patient.status == "transferred":
            facts.append(f"InICU({patient.id})")
        if patient.monitored:
            facts.append(f"Monitored({patient.id})")

    for doctor in state.doctors.values():
        facts.append(f"Doctor({doctor.id})")
        facts.append(f"Specialty({doctor.id},{doctor.specialty})")
        facts.append(
            f"{'Available' if doctor.available else 'NotAvailable'}"
            f"({doctor.id})"
        )

    for nurse in state.nurses.values():
        facts.append(f"Nurse({nurse.id})")
        facts.append(
            f"{'Available' if nurse.available else 'NotAvailable'}"
            f"({nurse.id})"
        )

    for bed in state.beds.values():
        facts.extend(
            [
                f"Bed({bed.id})",
                f"Type({bed.id},{bed.type})",
                f"{'Available' if bed.available else 'NotAvailable'}"
                f"({bed.id})",
            ]
        )

    for equipment in state.equipment.values():
        facts.append(f"Equipment({equipment.id})")
        facts.append(
            f"{'Available' if equipment.available else 'NotAvailable'}"
            f"({equipment.id})"
        )

    for room in state.rooms.values():
        facts.append(f"Room({room.id})")
        facts.append(
            f"{'Available' if room.available else 'NotAvailable'}"
            f"({room.id})"
        )

    for patient_id, assignment in state.assignments.items():
        doctor_id = assignment.get("doctor")
        bed_id = assignment.get("bed")
        if doctor_id is not None:
            facts.append(f"DoctorAssigned({patient_id},{doctor_id})")
        if bed_id is not None:
            facts.append(f"BedAssigned({patient_id},{bed_id})")
            bed = state.beds.get(bed_id)
            if bed is not None and bed.type == "ICU":
                facts.append(f"PatientAssignedToICU({patient_id})")

    return facts
