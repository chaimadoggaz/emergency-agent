"""Schémas d'actions STRIPS : préconditions, add list, delete list.

Ces schémas documentent ce que `validate_plan` vérifie et simule (strips.py).
p = patient, d = médecin, b = lit, r = ressource, s = salle.
"""

ACTIONS = {
    "AssignDoctor(p,d)": {
        "pre": ["PatientWaiting(p)", "Doctor(d)", "Available(d)",
                "aucun DoctorAssigned(p,_)"],
        "add": ["DoctorAssigned(p,d)", "NotAvailable(d)"],
        "del": ["Available(d)"],
    },
    "ReserveICUBed(p,b)": {
        "pre": ["PatientWaiting(p)", "Bed(b)", "Type(b,ICU)", "Available(b)",
                "aucun BedAssigned(p,_)"],
        "add": ["BedAssigned(p,b)", "PatientAssignedToICU(p)", "NotAvailable(b)"],
        "del": ["Available(b)"],
    },
    "ReserveBed(p,b)": {
        "pre": ["PatientWaiting(p)", "Bed(b)", "Available(b)",
                "aucun BedAssigned(p,_)"],
        "add": ["BedAssigned(p,b)", "NotAvailable(b)"],
        "del": ["Available(b)"],
    },
    "AssignRoom(p,s)": {
        "pre": ["PatientWaiting(p)", "Room(s)", "Available(s)",
                "aucun RoomAssigned(p,_)"],
        "add": ["RoomAssigned(p,s)", "NotAvailable(s)"],
        "del": ["Available(s)"],
    },
    "UrgentEvaluation(p)": {
        "pre": ["PatientWaiting(p)", "DoctorAssigned(p,d)"],
        "add": ["Evaluated(p)"],
        "del": [],
    },
    "TransferToICU(p)": {
        "pre": ["BedAssigned(p,b)", "Type(b,ICU)", "Evaluated(p)"],
        "add": ["InICU(p)"],
        "del": ["PatientWaiting(p)"],
    },
    "StartMonitoring(p)": {
        "pre": ["BedAssigned(p,b)", "Evaluated(p)"],
        "add": ["Monitored(p)"],
        "del": [],
    },
    "CancelReservation(p,r)": {
        "pre": ["DoctorAssigned(p,r) ou BedAssigned(p,r) ou RoomAssigned(p,r)"],
        "add": ["Available(r)"],
        "del": ["NotAvailable(r)", "l'affectation correspondante"],
    },
}


def to_markdown() -> str:
    """Tableau prêt à coller dans le rapport."""
    lines = ["| Action | Préconditions | Effets ajoutés | Effets supprimés |",
             "|---|---|---|---|"]
    for name, a in ACTIONS.items():
        lines.append(
            f"| `{name}` | {', '.join(a['pre'])} | {', '.join(a['add'])} "
            f"| {', '.join(a['del']) or '—'} |"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    print(to_markdown())