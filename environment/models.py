"""Modèles de données de l'environnement hospitalier simulé."""

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Union


LOW_BP_THRESHOLD = 90


@dataclass
class Patient:
    """Représente un patient et ses constantes vitales."""

    id: str
    age: int
    hr: int
    bp: int
    spo2: int
    temp: float
    resp_rate: int = 16
    symptoms: List[str] = field(default_factory=list)
    status: Literal[
        "waiting", "under_treatment", "transferred", "discharged"
    ] = "waiting"
    vitals_history: List[List[int]] = field(default_factory=list)
    monitored: bool = False

    def low_bp(self) -> bool:
        """Indique si la tension systolique est basse."""
        return self.bp < LOW_BP_THRESHOLD


@dataclass
class Doctor:
    """Représente un médecin."""

    id: str
    specialty: str
    available: bool = True


@dataclass
class Nurse:
    """Représente un infirmier ou une infirmière."""

    id: str
    available: bool = True


@dataclass
class Bed:
    """Représente un lit de type ICU ou ER."""

    id: str
    type: Literal["ICU", "ER"]
    available: bool = True


@dataclass
class Equipment:
    """Représente un équipement hospitalier."""

    id: str
    type: str
    available: bool = True


@dataclass
class Room:
    """Représente une salle d'examen ou de radiologie."""

    id: str
    type: Literal["Exam", "Radiology"]
    available: bool = True


Resource = Union[Doctor, Nurse, Bed, Equipment, Room]


@dataclass
class State:
    """Contient l'état courant de la simulation hospitalière."""

    patients: Dict[str, Patient] = field(default_factory=dict)
    doctors: Dict[str, Doctor] = field(default_factory=dict)
    nurses: Dict[str, Nurse] = field(default_factory=dict)
    beds: Dict[str, Bed] = field(default_factory=dict)
    equipment: Dict[str, Equipment] = field(default_factory=dict)
    rooms: Dict[str, Room] = field(default_factory=dict)
    assignments: Dict[str, Dict[str, Optional[str]]] = field(
        default_factory=dict
    )
    time: int = 0

    def copy(self) -> "State":
        """Retourne une copie indépendante de l'état."""
        return deepcopy(self)

    def waiting_patients(self) -> List[Patient]:
        """Retourne les patients actuellement en attente."""
        return [
            patient
            for patient in self.patients.values()
            if patient.status == "waiting"
        ]

    def available_doctors(self) -> List[Doctor]:
        """Retourne les médecins disponibles."""
        return [
            doctor
            for doctor in self.doctors.values()
            if doctor.available
        ]

    def available_beds(self, bed_type: Optional[str] = None) -> List[Bed]:
        """Retourne les lits disponibles, éventuellement filtrés par type."""
        return [
            bed
            for bed in self.beds.values()
            if bed.available and (bed_type is None or bed.type == bed_type)
        ]

    def get_resource(self, resource_id: str) -> Optional[Resource]:
        """Recherche une ressource par identifiant."""
        for resources in (
            self.doctors,
            self.nurses,
            self.beds,
            self.equipment,
            self.rooms,
        ):
            resource = resources.get(resource_id)
            if resource is not None:
                return resource
        return None
