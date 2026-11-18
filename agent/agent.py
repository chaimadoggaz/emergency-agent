"""Orchestration du cycle de décision de l'agent."""

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

from dl import InsufficientHistoryError
from environment.events import apply_event
from environment.facts import state_to_facts
from environment.models import Patient, State


Prediction = Tuple[str, float]
Predictor = Callable[[dict], Prediction]
SequencePredictor = Callable[[list], Prediction]
SearchFunction = Callable[[dict, State], dict]
PlanFunction = Callable[[dict, State], List[str]]
Validator = Callable[[List[str], State], Tuple[bool, str]]


@dataclass
class Agent:
    """Coordonne l'environnement et les modules de décision."""

    state: State
    ml_predictor: Optional[Predictor] = None
    dl_predictor: Optional[SequencePredictor] = None
    knowledge_base: Optional[Any] = None
    search_function: Optional[SearchFunction] = None
    make_plan_function: Optional[PlanFunction] = None
    validate_plan_function: Optional[Validator] = None

    def handle_event(self, event: dict) -> Dict[str, Any]:
        """Applique un événement puis relance un cycle complet."""
        self.state = apply_event(self.state, event)
        return self.run_cycle()

    def run_cycle(self) -> Dict[str, Any]:
        """Exécute le cycle d'observation, de raisonnement et de planification."""
        facts = state_to_facts(self.state)
        predictions = self._predict()
        all_facts = facts + predictions

        inference: Any = []
        requirements: dict = {}
        if self.knowledge_base is not None:
            # La KB est reconstruite à chaque cycle : aucun fait obsolète.
            if hasattr(self.knowledge_base, "reset_facts"):
                self.knowledge_base.reset_facts()
            self.knowledge_base.add_facts(all_facts)
            inference = self.knowledge_base.forward_chain()
            requirements = self.knowledge_base.get_requirements()

        allocation: dict = {}
        if self.search_function is not None:
            allocation = self.search_function(requirements, self.state)

        plan: List[str] = []
        if self.make_plan_function is not None:
            plan = self.make_plan_function(allocation, self.state)

        plan_valid: Optional[Tuple[bool, str]] = None
        if self.validate_plan_function is not None:
            plan_valid = self.validate_plan_function(plan, self.state)

        return {
            "state": self.state,
            "facts": all_facts,
            "predictions": predictions,
            "inference": inference,
            "requirements": requirements,
            "allocation": allocation,
            "plan": plan,
            "plan_valid": plan_valid,
        }

    def _predict(self) -> List[str]:
        predictions: List[str] = []
        for patient in self.state.patients.values():
            if self.ml_predictor is not None:
                label, probability = self.ml_predictor(
                    _patient_features(patient)
                )
                predictions.append(
                    f"ML_Risk({patient.id},{label},{probability:g})"
                )
            if self.dl_predictor is not None:
                # Historique trop court (< 3 mesures) : pas de DL_Risk, la KB
                # produit alors NoDLConflict et le ML décide seul.
                try:
                    label, probability = self.dl_predictor(
                        patient.vitals_history
                    )
                except InsufficientHistoryError:
                    continue
                predictions.append(
                    f"DL_Risk({patient.id},{label},{probability:g})"
                )
        return predictions


def _patient_features(patient: Patient) -> dict:
    """Construit les caractéristiques attendues par le modèle ML."""
    return {
        "age": patient.age,
        "hr": patient.hr,
        "bp": patient.bp,
        "spo2": patient.spo2,
        "temp": patient.temp,
        "resp_rate": patient.resp_rate,
        "symptoms": list(patient.symptoms),
    }
