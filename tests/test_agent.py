"""Tests de l'orchestrateur et de l'interface agent."""

from pathlib import Path

from agent.agent import Agent
from dl import dl_predict
from environment.loader import load_scenario
from environment.models import Bed
from ml import ml_predict
from planning import make_plan, validate_plan
from search import search


SCENARIO_PATH = (
    Path(__file__).parents[1] / "demo" / "scenarios" / "three_patients_one_critical.json"
)
SCENARIO_C_PATH = (
    Path(__file__).parents[1] / "demo" / "scenarios" / "single_patient_deterioration.json"
)


def test_agent_cycle_generates_environment_facts() -> None:
    """Le cycle initial expose les faits de l'environnement."""
    result = Agent(load_scenario(str(SCENARIO_PATH))).run_cycle()

    assert "Patient(P1)" in result["facts"]
    assert result["predictions"] == []
    assert result["requirements"] == {}


def test_agent_adds_ml_and_dl_predictions() -> None:
    """Les prédictions injectées deviennent des faits partagés."""
    state = load_scenario(str(SCENARIO_PATH))
    agent = Agent(
        state,
        ml_predictor=lambda features: ("High", 0.87),
        dl_predictor=lambda sequence: ("Critical", 0.91),
    )

    result = agent.run_cycle()

    assert "ML_Risk(P1,High,0.87)" in result["facts"]
    assert "DL_Risk(P1,Critical,0.91)" in result["facts"]


def test_agent_uses_real_ml_predict_for_full_scenario() -> None:
    state = load_scenario(
        str(Path(__file__).parents[1] / "demo" / "scenarios" / "full_hospital_12_patients.json")
    )
    agent = Agent(state, ml_predictor=ml_predict)

    result = agent.run_cycle()

    ml_facts = [
        fact for fact in result["predictions"]
        if fact.startswith("ML_Risk(")
    ]
    assert len(ml_facts) == 12
    assert any(fact.startswith("ML_Risk(P1,Critical,") for fact in ml_facts)


def test_agent_dl_handles_any_history_length() -> None:
    """Le vrai modèle DL accepte 6 mesures et ignore un historique trop court."""
    state = load_scenario(str(SCENARIO_PATH))
    state.patients["P1"].vitals_history.append([140, 80, 85])  # 6 mesures
    state.patients["P2"].vitals_history = [[85, 120, 97]]       # 1 mesure
    result = Agent(state, dl_predictor=dl_predict).run_cycle()

    assert any(p.startswith("DL_Risk(P1,") for p in result["predictions"])
    assert not any(p.startswith("DL_Risk(P2,") for p in result["predictions"])


def test_agent_dl_after_vitals_update() -> None:
    """Après un VITALS_UPDATE (6 mesures), le cycle ne plante plus."""
    agent = Agent(load_scenario(str(SCENARIO_PATH)), dl_predictor=dl_predict)

    result = agent.handle_event(
        {
            "type": "VITALS_UPDATE",
            "time": 5,
            "payload": {"patient_id": "P2", "hr": 110, "bp": 95, "spo2": 91},
        }
    )

    assert "DL_Risk(P2,Critical,0.99)" in result["predictions"]


def test_agent_handles_event_and_rebuilds_cycle() -> None:
    """Un événement modifie l'état puis relance le cycle."""
    agent = Agent(load_scenario(str(SCENARIO_PATH)))

    result = agent.handle_event(
        {
            "type": "RESOURCE_UNAVAILABLE",
            "time": 12,
            "payload": {"resource": "ICU1"},
        }
    )

    assert result["state"].time == 12
    assert result["state"].beds["ICU1"].available is False
    assert "NotAvailable(ICU1)" in result["facts"]


def test_project_agent_runs_full_decision_pipeline() -> None:
    """L'agent de projet relie ML, DL, KB, recherche et planification."""
    agent = Agent.with_project_modules(
        load_scenario(str(SCENARIO_PATH))
    )

    result = agent.run_cycle()

    assert any(fact.startswith("ML_Risk(") for fact in result["predictions"])
    assert any(fact.startswith("DL_Risk(") for fact in result["predictions"])
    assert result["requirements"]
    assert "cost" in result["allocation"]
    assert "expanded" in result["allocation"]
    assert result["plan"]
    assert result["plan_valid"] == (True, "Plan is valid")
    assert result["execution"]["executed"] is True
    assert result["state"].assignments


def test_agent_executes_a_validated_plan_and_refreshes_state_facts() -> None:
    state = load_scenario(str(SCENARIO_PATH))
    allocation = {"P1": {"doctor": "D1", "bed": "ICU1"}}
    agent = Agent(
        state,
        search_function=lambda requirements, current_state: allocation,
        make_plan_function=make_plan,
        validate_plan_function=validate_plan,
    )

    result = agent.run_cycle()

    assert result["execution"]["executed"] is True
    assert result["execution"]["actions"] == result["plan"]
    assert result["state"].assignments["P1"] == {
        "doctor": "D1",
        "bed": "ICU1",
    }
    assert result["state"].patients["P1"].status == "transferred"
    assert result["state"].doctors["D1"].available is False
    assert result["state"].beds["ICU1"].available is False
    assert "PatientWaiting(P1)" not in result["facts"]
    assert "InICU(P1)" in result["facts"]


def test_agent_replans_and_executes_after_assigned_icu_fails() -> None:
    state = load_scenario(str(SCENARIO_PATH))
    state.beds["ICU2"] = Bed(id="ICU2", type="ICU")
    requirements = {
        "P1": {
            "icu": True,
            "bed": "ICU",
            "specialty": "Cardiology",
            "waiting": True,
            "priority": 10,
        }
    }
    agent = Agent(
        state,
        search_function=lambda current_requirements, current_state: search(
            requirements, current_state
        ),
        make_plan_function=make_plan,
        validate_plan_function=validate_plan,
    )
    initial = agent.run_cycle()
    assert initial["state"].assignments["P1"]["bed"] == "ICU1"

    result = agent.handle_event(
        {
            "type": "RESOURCE_UNAVAILABLE",
            "time": 12,
            "payload": {"resource": "ICU1"},
        }
    )

    assert result["execution"]["executed"] is True
    assert result["state"].assignments["P1"]["bed"] == "ICU2"
    assert result["state"].beds["ICU1"].available is False
    assert result["state"].beds["ICU2"].available is False
    assert result["state"].patients["P1"].status == "transferred"


def test_scenario_c_deterioration_replans_and_executes_icu_transfer() -> None:
    state = load_scenario(str(SCENARIO_C_PATH))
    agent = Agent.with_project_modules(state)

    before = agent.run_cycle()
    assert before["predictions"][:2] == [
        "ML_Risk(P2,Low,0.99)",
        "DL_Risk(P2,Low,0.97)",
    ]
    assert before["state"].patients["P2"].status == "under_treatment"
    assert before["state"].assignments["P2"] == {"doctor": "D2"}
    assert before["state"].beds["ICU1"].available is True

    after = agent.handle_event(
        {
            "type": "VITALS_UPDATE",
            "time": 1,
            "payload": {"patient_id": "P2", "hr": 110, "bp": 95, "spo2": 91},
        }
    )

    assert "DL_Risk(P2,Critical,0.99)" in after["predictions"]
    assert "CriticalRisk(P2)" in after["inference"][0]
    assert after["requirements"]["P2"]["risk"] == "Critical"
    assert after["allocation"]["P2"]["bed"] == "ICU1"
    assert "ReserveICUBed(P2,ICU1)" in after["plan"]
    assert after["plan_valid"] == (True, "Plan is valid")
    assert after["execution"]["executed"] is True
    assert after["state"].patients["P2"].status == "transferred"
    assert after["state"].assignments["P2"] == {
        "doctor": "D2",
        "bed": "ICU1",
    }
    assert after["state"].beds["ICU1"].available is False
