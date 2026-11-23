"""Tests de l'orchestrateur et de l'interface agent."""

from pathlib import Path

from agent.agent import Agent
from dl import dl_predict
from environment.loader import load_scenario
from ml import ml_predict


SCENARIO_PATH = (
    Path(__file__).parents[1] / "data" / "scenarios" / "scenario1.json"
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
        str(Path(__file__).parents[1] / "data" / "scenarios" / "scenario_full.json")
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
