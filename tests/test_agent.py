"""Tests de l'orchestrateur et de l'interface agent."""

from pathlib import Path

from agent.agent import Agent
from environment.loader import load_scenario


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
