"""Tests du moteur logique (M2)."""

from pathlib import Path

import pytest

from environment.facts import state_to_facts
from environment.loader import load_scenario
from logic import KnowledgeBase, parse_atom, parse_rule, unify
from logic.terms import Comparison, Const, Var

SCENARIO_PATH = (
    Path(__file__).parents[1] / "demo" / "scenarios" / "three_patients_one_critical.json"
)


# ------------------------------------------------------------------ parseur
def test_parse_fact_with_numbers_and_constants() -> None:
    atom = parse_atom("DL_Risk(P1,Critical,0.91)")
    assert atom.predicate == "DL_Risk"
    assert atom.args == (Const("P1"), Const("Critical"), Const(0.91))
    assert str(atom) == "DL_Risk(P1,Critical,0.91)"


def test_parse_rule_with_comparison() -> None:
    rule = parse_rule("DL_Risk(x,Critical,p) AND p>0.8 -> CriticalRisk(x)")
    assert isinstance(rule.premises[1], Comparison)
    assert rule.conclusion == parse_atom("CriticalRisk(x)")


def test_parse_rule_rejects_unbound_conclusion_variable() -> None:
    with pytest.raises(ValueError):
        parse_rule("Patient(x) -> RequiresSpecialist(x,s)")


def test_fact_with_variable_is_rejected() -> None:
    with pytest.raises(ValueError):
        KnowledgeBase().add_fact("Patient(x)")


# ------------------------------------------------------------- unification
def test_unify_variable_with_constant() -> None:
    theta = unify(parse_atom("RequiresSpecialist(x,Cardiology)"),
                  parse_atom("RequiresSpecialist(P1,Cardiology)"))
    assert theta == {Var("x"): Const("P1")}


def test_unify_fails_on_constant_clash() -> None:
    trace: list = []
    assert unify(parse_atom("HasSymptom(P1,ChestPain)"),
                 parse_atom("HasSymptom(P1,Fever)"), trace=trace) is None
    assert any("failure" in line for line in trace)


def test_unify_respects_existing_bindings() -> None:
    theta = unify(parse_atom("Age(x,y)"), parse_atom("Age(P1,72)"))
    assert unify(parse_atom("HeartRate(x,z)"),
                 parse_atom("HeartRate(P2,90)"), theta) is None


# ------------------------------------------------------------ chaînage avant
def test_forward_chain_derives_icu_from_dl_risk() -> None:
    kb = KnowledgeBase()
    kb.add_facts(["Patient(P1)", "DL_Risk(P1,Critical,0.91)"])
    derived, trace = kb.forward_chain()
    assert "CriticalRisk(P1)" in derived
    assert "RequiresICU(P1)" in derived
    assert "RequiresUrgentEvaluation(P1)" in derived
    assert any("DL_Risk(P1,Critical,0.91)" in line for line in trace)


def test_threshold_blocks_low_confidence() -> None:
    kb = KnowledgeBase()
    kb.add_facts(["Patient(P1)", "DL_Risk(P1,Critical,0.75)"])
    derived, _ = kb.forward_chain()
    assert "CriticalRisk(P1)" not in derived


def test_chest_pain_and_low_bp_gives_high_risk() -> None:
    kb = KnowledgeBase()
    kb.add_facts(["Patient(P1)", "HasSymptom(P1,ChestPain)",
                  "LowBloodPressure(P1)"])
    derived, _ = kb.forward_chain()
    assert "HighRisk(P1)" in derived
    assert "RequiresSpecialist(P1,Cardiology)" in derived
    assert "RequiresICU(P1)" not in derived


def test_conflict_policy_dl_overrides_ml_critical() -> None:
    kb = KnowledgeBase()
    kb.add_facts(["Patient(P9)", "ML_Risk(P9,Critical,0.95)",
                  "DL_Risk(P9,Medium,0.7)"])
    derived, _ = kb.forward_chain()
    assert "CriticalRisk(P9)" not in derived
    assert kb.conflicts


def test_ml_critical_used_when_no_dl() -> None:
    kb = KnowledgeBase()
    kb.add_facts(["Patient(P9)", "ML_Risk(P9,Critical,0.95)"])
    derived, _ = kb.forward_chain()
    assert "CriticalRisk(P9)" in derived


def _risk(*facts: str) -> dict:
    kb = KnowledgeBase()
    kb.add_facts(["Patient(P9)", *facts])
    kb.forward_chain()
    return kb.get_requirements()["P9"]


@pytest.mark.parametrize("dl_probability", ["0.6", "0.9"])
def test_r18_ml_critical_vetoed_by_dl_high_stays_high(dl_probability: str) -> None:
    # Before R18, an unsure DL High (p <= 0.7) left the patient at Low.
    need = _risk("ML_Risk(P9,Critical,0.95)", f"DL_Risk(P9,High,{dl_probability})")
    assert need["risk"] == "High"
    assert need["urgent"] and need["bed"] == "ER" and not need["icu"]


def test_r19_dl_critical_below_icu_threshold_is_high() -> None:
    # Before R19, DL Critical at p <= 0.8 with an ML Low ended at Low.
    need = _risk("ML_Risk(P9,Low,0.9)", "DL_Risk(P9,Critical,0.7)")
    assert need["risk"] == "High"
    assert need["urgent"] and not need["icu"]


def test_confident_dl_critical_still_goes_to_icu() -> None:
    need = _risk("ML_Risk(P9,Low,0.9)", "DL_Risk(P9,Critical,0.9)")
    assert need["risk"] == "Critical" and need["icu"]


def test_ml_critical_vetoed_by_confident_dl_low_stays_low() -> None:
    # Recovering patient: DL keeps precedence, no safety net applies.
    need = _risk("ML_Risk(P9,Critical,0.95)", "DL_Risk(P9,Low,0.9)")
    assert need["risk"] == "Low"


def test_reset_facts_removes_obsolete_facts() -> None:
    kb = KnowledgeBase()
    kb.add_facts(["Patient(P1)", "DL_Risk(P1,Critical,0.91)"])
    kb.forward_chain()
    kb.reset_facts()
    kb.add_facts(["Patient(P1)", "DL_Risk(P1,Low,0.9)"])
    derived, _ = kb.forward_chain()
    assert "RequiresICU(P1)" not in derived


# ---------------------------------------------------------------- résolution
def test_query_proves_requires_icu_back_to_dl_risk() -> None:
    kb = KnowledgeBase()
    kb.add_facts(["Patient(P1)", "DL_Risk(P1,Critical,0.91)"])
    ok, trace = kb.query("RequiresICU(P1)")
    assert ok is True
    text = "\n".join(trace)
    assert "~RequiresICU(P1)" in text
    assert "DL_Risk(P1,Critical,0.91)" in text
    assert "empty clause" in text


def test_query_fails_without_evidence() -> None:
    kb = KnowledgeBase()
    kb.add_facts(["Patient(P2)", "HasSymptom(P2,Fever)"])
    ok, trace = kb.query("RequiresICU(P2)")
    assert ok is False
    assert trace


def test_query_with_variable_returns_answer() -> None:
    kb = KnowledgeBase()
    kb.add_facts(["Patient(P1)", "HasSymptom(P1,ChestPain)"])
    ok, trace = kb.query("RequiresSpecialist(P1,s)")
    assert ok is True
    assert any("Cardiology" in line for line in trace)


# -------------------------------------------------------------- besoins M5
def test_get_requirements_format() -> None:
    kb = KnowledgeBase()
    kb.add_facts(["Patient(P1)", "HasSymptom(P1,ChestPain)",
                  "DL_Risk(P1,Critical,0.91)", "Patient(P3)",
                  "HasSymptom(P3,AbdominalPain)"])
    req = kb.get_requirements()
    assert req["P1"]["icu"] is True
    assert req["P1"]["specialty"] == "Cardiology"
    assert req["P1"]["priority"] == 10
    assert req["P3"]["icu"] is False
    assert req["P3"]["specialty"] == "Surgery"
    assert req["P3"]["room"] == "Exam"
    assert req["P3"]["priority"] == 1


def test_integration_with_environment_facts() -> None:
    facts = state_to_facts(load_scenario(str(SCENARIO_PATH)))
    kb = KnowledgeBase()
    kb.add_facts(facts + ["ML_Risk(P1,High,0.87)", "DL_Risk(P1,Critical,0.91)"])
    req = kb.get_requirements()
    assert set(req) == {"P1", "P2", "P3"}
    assert req["P1"]["icu"] is True
    assert req["P2"]["icu"] is False
