"""Tests for M5 search and planning."""

from environment.loader import load_scenario
from planning import make_plan, validate_plan
from search import search


SCENARIO = "demo/scenarios/three_patients_one_critical.json"

# Clés de métadonnées retournées par search() (ce ne sont pas des patients).
RESERVED_KEYS = {"cost", "expanded", "duration_ms", "method", "unallocated"}


# --------------------------------------------------------------------------
# Search
# --------------------------------------------------------------------------

def test_ucs_and_astar_find_p1_icu_allocation() -> None:
    state = load_scenario(SCENARIO)
    requirements = {
        "P1": {
            "icu": True,
            "bed": "ICU",
            "specialty": "Cardiology",
            "room": None,
            "waiting": True,
            "priority": 10,
        },
        "P3": {
            "icu": False,
            "bed": None,
            "specialty": "Surgery",
            "room": "Exam",
            "waiting": True,
            "priority": 1,
        },
    }

    for method in ("ucs", "astar"):
        allocation = search(requirements, state, method=method)
        assert allocation["P1"]["bed"] == "ICU1"
        assert allocation["P1"]["doctor"] == "D1"
        assert allocation["P3"]["room"] == "EXAM1"
        assert allocation["unallocated"] == []
        assert allocation["cost"] is not None
        assert allocation["expanded"] > 0


def test_search_returns_best_partial_allocation_when_resources_are_limited() -> None:
    state = load_scenario(SCENARIO)
    requirements = {
        "P1": {
            "icu": True,
            "bed": "ICU",
            "specialty": "Cardiology",
            "waiting": True,
            "urgent": True,
            "priority": 10,
        },
        "P2": {
            "icu": False,
            "bed": None,
            "specialty": "General",
            "waiting": True,
            "priority": 1,
        },
        "P3": {
            "icu": False,
            "bed": None,
            "specialty": "Surgery",
            "room": "Exam",
            "waiting": True,
            "priority": 1,
        },
    }

    allocation = search(requirements, state)
    plan = make_plan(allocation, state)

    assert set(allocation) >= {"P1", "P3", "unallocated"}
    assert allocation["unallocated"] == ["P2"]
    assert "P2" not in allocation
    assert plan
    assert "AssignDoctor(P1,D1)" in plan
    assert "ReserveICUBed(P1,ICU1)" in plan
    assert "AssignRoom(P3,EXAM1)" in plan
    assert validate_plan(plan, state)[0] is True


def test_search_reports_patient_when_required_icu_is_unavailable() -> None:
    state = load_scenario(SCENARIO)
    state.beds["ICU1"].available = False
    allocation = search(
        {"P1": {
            "icu": True,
            "bed": "ICU",
            "specialty": "Cardiology",
            "waiting": True,
            "priority": 10,
        }},
        state,
    )
    assert "P1" not in allocation
    assert allocation["unallocated"] == ["P1"]
    assert allocation["cost"] is not None


def test_ucs_and_astar_have_same_cost() -> None:
    """A* est admissible : même coût qu'UCS, jamais plus d'états explorés."""
    state = load_scenario(SCENARIO)
    requirements = {
        "P1": {"icu": True, "bed": "ICU", "specialty": "Cardiology",
               "waiting": True, "priority": 10},
        "P2": {"icu": False, "bed": None, "specialty": "General",
               "waiting": True, "priority": 1},
        "P3": {"icu": False, "bed": None, "specialty": "Surgery",
               "room": "Exam", "waiting": True, "priority": 1},
    }
    ucs = search(requirements, state, method="ucs")
    astar = search(requirements, state, method="astar")
    assert ucs["cost"] == astar["cost"]
    assert astar["expanded"] <= ucs["expanded"]


def test_no_double_booking() -> None:
    """Aucun médecin ni aucun lit n'est affecté à plusieurs patients."""
    state = load_scenario(SCENARIO)
    requirements = {
        pid: {"icu": False, "bed": "ER", "specialty": "General",
              "waiting": True, "priority": 3}
        for pid in ("P1", "P2", "P3")
    }
    allocation = search(requirements, state)
    served = [a for k, a in allocation.items() if k not in RESERVED_KEYS]
    doctors = [a["doctor"] for a in served if a.get("doctor")]
    beds = [a["bed"] for a in served if a.get("bed")]
    assert len(doctors) == len(set(doctors))
    assert len(beds) == len(set(beds))


# --------------------------------------------------------------------------
# Planning
# --------------------------------------------------------------------------

def test_make_plan_is_ordered_and_validate_passes() -> None:
    state = load_scenario(SCENARIO)
    allocation = {
        "P1": {"doctor": "D1", "bed": "ICU1"},
        "P3": {"doctor": "D2", "bed": "ER1", "room": "EXAM1"},
    }
    plan = make_plan(allocation, state)

    assert plan.index("AssignDoctor(P1,D1)") < plan.index("ReserveICUBed(P1,ICU1)")
    assert plan.index("ReserveICUBed(P1,ICU1)") < plan.index("TransferToICU(P1)")
    ok, reason = validate_plan(plan, state)
    assert ok, reason


def test_validate_plan_rejects_unavailable_resource() -> None:
    state = load_scenario(SCENARIO)
    state.beds["ICU1"].available = False
    ok, reason = validate_plan(
        ["AssignDoctor(P1,D1)", "ReserveICUBed(P1,ICU1)"],
        state,
    )
    assert not ok
    assert "unavailable" in reason


def test_validate_plan_rejects_transfer_without_icu_bed() -> None:
    state = load_scenario(SCENARIO)
    ok, _ = validate_plan(["TransferToICU(P1)"], state)
    assert not ok


def test_validate_plan_rejects_cancel_of_missing_reservation() -> None:
    state = load_scenario(SCENARIO)
    ok, _ = validate_plan(["CancelReservation(P1,ICU1)"], state)
    assert not ok


def test_plan_without_bed_has_no_bed_actions() -> None:
    """Un patient sans lit ne produit ni réservation de lit ni surveillance."""
    state = load_scenario(SCENARIO)
    allocation = {"P3": {"doctor": "D2", "bed": None, "room": "EXAM1"}}
    plan = make_plan(allocation, state)
    assert not any(
        a.startswith(("ReserveBed", "ReserveICUBed", "StartMonitoring"))
        for a in plan
    )
    assert validate_plan(plan, state)[0]


def test_replan_does_not_reassign_held_resources() -> None:
    """Re-planning : un patient qui garde sa ressource ne la réserve pas à nouveau."""
    state = load_scenario(SCENARIO)
    state.assignments["P1"] = {"doctor": "D1", "bed": "ICU1"}
    state.doctors["D1"].available = False
    state.beds["ICU1"].available = False
    plan = make_plan({"P1": {"doctor": "D1", "bed": "ICU1"}}, state)
    assert not any(a.startswith(("AssignDoctor", "ReserveICUBed")) for a in plan)
    assert validate_plan(plan, state)[0]