"""Démonstration M2 : affiche les traces demandées pour le rapport.

    python -m logic.demo            (ou  python -m logic.demo > report/traces_m2.txt)

- 3 exemples d'unification
- conversion des règles en clauses
- chaînage avant sur le scénario A + 3 arbres de déduction
- 3 traces de résolution (vraie, fausse, avec variable)
- politique de conflit ML/DL
- besoins transmis à M5
"""

import json
import sys
from pathlib import Path

from environment.facts import state_to_facts
from environment.loader import load_scenario

from .kb import KnowledgeBase
from .terms import parse_atom
from .unify import unify

SCENARIO = Path(__file__).parents[1] / "demo" / "scenarios" / "three_patients_one_critical.json"

# Prédictions écrites à la main en attendant M3/M4.
PREDICTIONS = [
    "ML_Risk(P1,High,0.87)", "DL_Risk(P1,Critical,0.91)",
    "ML_Risk(P2,Medium,0.62)", "DL_Risk(P2,Low,0.81)",
    "ML_Risk(P3,Low,0.9)", "DL_Risk(P3,Low,0.88)",
]


def title(text: str) -> None:
    print("\n" + "=" * 70 + f"\n{text}\n" + "=" * 70)


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass

    title("1. Unification")
    for left, right in [
        ("RequiresSpecialist(x,Cardiology)", "RequiresSpecialist(P1,Cardiology)"),
        ("DL_Risk(x,Critical,p)", "DL_Risk(P1,Critical,0.91)"),
        ("HasSymptom(x,ChestPain)", "HasSymptom(P2,Fever)"),
    ]:
        trace: list = []
        unify(parse_atom(left), parse_atom(right), trace=trace)
        print("\n".join(trace) + "\n")

    kb = KnowledgeBase()
    kb.add_facts(state_to_facts(load_scenario(str(SCENARIO))) + PREDICTIONS)

    title("2. Règles en forme clausale")
    print("\n".join(kb.clauses()))

    title("3. Chaînage avant (scénario A)")
    _, trace = kb.forward_chain()
    print("\n".join(trace))

    title("4. Arbres de déduction")
    for fact in ["RequiresICU(P1)", "RequiresSpecialist(P1,Cardiology)",
                 "RequiresRoom(P3,Exam)"]:
        print("\n".join(kb.explain(fact)) + "\n")

    title("5. Résolution")
    for query in ["RequiresICU(P1)", "RequiresICU(P2)",
                  "RequiresSpecialist(P3,s)"]:
        ok, trace = kb.query(query)
        print("\n".join(trace))
        print(f"--> résultat : {ok}\n")

    title("6. Politique de conflit ML/DL")
    conflict = KnowledgeBase()
    conflict.add_facts(["Patient(P9)", "ML_Risk(P9,Critical,0.95)",
                        "DL_Risk(P9,Medium,0.7)"])
    derived, trace = conflict.forward_chain()
    print("\n".join(trace))
    print("CriticalRisk(P9) dérivé ?", "CriticalRisk(P9)" in derived)

    title("7. Besoins transmis à la recherche (M5)")
    print(json.dumps(kb.get_requirements(), indent=2))


if __name__ == "__main__":
    main()
