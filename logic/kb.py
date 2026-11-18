"""Base de connaissances : faits, règles, chaînage avant, résolution (M2).

Usage (voir contracts.md) ::

    kb = KnowledgeBase()                 # charge RULES_V1 par défaut
    kb.add_facts(["Patient(P1)", "DL_Risk(P1,Critical,0.91)"])
    derived, trace = kb.forward_chain()
    ok, trace = kb.query("RequiresICU(P1)")
    kb.get_requirements()
"""

from __future__ import annotations

from typing import Dict, Iterable, Iterator, List, Optional, Tuple, Union

from .resolution import clause_conversion_trace, prove
from .rules import PRIORITIES, RULES_V1, SPECIALTY_ORDER
from .terms import (
    Atom,
    Comparison,
    Const,
    Literal,
    Rule,
    Substitution,
    format_substitution,
    parse_atom,
    parse_fact,
    parse_rule,
    select_literal,
    substitute,
)
from .unify import unify

# Provenance d'un fait : (nom de règle, substitution, éléments support)
_Support = Tuple[str, str, List[Union[Atom, str]]]


class KnowledgeBase:
    """Base de connaissances du premier ordre (clauses de Horn)."""

    def __init__(
        self, rules: Optional[Iterable[Union[str, Rule]]] = None,
        load_default_rules: bool = True,
    ) -> None:
        self.rules: List[Rule] = []
        self._facts: List[Atom] = []
        self._fact_set = set()
        self._known: Dict[Atom, Optional[_Support]] = {}
        self._index: Dict[str, List[Atom]] = {}
        self._derived: List[Atom] = []
        self.trace: List[str] = []
        self.conflicts: List[str] = []
        self._chained = False
        if load_default_rules:
            self.add_rules(RULES_V1)
        if rules is not None:
            self.add_rules(rules)

    # faits
    def add_fact(self, fact: Union[str, Atom]) -> None:
        atom = parse_fact(fact) if isinstance(fact, str) else fact
        if not atom.is_ground():
            raise ValueError(f"Un fait ne doit pas contenir de variable : {atom}")
        if atom not in self._fact_set:
            self._fact_set.add(atom)
            self._facts.append(atom)
            self._chained = False

    def add_facts(self, facts: Iterable[Union[str, Atom]]) -> None:
        for fact in facts:
            self.add_fact(fact)

    def reset_facts(self) -> None:
        """Vide les faits (les règles sont conservées).

        À appeler à chaque cycle de l'agent pour reconstruire la KB depuis
        l'état courant : aucun fait obsolète ne survit à un changement.
        """
        self._facts, self._fact_set = [], set()
        self._known, self._index, self._derived = {}, {}, []
        self.trace, self.conflicts = [], []
        self._chained = False

    @property
    def facts(self) -> List[str]:
        """Faits de base (ajoutés depuis l'environnement et ML/DL)."""
        return [str(f) for f in self._facts]

    def all_facts(self) -> List[str]:
        """Faits de base + faits de politique + faits dérivés."""
        self._ensure_chained()
        return [str(f) for f in self._known]

    # règles
    def add_rule(self, rule: Union[str, Rule]) -> None:
        if isinstance(rule, str):
            rule = parse_rule(rule)
        if any(str(r) == str(rule) for r in self.rules):
            return
        name = rule.name or f"R{len(self.rules) + 1}"
        self.rules.append(Rule(rule.premises, rule.conclusion, name))
        self._chained = False

    def add_rules(self, rules: Iterable[Union[str, Rule]]) -> None:
        for rule in rules:
            self.add_rule(rule)

    def clauses(self) -> List[str]:
        """Conversion des règles en forme clausale (pour le rapport)."""
        return clause_conversion_trace(self.rules)

    # politique de conflit
    def _policy_facts(self) -> List[Atom]:
        """Politique ML/DL : le DL (données temporelles) prime pour la criticité.

        ``NoDLConflict(x)`` est vrai si aucun DL_Risk n'existe pour x, ou si le
        DL prédit aussi Critical. C'est une vérification en monde clos
        (négation par échec) faite ici, puis exposée comme un fait ordinaire.
        """
        self.conflicts = []
        patients: Dict[str, None] = {}
        ml: Dict[str, List[str]] = {}
        dl: Dict[str, List[str]] = {}
        for fact in self._facts:
            if fact.predicate in ("Patient", "ML_Risk", "DL_Risk") and fact.args:
                pid = str(fact.args[0])
                patients[pid] = None
                if fact.predicate == "ML_Risk" and len(fact.args) >= 2:
                    ml.setdefault(pid, []).append(str(fact.args[1]))
                if fact.predicate == "DL_Risk" and len(fact.args) >= 2:
                    dl.setdefault(pid, []).append(str(fact.args[1]))

        result = []
        for pid in patients:
            dl_labels = dl.get(pid, [])
            if not dl_labels or "Critical" in dl_labels:
                result.append(Atom("NoDLConflict", (Const(pid),)))
            elif "Critical" in ml.get(pid, []):
                self.conflicts.append(
                    f"Conflit {pid} : ML=Critical, DL={'/'.join(dl_labels)} -> "
                    "politique : le DL prime, le Critical du ML est ignoré "
                    "pour la criticité."
                )
        return result

    # chaînage avant
    def _add_known(self, atom: Atom, support: Optional[_Support]) -> bool:
        if atom in self._known:
            return False
        self._known[atom] = support
        self._index.setdefault(atom.predicate, []).append(atom)
        return True

    def _match(
        self, premises: Tuple[Literal, ...], theta: Substitution,
        support: List[Union[Atom, str]],
    ) -> Iterator[Tuple[Substitution, List[Union[Atom, str]]]]:
        if not premises:
            yield theta, support
            return
        i = select_literal(premises, theta)
        lit, rest = premises[i], premises[:i] + premises[i + 1:]
        if isinstance(lit, Comparison):
            if lit.evaluate(theta):
                yield from self._match(
                    rest, theta, support + [str(substitute(lit, theta))])
            return
        for fact in list(self._index.get(lit.predicate, [])):
            new_theta = unify(lit, fact, theta)
            if new_theta is not None:
                yield from self._match(rest, new_theta, support + [fact])

    def forward_chain(self) -> Tuple[List[str], List[str]]:
        """Chaînage avant jusqu'au point fixe.

        Retourne ``(faits dérivés, trace)``.
        """
        self._known, self._index, self._derived = {}, {}, []
        for fact in self._facts:
            self._add_known(fact, None)
        policy = self._policy_facts()
        for fact in policy:
            self._add_known(fact, ("politique ML/DL", "{}", []))

        trace = ["=== Chaînage avant ==="]
        if policy:
            trace.append("Faits de politique : " + ", ".join(map(str, policy)))
        trace.extend(self.conflicts)

        iteration, changed = 0, True
        while changed:
            changed = False
            iteration += 1
            for rule in self.rules:
                for theta, support in list(self._match(rule.premises, {}, [])):
                    conclusion = substitute(rule.conclusion, theta)
                    shown_theta = format_substitution(theta)
                    if self._add_known(conclusion,
                                       (rule.name, shown_theta, support)):
                        self._derived.append(conclusion)
                        changed = True
                        trace.append(f"[itération {iteration}] {rule.labelled()}")
                        trace.append(f"    theta = {shown_theta}")
                        trace.append("    à partir de "
                                     + ", ".join(map(str, support)))
                        trace.append(f"    => {conclusion}")
        trace.append(f"Point fixe atteint après {iteration} itération(s) : "
                     f"{len(self._derived)} fait(s) dérivé(s).")
        self.trace = trace
        self._chained = True
        return [str(f) for f in self._derived], trace

    def _ensure_chained(self) -> None:
        if not self._chained:
            self.forward_chain()

    def explain(self, fact: Union[str, Atom]) -> List[str]:
        """Arbre de déduction d'un fait obtenu par chaînage avant."""
        self._ensure_chained()
        atom = parse_fact(fact) if isinstance(fact, str) else fact
        if atom not in self._known:
            return [f"{atom} n'est pas dérivable de la KB."]
        lines: List[str] = []
        self._explain(atom, 0, lines)
        return lines

    def _explain(self, atom: Atom, depth: int, lines: List[str]) -> None:
        pad = "  " * depth
        support = self._known.get(atom)
        if support is None:
            lines.append(f"{pad}{atom}   [fait]")
            return
        rule_name, theta, items = support
        lines.append(f"{pad}{atom}   [{rule_name}, theta = {theta}]")
        for item in items:
            if isinstance(item, Atom):
                self._explain(item, depth + 1, lines)
            else:
                lines.append(f"{pad}  {item}   [prédicat intégré : vrai]")

    #  requêtes
    def query(self, text: Union[str, Atom]) -> Tuple[bool, List[str]]:
        """Preuve par résolution (réfutation) à partir des faits de base."""
        atom = parse_atom(text.strip().rstrip("?")) if isinstance(text, str) else text
        base = list(self._facts) + self._policy_facts()
        proved, trace, _ = prove(atom, base, self.rules)
        return proved, trace

    def ask(self, pattern: str) -> List[str]:
        """Tous les faits connus (après chaînage) qui s'unifient au motif."""
        self._ensure_chained()
        target = parse_atom(pattern)
        return [str(f) for f in self._index.get(target.predicate, [])
                if unify(target, f) is not None]

    # ------------------------------------------------------------ besoins M5
    def _holds(self, predicate: str, *args: str) -> bool:
        return Atom(predicate, tuple(Const(a) for a in args)) in self._known

    def _values(self, predicate: str, pid: str, position: int) -> List[str]:
        return [str(f.args[position]) for f in self._index.get(predicate, [])
                if len(f.args) > position and str(f.args[0]) == pid]

    def get_requirements(self) -> Dict[str, dict]:
        """Besoins dérivés par patient, transmis à la recherche (M5).

        Exemple : ``{"P1": {"icu": True, "bed": "ICU", "specialty":
        "Cardiology", "priority": 10, ...}}``
        """
        self._ensure_chained()
        patients = [str(f.args[0]) for f in self._index.get("Patient", [])]
        result: Dict[str, dict] = {}
        for pid in patients:
            if self._holds("CriticalRisk", pid):
                risk = "Critical"
            elif self._holds("HighRisk", pid):
                risk = "High"
            elif "Medium" in (self._values("ML_Risk", pid, 1)
                              + self._values("DL_Risk", pid, 1)):
                risk = "Medium"
            else:
                risk = "Low"

            specialties = sorted(
                set(self._values("RequiresSpecialist", pid, 1)),
                key=lambda s: (SPECIALTY_ORDER.index(s)
                               if s in SPECIALTY_ORDER else len(SPECIALTY_ORDER)),
            )
            rooms = self._values("RequiresRoom", pid, 1)
            icu = self._holds("RequiresICU", pid)
            if icu:
                bed = "ICU"
            elif self._holds("RequiresBed", pid):
                bed = "ER"
            else:
                bed = None

            result[pid] = {
                "icu": icu,
                "bed": bed,
                "specialty": specialties[0] if specialties else "General",
                "specialties": specialties or ["General"],
                "room": rooms[0] if rooms else None,
                "urgent": self._holds("RequiresUrgentEvaluation", pid),
                "waiting": self._holds("PatientWaiting", pid),
                "risk": risk,
                "priority": PRIORITIES[risk],
            }
        return result
