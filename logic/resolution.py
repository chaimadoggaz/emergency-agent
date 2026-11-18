"""Résolution par réfutation avec trace (M2).

Principe :
1. chaque règle ``A AND B -> C`` devient la clause ``~A | ~B | C``
   (élimination de l'implication puis loi de De Morgan) ;
2. chaque fait ``F`` devient la clause unitaire ``F`` ;
3. on ajoute la négation de la requête ``~Q`` ;
4. on applique la résolution (stratégie linéaire / SLD, complète pour les
   clauses de Horn) jusqu'à obtenir la clause vide ``[]``.
   Clause vide => KB AND ~Q est insatisfiable => KB |= Q.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

from .terms import (
    Atom,
    Comparison,
    Literal,
    Rule,
    Substitution,
    Var,
    format_substitution,
    select_literal,
    substitute,
)
from .unify import unify


@dataclass(frozen=True)
class ClauseLiteral:
    atom: Literal
    positive: bool

    def __str__(self) -> str:
        if self.positive:
            return str(self.atom)
        if isinstance(self.atom, Comparison):
            return f"~({self.atom})"
        return f"~{self.atom}"


@dataclass(frozen=True)
class Clause:
    literals: Tuple[ClauseLiteral, ...]
    source: str = ""

    def __str__(self) -> str:
        if not self.literals:
            return "[] (clause vide)"
        return " | ".join(str(lit) for lit in self.literals)


def rule_to_clause(rule: Rule) -> Clause:
    negatives = tuple(ClauseLiteral(p, False) for p in rule.premises)
    return Clause(negatives + (ClauseLiteral(rule.conclusion, True),), rule.name)


def fact_to_clause(fact: Atom) -> Clause:
    return Clause((ClauseLiteral(fact, True),), "fait")


def goal_clause(goals: Sequence[Literal], theta: Substitution) -> Clause:
    return Clause(
        tuple(ClauseLiteral(substitute(g, theta), False) for g in goals), "but"
    )


def clause_conversion_trace(rules: Sequence[Rule]) -> List[str]:
    """Montre la conversion de chaque règle en forme clausale."""
    lines = []
    for rule in rules:
        negated = " | ".join(f"~{p}" if isinstance(p, Atom) else f"~({p})"
                             for p in rule.premises)
        lines.append(f"{rule.name}: {rule}")
        lines.append(f"    = ~({' AND '.join(map(str, rule.premises))}) "
                     f"| {rule.conclusion}")
        lines.append(f"    = {negated} | {rule.conclusion}")
    return lines


@dataclass
class _Step:
    goal: Clause
    partner: str
    unifier: str
    resolvent: Clause


class _Prover:
    def __init__(
        self,
        facts: Sequence[Atom],
        rules: Sequence[Rule],
        max_depth: int,
        max_steps: int,
    ) -> None:
        self.facts: Dict[str, List[Atom]] = {}
        for fact in facts:
            self.facts.setdefault(fact.predicate, []).append(fact)
        self.rules: Dict[str, List[Rule]] = {}
        for rule in rules:
            self.rules.setdefault(rule.conclusion.predicate, []).append(rule)
        self.max_depth = max_depth
        self.max_steps = max_steps
        self.steps = 0
        self.renames = 0
        self.log: List[str] = []

    def _rename(self, rule: Rule) -> Rule:
        """Renommage des variables (standardisation à part)."""
        self.renames += 1
        mapping = {v: Var(f"{v.name}_{self.renames}") for v in rule.variables()}
        return Rule(
            tuple(substitute(p, mapping) for p in rule.premises),
            substitute(rule.conclusion, mapping),
            rule.name,
        )

    def _note(self, depth: int, message: str) -> None:
        self.log.append("  " * depth + message)

    def solve(
        self,
        goals: Tuple[Literal, ...],
        theta: Substitution,
        depth: int,
        path: List[_Step],
    ) -> Iterator[Tuple[Substitution, List[_Step]]]:
        if not goals:
            yield theta, path
            return
        if depth > self.max_depth or self.steps > self.max_steps:
            self._note(depth, "limite de profondeur atteinte -> abandon")
            return

        index = select_literal(goals, theta)
        goal = goals[index]
        rest = goals[:index] + goals[index + 1:]
        current = goal_clause(goals, theta)
        shown = substitute(goal, theta)

        if isinstance(goal, Comparison):
            self.steps += 1
            if goal.evaluate(theta):
                self._note(depth, f"{shown} est VRAI (prédicat intégré)")
                step = _Step(current, f"prédicat intégré : {shown} est VRAI",
                             "{}", goal_clause(rest, theta))
                yield from self.solve(rest, theta, depth + 1, path + [step])
            else:
                self._note(depth, f"{shown} est FAUX -> échec de la branche")
            return

        matched = False
        for fact in self.facts.get(goal.predicate, []):
            self.steps += 1
            new_theta = unify(goal, fact, theta)
            if new_theta is None:
                continue
            matched = True
            self._note(depth, f"~{shown} résolu avec le fait {fact}")
            step = _Step(current, f"{fact}   [fait]",
                         _new_bindings(theta, new_theta),
                         goal_clause(rest, new_theta))
            yield from self.solve(rest, new_theta, depth + 1, path + [step])

        for rule in self.rules.get(goal.predicate, []):
            self.steps += 1
            renamed = self._rename(rule)
            new_theta = unify(goal, renamed.conclusion, theta)
            if new_theta is None:
                continue
            matched = True
            self._note(depth, f"~{shown} résolu avec {rule.name}")
            new_goals = renamed.premises + rest
            step = _Step(current,
                         f"{rule_to_clause(renamed)}   [{rule.name}]",
                         _new_bindings(theta, new_theta),
                         goal_clause(new_goals, new_theta))
            yield from self.solve(new_goals, new_theta, depth + 1,
                                  path + [step])

        if not matched:
            self._note(depth, f"aucune clause ne contient {shown} positif "
                              f"-> échec de la branche")


def _new_bindings(old: Substitution, new: Substitution) -> str:
    added = [v for v in new if v not in old]
    return format_substitution(new, only=added)


def prove(
    query: Atom,
    facts: Sequence[Atom],
    rules: Sequence[Rule],
    max_depth: int = 40,
    max_steps: int = 20000,
) -> Tuple[bool, List[str], Optional[Atom]]:
    """Cherche une réfutation de ``~query``.

    Retourne ``(prouvé, trace, réponse)`` où ``réponse`` est la requête
    instanciée (utile si elle contient des variables).
    """
    prover = _Prover(facts, rules, max_depth, max_steps)
    negated = Clause((ClauseLiteral(query, False),), "requête niée")
    trace = [
        f"Requête : {query} ?",
        f"On ajoute la négation de la requête à la KB : {negated}",
        "Recherche d'une réfutation (résolution linéaire) :",
    ]

    for theta, path in prover.solve((query,), {}, 0, []):
        for number, step in enumerate(path, start=1):
            trace.append(f"Étape {number} :")
            trace.append(f"  clause but    : {step.goal}")
            trace.append(f"  résolue avec  : {step.partner}")
            trace.append(f"  unificateur   : {step.unifier}")
            trace.append(f"  résolvante    : {step.resolvent}")
        answer = substitute(query, theta)
        trace.append("Clause vide obtenue : KB AND ~Q est insatisfiable, "
                     f"donc KB |= {answer}")
        if query.variables():
            trace.append(f"Réponse : {answer}   "
                         f"{format_substitution(theta, only=query.variables())}")
        return True, trace, answer

    trace.append("Exploration :")
    trace.extend("  " + line for line in prover.log[:80])
    if len(prover.log) > 80:
        trace.append(f"  ... ({len(prover.log) - 80} lignes supplémentaires)")
    trace.append("Aucune clause vide n'a pu être dérivée : "
                 f"{query} ne découle pas de la KB.")
    return False, trace, None
