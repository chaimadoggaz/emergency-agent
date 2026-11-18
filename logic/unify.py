"""Unification avec substitution (algorithme de Robinson, termes plats).

Les termes du projet sont des variables ou des constantes (pas de symboles
de fonction) ; le test d'occurrence se réduit donc au cas ``x = x``.
"""

from __future__ import annotations

from typing import List, Optional

from .terms import (
    Atom,
    Substitution,
    Term,
    Var,
    format_substitution,
    walk,
)


def unify(
    x,
    y,
    theta: Optional[Substitution] = None,
    trace: Optional[List[str]] = None,
) -> Optional[Substitution]:
    """Retourne l'unificateur le plus général de ``x`` et ``y`` ou ``None``.

    ``x`` et ``y`` sont deux atomes ou deux termes. ``theta`` est la
    substitution courante (non modifiée). Si ``trace`` est une liste, chaque
    étape y est ajoutée.
    """
    theta = {} if theta is None else dict(theta)

    if isinstance(x, Atom) and isinstance(y, Atom):
        _log(trace, f"Unifier {x} et {y}")
        if x.predicate != y.predicate:
            _log(trace, f"  échec : prédicats différents "
                        f"({x.predicate} != {y.predicate})")
            return None
        if len(x.args) != len(y.args):
            _log(trace, f"  échec : arités différentes "
                        f"({len(x.args)} != {len(y.args)})")
            return None
        for a, b in zip(x.args, y.args):
            result = _unify_terms(a, b, theta, trace)
            if result is None:
                return None
            theta = result
        _log(trace, f"  succès : theta = {format_substitution(theta)}")
        return theta

    if isinstance(x, Atom) or isinstance(y, Atom):
        _log(trace, f"  échec : {x} et {y} ne sont pas de même nature")
        return None
    return _unify_terms(x, y, theta, trace)


def _unify_terms(
    a: Term, b: Term, theta: Substitution, trace: Optional[List[str]]
) -> Optional[Substitution]:
    s, t = walk(a, theta), walk(b, theta)
    if s == t:
        _log(trace, f"  {s} = {t} : déjà identiques")
        return theta
    if isinstance(s, Var):
        return _bind(s, t, theta, trace)
    if isinstance(t, Var):
        return _bind(t, s, theta, trace)
    _log(trace, f"  échec : constantes différentes {s} != {t}")
    return None


def _bind(
    var: Var, term: Term, theta: Substitution, trace: Optional[List[str]]
) -> Substitution:
    # Test d'occurrence : sans symbole de fonction, ``var`` ne peut apparaître
    # dans ``term`` que si ``term == var``, cas déjà traité par l'appelant.
    new_theta = dict(theta)
    new_theta[var] = term
    _log(trace, f"  {var} := {term}")
    return new_theta


def _log(trace: Optional[List[str]], message: str) -> None:
    if trace is not None:
        trace.append(message)
