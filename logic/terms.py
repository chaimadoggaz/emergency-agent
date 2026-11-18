"""Termes, atomes et règles de la logique du premier ordre (M2).

Conventions (style Prolog) :
- une variable commence par une minuscule : ``x``, ``p``, ``s`` ;
- une constante commence par une majuscule ou est un nombre :
  ``P1``, ``ChestPain``, ``0.91``.

Exemples de syntaxe acceptée :
    fait  : ``DL_Risk(P1,Critical,0.91)``
    règle : ``DL_Risk(x,Critical,p) AND p>0.8 -> CriticalRisk(x)``
"""

from __future__ import annotations

import operator
import re
from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Set, Tuple, Union


@dataclass(frozen=True)
class Var:
    """Variable logique (ex. ``x``)."""

    name: str

    def __str__(self) -> str:
        return self.name


@dataclass(frozen=True)
class Const:
    """Constante : symbole (``P1``) ou nombre (``0.91``)."""

    value: Union[int, float, str]

    def __str__(self) -> str:
        if isinstance(self.value, float):
            return repr(self.value)
        return str(self.value)

    @property
    def is_number(self) -> bool:
        return isinstance(self.value, (int, float)) and not isinstance(
            self.value, bool
        )


Term = Union[Var, Const]
Substitution = Dict[Var, Term]


@dataclass(frozen=True)
class Atom:
    """Formule atomique ``Predicat(t1,...,tn)``."""

    predicate: str
    args: Tuple[Term, ...] = ()

    def __str__(self) -> str:
        return f"{self.predicate}({','.join(str(a) for a in self.args)})"

    def is_ground(self) -> bool:
        return all(isinstance(a, Const) for a in self.args)

    def variables(self) -> Set[Var]:
        return {a for a in self.args if isinstance(a, Var)}


_OPERATORS = {
    ">": operator.gt,
    "<": operator.lt,
    ">=": operator.ge,
    "<=": operator.le,
    "=": operator.eq,
    "!=": operator.ne,
}


@dataclass(frozen=True)
class Comparison:
    """Prédicat intégré de comparaison, ex. ``p>0.8``."""

    op: str
    left: Term
    right: Term

    def __str__(self) -> str:
        return f"{self.left}{self.op}{self.right}"

    def variables(self) -> Set[Var]:
        return {t for t in (self.left, self.right) if isinstance(t, Var)}

    def evaluate(self, theta: Substitution) -> Optional[bool]:
        """Évalue la comparaison ; ``None`` si une variable est encore libre."""
        left, right = walk(self.left, theta), walk(self.right, theta)
        if isinstance(left, Var) or isinstance(right, Var):
            return None
        if self.op in ("=", "!="):
            return _OPERATORS[self.op](left.value, right.value)
        if not (left.is_number and right.is_number):
            return False
        return _OPERATORS[self.op](left.value, right.value)


Literal = Union[Atom, Comparison]


@dataclass(frozen=True)
class Rule:
    """Clause de Horn : ``P1 AND ... AND Pn -> Conclusion``."""

    premises: Tuple[Literal, ...]
    conclusion: Atom
    name: str = ""

    def __str__(self) -> str:
        body = " AND ".join(str(p) for p in self.premises)
        return f"{body} -> {self.conclusion}"

    def labelled(self) -> str:
        return f"{self.name}: {self}" if self.name else str(self)

    def variables(self) -> Set[Var]:
        result = set(self.conclusion.variables())
        for premise in self.premises:
            result |= premise.variables()
        return result


# --------------------------------------------------------------------------
# Substitutions
# --------------------------------------------------------------------------


def walk(term: Term, theta: Substitution) -> Term:
    """Suit les liaisons d'une variable jusqu'à sa valeur finale."""
    while isinstance(term, Var) and term in theta:
        term = theta[term]
    return term


def substitute(literal, theta: Substitution):
    """Applique la substitution ``theta`` à un terme, atome ou comparaison."""
    if isinstance(literal, Atom):
        return Atom(
            literal.predicate, tuple(walk(a, theta) for a in literal.args)
        )
    if isinstance(literal, Comparison):
        return Comparison(
            literal.op, walk(literal.left, theta), walk(literal.right, theta)
        )
    return walk(literal, theta)


def format_substitution(
    theta: Substitution, only: Optional[Iterable[Var]] = None
) -> str:
    """Affiche une substitution sous la forme ``{x/P1, p/0.91}``."""
    keep = set(only) if only is not None else None
    items = sorted(
        (v for v in theta if keep is None or v in keep), key=lambda v: v.name
    )
    return "{" + ", ".join(f"{v}/{walk(v, theta)}" for v in items) + "}"


def select_literal(literals: Tuple[Literal, ...], theta: Substitution) -> int:
    """Choisit le prochain littéral à traiter.

    Une comparaison n'est évaluée que lorsque ses variables sont liées ;
    sinon on traite d'abord un atome ordinaire.
    """
    for i, lit in enumerate(literals):
        if isinstance(lit, Comparison) and lit.evaluate(theta) is not None:
            return i
    for i, lit in enumerate(literals):
        if isinstance(lit, Atom):
            return i
    return 0


# --------------------------------------------------------------------------
# Parseur
# --------------------------------------------------------------------------

_ATOM_RE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*(?:\((.*)\))?\s*$")
_CMP_RE = re.compile(
    r"^\s*([^<>=!()\s]+)\s*(>=|<=|!=|>|<|=)\s*([^<>=!()\s]+)\s*$"
)
_INT_RE = re.compile(r"^[+-]?\d+$")
_FLOAT_RE = re.compile(r"^[+-]?(\d+\.\d*|\.\d+|\d+)([eE][+-]?\d+)?$")
_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_AND_RE = re.compile(r"\s+AND\s+|\s*&\s*")


def parse_term(text: str) -> Term:
    """``x`` -> Var, ``P1`` -> Const, ``0.91`` -> Const(0.91)."""
    text = text.strip()
    if not text:
        raise ValueError("Terme vide.")
    if _INT_RE.match(text):
        return Const(int(text))
    if _FLOAT_RE.match(text):
        return Const(float(text))
    if not _NAME_RE.match(text):
        raise ValueError(f"Terme invalide : {text!r}")
    if text[0].islower() or text[0] == "_":
        return Var(text)
    return Const(text)


def parse_atom(text: str) -> Atom:
    """Analyse ``Pred(a,b,...)``."""
    match = _ATOM_RE.match(text)
    if not match:
        raise ValueError(f"Atome invalide : {text!r}")
    predicate, inner = match.group(1), match.group(2)
    if not predicate[0].isupper():
        raise ValueError(
            f"Un prédicat doit commencer par une majuscule : {text!r}"
        )
    if inner is None or not inner.strip():
        return Atom(predicate, ())
    return Atom(predicate, tuple(parse_term(t) for t in inner.split(",")))


def parse_literal(text: str) -> Literal:
    """Analyse un atome ou une comparaison (``p>0.8``)."""
    if "(" not in text:
        match = _CMP_RE.match(text)
        if match:
            return Comparison(
                match.group(2),
                parse_term(match.group(1)),
                parse_term(match.group(3)),
            )
    return parse_atom(text)


def parse_fact(text: str) -> Atom:
    """Analyse un fait ; il doit être clos (sans variable)."""
    atom = parse_atom(text)
    if not atom.is_ground():
        raise ValueError(f"Un fait ne doit pas contenir de variable : {text!r}")
    return atom


def parse_rule(text: str, name: str = "") -> Rule:
    """Analyse ``A AND B -> C``."""
    if "->" not in text:
        raise ValueError(f"Règle sans '->' : {text!r}")
    body, head = text.split("->", 1)
    parts = [p for p in _AND_RE.split(body.strip()) if p.strip()]
    if not parts:
        raise ValueError(f"Règle sans prémisse : {text!r}")
    premises = tuple(parse_literal(p) for p in parts)
    conclusion = parse_atom(head)

    bound: Set[Var] = set()
    for premise in premises:
        if isinstance(premise, Atom):
            bound |= premise.variables()
    unbound = set(conclusion.variables())
    for premise in premises:
        if isinstance(premise, Comparison):
            unbound |= premise.variables()
    unbound -= bound
    if unbound:
        names = ", ".join(sorted(v.name for v in unbound))
        raise ValueError(
            f"Variables non liées par une prémisse ({names}) : {text!r}"
        )
    return Rule(premises, conclusion, name)
