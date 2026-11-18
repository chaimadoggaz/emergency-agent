"""M2 : moteur logique (unification, chaînage avant, résolution)."""

from .kb import KnowledgeBase
from .rules import PRIORITIES, RULES_V1
from .terms import parse_atom, parse_fact, parse_rule
from .unify import unify

__all__ = [
    "KnowledgeBase",
    "PRIORITIES",
    "RULES_V1",
    "parse_atom",
    "parse_fact",
    "parse_rule",
    "unify",
]
