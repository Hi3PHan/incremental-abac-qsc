"""Policy representation, evaluation, and semantic comparison utilities."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from itertools import product
from typing import Any, Iterable, Mapping, Sequence

from src.abac_parser import AbacRule, Constraint
from .models import Decision


@dataclass(frozen=True)
class PolicyRule:
    rule_id: str
    subject_conditions: tuple[tuple[str, frozenset[str]], ...]
    object_conditions: tuple[tuple[str, frozenset[str]], ...]
    actions: frozenset[str]
    constraints: tuple[Constraint, ...] = ()
    source: str = "existing"

    @classmethod
    def from_abac_rule(cls, rule: AbacRule, source: str = "existing") -> "PolicyRule":
        return cls(
            rule_id=str(rule.rule_id),
            subject_conditions=tuple(
                sorted((cond.attr, frozenset(cond.values)) for cond in rule.sub_conds)
            ),
            object_conditions=tuple(
                sorted((cond.attr, frozenset(cond.values)) for cond in rule.res_conds)
            ),
            actions=frozenset(rule.actions),
            constraints=tuple(rule.constraints),
            source=source,
        )

    @property
    def canonical_key(self) -> tuple:
        return (
            tuple((name, tuple(sorted(values))) for name, values in self.subject_conditions),
            tuple((name, tuple(sorted(values))) for name, values in self.object_conditions),
            tuple(sorted(self.actions)),
            tuple(sorted((c.u_attr, c.op, c.r_attr) for c in self.constraints)),
        )

    @property
    def complexity(self) -> int:
        def length(name: str) -> int:
            # Reserved graph-view keys preserve the navigated reference path.
            # Ordinary ABAC attributes keep their historical unit cost.
            if name.startswith("path:"):
                path = name.removeprefix("path:")
                return 0 if path == "$self" else len(path.split("."))
            return 1

        return (
            sum(max(1, len(values)) for _, values in self.subject_conditions)
            + sum(max(1, len(values)) for _, values in self.object_conditions)
            + len(self.actions)
            + sum(
                length(c.u_attr) + length(c.r_attr)
                if c.u_attr.startswith("path:") or c.r_attr.startswith("path:")
                else 1 for c in self.constraints
            )
        )


def _value_matches(actual, allowed: frozenset[str]) -> bool:
    if isinstance(actual, (set, frozenset, list, tuple)):
        return any(
            type(item) is type(expected) and item == expected
            for item in actual
            for expected in allowed
        )
    return any(
        type(actual) is type(expected) and actual == expected
        for expected in allowed
    )


class TruthValue(str, Enum):
    """Three-valued result used by relational predicates."""

    TRUE = "TRUE"
    FALSE = "FALSE"
    UNKNOWN = "UNKNOWN"


class InvalidPredicateData(ValueError):
    """Raised when a value violates an operator's scalar/set contract."""


_MISSING = object()
_COLLECTION_TYPES = (set, frozenset, list, tuple)


def _is_collection(value: Any) -> bool:
    return isinstance(value, _COLLECTION_TYPES)


def constraint_truth(
    constraint: Constraint,
    subject_attributes: Mapping,
    object_attributes: Mapping,
) -> TruthValue:
    """Evaluate a relational predicate without filling missing observations.

    Missing keys and explicit ``None`` are UNKNOWN. Invalid scalar/set shapes
    raise :class:`InvalidPredicateData`; callers performing authorization can
    fail closed, while discovery callers can report and exclude bad data.
    """

    subject_value = subject_attributes.get(constraint.u_attr, _MISSING)
    object_value = object_attributes.get(constraint.r_attr, _MISSING)
    if (
        subject_value is _MISSING
        or object_value is _MISSING
        or subject_value is None
        or object_value is None
    ):
        return TruthValue.UNKNOWN
    if constraint.op == "eq":
        if _is_collection(subject_value) or _is_collection(object_value):
            raise InvalidPredicateData("eq requires two scalar values")
        return (
            TruthValue.TRUE
            if type(subject_value) is type(object_value) and subject_value == object_value
            else TruthValue.FALSE
        )
    if constraint.op == "contains":
        if not _is_collection(subject_value) or _is_collection(object_value):
            raise InvalidPredicateData(
                "contains requires subject collection and object scalar"
            )
        return (
            TruthValue.TRUE
            if any(
                type(item) is type(object_value) and item == object_value
                for item in subject_value
            )
            else TruthValue.FALSE
        )
    if constraint.op == "elem_of":
        if _is_collection(subject_value) or not _is_collection(object_value):
            raise InvalidPredicateData(
                "elem_of requires subject scalar and object collection"
            )
        return (
            TruthValue.TRUE
            if any(
                type(item) is type(subject_value) and item == subject_value
                for item in object_value
            )
            else TruthValue.FALSE
        )
    if constraint.op == "superset":
        if not _is_collection(subject_value) or not _is_collection(object_value):
            raise InvalidPredicateData("superset requires two collections")
        return (
            TruthValue.TRUE
            if set(subject_value).issuperset(set(object_value))
            else TruthValue.FALSE
        )
    if constraint.op in {"geq", "leq"}:
        if _is_collection(subject_value) or _is_collection(object_value):
            raise InvalidPredicateData(f"{constraint.op} requires two scalars")
        try:
            matched = (
                subject_value >= object_value
                if constraint.op == "geq"
                else subject_value <= object_value
            )
        except TypeError as exc:
            raise InvalidPredicateData(
                f"incomparable values for {constraint.op}"
            ) from exc
        return TruthValue.TRUE if matched else TruthValue.FALSE
    raise InvalidPredicateData(f"unknown constraint operator: {constraint.op}")


def _constraint_matches(
    constraint: Constraint,
    subject_attributes: Mapping,
    object_attributes: Mapping,
) -> bool:
    try:
        return (
            constraint_truth(constraint, subject_attributes, object_attributes)
            is TruthValue.TRUE
        )
    except InvalidPredicateData:
        # Authorization evaluation fails closed on malformed attributes.
        return False


def rule_matches(
    rule: PolicyRule,
    subject_attributes: Mapping,
    object_attributes: Mapping,
    action: str,
) -> bool:
    if action not in rule.actions:
        return False
    for name, allowed in rule.subject_conditions:
        if name not in subject_attributes or not _value_matches(subject_attributes[name], allowed):
            return False
    for name, allowed in rule.object_conditions:
        if name not in object_attributes or not _value_matches(object_attributes[name], allowed):
            return False
    return all(
        _constraint_matches(c, subject_attributes, object_attributes)
        for c in rule.constraints
    )


def evaluate_policy(
    rules: Sequence[PolicyRule],
    subject_attributes: Mapping,
    object_attributes: Mapping,
    action: str,
) -> tuple[Decision, tuple[str, ...]]:
    matched = tuple(
        rule.rule_id
        for rule in rules
        if rule_matches(rule, subject_attributes, object_attributes, action)
    )
    return (Decision.PERMIT, matched) if matched else (Decision.DENY, ())


def rule_semantics(
    rule: PolicyRule,
    users: Mapping[str, Mapping],
    objects: Mapping[str, Mapping],
) -> set[tuple[str, str, str]]:
    result: set[tuple[str, str, str]] = set()
    for subject_id, object_id, action in product(users, objects, rule.actions):
        if rule_matches(rule, users[subject_id], objects[object_id], action):
            result.add((subject_id, object_id, action))
    return result


def policy_semantics(
    rules: Iterable[PolicyRule],
    users: Mapping[str, Mapping],
    objects: Mapping[str, Mapping],
) -> set[tuple[str, str, str]]:
    result: set[tuple[str, str, str]] = set()
    for rule in rules:
        result.update(rule_semantics(rule, users, objects))
    return result


class SemanticCache:
    """Lightweight per-rule cache for :func:`rule_semantics` results.

    The cache is keyed by ``(rule.canonical_key, entity_version)`` where
    *entity_version* is an integer that callers increment whenever the user or
    object attribute maps change.  This avoids the full O(|U|×|R|×|actions|)
    recomputation when the same rule is queried multiple times within a batch.

    Usage::

        cache = SemanticCache()
        # entity_version increments when users/objects change (usually stays 0)
        s = cache.rule(rule, users, objects, entity_version=0)
        p = cache.policy(rules, users, objects, entity_version=0)
        cache.invalidate()   # call between batches when policy is updated
    """

    def __init__(self, maxsize: int = 512) -> None:
        self._maxsize = maxsize
        self._store: dict[tuple, set[tuple[str, str, str]]] = {}
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def rule(
        self,
        rule: PolicyRule,
        users: Mapping[str, Mapping],
        objects: Mapping[str, Mapping],
        entity_version: int = 0,
    ) -> set[tuple[str, str, str]]:
        key = (rule.canonical_key, entity_version)
        if key in self._store:
            self.hits += 1
        else:
            self.misses += 1
            if len(self._store) >= self._maxsize:
                # Evict a roughly-random quarter of entries to stay under limit.
                evict_keys = list(self._store)[: self._maxsize // 4]
                for k in evict_keys:
                    del self._store[k]
                self.evictions += len(evict_keys)
            self._store[key] = rule_semantics(rule, users, objects)
        return self._store[key]

    def policy(
        self,
        rules: Iterable[PolicyRule],
        users: Mapping[str, Mapping],
        objects: Mapping[str, Mapping],
        entity_version: int = 0,
    ) -> set[tuple[str, str, str]]:
        result: set[tuple[str, str, str]] = set()
        for rule in rules:
            result.update(self.rule(rule, users, objects, entity_version))
        return result

    def invalidate(self) -> None:
        """Clear the entire cache (call after policy or entity attribute changes)."""
        self._store.clear()

    def info(self) -> dict[str, int | float]:
        calls = self.hits + self.misses
        return {
            "size": len(self._store),
            "maxsize": self._maxsize,
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
            "hit_rate": self.hits / calls if calls else 0.0,
        }
