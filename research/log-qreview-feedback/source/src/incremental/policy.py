"""Policy representation, evaluation, and semantic comparison utilities."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Iterable, Mapping, Sequence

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
            tuple((c.u_attr, c.op, c.r_attr) for c in self.constraints),
        )

    @property
    def complexity(self) -> int:
        return (
            sum(max(1, len(values)) for _, values in self.subject_conditions)
            + sum(max(1, len(values)) for _, values in self.object_conditions)
            + len(self.actions)
            + len(self.constraints)
        )


def _value_matches(actual, allowed: frozenset[str]) -> bool:
    if actual is None:
        return False
    if isinstance(actual, (set, frozenset, list, tuple)):
        return bool(set(actual) & set(allowed))
    return actual in allowed


def _constraint_matches(
    constraint: Constraint,
    subject_attributes: Mapping,
    object_attributes: Mapping,
) -> bool:
    subject_value = subject_attributes.get(constraint.u_attr)
    object_value = object_attributes.get(constraint.r_attr)
    # Missing on either side never establishes a relationship (None != evidence).
    if subject_value is None or object_value is None:
        return False
    if constraint.op == "eq":
        return subject_value == object_value
    if constraint.op == "contains":
        values = subject_value if isinstance(subject_value, (set, frozenset)) else {subject_value}
        return object_value in values
    if constraint.op == "elem_of":
        values = object_value if isinstance(object_value, (set, frozenset)) else {object_value}
        return subject_value in values
    if constraint.op == "superset":
        left = subject_value if isinstance(subject_value, (set, frozenset)) else {subject_value}
        right = object_value if isinstance(object_value, (set, frozenset)) else {object_value}
        return set(left).issuperset(set(right))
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
    subjects = [uid for uid, attrs in users.items() if all(
        name in attrs and _value_matches(attrs[name], allowed)
        for name, allowed in rule.subject_conditions
    )]
    resources = [oid for oid, attrs in objects.items() if all(
        name in attrs and _value_matches(attrs[name], allowed)
        for name, allowed in rule.object_conditions
    )]
    for subject_id, object_id, action in product(subjects, resources, rule.actions):
        if all(_constraint_matches(c, users[subject_id], objects[object_id]) for c in rule.constraints):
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


class AttributeBitsetIndex:
    """Inverted value indexes over an immutable attribute catalog snapshot."""

    def __init__(self, entities: Mapping[str, Mapping]) -> None:
        self.catalog = entities  # keep snapshot identity alive for cache lifetime
        self.ids = tuple(entities)
        self.all_bits = (1 << len(self.ids)) - 1
        self.values: dict[tuple, int] = {}
        for index, entity in enumerate(self.ids):
            for name, actual in entities[entity].items():
                if actual is None:
                    continue
                values = actual if isinstance(actual, (set, frozenset, list, tuple)) else (actual,)
                for value in values:
                    if value is not None:
                        key = (name, value)
                        self.values[key] = self.values.get(key, 0) | (1 << index)

    def matching_bits(self, conditions) -> int:
        bits = self.all_bits
        for name, allowed in conditions:
            union = 0
            for value in allowed:
                union |= self.values.get((name, value), 0)
            bits &= union
        return bits

    def matching(self, conditions) -> list[str]:
        bits = self.matching_bits(conditions)
        ids = []
        while bits:
            lowest = bits & -bits
            ids.append(self.ids[lowest.bit_length() - 1])
            bits ^= lowest
        return ids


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
        self._indexes: dict[tuple, tuple[AttributeBitsetIndex, AttributeBitsetIndex]] = {}
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.rule_transforms: dict[tuple, tuple] = {}
        self.transform_hits = 0
        self.transform_misses = 0

    def rule(
        self,
        rule: PolicyRule,
        users: Mapping[str, Mapping],
        objects: Mapping[str, Mapping],
        entity_version: int = 0,
    ) -> set[tuple[str, str, str]]:
        key = (rule.canonical_key, id(users), id(objects), entity_version)
        if key in self._store:
            self.hits += 1
        else:
            self.misses += 1
            if len(self._store) >= self._maxsize:
                # Evict a roughly-random quarter of entries to stay under limit.
                evict_keys = list(self._store)[: max(1, self._maxsize // 4)]
                for k in evict_keys:
                    del self._store[k]
                self.evictions += len(evict_keys)
            catalog_key = (id(users), id(objects), entity_version)
            if catalog_key not in self._indexes:
                self._indexes[catalog_key] = (AttributeBitsetIndex(users), AttributeBitsetIndex(objects))
            subject_index, object_index = self._indexes[catalog_key]
            subjects = subject_index.matching(rule.subject_conditions)
            resources = object_index.matching(rule.object_conditions)
            self._store[key] = {
                (u, o, a) for u, o, a in product(subjects, resources, rule.actions)
                if all(_constraint_matches(c, users[u], objects[o]) for c in rule.constraints)
            }
        return self._store[key]

    def static_signature(self, rule, users, objects, entity_version=0):
        """Exact factorized semantics for static-rule equality in one catalog.

        No permission triples are allocated. This signature is only comparable
        for rules in the same catalog/version and does not support constraints.
        """
        if rule.constraints:
            raise ValueError("static_signature cannot represent relational constraints")
        key=(id(users),id(objects),entity_version)
        if key not in self._indexes:
            self._indexes[key]=(AttributeBitsetIndex(users),AttributeBitsetIndex(objects))
        subject,resource=self._indexes[key]
        s=subject.matching_bits(rule.subject_conditions)
        o=resource.matching_bits(rule.object_conditions)
        return (s,o,rule.actions) if s and o and rule.actions else (0,0,frozenset())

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
        self._indexes.clear()
        self.rule_transforms.clear()

    def info(self) -> dict[str, int | float]:
        calls = self.hits + self.misses
        return {
            "size": len(self._store),
            "maxsize": self._maxsize,
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
            "hit_rate": self.hits / calls if calls else 0.0,
            "transform_hits": self.transform_hits,
            "transform_misses": self.transform_misses,
            "transform_size": len(self.rule_transforms),
        }
