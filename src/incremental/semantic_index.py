"""Exact bitmap semantics and indexed relational joins.

The representation is sparse by subject and dense only over the object axis:
``action -> subject -> integer object bitmap``.  It never truncates results.
"""

from __future__ import annotations

from collections import OrderedDict, defaultdict
from collections.abc import Iterable, Iterator, Set
from dataclasses import dataclass
from time import perf_counter
from typing import Any, Mapping, Sequence

from src.abac_parser import Constraint

from .policy import (
    InvalidPredicateData,
    PolicyRule,
    TruthValue,
    constraint_truth,
    rule_matches,
)


Permission = tuple[str, str, str]


class PermissionBitmap(Set[Permission]):
    """An exact permission set with bitmap set operations."""

    def __init__(
        self,
        subjects: Sequence[str],
        objects: Sequence[str],
        masks: Mapping[str, Mapping[str, int]] | None = None,
    ) -> None:
        self.subjects = tuple(subjects)
        self.objects = tuple(objects)
        self._subject_set = frozenset(self.subjects)
        self._object_pos = {object_id: index for index, object_id in enumerate(self.objects)}
        self.masks: dict[str, dict[str, int]] = {
            action: {
                subject: int(mask)
                for subject, mask in subject_masks.items()
                if mask
            }
            for action, subject_masks in (masks or {}).items()
            if any(subject_masks.values())
        }

    @classmethod
    def empty(
        cls, subjects: Sequence[str], objects: Sequence[str]
    ) -> "PermissionBitmap":
        return cls(subjects, objects)

    @classmethod
    def from_permissions(
        cls,
        subjects: Sequence[str],
        objects: Sequence[str],
        permissions: Iterable[Permission],
    ) -> "PermissionBitmap":
        object_pos = {object_id: index for index, object_id in enumerate(objects)}
        subject_set = set(subjects)
        masks: dict[str, dict[str, int]] = defaultdict(dict)
        for subject, object_id, action in permissions:
            if subject not in subject_set or object_id not in object_pos:
                raise ValueError(f"permission outside bitmap universe: {(subject, object_id, action)!r}")
            masks[action][subject] = (
                masks[action].get(subject, 0) | (1 << object_pos[object_id])
            )
        return cls(subjects, objects, masks)

    def copy(self) -> "PermissionBitmap":
        return PermissionBitmap(self.subjects, self.objects, self.masks)

    def __contains__(self, permission: object) -> bool:
        if not isinstance(permission, tuple) or len(permission) != 3:
            return False
        subject, object_id, action = permission
        position = self._object_pos.get(object_id)
        if position is None:
            return False
        return bool(self.masks.get(action, {}).get(subject, 0) & (1 << position))

    def __iter__(self) -> Iterator[Permission]:
        for action in sorted(self.masks):
            for subject in sorted(self.masks[action]):
                mask = self.masks[action][subject]
                while mask:
                    least = mask & -mask
                    position = least.bit_length() - 1
                    yield subject, self.objects[position], action
                    mask ^= least

    def __len__(self) -> int:
        return sum(
            mask.bit_count()
            for subject_masks in self.masks.values()
            for mask in subject_masks.values()
        )

    @property
    def estimated_bytes(self) -> int:
        # Conservative accounting for Python dict/int overhead, used only for
        # cache admission and reporting (not a claim about process RSS).
        rows = sum(len(rows) for rows in self.masks.values())
        words = sum(
            max(1, (mask.bit_length() + 63) // 64)
            for rows_by_subject in self.masks.values()
            for mask in rows_by_subject.values()
        )
        return 64 + 96 * len(self.masks) + 96 * rows + 8 * words

    def to_set(self) -> set[Permission]:
        return set(self)

    def _coerce(self, other: Iterable[Permission]) -> "PermissionBitmap":
        if isinstance(other, PermissionBitmap):
            if self.subjects != other.subjects or self.objects != other.objects:
                raise ValueError("bitmap universes differ")
            return other
        return PermissionBitmap.from_permissions(self.subjects, self.objects, other)

    def union(self, *others: Iterable[Permission]) -> "PermissionBitmap":
        result = self.copy()
        for raw in others:
            other = self._coerce(raw)
            for action, rows in other.masks.items():
                target = result.masks.setdefault(action, {})
                for subject, mask in rows.items():
                    target[subject] = target.get(subject, 0) | mask
        return result

    def intersection(self, *others: Iterable[Permission]) -> "PermissionBitmap":
        result = self.copy()
        for raw in others:
            other = self._coerce(raw)
            next_masks: dict[str, dict[str, int]] = {}
            for action, rows in result.masks.items():
                common_rows: dict[str, int] = {}
                other_rows = other.masks.get(action, {})
                for subject, mask in rows.items():
                    common = mask & other_rows.get(subject, 0)
                    if common:
                        common_rows[subject] = common
                if common_rows:
                    next_masks[action] = common_rows
            result = PermissionBitmap(self.subjects, self.objects, next_masks)
        return result

    def difference(self, *others: Iterable[Permission]) -> "PermissionBitmap":
        result = self.copy()
        for raw in others:
            other = self._coerce(raw)
            next_masks: dict[str, dict[str, int]] = {}
            for action, rows in result.masks.items():
                diff_rows: dict[str, int] = {}
                other_rows = other.masks.get(action, {})
                for subject, mask in rows.items():
                    diff = mask & ~other_rows.get(subject, 0)
                    if diff:
                        diff_rows[subject] = diff
                if diff_rows:
                    next_masks[action] = diff_rows
            result = PermissionBitmap(self.subjects, self.objects, next_masks)
        return result

    def issubset(self, other: Iterable[Permission]) -> bool:
        return not self.difference(other)

    def __or__(self, other: Iterable[Permission]) -> "PermissionBitmap":
        return self.union(other)

    def __and__(self, other: Iterable[Permission]) -> "PermissionBitmap":
        return self.intersection(other)

    def __sub__(self, other: Iterable[Permission]) -> "PermissionBitmap":
        return self.difference(other)

    def __bool__(self) -> bool:
        return any(self.masks.values())

    def __eq__(self, other: object) -> bool:
        if isinstance(other, PermissionBitmap):
            return (
                self.subjects == other.subjects
                and self.objects == other.objects
                and self.masks == other.masks
            )
        if isinstance(other, Set):
            return self.to_set() == set(other)
        return NotImplemented


@dataclass(frozen=True)
class JoinStats:
    index_seconds: float
    join_seconds: float
    result_count: int
    result_bytes: int
    materialization_seconds: float = 0.0


def _is_collection(value: Any) -> bool:
    return isinstance(value, (set, frozenset, list, tuple))


def _static_value_matches(actual: Any, allowed: frozenset) -> bool:
    if actual is None:
        return False
    if _is_collection(actual):
        return any(
            type(item) is type(expected) and item == expected
            for item in actual
            for expected in allowed
        )
    return any(
        type(actual) is type(expected) and actual == expected
        for expected in allowed
    )


class SemanticIndex:
    """Entity-catalog indexes used by the exact semantics backend."""

    def __init__(
        self,
        users: Mapping[str, Mapping[str, Any]],
        objects: Mapping[str, Mapping[str, Any]],
        entity_version: int = 0,
    ) -> None:
        started = perf_counter()
        self.users = users
        self.objects = objects
        self.subject_ids = tuple(sorted(users))
        self.object_ids = tuple(sorted(objects))
        self.object_pos = {
            object_id: index for index, object_id in enumerate(self.object_ids)
        }
        self.entity_version = entity_version
        self.subject_scalars, self.subject_members = self._build_indexes(users)
        self.object_scalars, self.object_members = self._build_indexes(objects)
        self.index_seconds = perf_counter() - started

    @staticmethod
    def _build_indexes(entity_map: Mapping[str, Mapping[str, Any]]):
        scalars: dict[str, dict[Any, set[str]]] = defaultdict(lambda: defaultdict(set))
        members: dict[str, dict[Any, set[str]]] = defaultdict(lambda: defaultdict(set))
        for entity_id, attributes in entity_map.items():
            for attribute, value in attributes.items():
                if value is None:
                    continue
                if _is_collection(value):
                    for member in value:
                        try:
                            members[str(attribute)][(type(member), member)].add(entity_id)
                        except TypeError:
                            continue
                else:
                    try:
                        scalars[str(attribute)][(type(value), value)].add(entity_id)
                    except TypeError:
                        continue
        return scalars, members

    def empty(self) -> PermissionBitmap:
        return PermissionBitmap.empty(self.subject_ids, self.object_ids)

    def from_permissions(self, permissions: Iterable[Permission]) -> PermissionBitmap:
        return PermissionBitmap.from_permissions(
            self.subject_ids, self.object_ids, permissions
        )

    def _filtered_entities(self, rule: PolicyRule) -> tuple[set[str], set[str]]:
        subjects = set(self.subject_ids)
        for attribute, allowed in rule.subject_conditions:
            subjects = {
                subject
                for subject in subjects
                if attribute in self.users[subject]
                and _static_value_matches(self.users[subject][attribute], allowed)
            }
        objects = set(self.object_ids)
        for attribute, allowed in rule.object_conditions:
            objects = {
                object_id
                for object_id in objects
                if attribute in self.objects[object_id]
                and _static_value_matches(self.objects[object_id][attribute], allowed)
            }
        return subjects, objects

    def _groups_for_constraint(
        self,
        constraint: Constraint,
        subjects: set[str],
        objects: set[str],
    ) -> list[tuple[set[str], set[str]]]:
        if constraint.op == "eq":
            left = self.subject_scalars.get(constraint.u_attr, {})
            right = self.object_scalars.get(constraint.r_attr, {})
        elif constraint.op == "contains":
            left = self.subject_members.get(constraint.u_attr, {})
            right = self.object_scalars.get(constraint.r_attr, {})
        elif constraint.op == "elem_of":
            left = self.subject_scalars.get(constraint.u_attr, {})
            right = self.object_members.get(constraint.r_attr, {})
        else:
            raise ValueError(
                f"indexed backend supports eq/contains/elem_of, not {constraint.op}"
            )
        groups = []
        for value in left.keys() & right.keys():
            left_ids = left[value] & subjects
            right_ids = right[value] & objects
            if left_ids and right_ids:
                groups.append((left_ids, right_ids))
        return groups

    def rule(self, rule: PolicyRule) -> tuple[PermissionBitmap, JoinStats]:
        started = perf_counter()
        subjects, objects = self._filtered_entities(rule)
        constraints = tuple(rule.constraints)
        rows: dict[str, int] = {}

        if not constraints:
            object_mask = 0
            for object_id in objects:
                object_mask |= 1 << self.object_pos[object_id]
            rows = {subject: object_mask for subject in subjects if object_mask}
        elif any(c.op not in {"eq", "contains", "elem_of"} for c in constraints):
            # Deployed policies may be richer than the discovery language.
            # Preserve exact fail-closed semantics via enumeration when an
            # operator has no indexed join; never silently drop a base rule.
            if rule.actions:
                action = min(rule.actions)
                for subject in subjects:
                    mask = 0
                    for object_id in objects:
                        if rule_matches(rule, self.users[subject], self.objects[object_id], action):
                            mask |= 1 << self.object_pos[object_id]
                    if mask:
                        rows[subject] = mask
        else:
            grouped = [
                self._groups_for_constraint(constraint, subjects, objects)
                for constraint in constraints
            ]
            estimates = [
                sum(len(left) * len(right) for left, right in groups)
                for groups in grouped
            ]
            primary_index = min(range(len(constraints)), key=lambda index: estimates[index])
            primary_groups = grouped[primary_index]
            remaining = [
                constraint
                for index, constraint in enumerate(constraints)
                if index != primary_index
            ]
            for left_ids, right_ids in primary_groups:
                for subject in left_ids:
                    subject_attributes = self.users[subject]
                    mask = rows.get(subject, 0)
                    for object_id in right_ids:
                        object_attributes = self.objects[object_id]
                        try:
                            matches = all(
                                constraint_truth(
                                    constraint,
                                    subject_attributes,
                                    object_attributes,
                                )
                                is TruthValue.TRUE
                                for constraint in remaining
                            )
                        except InvalidPredicateData:
                            matches = False
                        if matches:
                            mask |= 1 << self.object_pos[object_id]
                    if mask:
                        rows[subject] = mask

        masks = {action: dict(rows) for action in rule.actions if rows}
        result = PermissionBitmap(self.subject_ids, self.object_ids, masks)
        elapsed = perf_counter() - started
        return result, JoinStats(
            index_seconds=self.index_seconds,
            join_seconds=elapsed,
            result_count=len(result),
            result_bytes=result.estimated_bytes,
        )

    def policy(self, rules: Iterable[PolicyRule]) -> PermissionBitmap:
        result = self.empty()
        for rule in rules:
            result = result.union(self.rule(rule)[0])
        return result


class BitmapSemanticCache:
    """Byte-bounded LRU cache for exact bitmap rule semantics."""

    def __init__(self, index: SemanticIndex, max_bytes: int = 256 * 1024 * 1024) -> None:
        self.index = index
        self.max_bytes = max_bytes
        self._store: OrderedDict[tuple, PermissionBitmap] = OrderedDict()
        self.current_bytes = 0
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def _admit(self, key: tuple, result: PermissionBitmap) -> None:
        size = result.estimated_bytes
        if size > self.max_bytes:
            return
        while self._store and self.current_bytes + size > self.max_bytes:
            _old_key, old = self._store.popitem(last=False)
            self.current_bytes -= old.estimated_bytes
            self.evictions += 1
        self._store[key] = result
        self.current_bytes += size

    def rule(self, rule: PolicyRule) -> PermissionBitmap:
        key = ("rule", rule.canonical_key, self.index.entity_version)
        cached = self._store.get(key)
        if cached is not None:
            self.hits += 1
            self._store.move_to_end(key)
            return cached
        self.misses += 1
        result, _stats = self.index.rule(rule)
        self._admit(key, result)
        return result

    def policy(
        self, rules: Iterable[PolicyRule], policy_version: int | None = None
    ) -> PermissionBitmap:
        # Full OR is intentional: subtracting a deleted rule is incorrect when
        # another effective rule still grants overlapping permissions.
        rule_list = list(rules)
        key = (
            "policy",
            policy_version,
            self.index.entity_version,
            tuple(rule.canonical_key for rule in rule_list),
        )
        cached = self._store.get(key)
        if cached is not None:
            self.hits += 1
            self._store.move_to_end(key)
            return cached
        self.misses += 1
        result = self.index.empty()
        for rule in rule_list:
            result = result.union(self.rule(rule))
        self._admit(key, result)
        return result

    def info(self) -> dict[str, int | float]:
        calls = self.hits + self.misses
        return {
            "size": len(self._store),
            "bytes": self.current_bytes,
            "max_bytes": self.max_bytes,
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
            "hit_rate": self.hits / calls if calls else 0.0,
        }
