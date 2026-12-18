"""Semantic-preserving compaction for incrementally accepted ABAC rules."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

from .policy import PolicyRule, SemanticCache, rule_semantics


@dataclass(frozen=True)
class SemanticCompactionResult:
    removed: tuple[PolicyRule, ...]

    @property
    def removed_count(self) -> int:
        return len(self.removed)

    @property
    def removed_wsc(self) -> int:
        return sum(rule.complexity for rule in self.removed)


def _preference(rule: PolicyRule) -> tuple:
    """Choose one deterministic representative for equivalent semantics."""

    return (
        rule.source == "accepted",
        rule.complexity,
        repr(rule.canonical_key),
        rule.rule_id,
    )


def compact_semantically_subsumed(
    current_rules: list[PolicyRule],
    users: Mapping[str, Mapping],
    objects: Mapping[str, Mapping],
    *,
    semantic_cache: SemanticCache | None = None,
    removable_sources: Sequence[str] = ("accepted",),
) -> SemanticCompactionResult:
    """Remove incrementally accepted rules subsumed by another current rule.

    For rules ``c1`` and ``c2``, ``c1`` is subsumed exactly when
    ``Sem(c1) <= Sem(c2)``.  Only rules whose source is explicitly removable
    are deleted, so D6 does not compact the initial policy and confound the
    before/after experiment.  Strict subset chains are safe by transitivity;
    equivalent rules retain the deterministic preferred representative.
    The input list is updated in place because oracle review owns that list.
    """

    if len(current_rules) < 2:
        return SemanticCompactionResult(())

    removable = frozenset(removable_sources)
    semantics = [
        (
            semantic_cache.rule(rule, users, objects)
            if semantic_cache is not None
            else rule_semantics(rule, users, objects)
        )
        for rule in current_rules
    ]
    removed_indexes: set[int] = set()
    for left_index, (left_rule, left_semantics) in enumerate(
        zip(current_rules, semantics)
    ):
        if left_rule.source not in removable:
            continue
        for right_index, (right_rule, right_semantics) in enumerate(
            zip(current_rules, semantics)
        ):
            if left_index == right_index or not left_semantics.issubset(right_semantics):
                continue
            if left_semantics < right_semantics:
                removed_indexes.add(left_index)
                break
            if _preference(right_rule) < _preference(left_rule):
                removed_indexes.add(left_index)
                break

    removed_rules = tuple(
        rule for index, rule in enumerate(current_rules)
        if index in removed_indexes
    )
    if removed_indexes:
        current_rules[:] = [
            rule for index, rule in enumerate(current_rules)
            if index not in removed_indexes
        ]
    return SemanticCompactionResult(removed_rules)


def compact_semantically_covered(current_rules, users, objects, *, semantic_cache=None):
    """Sequentially remove accepted rules covered by the union of survivors.

    This preserves permissions on the current catalog only. Initial rules are
    never removed; sequential removal prevents mutually supporting deletions.
    """
    semantics = [semantic_cache.rule(r, users, objects) if semantic_cache is not None
                 else rule_semantics(r, users, objects) for r in current_rules]
    survivors = set(range(len(current_rules)))
    removed = []
    order = sorted(survivors, key=lambda i: _preference(current_rules[i]), reverse=True)
    for i in order:
        if current_rules[i].source != "accepted":
            continue
        others = set().union(*(semantics[j] for j in survivors if j != i))
        if semantics[i].issubset(others):
            survivors.remove(i)
            removed.append(current_rules[i])
    current_rules[:] = [r for i, r in enumerate(current_rules) if i in survivors]
    return SemanticCompactionResult(tuple(removed))
