"""Semantic-preserving compaction for incrementally accepted ABAC rules."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Mapping, Sequence

from .policy import PolicyRule, SemanticCache, rule_semantics, _value_matches


def simplify_candidate(rule, users, objects, cache, entity_version=0):
    """Remove catalog-redundant conditions, trying narrow predicates first.

    This uses only catalog attributes and exact candidate semantics. Keeping
    broader equivalent predicates is an observable inductive bias, not access
    to held-out policy syntax or ground truth.
    """
    original_rule=rule
    key=("simplify-candidate-v1",rule.canonical_key,id(users),id(objects),entity_version)
    if key in cache.rule_transforms:
        cache.transform_hits+=1
        subject,resource=cache.rule_transforms[key]
        return replace(rule,subject_conditions=subject,object_conditions=resource)
    cache.transform_misses+=1
    semantics = (cache.rule(rule, users, objects,entity_version) if rule.constraints else
                 cache.static_signature(rule,users,objects,entity_version))
    order=[]
    for side, entities in (("subject_conditions",users),("object_conditions",objects)):
        for condition in getattr(rule,side):
            name,allowed=condition
            support=sum(_value_matches(attrs.get(name),allowed) for attrs in entities.values())
            order.append((support/max(1,len(entities)),side,condition))
    for _,side,condition in sorted(order,key=lambda x:(x[0],x[1],repr(x[2]))):
        remaining=tuple(x for x in getattr(rule,side) if x!=condition)
        candidate=replace(rule,**{side:remaining})
        if not (candidate.subject_conditions or candidate.object_conditions or candidate.constraints):
            continue
        candidate_semantics=(cache.rule(candidate,users,objects,entity_version) if candidate.constraints else
                             cache.static_signature(candidate,users,objects,entity_version))
        if candidate_semantics==semantics:
            rule=candidate
    if cache.rule(rule,users,objects,entity_version)!=cache.rule(original_rule,users,objects,entity_version):
        raise RuntimeError("candidate simplification changed permissions")
    if len(cache.rule_transforms)>=cache._maxsize:
        for expired in list(cache.rule_transforms)[:max(1,cache._maxsize//4)]:
            del cache.rule_transforms[expired]
    cache.rule_transforms[key]=(rule.subject_conditions,rule.object_conditions)
    return rule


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
    union_subsumption: bool = False,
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
    if union_subsumption:
        # Remove sequentially, never simultaneously: overlapping explanations
        # cannot each rely on another rule that has already been deleted.
        order = sorted(range(len(current_rules)), key=lambda i: (
            len(semantics[i]), -current_rules[i].complexity,
            repr(current_rules[i].canonical_key), current_rules[i].rule_id,
        ))
        before = set().union(*semantics)
        for index in order:
            if current_rules[index].source not in removable:
                continue
            others = set().union(*(s for j, s in enumerate(semantics)
                                   if j != index and j not in removed_indexes))
            if semantics[index].issubset(others):
                removed_indexes.add(index)
        after = set().union(*(s for j, s in enumerate(semantics) if j not in removed_indexes))
        if before != after:
            raise RuntimeError("union compaction changed permissions")
        removed_rules = tuple(r for i, r in enumerate(current_rules) if i in removed_indexes)
        current_rules[:] = [r for i, r in enumerate(current_rules) if i not in removed_indexes]
        return SemanticCompactionResult(removed_rules)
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


def compact_extended(current_rules, users, objects, *, semantic_cache=None):
    """Merge actions and remove catalog-redundant conjuncts, protecting P0.

    Every edit preserves exact semantics on the frozen catalog. This is not
    a claim about new entities, nor a minimum-WSC solver.
    """
    cache = semantic_cache if semantic_cache is not None else SemanticCache()
    before = cache.policy(current_rules, users, objects)
    protected = [r for r in current_rules if r.source != "accepted"]
    grouped, merged = {}, []
    stats = dict(merged_rules=0, removed_conjuncts=0, wsc_before=sum(r.complexity for r in current_rules))
    for rule in current_rules:
        if rule.source != "accepted":
            merged.append(rule)
            continue
        key = (rule.subject_conditions, rule.object_conditions,
               tuple((c.u_attr, c.op, c.r_attr) for c in rule.constraints))
        if key in grouped:
            i = grouped[key]
            replacement = replace(merged[i], actions=merged[i].actions | rule.actions)
            expected = cache.rule(merged[i], users, objects) | cache.rule(rule, users, objects)
            if cache.rule(replacement, users, objects) != expected:
                raise RuntimeError("action merge changed permissions")
            merged[i] = replacement
            stats["merged_rules"] += 1
        else:
            grouped[key] = len(merged)
            merged.append(rule)
    for i, rule in enumerate(merged):
        if rule.source != "accepted":
            continue
        original = cache.rule(rule, users, objects)
        for side in ("subject_conditions", "object_conditions"):
            j = 0
            while j < len(getattr(rule, side)):
                values = getattr(rule, side)
                candidate = replace(rule, **{side: values[:j] + values[j+1:]})
                if not (candidate.subject_conditions or candidate.object_conditions or candidate.constraints):
                    j += 1
                    continue
                if cache.rule(candidate, users, objects) == original:
                    rule = candidate
                    stats["removed_conjuncts"] += 1
                else:
                    j += 1
        merged[i] = rule
    removed = compact_semantically_subsumed(merged, users, objects, semantic_cache=cache,
                                           union_subsumption=True)
    if cache.policy(merged, users, objects) != before or any(r not in merged for r in protected):
        raise RuntimeError("extended compaction violated semantics or P0 protection")
    current_rules[:] = merged
    stats.update(removed_subsumed=removed.removed_count, wsc_after=sum(r.complexity for r in merged))
    if stats["wsc_after"] > stats["wsc_before"]:
        raise RuntimeError("compaction increased WSC")
    return stats
