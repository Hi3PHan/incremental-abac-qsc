"""Ground-truth oracle used to simulate administrator review in experiments."""

from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter
from typing import Mapping, Sequence

from .models import Candidate
from .policy import PolicyRule, SemanticCache, policy_semantics, rule_semantics


@dataclass(frozen=True)
class ReviewResult:
    reviewed: int
    approved: tuple[Candidate, ...]
    rejected: tuple[Candidate, ...]
    outcomes: dict[str, str] = field(default_factory=dict)
    review_order: tuple[str, ...] = ()
    memory_events: tuple[dict, ...] = ()


def oracle_review(
    candidates: Sequence[Candidate],
    current_rules: list[PolicyRule],
    ground_truth_rules: Sequence[PolicyRule],
    users: Mapping[str, Mapping],
    objects: Mapping[str, Mapping],
    top_k: int,
    semantic_cache: SemanticCache | None = None,
    *,
    budget_aware: bool = False,
    requested: set | None = None,
    max_expansion_risk: float = 1.0,
    rerank=None,
    efficient: bool = False,
    priority_id: str | None = None,
    rejection_memory=None,
    current_batch: int = 0,
) -> ReviewResult:
    ground_truth = (
        semantic_cache.policy(ground_truth_rules, users, objects)
        if semantic_cache is not None
        else policy_semantics(ground_truth_rules, users, objects)
    )
    # Compute current semantics once; update incrementally after each approval
    # instead of recomputing from scratch (saves O(top_k − 1) expensive calls).
    current = (
        semantic_cache.policy(current_rules, users, objects)
        if semantic_cache is not None
        else policy_semantics(current_rules, users, objects)
    )
    approved: list[Candidate] = []
    rejected: list[Candidate] = []
    reviewed = 0

    outcomes = {}
    review_order = []
    pool = list(candidates if budget_aware else candidates[:top_k])
    revision = 0
    counts = {}
    memory_events = (rejection_memory.prepare(current_batch, users, objects)
                     if rejection_memory is not None else [])
    while pool and reviewed < top_k:
        if budget_aware:
            refreshed = []
            outstanding = (requested or set()) - current
            for candidate in pool:
                # Rejection does not change P: reuse counts until an approval.
                # D = requested - P is disjoint from P, so
                # |(cover-P) intersect D| = |cover intersect D|. Avoid creating
                # the often very large cover-P set for every unreviewed rule.
                key = (candidate.candidate_id, revision)
                if efficient and key in counts:
                    new_count, demand_count = counts[key]
                else:
                    cover = (semantic_cache.rule(candidate.rule, users, objects)
                             if semantic_cache else rule_semantics(candidate.rule, users, objects))
                    if efficient:
                        new_count = len(cover) - len(cover & current)
                        demand_count = len(cover & outstanding)
                        counts[key] = (new_count, demand_count)
                    else:
                        new = cover - current
                        new_count = len(new)
                        demand_count = len(new & outstanding)
                if not new_count:
                    outcomes[candidate.candidate_id] = "redundant_skipped"
                    continue
                if requested is not None:
                    candidate.demand_coverage = demand_count / max(1, len(outstanding))
                    candidate.expansion_risk = (new_count - demand_count) / new_count
                    candidate.reliability = 1.0 - candidate.expansion_risk
                    candidate.new_allow_count = new_count
                if candidate.expansion_risk > max_expansion_risk:
                    outcomes[candidate.candidate_id] = "risk_filtered"
                    continue
                refreshed.append(candidate)
            pool = list(rerank(refreshed) if rerank and refreshed else refreshed)
            if not pool:
                break
        selected_semantics = None
        if rejection_memory is not None:
            # Keep deferred candidates in the full pool: an approval may change
            # their NewAllow before the next selection.  Reranking above sees
            # exactly the same full remaining pool as the ordinary reviewer.
            if not budget_aware:
                eligible = []
                for item in pool:
                    if item.expansion_risk > max_expansion_risk:
                        outcomes[item.candidate_id] = "risk_filtered"
                    else:
                        eligible.append(item)
                pool = eligible
            order = list(range(len(pool)))
            if priority_id is not None:
                priority_index = next((i for i, c in enumerate(pool)
                                       if c.candidate_id == priority_id), None)
                if priority_index is not None:
                    order.remove(priority_index)
                    order.insert(0, priority_index)
                priority_id = None
            selected_index = None
            for index in order:
                item = pool[index]
                lookup_started = perf_counter()
                cover = (semantic_cache.rule(item.rule, users, objects)
                         if semantic_cache is not None else rule_semantics(item.rule, users, objects))
                new = cover - current
                rejection_memory.note_semantic_lookup(perf_counter() - lookup_started)
                deferred, event = rejection_memory.inspect(new, requested or set(), current_batch,
                    item.candidate_id, reviewed + 1, revision)
                if event is not None:
                    memory_events.append(event)
                if deferred:
                    outcomes[item.candidate_id] = "rejection_deferred"
                    continue
                selected_index = index
                selected_semantics = cover
                break
            if selected_index is None:
                break
            candidate = pool.pop(selected_index)
        elif priority_id is not None:
            priority_index = next((i for i,c in enumerate(pool) if c.candidate_id == priority_id), None)
            candidate = pool.pop(priority_index) if priority_index is not None else pool.pop(0)
            priority_id = None
        else:
            candidate = pool.pop(0)
        if not budget_aware and candidate.expansion_risk > max_expansion_risk:
            outcomes[candidate.candidate_id] = "risk_filtered"
            continue
        reviewed += 1
        review_order.append(candidate.candidate_id)
        candidate_semantics = selected_semantics if selected_semantics is not None else (
            semantic_cache.rule(candidate.rule, users, objects)
            if semantic_cache is not None
            else rule_semantics(candidate.rule, users, objects)
        )
        new_allow = candidate_semantics - current
        if new_allow and new_allow.issubset(ground_truth):
            accepted_rule = PolicyRule(
                rule_id=f"accepted:{candidate.candidate_id}",
                subject_conditions=candidate.rule.subject_conditions,
                object_conditions=candidate.rule.object_conditions,
                actions=candidate.rule.actions,
                constraints=candidate.rule.constraints,
                source="accepted",
            )
            current_rules.append(accepted_rule)
            # Incrementally extend the semantic set instead of recomputing.
            current |= new_allow
            revision += 1
            approved.append(candidate)
            outcomes[candidate.candidate_id] = "approved"
        else:
            rejected.append(candidate)
            outcomes[candidate.candidate_id] = "over_granting" if new_allow else "redundant_rejected"
            if rejection_memory is not None and new_allow:
                event = rejection_memory.record_rejection(new_allow, requested or set(), current_batch,
                    candidate.candidate_id, reviewed, revision)
                if event is not None:
                    memory_events.append(event)
    return ReviewResult(reviewed, tuple(approved), tuple(rejected), outcomes, tuple(review_order),
                        tuple(memory_events))
