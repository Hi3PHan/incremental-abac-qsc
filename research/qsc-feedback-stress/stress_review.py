"""Ground-truth oracle used to simulate administrator review in experiments."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence
from src.incremental.review import ReviewResult as NativeReviewResult

from src.incremental.models import Candidate
from src.incremental.policy import PolicyRule, SemanticCache, policy_semantics, rule_semantics


@dataclass(frozen=True)
class ReviewResult:
    reviewed: int
    approved: tuple[Candidate, ...]
    rejected: tuple[Candidate, ...]
    outcomes: dict[str, str] = field(default_factory=dict)
    review_order: tuple[str, ...] = ()
    nominal_order: tuple[str, ...] = ()
    rejection_proofs: dict[str, dict] = field(default_factory=dict)


def stress_review(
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
    oracle_cache: SemanticCache | None = None,
    select_candidate=None,
    selector_uses_public_counts: bool = False,
    compress_rejections: bool = False,
    feedback_context=None,
) -> ReviewResult:
    if compress_rejections and not budget_aware:
        raise ValueError('compression requires dynamic budget-aware review')
    from src.incremental.rejection_memory import RejectionMemory
    memory = RejectionMemory() if compress_rejections else None
    pending_certificates = []
    nominal_order = []
    rejection_proofs = {}
    truth_cache = oracle_cache or semantic_cache
    ground_truth = (
        truth_cache.policy(ground_truth_rules, users, objects)
        if truth_cache is not None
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
    while pool and (len(nominal_order) if compress_rejections else reviewed) < top_k:
        nominal_position = len(nominal_order) + 1 if compress_rejections else reviewed + 1
        for due, identity, scope, actual_position in list(pending_certificates):
            if due <= nominal_position:
                memory.rejected(identity, scope, actual_position)
                pending_certificates.remove((due, identity, scope, actual_position))
        if budget_aware:
            refreshed = []
            public_counts = {}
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
                public_counts[candidate.candidate_id] = (new_count, demand_count)
            pool = list(rerank(refreshed) if rerank and refreshed else refreshed)
            if not pool:
                break
        if select_candidate is not None:
            identity = (select_candidate(pool, len(nominal_order) if compress_rejections else reviewed, public_counts) if selector_uses_public_counts
                        else select_candidate(pool, len(nominal_order) if compress_rejections else reviewed))
            selected_index = next((i for i,c in enumerate(pool) if c.candidate_id == identity), None)
            if selected_index is None:
                raise ValueError('review selector returned an ineligible candidate')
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
        if memory is not None:
            nominal_order.append(candidate.candidate_id)
            cover = (semantic_cache.rule(candidate.rule, users, objects)
                     if semantic_cache else rule_semantics(candidate.rule, users, objects))
            witness = memory.witness(cover, current)
            if witness is not None:
                feedback_context.inferred(candidate, cover-current, witness, nominal_position, reviewed, ground_truth)
                outcomes[candidate.candidate_id] = "rejection_implied"
                rejection_proofs[candidate.candidate_id] = dict(witness, nominal_position=len(nominal_order), after_feedback=reviewed)
                continue
        reviewed += 1
        review_order.append(candidate.candidate_id)
        candidate_semantics = (
            semantic_cache.rule(candidate.rule, users, objects)
            if semantic_cache is not None
            else rule_semantics(candidate.rule, users, objects)
        )
        new_allow = candidate_semantics - current
        valid = bool(new_allow and new_allow.issubset(ground_truth))
        approve = feedback_context.answer(candidate, new_allow, valid, nominal_position, reviewed, ground_truth)
        if approve:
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
            if memory is not None and new_allow:
                due = nominal_position + (2 if feedback_context.scenario == 'negative_feedback_lag2' else 0)
                if due <= nominal_position:
                    memory.rejected(candidate.candidate_id, new_allow, reviewed)
                else:
                    pending_certificates.append((due, candidate.candidate_id, frozenset(new_allow), reviewed))
    return NativeReviewResult(reviewed, tuple(approved), tuple(rejected), outcomes, tuple(review_order), tuple(nominal_order), rejection_proofs)
