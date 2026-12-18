"""Ground-truth oracle used to simulate administrator review in experiments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

from .models import Candidate
from .policy import PolicyRule, SemanticCache, policy_semantics, rule_semantics


@dataclass(frozen=True)
class ReviewResult:
    reviewed: int
    approved: tuple[Candidate, ...]
    rejected: tuple[Candidate, ...]
    # At most one confirmed invalid permission per unsafe reviewed candidate.
    # Redundant candidates produce no counterexample.
    counterexamples: tuple[tuple[str, tuple[str, str, str]], ...] = ()
    skipped: tuple[tuple[str, str], ...] = ()


def oracle_review(
    candidates: Sequence[Candidate],
    current_rules: list[PolicyRule],
    ground_truth_rules: Sequence[PolicyRule],
    users: Mapping[str, Mapping],
    objects: Mapping[str, Mapping],
    top_k: int,
    semantic_cache: SemanticCache | None = None,
    return_counterexamples: bool = False,
    reuse_within_batch: bool = False,
    *,
    refill_skips: bool = False,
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
    counterexamples = []
    skipped = []
    known_invalid = set()

    shortlist = candidates if refill_skips else candidates[:top_k]
    for candidate in shortlist:
        if reviewed >= top_k:
            break
        candidate_semantics = (
            semantic_cache.rule(candidate.rule, users, objects)
            if semantic_cache is not None
            else rule_semantics(candidate.rule, users, objects)
        )
        new_allow = candidate_semantics - current
        # Legacy mode counts shortlist positions. Opt-in mode counts actual calls.
        if reuse_within_batch and not new_allow:
            skipped.append((candidate.candidate_id, "redundant"))
            continue
        if reuse_within_batch and new_allow & known_invalid:
            skipped.append((candidate.candidate_id, "known_counterexample"))
            continue
        reviewed += 1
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
            approved.append(candidate)
        else:
            rejected.append(candidate)
            if return_counterexamples:
                invalid = new_allow - ground_truth
                if invalid:
                    witness = min(invalid)
                    counterexamples.append((candidate.candidate_id, witness))
                    known_invalid.add(witness)
    return ReviewResult(reviewed, tuple(approved), tuple(rejected), tuple(counterexamples), tuple(skipped))
