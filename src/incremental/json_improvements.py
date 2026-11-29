"""Optional JSON discovery profile; uses public schema and observed decisions.

No target ids, hidden Permit rules, or oracle labels enter these decisions.
The reference evaluator and the raw request tape remain unchanged.
"""
from collections import deque
from dataclasses import replace

from .candidates import CandidateConfig
from .extracted_json import ExtractionInputError
from .pipeline import PipelineConfig
from .relational import RelationalConfig
from .triage import DeniedDecisionTriage, TriageConfig
from .json_balanced import VARIANTS


PROFILES = ('baseline', 'evidence-v2', *VARIANTS)
SUBJECT_FIELDS = frozenset({'role', 'department'})
OBJECT_FIELDS = frozenset({'type'})
NOVEL_REVIEW_SLOTS = 1


def schema_exclusions(users, objects):
    subjects = {name for attrs in users.values() for name in attrs}
    resources = {name for attrs in objects.values() for name in attrs}
    if not subjects & SUBJECT_FIELDS or not resources & OBJECT_FIELDS:
        raise ExtractionInputError('evidence-v2 requires subject role/department and object type')
    return frozenset(subjects - SUBJECT_FIELDS), frozenset(resources - OBJECT_FIELDS)


def pipeline_for_profile(profile, users, objects):
    if profile not in PROFILES:
        raise ExtractionInputError(f'unknown JSON mining profile: {profile}')
    baseline = PipelineConfig(candidate=CandidateConfig(scoring_mode='ewm_ahp'),
                              semantic_subsumption=True, reuse_within_batch=True)
    if profile == 'baseline':
        return baseline
    excluded_subject, excluded_object = schema_exclusions(users, objects)
    # The existing pattern engine also discovers short static conjunctions.
    # Both sides must occur; graph-derived candidates keep their full language.
    patterns = RelationalConfig(
        enabled=True, include_static_patterns=True, static_require_both_sides=True,
        mode='exact', max_constraints=1, max_static_conditions=2,
        allowed_relations=(), min_permission_support=4, min_batches=2,
        min_subjects=2, min_objects=2,
        excluded_static_subject_attributes=excluded_subject,
        excluded_static_object_attributes=excluded_object,
    )
    options = VARIANTS.get(profile)
    candidate = (replace(baseline.candidate,
                         excluded_subject_attributes=baseline.candidate.excluded_subject_attributes | {'reference_uid'})
                 if options and options.grammar else baseline.candidate)
    return replace(baseline, candidate=candidate, counterexample_feedback=True, relational=patterns,
                   review_refill_skips=bool(options and options.refill))


class StructuredEvidenceGate:
    """Retain qualified historical requests with their original ids/timestamps."""
    def __init__(self, users, objects, forbidden):
        excluded_subject, excluded_object = schema_exclusions(users, objects)
        self.triage = DeniedDecisionTriage(TriageConfig(
            excluded_subject_attributes=excluded_subject,
            excluded_object_attributes=excluded_object,
        ))
        self.forbidden = frozenset(forbidden)
        self.trace = []

    def process(self, records, batch_id):
        kept = [r for r in records if r.request.permission not in self.forbidden]
        result = self.triage.process(kept)
        self.trace.append(dict(batch_id=batch_id, observed_denials=len(records),
                               explicitly_denied=len(records)-len(kept),
                               qualified_records=len(result.promoted),
                               pending_records=result.pending_count))
        return list(result.promoted)


def diverse_review_order(candidates, top_k, novel_slots=NOVEL_REVIEW_SLOTS):
    """Reserve a small share for short hypotheses, retaining every candidate.

    Ranking within each stream is unchanged. Empty streams release their slots.
    This never increases the existing per-batch Top-K review budget.
    """
    if top_k < 1 or not 0 <= novel_slots <= top_k:
        raise ValueError('invalid review quota')
    if novel_slots in (0, top_k):
        return list(candidates)
    graph = deque(c for c in candidates if c.source != 'static_pattern')
    novel = deque(c for c in candidates if c.source == 'static_pattern')
    result = []
    while graph and novel:
        for _ in range(min(top_k-novel_slots, len(graph))):
            result.append(graph.popleft())
        for _ in range(min(novel_slots, len(novel))):
            result.append(novel.popleft())
    result.extend(graph)
    result.extend(novel)
    return result
