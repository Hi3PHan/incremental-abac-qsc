"""Metrics and lightweight permitted-rule usage auditing."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Iterable, Mapping, Sequence

from .models import AuthorizationDecisionRecord, GroundTruthLabel
from .policy import PolicyRule, SemanticCache, policy_semantics, rule_semantics

if TYPE_CHECKING:
    from .evolution import EvolutionScenario


RQ1_BATCH_FIELDS = (
    "batch_id",
    "active_heldout_count",
    "recovered_heldout_count",
    "recovered_this_batch",
    "censored_heldout_count",
    "heldout_recovery_rate",
    "triage_promoted",
    "triage_true_positive",
    "triage_precision",
    "reviewed",
    "review_true_positive",
    "review_precision",
    "recovery_latency_batches",
)


@dataclass(frozen=True)
class RecoverySnapshot:
    """Per-batch state for semantic recovery of activated held-out rules."""

    active_heldout_count: int
    recovered_heldout_count: int
    recovered_this_batch: int
    censored_heldout_count: int
    heldout_recovery_rate: float | None
    recovery_latency_batches: float | None
    target_coverage_macro: float | None = None
    target_coverage_micro: float | None = None
    target_residual_permissions: int = 0


class HeldoutRecoveryTracker:
    """Track first full recovery of each held-out rule's semantic delta."""

    def __init__(self, targets: Sequence[tuple[int, frozenset[tuple[str, str, str]]]]) -> None:
        self.targets = tuple(targets)
        self.first_recovery_batch: dict[int, int] = {}
        self.first_coverage_batch: dict[tuple[int, float], int] = {}

    @classmethod
    def from_scenario(
        cls,
        scenario: "EvolutionScenario",
        semantic_cache: SemanticCache | None = None,
    ) -> "HeldoutRecoveryTracker":
        targets: list[tuple[int, frozenset[tuple[str, str, str]]]] = []
        for change in scenario.changes:
            if change.added_rule is None:
                continue
            before = scenario.ground_truth_rules(change.batch_id - 1)
            if semantic_cache is None:
                before_semantics = policy_semantics(
                    before, scenario.users, scenario.objects
                )
                added_semantics = rule_semantics(
                    change.added_rule, scenario.users, scenario.objects
                )
            else:
                before_semantics = semantic_cache.policy(
                    before, scenario.users, scenario.objects
                )
                added_semantics = semantic_cache.rule(
                    change.added_rule, scenario.users, scenario.objects
                )
            delta = added_semantics - before_semantics
            # A redundant rule has no observable authorization delta and cannot
            # be evaluated through an event-stream recovery experiment.
            if delta:
                targets.append((change.batch_id, frozenset(delta)))
        return cls(targets)

    def snapshot(
        self,
        batch_id: int,
        current_rules: Sequence[PolicyRule],
        users: Mapping[str, Mapping],
        objects: Mapping[str, Mapping],
    ) -> RecoverySnapshot:
        current = policy_semantics(current_rules, users, objects)
        return self.snapshot_semantics(batch_id, current)

    def snapshot_semantics(
        self,
        batch_id: int,
        current: set[tuple[str, str, str]],
    ) -> RecoverySnapshot:
        """Update recovery state using semantics already materialized upstream."""

        active = [
            (target_id, injection_batch, semantics)
            for target_id, (injection_batch, semantics) in enumerate(self.targets)
            if injection_batch <= batch_id
        ]
        recovered_this_batch = 0
        for target_id, _injection_batch, semantics in active:
            coverage = len(semantics & current) / len(semantics)
            for threshold in (0.5, 0.9, 1.0):
                if coverage >= threshold:
                    self.first_coverage_batch.setdefault((target_id, threshold), batch_id)
            if target_id not in self.first_recovery_batch and semantics.issubset(current):
                self.first_recovery_batch[target_id] = batch_id
                recovered_this_batch += 1

        recovered = [
            (target_id, injection_batch)
            for target_id, injection_batch, _semantics in active
            if target_id in self.first_recovery_batch
        ]
        latencies = [
            self.first_recovery_batch[target_id] - injection_batch
            for target_id, injection_batch in recovered
        ]
        active_count = len(active)
        recovered_count = len(recovered)
        target_union = set().union(*(s for _, _, s in active))
        return RecoverySnapshot(
            active_heldout_count=active_count,
            recovered_heldout_count=recovered_count,
            recovered_this_batch=recovered_this_batch,
            censored_heldout_count=active_count - recovered_count,
            heldout_recovery_rate=(
                recovered_count / active_count if active_count else None
            ),
            recovery_latency_batches=(
                sum(latencies) / len(latencies) if latencies else None
            ),
            target_coverage_macro=(sum(len(s & current) / len(s) for _, _, s in active) / active_count
                                   if active_count else None),
            target_coverage_micro=(len(target_union & current) / len(target_union) if target_union else None),
            target_residual_permissions=len(target_union - current),
        )


@dataclass
class BatchMetrics:
    batch_id: int
    records: int
    permits: int
    denies: int
    unmet_denies: int
    correct_denies: int
    promoted: int
    promoted_precision: float
    pending: int
    demand_edges: int
    local_bicliques: int
    global_bicliques: int
    biclique_recall: float
    candidate_count: int
    candidate_recall: float
    reviewed: int
    approved: int
    local_seconds: float
    global_seconds: float
    local_peak_bytes: int
    global_peak_bytes: int
    policy_precision: float
    policy_recall: float
    policy_f1: float
    policy_rules: int
    active_heldout_count: int
    recovered_heldout_count: int
    recovered_this_batch: int
    censored_heldout_count: int
    heldout_recovery_rate: float | None
    triage_true_positive: int
    triage_precision: float
    review_true_positive: int
    review_precision: float
    recovery_latency_batches: float | None
    local_bicliques_cumulative: int
    preparation_seconds: float = 0.0
    triage_seconds: float = 0.0
    scoring_seconds: float = 0.0
    review_seconds: float = 0.0
    compaction_seconds: float = 0.0
    evaluation_seconds: float = 0.0
    diagnostic_seconds: float = 0.0
    processing_seconds: float = 0.0
    enumeration_truncated: bool = False
    graph_edges_pruned: int = 0
    deletion_rebuilds: int = 0
    deletion_rebuild_seconds: float = 0.0
    target_coverage_macro: float | None = None
    target_coverage_micro: float | None = None
    target_residual_permissions: int = 0
    mining_seconds: float = 0.0
    policy_wsc: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


def rq1_batch_rows(
    batches: Sequence[BatchMetrics],
    **metadata,
) -> list[dict]:
    """Return a stable, flat RQ1 CSV schema while preserving run metadata."""

    rows: list[dict] = []
    for batch in batches:
        raw = batch.to_dict()
        raw["triage_promoted"] = raw["promoted"]
        row = dict(metadata)
        row.update({field: raw[field] for field in RQ1_BATCH_FIELDS})
        rows.append(row)
    return rows


def semantic_quality(
    current_rules: Sequence[PolicyRule],
    ground_truth_rules: Sequence[PolicyRule],
    users: Mapping[str, Mapping],
    objects: Mapping[str, Mapping],
) -> tuple[float, float, float]:
    current = policy_semantics(current_rules, users, objects)
    truth = policy_semantics(ground_truth_rules, users, objects)
    return semantic_set_quality(current, truth)


def semantic_set_quality(
    current: set[tuple[str, str, str]],
    truth: set[tuple[str, str, str]],
) -> tuple[float, float, float]:
    """Quality metrics for precomputed semantic sets."""

    overlap = len(current & truth)
    precision = overlap / len(current) if current else (1.0 if not truth else 0.0)
    recall = overlap / len(truth) if truth else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def label_precision(records: Iterable[AuthorizationDecisionRecord]) -> float:
    records = list(records)
    if not records:
        return 0.0
    correct = sum(
        record.ground_truth_label is GroundTruthLabel.UNMET_DEMAND
        for record in records
    )
    return correct / len(records)


class UsageAudit:
    def __init__(self) -> None:
        self.support: dict[str, int] = defaultdict(int)
        self.observed: dict[str, set[tuple[str, str, str]]] = defaultdict(set)

    def update(self, permitted: Iterable[AuthorizationDecisionRecord]) -> None:
        for record in permitted:
            for rule_id in record.matched_rule_ids:
                self.support[rule_id] += 1
                self.observed[rule_id].add(record.request.permission)

    def exposure(
        self,
        rules: Sequence[PolicyRule],
        users: Mapping[str, Mapping],
        objects: Mapping[str, Mapping],
        semantic_cache: SemanticCache | None = None,
    ) -> dict[str, float]:
        result: dict[str, float] = {}
        for rule in rules:
            cover = (semantic_cache.rule(rule,users,objects) if semantic_cache is not None
                     else rule_semantics(rule, users, objects))
            result[rule.rule_id] = (
                len(cover - self.observed.get(rule.rule_id, set())) / len(cover)
                if cover else 0.0
            )
        return result
