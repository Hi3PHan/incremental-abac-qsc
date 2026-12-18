"""Interpretable triage for denied authorization decisions."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Mapping
from math import sqrt

from .models import AuthorizationDecisionRecord, Decision
from .weighting import (
    WeightCalibrator,
    normalization_bounds,
    normalize_with_bounds,
    weighted_scores,
)


def _freeze(value) -> tuple | str:
    if isinstance(value, (set, frozenset, list, tuple)):
        return tuple(sorted(str(item) for item in value))
    return str(value)


PatternKey = tuple[str, str, tuple | str, str, tuple | str]


@dataclass(frozen=True)
class TriageConfig:
    mode: str = "proposed"  # proposed | no_triage | support_only
    min_support: int = 4
    min_batches: int = 2
    min_subjects: int = 2
    min_objects: int = 2
    score_threshold: float = 0.75
    weighting_mode: str = "legacy"  # legacy | entropy | hybrid
    entropy_lambda: float = 0.5
    entropy_score_threshold: float = 0.5
    warmup_batches: int = 3
    weighted_score_threshold: float = 0.5
    weight_lambda: float = 0.5
    recalibration_interval: int = 0
    ahp_consistency_threshold: float = 0.1
    ahp_on_inconsistent: str = "raise"
    ahp_pairwise_matrix: tuple[tuple[float, ...], ...] = (
        (1.0, 4.0 / 3.0, 4.0 / 3.0),
        (3.0 / 4.0, 1.0, 1.0),
        (3.0 / 4.0, 1.0, 1.0),
    )
    excluded_subject_attributes: frozenset[str] = frozenset({"uid", "id"})
    excluded_object_attributes: frozenset[str] = frozenset({"rid", "id"})
    # Memory management: evict demand groups that have not received a new
    # request for more than this many batches (0 = never evict).
    group_max_age_batches: int = 20
    # Cap on the number of emitted request IDs kept in memory.
    # When exceeded the oldest half is discarded (approximate LRU).
    max_emitted_ids: int = 200_000


@dataclass
class DemandGroup:
    key: PatternKey
    records: dict[str, AuthorizationDecisionRecord] = field(default_factory=dict)
    subjects: set[str] = field(default_factory=set)
    objects: set[str] = field(default_factory=set)
    batches: set[int] = field(default_factory=set)

    def add(self, record: AuthorizationDecisionRecord) -> None:
        request = record.request
        self.records[request.request_id] = record
        self.subjects.add(request.subject_id)
        self.objects.add(request.object_id)
        self.batches.add(request.batch_id)

    @property
    def support(self) -> int:
        return len(self.records)

    def score(self, config: TriageConfig) -> float:
        support = min(1.0, self.support / max(1, config.min_support))
        stability = min(1.0, len(self.batches) / max(1, config.min_batches))
        subject_diversity = min(1.0, len(self.subjects) / max(1, config.min_subjects))
        object_diversity = min(1.0, len(self.objects) / max(1, config.min_objects))
        diversity = min(subject_diversity, object_diversity)
        return 0.40 * support + 0.30 * stability + 0.30 * diversity

    def qualifies(self, config: TriageConfig) -> bool:
        if config.mode == "support_only":
            return self.support >= config.min_support
        return (
            self.support >= config.min_support
            and len(self.batches) >= config.min_batches
            and len(self.subjects) >= config.min_subjects
            and len(self.objects) >= config.min_objects
            and self.score(config) >= config.score_threshold
        )


@dataclass(frozen=True)
class TriageResult:
    promoted: tuple[AuthorizationDecisionRecord, ...]
    pending_count: int
    qualified_groups: int


class DeniedDecisionTriage:
    def __init__(self, config: TriageConfig | None = None) -> None:
        self.config = config or TriageConfig()
        self.groups: dict[PatternKey, DemandGroup] = {}
        self.emitted_request_ids: set[str] = set()
        self.frozen_weights: list[float] | None = None
        self.frozen_bounds: list[tuple[float, float]] | None = None
        self.weight_history: list[dict] = []
        # Per-group scores from the most recent batch. The pipeline consumes
        # this read-only state when tracing why held-out demand did or did not
        # pass triage; it does not affect promotion decisions.
        self.last_group_diagnostics: dict[PatternKey, dict] = {}
        self.calibrator = (
            WeightCalibrator(
                mode=self.config.weighting_mode,
                pairwise_matrix=self.config.ahp_pairwise_matrix,
                lam=self.config.weight_lambda,
                criterion_types=("benefit", "benefit", "benefit"),
                warmup_batches=self.config.warmup_batches,
                recalibration_interval=self.config.recalibration_interval,
                consistency_threshold=self.config.ahp_consistency_threshold,
                on_inconsistent=self.config.ahp_on_inconsistent,
            )
            if self.config.weighting_mode
            in {"ewm", "ahp", "ewm_ahp", "critic_ahp"}
            else None
        )

    def process(
        self,
        records: Iterable[AuthorizationDecisionRecord],
        *,
        admission_decisions: Mapping[str, Decision] | None = None,
    ) -> TriageResult:
        if admission_decisions is None:
            denied = [record for record in records if record.decision is Decision.DENY]
        else:
            records = list(records)
            if any(record.request.request_id not in admission_decisions for record in records):
                raise ValueError("Missing separate mining-admission decision")
            if any(not isinstance(value, Decision) for value in admission_decisions.values()):
                raise ValueError("Mining admission decisions must be Decision values")
            unique = {}
            for record in records:
                identity = record.request.request_id
                if identity in unique and unique[identity].request != record.request:
                    raise ValueError("Conflicting mining observations share a request ID")
                unique.setdefault(identity, record)
            records = list(unique.values())
            denied = [record for record in records
                      if admission_decisions[record.request.request_id] is Decision.DENY]
        valid = [record for record in denied if self._data_is_valid(record)]

        if self.config.mode == "no_triage":
            self.last_group_diagnostics = {}
            promoted = tuple(
                record for record in valid
                if record.request.request_id not in self.emitted_request_ids
            )
            self.emitted_request_ids.update(record.request.request_id for record in promoted)
            return TriageResult(promoted, pending_count=0, qualified_groups=0)

        for record in valid:
            for key in self._pattern_keys(record):
                self.groups.setdefault(key, DemandGroup(key)).add(record)

        groups = list(self.groups.values())
        qualified = self._qualified_groups(groups)
        promoted_by_id: dict[str, AuthorizationDecisionRecord] = {}
        for group in qualified:
            for request_id, record in group.records.items():
                if request_id not in self.emitted_request_ids:
                    promoted_by_id[request_id] = record

        promoted = tuple(sorted(
            promoted_by_id.values(), key=lambda item: item.request.timestamp
        ))
        self.emitted_request_ids.update(promoted_by_id)
        pending_ids = {
            request_id
            for group in self.groups.values()
            for request_id in group.records
            if request_id not in self.emitted_request_ids
        }
        result = TriageResult(promoted, len(pending_ids), len(qualified))

        # Evict stale state to prevent unbounded memory growth.
        current_batch = max(
            (max(group.batches) for group in self.groups.values() if group.batches),
            default=0,
        )
        self.evict(current_batch)
        return result

    def _qualified_groups(self, groups: list[DemandGroup]) -> list[DemandGroup]:
        if self.config.weighting_mode == "legacy":
            scores = [group.score(self.config) for group in groups]
            return self._record_group_diagnostics(
                groups, scores, self.config.score_threshold
            )
        if self.calibrator is not None:
            return self._calibrated_groups(groups)
        if self.config.weighting_mode not in {"entropy", "hybrid"}:
            raise ValueError(f"unknown triage weighting mode: {self.config.weighting_mode}")
        if not groups:
            return []

        raw = [
            [float(group.support), float(len(group.batches)),
             sqrt(len(group.subjects) * len(group.objects))]
            for group in groups
        ]
        lam = 1.0 if self.config.weighting_mode == "entropy" else self.config.entropy_lambda
        dynamic_scores, dynamic_weights, entropies, objective = weighted_scores(
            raw, (0.4, 0.3, 0.3), lam
        )
        current_batch = max((max(group.batches) for group in groups if group.batches), default=0)
        if self.frozen_weights is None and current_batch + 1 >= self.config.warmup_batches:
            self.frozen_weights = list(dynamic_weights)
            self.frozen_bounds = normalization_bounds(raw)

        weights = self.frozen_weights or dynamic_weights
        if self.frozen_weights is None:
            scores = dynamic_scores
        else:
            scores = [
                sum(weight * value for weight, value in zip(weights, row))
                for row in normalize_with_bounds(raw, self.frozen_bounds or [])
            ]
        self.weight_history.append({
            "batch_id": current_batch,
            "mode": self.config.weighting_mode,
            "weights": dict(zip(("support", "stability", "diversity"), weights)),
            "entropy": dict(zip(("support", "stability", "diversity"), entropies)),
            "objective_weights": dict(zip(("support", "stability", "diversity"), objective)),
            "frozen": self.frozen_weights is not None,
            "normalization_bounds": self.frozen_bounds,
        })
        return self._record_group_diagnostics(
            groups, scores, self.config.entropy_score_threshold
        )

    def _calibrated_groups(
        self, groups: list[DemandGroup]
    ) -> list[DemandGroup]:
        if not groups or self.calibrator is None:
            return []
        names = ("support", "stability", "diversity")
        raw = [
            [
                float(group.support),
                float(len(group.batches)),
                sqrt(len(group.subjects) * len(group.objects)),
            ]
            for group in groups
        ]
        current_batch = max(
            (max(group.batches) for group in groups if group.batches),
            default=0,
        )
        scores, weights, details = self.calibrator.score(raw, current_batch)
        compact_details = {
            key: value
            for key, value in details.items()
            if key not in {"normalized_values", "contributions"}
        }
        self.weight_history.append({
            **compact_details,
            "weights": dict(zip(names, weights.tolist())),
            "objective_weights": dict(
                zip(names, details["objective_weights"])
            ),
            "ahp_weights": dict(zip(names, details["ahp_weights"])),
        })
        return self._record_group_diagnostics(
            groups, scores, self.config.weighted_score_threshold
        )

    def _record_group_diagnostics(
        self,
        groups: list[DemandGroup],
        scores,
        threshold: float,
    ) -> list[DemandGroup]:
        """Persist exact score/threshold decisions for non-invasive tracing."""

        qualified: list[DemandGroup] = []
        diagnostics: dict[PatternKey, dict] = {}
        for group, raw_score in zip(groups, scores):
            score = float(raw_score)
            support_pass = group.support >= self.config.min_support
            batches_pass = len(group.batches) >= self.config.min_batches
            subjects_pass = len(group.subjects) >= self.config.min_subjects
            objects_pass = len(group.objects) >= self.config.min_objects
            score_pass = score >= threshold
            passes = (
                support_pass
                and batches_pass
                and subjects_pass
                and objects_pass
                and score_pass
            )
            diagnostics[group.key] = {
                "score": score,
                "threshold": float(threshold),
                "support": group.support,
                "batches": len(group.batches),
                "subjects": len(group.subjects),
                "objects": len(group.objects),
                "support_pass": support_pass,
                "batches_pass": batches_pass,
                "subjects_pass": subjects_pass,
                "objects_pass": objects_pass,
                "score_pass": score_pass,
                "qualified": passes,
            }
            if passes:
                qualified.append(group)
        self.last_group_diagnostics = diagnostics
        return qualified

    def evict(self, current_batch_id: int) -> None:
        """Remove demand groups that have not been updated recently and trim
        the emitted-IDs buffer when it exceeds *max_emitted_ids*."""
        max_age = self.config.group_max_age_batches
        if max_age > 0:
            stale_keys = [
                key
                for key, group in self.groups.items()
                if group.batches
                and current_batch_id - max(group.batches) > max_age
            ]
            for key in stale_keys:
                del self.groups[key]

        cap = self.config.max_emitted_ids
        if cap > 0 and len(self.emitted_request_ids) > cap:
            # Discard roughly half the buffer; order is arbitrary but stable.
            overflow = list(self.emitted_request_ids)
            self.emitted_request_ids = set(overflow[len(overflow) // 2:])

    def _pattern_keys(self, record: AuthorizationDecisionRecord) -> list[PatternKey]:
        request = record.request
        subject_items = self._usable_attributes(
            request.subject_attributes,
            self.config.excluded_subject_attributes,
        )
        object_items = self._usable_attributes(
            request.object_attributes,
            self.config.excluded_object_attributes,
        )
        return [
            (request.action, subject_name, subject_value, object_name, object_value)
            for subject_name, subject_value in subject_items
            for object_name, object_value in object_items
        ]

    @staticmethod
    def _usable_attributes(
        attributes: Mapping,
        excluded: frozenset[str],
    ) -> list[tuple[str, tuple | str]]:
        return sorted(
            (str(name), _freeze(value))
            for name, value in attributes.items()
            if str(name).lower() not in excluded and value is not None
        )

    @staticmethod
    def _data_is_valid(record: AuthorizationDecisionRecord) -> bool:
        request = record.request
        return bool(
            request.subject_id
            and request.object_id
            and request.action
            and request.subject_attributes
            and request.object_attributes
        )
