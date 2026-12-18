"""Shared data models for the incremental ABAC workflow."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping, TYPE_CHECKING

if TYPE_CHECKING:
    from .policy import PolicyRule


class Decision(str, Enum):
    PERMIT = "Permit"
    DENY = "Deny"


class GroundTruthLabel(str, Enum):
    VALID_PERMIT = "valid_permit"
    OVER_PERMIT = "over_permit"
    UNMET_DEMAND = "unmet_demand"
    CORRECT_DENY = "correct_deny"


@dataclass(frozen=True)
class AuthorizationRequest:
    request_id: str
    batch_id: int
    timestamp: int
    subject_id: str
    object_id: str
    action: str
    subject_attributes: Mapping[str, Any] = field(default_factory=dict)
    object_attributes: Mapping[str, Any] = field(default_factory=dict)
    context: Mapping[str, Any] = field(default_factory=dict)

    @property
    def permission(self) -> tuple[str, str, str]:
        return self.subject_id, self.object_id, self.action


@dataclass(frozen=True)
class AuthorizationDecisionRecord:
    request: AuthorizationRequest
    decision: Decision
    policy_version: int
    matched_rule_ids: tuple[str, ...] = ()
    ground_truth_label: GroundTruthLabel | None = None


@dataclass
class Candidate:
    candidate_id: str
    rule: "PolicyRule"
    source_users: frozenset[str]
    source_objects: frozenset[str]
    kind: str = "ADD"
    source: str = "static"
    support: int = 0
    request_count: int = 0
    batches_seen: int = 0
    demand_coverage: float = 0.0
    stability: float = 0.0
    diversity: float = 0.0
    expansion_risk: float = 1.0
    complexity: float = 0.0
    reliability: float = 0.0
    wsc: float = 0.0
    benefit: float = 0.0
    score: float = 0.0
    new_allow_count: int = 0
    active: bool = True
    witness_counts: dict[str, int] = field(default_factory=dict)
    scoring_weights: dict[str, float] = field(default_factory=dict)
    scoring_values: dict[str, float] = field(default_factory=dict)
    scoring_contributions: dict[str, float] = field(default_factory=dict)

    @property
    def key(self) -> tuple:
        return self.rule.canonical_key
