"""Read-only, target-aware evaluation; never consumed by the miner or ranker."""
from __future__ import annotations

from dataclasses import dataclass, field
from .models import Decision


def policy_cost(rules):
    """Decompose the actual PolicyRule.complexity without changing its weights."""
    rows = []
    for source in ("existing", "accepted", "other"):
        group = [r for r in rules if (
            r.source == source if source != "other" else r.source not in {"existing", "accepted"}
        )]
        subject = sum(max(1, len(v)) for r in group for _, v in r.subject_conditions)
        obj = sum(max(1, len(v)) for r in group for _, v in r.object_conditions)
        actions = sum(len(r.actions) for r in group)
        constraints = sum(len(r.constraints) for r in group)
        wsc = sum(r.complexity for r in group)
        assert subject + obj + actions + constraints == wsc
        rows.append(dict(source=source, rules=len(group), subject_cost=subject,
                         object_cost=obj, action_cost=actions, constraint_cost=constraints,
                         conjuncts=sum(len(r.subject_conditions) + len(r.object_conditions) for r in group),
                         wsc=wsc))
    return rows


@dataclass
class TargetEvidence:
    """Keep cumulative evidence distinct from the last batch's observations."""
    observed: set = field(default_factory=set)
    denied: set = field(default_factory=set)
    promoted: set = field(default_factory=set)
    first_seen: int | None = None
    last_seen: int | None = None
    valid_events: int = 0
    first_coverage_batch: dict = field(default_factory=dict)
    policy_version: int | None = None
    since_policy_change: set = field(default_factory=set)

    def update(self, batch, activation, target, records, promoted, current, policy_version=0):
        if policy_version != self.policy_version:
            self.policy_version = policy_version
            self.since_policy_change.clear()
        active = batch >= activation
        observed = [r for r in records if active and r.request.permission in target]
        denied = [r for r in observed if r.decision is Decision.DENY]
        # Promotion may emit old records: filter their original event batch.
        promoted = [r for r in promoted if active and r.request.batch_id >= activation
                    and r.request.permission in target]
        self.observed.update(r.request.permission for r in observed)
        self.since_policy_change.update(r.request.permission for r in observed)
        self.denied.update(r.request.permission for r in denied)
        self.promoted.update(r.request.permission for r in promoted)
        self.valid_events += len(observed)
        if observed:
            self.first_seen = batch if self.first_seen is None else self.first_seen
            self.last_seen = batch
        covered = len(target & current) if active else 0
        partial = covered / len(target)
        if active:
            for threshold in (0.5, 0.9, 1.0):
                if partial >= threshold:
                    self.first_coverage_batch.setdefault(threshold, batch)
        return dict(
            observed_target_records=len(observed), cumulative_valid_target_records=self.valid_events,
            cumulative_observed_unique=len(self.observed), cumulative_denied_unique=len(self.denied),
            cumulative_promoted_unique=len(self.promoted),
            cumulative_log_coverage=len(self.observed) / len(target),
            first_seen_batch=self.first_seen, last_seen_batch=self.last_seen,
            partial_recovery=partial if active else None,
            residual_permissions=len(target) - covered if active else None,
            target_subjects=len({p[0] for p in target}), target_objects=len({p[1] for p in target}),
            target_actions=len({p[2] for p in target}),
            observed_subjects=len({p[0] for p in self.observed}),
            observed_objects=len({p[1] for p in self.observed}),
            observed_actions=len({p[2] for p in self.observed}),
            latency_50=(self.first_coverage_batch[0.5] - activation if 0.5 in self.first_coverage_batch else None),
            latency_90=(self.first_coverage_batch[0.9] - activation if 0.9 in self.first_coverage_batch else None),
            latency_100=(self.first_coverage_batch[1.0] - activation if 1.0 in self.first_coverage_batch else None),
            never_observed_since_activation=active and not self.observed,
            no_observation_this_batch=active and not observed,
            evidence_policy_version=policy_version,
            observed_unique_since_policy_change=len(self.since_policy_change),
        )
