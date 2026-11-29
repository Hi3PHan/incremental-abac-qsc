"""Opt-in JSON follow-up ablations; the published v2/v3 implementation is unchanged.

Only public attributes, observed requests and confirmed reviewer feedback are
used here. Hidden reference policies and target annotations belong to the runner.
"""
from dataclasses import dataclass, replace

from src.incremental.json_balanced import BalancedDiscovery, BalancedOptions
from src.incremental.json_improvements import pipeline_for_profile
from src.incremental.json_mining import JsonIncrementalExperiment


@dataclass(frozen=True)
class FollowupOptions:
    grammar: str = "both"
    ttl: int = 2
    residual_evidence: bool = False


PROFILES = {
    "evidence-v4-refinement": FollowupOptions(grammar="refinement"),
    "evidence-v4-relational": FollowupOptions(grammar="relational"),
    "evidence-v4-ttl4": FollowupOptions(ttl=4),
    "evidence-v4-ttl8": FollowupOptions(ttl=8),
    "evidence-v4-residual": FollowupOptions(residual_evidence=True),
    # Combinations are declared before viewing the single-factor results.
    "evidence-v4-refinement-ttl4": FollowupOptions(grammar="refinement", ttl=4),
    "evidence-v4-residual-ttl4": FollowupOptions(ttl=4, residual_evidence=True),
}


class _NoRelations:
    policy_version = 0

    def apply_policy_transaction(self, rules, version):
        self.policy_version = version

    def update_batch(self, records, **kwargs):
        return []


class FollowupDiscovery(BalancedDiscovery):
    def __init__(self, options, users, objects):
        super().__init__(BalancedOptions(grammar=True), users, objects)
        self.followup = options
        if options.grammar == "refinement":
            self.relational = _NoRelations()

    def extra(self, parents, *args, **kwargs):
        if self.followup.grammar == "relational":
            parents = []
        return super().extra(parents, *args, **kwargs)

    def residual_features(self, candidate, records, current, batch):
        """Refresh ranking features only; leave admission thresholds unchanged."""
        new = self.semantics.cover(candidate.rule) - current
        records = {r.request.request_id: r for r in records}
        outstanding = {r.request.permission for r in records.values()} - current
        matched = [r for r in records.values() if r.request.permission in new]
        permissions = {r.request.permission for r in matched}
        batches = {r.request.batch_id for r in matched}
        subjects = frozenset(q[0] for q in permissions)
        objects = frozenset(q[1] for q in permissions)
        reliability = len(permissions) / max(1, len(new))
        return replace(candidate, support=len(permissions), request_count=len(matched),
            batches_seen=len(batches), source_users=subjects, source_objects=objects,
            demand_coverage=len(permissions) / max(1, len(outstanding)),
            stability=len(batches) / max(1, batch - min(batches) + 1) if batches else 0.,
            diversity=min(1., (len(subjects) * len(objects)) ** .5 / 5),
            reliability=reliability, expansion_risk=1-reliability,
            new_allow_count=len(new))


def followup_config(profile, users, objects):
    if profile not in PROFILES:
        return pipeline_for_profile(profile, users, objects)
    options = PROFILES[profile]
    return replace(pipeline_for_profile("evidence-v3-g", users, objects),
                   feedback_ttl_batches=options.ttl)


class FollowupExperiment(JsonIncrementalExperiment):
    def __init__(self, scenario, config, *, profile="baseline", trace_details=True):
        self.followup = PROFILES.get(profile)
        super().__init__(scenario, config,
            profile="evidence-v3-g" if self.followup else profile,
            trace_details=trace_details)
        if self.followup:
            self.profile = profile
            self.balanced = FollowupDiscovery(self.followup, self.scenario.users, self.scenario.objects)
            self.balanced.relational.apply_policy_transaction(self.current_rules, self.policy_version)

    def _prepare_candidates(self, candidates, current, batch_id):
        prepared = super()._prepare_candidates(candidates, current, batch_id)
        if self.followup and self.followup.residual_evidence:
            records = self._active_demand_records()
            prepared = [self.balanced.residual_features(c, records, current, batch_id)
                        for c in prepared]
            self._audit_candidates("residual_features", prepared, batch_id)
        return prepared

    def public_semantics_changed(self):
        """Caller may announce a public context/rule epoch change; never infer it.

        No hidden activation schedule or oracle-policy hash triggers this hook.
        A changing deployment must call it when its public semantics changes.
        The fixed post-activation experiment does not call it automatically.
        """
        self.feedback.expires.clear()
