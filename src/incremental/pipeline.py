"""End-to-end incremental ABAC enhancement experiment pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
import tracemalloc
from time import perf_counter

from .candidates import (
    CandidateConfig,
    generate_candidates,
    pareto_preserving_order,
    rank_candidates,
)
from .compaction import compact_semantically_subsumed, compact_semantically_covered
from .demand_graph import DemandGraphStore
from .evolution import EvolutionScenario, split_decisions
from .local_biclique import LocalBicliqueMaintainer
from .metrics import (
    BatchMetrics,
    HeldoutRecoveryTracker,
    UsageAudit,
    label_precision,
    semantic_set_quality,
)
from .models import AuthorizationDecisionRecord, Decision, GroundTruthLabel
from .policy import SemanticCache, evaluate_policy
from .relational import RelationalConfig, RelationalMiner
from .review import oracle_review
from .review import ReviewResult
from .selection import CounterexampleMemory, marginal_coverage_order
from .triage import DeniedDecisionTriage, TriageConfig
from .weighting import WeightCalibrator


@dataclass(frozen=True)
class PipelineConfig:
    review_refill_skips: bool = field(default=False, kw_only=True)
    triage: TriageConfig = TriageConfig()
    candidate: CandidateConfig = CandidateConfig()
    relational: RelationalConfig = RelationalConfig(enabled=False)
    biclique_min_support: int = 2
    review_top_k: int = 10
    # score: use the weighted ranking directly; pareto: preserve candidates
    # representing non-dominated evidence/risk trade-offs before Top-K review.
    review_order: str = "score"  # score | pareto | marginal
    counterexample_feedback: bool = False
    feedback_ttl_batches: int = 2
    reuse_within_batch: bool = False
    semantic_union_compaction: bool = False
    # oracle: approve only ground-truth changes; auto_reject: preserve review
    # workload while guaranteeing a negative control cannot mutate policy;
    # none: skip review entirely (ablation only).
    review_mode: str = "oracle"
    maintenance_mode: str = "local"  # local | global_recompute
    # D6: semantic-preserving subsumption of incrementally accepted rules.
    semantic_subsumption: bool = False
    # Policy compaction: remove accepted rules whose usage exposure exceeds this
    # threshold (i.e. most of the rule's coverage has never been exercised).
    # Set to 1.0 to disable compaction.
    compaction_exposure_threshold: float = 1.0
    # Run compaction every this many batches (0 = only when a rule is approved).
    compaction_interval: int = 0


@dataclass
class ExperimentResult:
    batches: list[BatchMetrics]
    current_rules: list
    usage_exposure: dict[str, float]
    candidate_events: list[dict]
    triage_weight_history: list[dict]
    candidate_weight_history: list[dict]
    semantic_cache_info: dict
    ground_truth_wsc: int
    subsumed_rules_removed: int
    subsumed_wsc_removed: int
    holdout_trace: list[dict]
    relational_diagnostics: dict

    @property
    def summary(self) -> dict:
        local_time = sum(batch.local_seconds for batch in self.batches)
        global_time = sum(batch.global_seconds for batch in self.batches)
        total_promoted = sum(batch.promoted for batch in self.batches)
        weighted_triage_precision = (
            sum(batch.promoted * batch.promoted_precision for batch in self.batches)
            / total_promoted if total_promoted else 0.0
        )
        total_reviewed = sum(batch.reviewed for batch in self.batches)
        total_approved = sum(batch.approved for batch in self.batches)
        total_review_true_positive = sum(
            batch.review_true_positive for batch in self.batches
        )
        structural = sum(
            event.get("candidate_class") == "structural"
            for event in self.candidate_events
        )
        noise = sum(
            event.get("candidate_class") == "noise"
            for event in self.candidate_events
        )
        signatures = {
            event.get("structural_signature")
            for event in self.candidate_events
            if (
                event.get("candidate_class") == "structural"
                and event.get("structural_signature")
            )
        }
        classified = structural + noise
        false_updates = sum(
            1 for batch in self.batches
            if batch.approved and batch.unmet_denies == 0
        )
        final_wsc = sum(rule.complexity for rule in self.current_rules)
        final_local_bicliques = self.batches[-1].local_bicliques if self.batches else 0
        cumulative_local_bicliques = self.batches[-1].local_bicliques_cumulative if self.batches else 0
        return {
            "batches": len(self.batches),
            "total_records": sum(batch.records for batch in self.batches),
            "total_promoted": total_promoted,
            "triage_precision": weighted_triage_precision,
            "total_reviewed": total_reviewed,
            "total_approved": total_approved,
            "total_review_skipped": sum(b.review_skipped for b in self.batches),
            "total_review_repeats": sum(b.review_repeats for b in self.batches),
            "feedback_received": sum(b.feedback_received for b in self.batches),
            "feedback_filtered": sum(b.feedback_filtered for b in self.batches),
            "batch_total_seconds": sum(b.batch_total_seconds for b in self.batches),
            "selection_seconds": sum(b.selection_seconds for b in self.batches),
            "review_seconds": sum(b.review_seconds for b in self.batches),
            "relational_policy_update_seconds": sum(b.relational_policy_update_seconds for b in self.batches),
            "effective_holdouts": self.batches[-1].active_heldout_count if self.batches else 0,
            "target_permissions": self.batches[-1].target_permissions if self.batches else 0,
            "recovered_target_permissions": self.batches[-1].recovered_target_permissions if self.batches else 0,
            "permission_recovery_rate": (
                self.batches[-1].recovered_target_permissions / self.batches[-1].target_permissions
                if self.batches and self.batches[-1].target_permissions else None
            ),
            "review_precision": (
                total_review_true_positive / total_reviewed if total_reviewed else 0.0
            ),
            "structural_candidate_count": structural,
            "noise_candidate_count": noise,
            "candidate_false_positive_rate": noise / classified if classified else 0.0,
            "unique_structural_signatures": len(signatures),
            "candidate_duplicate_rate": (
                1.0 - len(signatures) / structural if structural else 0.0
            ),
            "policy_version_increments": sum(batch.approved > 0 for batch in self.batches),
            "false_policy_updates": false_updates,
            "mean_biclique_recall": (
                sum(batch.biclique_recall for batch in self.batches) / len(self.batches)
                if self.batches else 0.0
            ),
            "mean_candidate_recall": (
                sum(batch.candidate_recall for batch in self.batches) / len(self.batches)
                if self.batches else 0.0
            ),
            "local_seconds": local_time,
            "global_seconds": global_time,
            "relational_seconds": sum(
                batch.relational_seconds for batch in self.batches
            ),
            "relational_peak_bytes": max(
                (batch.relational_peak_bytes for batch in self.batches),
                default=0,
            ),
            "speedup": global_time / local_time if local_time else 0.0,
            "local_peak_bytes": max((batch.local_peak_bytes for batch in self.batches), default=0),
            "global_peak_bytes": max((batch.global_peak_bytes for batch in self.batches), default=0),
            "final_policy_precision": self.batches[-1].policy_precision if self.batches else 0.0,
            "final_policy_recall": self.batches[-1].policy_recall if self.batches else 0.0,
            "final_policy_f1": self.batches[-1].policy_f1 if self.batches else 0.0,
            "heldout_recovery_rate": (
                self.batches[-1].heldout_recovery_rate if self.batches else None
            ),
            "recovered_heldout_count": (
                self.batches[-1].recovered_heldout_count if self.batches else 0
            ),
            "censored_heldout_count": (
                self.batches[-1].censored_heldout_count if self.batches else 0
            ),
            "recovery_latency_batches": (
                self.batches[-1].recovery_latency_batches if self.batches else None
            ),
            "semantic_cache": self.semantic_cache_info,
            "relational": self.relational_diagnostics,
            "final_policy_rules": len(self.current_rules),
            "final_policy_wsc": final_wsc,
            "ground_truth_wsc": self.ground_truth_wsc,
            "wsc_ratio": (
                final_wsc / self.ground_truth_wsc if self.ground_truth_wsc else 0.0
            ),
            "subsumed_rules_removed": self.subsumed_rules_removed,
            "subsumed_wsc_removed": self.subsumed_wsc_removed,
            "final_local_bicliques": final_local_bicliques,
            "local_bicliques_cumulative": cumulative_local_bicliques,
        }


class IncrementalExperiment:
    def __init__(
        self,
        scenario: EvolutionScenario,
        config: PipelineConfig | None = None,
    ) -> None:
        self.scenario = scenario
        self.config = config or PipelineConfig()
        if self.config.review_mode not in {"oracle", "auto_reject", "none"}:
            raise ValueError(f"unknown review mode: {self.config.review_mode}")
        if self.config.review_order not in {"score", "pareto", "marginal"}:
            raise ValueError(f"unknown review order: {self.config.review_order}")
        if self.config.maintenance_mode not in {"local", "global_recompute"}:
            raise ValueError(f"unknown maintenance mode: {self.config.maintenance_mode}")
        self.current_rules = scenario.initial_policy()
        self.policy_version = 0
        self.triage = DeniedDecisionTriage(self.config.triage)
        self.graphs = DemandGraphStore()
        self.bicliques = LocalBicliqueMaintainer(self.config.biclique_min_support)
        self.usage = UsageAudit()
        self.semantic_cache = SemanticCache()
        self.relational = (
            RelationalMiner(
                scenario.users,
                scenario.objects,
                self.config.relational,
            )
            if self.config.relational.enabled
            else None
        )
        if self.relational is not None:
            self.relational.apply_policy_transaction(
                self.current_rules, self.policy_version
            )
        self.recovery = HeldoutRecoveryTracker.from_scenario(
            scenario, self.semantic_cache
        )
        self.feedback = CounterexampleMemory(self.config.feedback_ttl_batches)
        self.observed_denials = set()
        self.previously_reviewed = set()
        self.promoted_records: dict[str, AuthorizationDecisionRecord] = {}
        self.candidate_events: list[dict] = []
        self.phase_timings: list[dict] = []
        self.holdout_trace: list[dict] = []
        self.holdout_targets = self._build_holdout_targets()
        self.subsumed_rules_removed = 0
        self.subsumed_wsc_removed = 0
        candidate_config = self.config.candidate
        self.candidate_calibrator = (
            WeightCalibrator(
                mode=candidate_config.scoring_mode,
                pairwise_matrix=candidate_config.ahp_pairwise_matrix,
                lam=candidate_config.weight_lambda,
                criterion_types=("benefit",) * 5,
                warmup_batches=candidate_config.warmup_batches,
                recalibration_interval=candidate_config.recalibration_interval,
                consistency_threshold=(
                    candidate_config.ahp_consistency_threshold
                ),
                on_inconsistent=candidate_config.ahp_on_inconsistent,
            )
            if candidate_config.scoring_mode
            in {"ewm", "ahp", "ewm_ahp", "critic_ahp"}
            else None
        )

    def apply_policy_transaction(
        self,
        *,
        added_rules=(),
        removed_rule_keys=(),
    ) -> int:
        """Apply a known deployed-policy add/delete transaction.

        Historical Deny evidence and rejected/sleeping candidates are retained.
        The effective policy is rebuilt from all remaining rules; overlapping
        permissions are therefore preserved when one rule is removed.
        """

        removed = set(removed_rule_keys)
        additions = list(added_rules)
        if not removed and not additions:
            raise ValueError("policy transaction is empty")
        next_rules = [
            rule for rule in self.current_rules if rule.canonical_key not in removed
        ]
        existing = {rule.canonical_key for rule in next_rules}
        for rule in additions:
            if rule.canonical_key not in existing:
                next_rules.append(rule)
                existing.add(rule.canonical_key)
        self.current_rules[:] = next_rules
        self.policy_version += 1
        if self.relational is not None:
            self.relational.apply_policy_transaction(
                self.current_rules, self.policy_version
            )
        return self.policy_version

    def run(self) -> ExperimentResult:
        metrics: list[BatchMetrics] = []
        for batch_id in range(self.scenario.config.total_batches):
            metrics.append(self.process_batch(batch_id))
            # Periodic compaction (if enabled)
            interval = self.config.compaction_interval
            if interval > 0 and (batch_id + 1) % interval == 0:
                self._compact_policy()
        exposure = self.usage.exposure(
            self.current_rules, self.scenario.users, self.scenario.objects
        )
        ground_truth_wsc = sum(
            rule.complexity for rule in self.scenario.ground_truth_rules(
                self.scenario.config.total_batches - 1
            )
        )
        return ExperimentResult(
            batches=metrics,
            current_rules=self.current_rules,
            usage_exposure=exposure,
            candidate_events=self.candidate_events,
            triage_weight_history=self.triage.weight_history,
            candidate_weight_history=(
                self.candidate_calibrator.history
                if self.candidate_calibrator is not None
                else []
            ),
            semantic_cache_info=self.semantic_cache.info(),
            ground_truth_wsc=ground_truth_wsc,
            subsumed_rules_removed=self.subsumed_rules_removed,
            subsumed_wsc_removed=self.subsumed_wsc_removed,
            holdout_trace=self.holdout_trace,
            relational_diagnostics=(
                self.relational.diagnostics.__dict__
                if self.relational is not None
                else {}
            ),
        )

    def process_batch(self, batch_id: int) -> BatchMetrics:
        batch_started = perf_counter()
        self._phase_started = batch_started
        records = self.scenario.generate_batch(
            batch_id,
            self.current_rules,
            self.policy_version,
            semantic_cache=self.semantic_cache,
        )
        permitted, denied = split_decisions(records)
        self._phase_checkpoint('request_generation', batch_id)
        self.observed_denials.update(r.request.permission for r in denied)
        self.usage.update(permitted)
        # Extension point: the default retains every historical Deny. JSON
        # profiles may screen public guards and qualify structured evidence.
        discovery_denied = self._discovery_denials(denied, batch_id)
        self._phase_checkpoint('gate_and_usage', batch_id)
        relational_peak = 0
        if self.relational is not None:
            tracemalloc.start()
            relational_candidates = self.relational.update_batch(
                discovery_denied,
                current_rules=self.current_rules,
                policy_version=self.policy_version,
            )
            _, relational_peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
        else:
            relational_candidates = []
        self._phase_checkpoint('pattern_mining', batch_id)
        triage_result = self.triage.process(discovery_denied)
        self._observe_batch(records, discovery_denied, triage_result.promoted, batch_id)
        for record in triage_result.promoted:
            self.promoted_records[record.request.request_id] = record
        edge_updates = self.graphs.upsert(triage_result.promoted)
        self._phase_checkpoint('triage_and_graph_edges', batch_id)

        tracemalloc.start()
        self.bicliques.update(self.graphs.graphs, edge_updates)
        _, local_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        self._phase_checkpoint('local_graph', batch_id)

        tracemalloc.start()
        global_index, global_seconds = self.bicliques.global_recompute(self.graphs.graphs)
        _, global_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        self._phase_checkpoint('global_graph_verification', batch_id)

        active_demand = self._active_demand_records()
        local_candidates = generate_candidates(
            self.bicliques.index,
            self.graphs,
            self.scenario.users,
            self.scenario.objects,
            self.current_rules,
            active_demand,
            current_batch=batch_id,
            config=self.config.candidate,
            semantic_cache=self.semantic_cache,
            rank_output=False,
        )
        global_candidates = generate_candidates(
            global_index,
            self.graphs,
            self.scenario.users,
            self.scenario.objects,
            self.current_rules,
            active_demand,
            current_batch=batch_id,
            config=self.config.candidate,
            semantic_cache=self.semantic_cache,
            rank_output=False,
        )
        local_candidates = self._merge_candidates(
            local_candidates, relational_candidates
        )
        global_candidates = self._merge_candidates(
            global_candidates, relational_candidates
        )
        local_keys = {candidate.key for candidate in local_candidates}
        global_keys = {candidate.key for candidate in global_candidates}
        candidate_recall = (
            len(local_keys & global_keys) / len(global_keys) if global_keys else 1.0
        )
        selected_candidates = (
            global_candidates
            if self.config.maintenance_mode == "global_recompute"
            else local_candidates
        )
        selection_started = perf_counter()
        self._phase_checkpoint('candidate_generation_both_modes', batch_id)
        current_before_review = list(self.current_rules)
        current_semantics = self._policy_semantics(current_before_review)
        selected_candidates = self._prepare_candidates(selected_candidates, current_semantics, batch_id)
        candidate_semantics = {
            c.candidate_id: self._rule_semantics(c.rule)
            for c in selected_candidates
        }
        feedback_blocked = []
        self._audit_candidates('before_feedback', selected_candidates, batch_id)
        self._phase_checkpoint('candidate_preparation_and_audit', batch_id)
        if self.config.counterexample_feedback:
            # Every bounded conjunction was discovered from observations.
            # Reviewer witnesses remove inconsistent hypotheses, leaving
            # supported refinements. Ground truth is inaccessible here.
            selected_candidates, feedback_blocked = self.feedback.filter(
                selected_candidates, candidate_semantics, current_semantics, batch_id
            )
        self._audit_candidates('after_feedback', selected_candidates, batch_id)
        if self.candidate_calibrator is not None:
            selected_candidates = rank_candidates(
                selected_candidates,
                self.config.candidate,
                calibrator=self.candidate_calibrator,
                current_batch=batch_id,
            )
        else:
            # The two discovery branches are combined before the one final
            # ranking pass, including in legacy mode.
            selected_candidates = rank_candidates(
                selected_candidates,
                self.config.candidate,
                current_batch=batch_id,
            )
        if self.config.review_order == "pareto":
            selected_candidates = pareto_preserving_order(selected_candidates)
        elif self.config.review_order == "marginal":
            selected_candidates = marginal_coverage_order(
                selected_candidates, candidate_semantics,
                self.observed_denials, current_semantics,
            )
        selected_candidates = self._order_review_candidates(selected_candidates)
        self._audit_candidates('ranked', selected_candidates, batch_id)
        selection_seconds = perf_counter() - selection_started
        self._phase_checkpoint('ranking_and_selection', batch_id)

        ground_truth_rules = self.scenario.ground_truth_rules(batch_id)
        ground_truth_semantics = self._policy_semantics(ground_truth_rules)
        oracle_labels = {}
        change_matches: dict[str, list[int]] = {}
        for candidate in selected_candidates:
            candidate_cover = candidate_semantics[candidate.candidate_id]
            candidate_semantics[candidate.candidate_id] = candidate_cover
            candidate_new_allow = candidate_cover - current_semantics
            oracle_labels[candidate.candidate_id] = bool(
                candidate_new_allow and candidate_new_allow.issubset(ground_truth_semantics)
            )
            change_matches[candidate.candidate_id] = [
                change.batch_id
                for change in self.scenario.changes
                if change.added_rule is not None
                and change.batch_id <= batch_id
                and candidate_new_allow
                and candidate_new_allow.issubset(self._rule_semantics(change.added_rule))
            ]
        review_started = perf_counter()
        self._phase_checkpoint('oracle_labels_for_evaluation', batch_id)
        if self.config.review_mode == "oracle":
            review = oracle_review(
                selected_candidates,
                self.current_rules,
                ground_truth_rules,
                self.scenario.users,
                self.scenario.objects,
                self.config.review_top_k,
                semantic_cache=self.semantic_cache,
                return_counterexamples=self.config.counterexample_feedback,
                reuse_within_batch=self.config.reuse_within_batch,
                refill_skips=self.config.review_refill_skips,
            )
        elif self.config.review_mode == "auto_reject":
            rejected = tuple(selected_candidates[:self.config.review_top_k])
            review = ReviewResult(len(rejected), (), rejected)
        else:
            review = ReviewResult(0, (), ())
        review_seconds = perf_counter() - review_started
        self._phase_checkpoint('review', batch_id)
        if self.config.counterexample_feedback:
            self.feedback.add(review.counterexamples, batch_id)
        self._after_review(review, batch_id)
        reviewed_keys = {c.key for c in (*review.approved, *review.rejected)}
        review_repeats = len(reviewed_keys & self.previously_reviewed)
        self.previously_reviewed.update(reviewed_keys)
        relational_policy_update_seconds = 0.0
        if review.approved:
            self.policy_version += 1
            if self.relational is not None:
                update_started = perf_counter()
                self.relational.apply_policy_transaction(
                    self.current_rules, self.policy_version
                )
                relational_policy_update_seconds = perf_counter() - update_started
        approved_ids = {candidate.candidate_id for candidate in review.approved}
        rejected_ids = {candidate.candidate_id for candidate in review.rejected}
        review_witnesses = dict(review.counterexamples)
        skipped_ids = dict(review.skipped)
        current_after_review_semantics = set(current_semantics)
        for candidate_id in approved_ids:
            current_after_review_semantics.update(candidate_semantics[candidate_id])
        compacted_candidate_ids: set[str] = set()
        if review.approved and (self.config.semantic_subsumption or self.config.semantic_union_compaction):
            compact = compact_semantically_covered if self.config.semantic_union_compaction else compact_semantically_subsumed
            compaction = compact(
                self.current_rules,
                self.scenario.users,
                self.scenario.objects,
                semantic_cache=self.semantic_cache,
            )
            compacted_candidate_ids = {
                rule.rule_id.removeprefix("accepted:")
                for rule in compaction.removed
            }
            self.subsumed_rules_removed += compaction.removed_count
            self.subsumed_wsc_removed += compaction.removed_wsc
            if self._policy_semantics(self.current_rules) != current_after_review_semantics:
                raise RuntimeError(
                    "semantic subsumption changed the effective policy"
                )
        self._phase_checkpoint('policy_update_and_compaction', batch_id)
        self._trace_holdouts(
            batch_id=batch_id,
            denied=denied,
            promoted=triage_result.promoted,
            candidates=selected_candidates,
            candidate_semantics=candidate_semantics,
            current_before=current_semantics,
            current_after=current_after_review_semantics,
            approved_ids=approved_ids,
            reviewed_ids=approved_ids | rejected_ids,
        )
        self._phase_checkpoint('evaluation_trace', batch_id)
        for rank, candidate in enumerate(selected_candidates, start=1):
            canonical_signature = repr(candidate.rule.canonical_key)
            # Population-overlap analysis must compare structure, not sampled
            # categorical values.  Keep the full canonical signature separately.
            signature = repr((
                tuple(name for name, _ in candidate.rule.subject_conditions),
                tuple(name for name, _ in candidate.rule.object_conditions),
                tuple(sorted(candidate.rule.actions)),
            ))
            # A candidate may be a sound specialization/generalization without
            # being textually identical to a source rule.  Classify by semantic
            # oracle validity; exact canonical equality would mislabel such
            # candidates as noise.
            candidate_class = (
                "structural" if oracle_labels[candidate.candidate_id] else "noise"
            )
            decision = (
                "approved" if candidate.candidate_id in approved_ids
                else "rejected" if candidate.candidate_id in rejected_ids
                else "skipped_" + skipped_ids[candidate.candidate_id] if candidate.candidate_id in skipped_ids
                else "not_reviewed"
            )
            self.candidate_events.append({
                "batch_id": batch_id,
                "rank": rank,
                "candidate_id": candidate.candidate_id,
                "kind": candidate.kind,
                "source": candidate.source,
                "action": next(iter(candidate.rule.actions)),
                "subject_conditions": repr(tuple(
                    (name, tuple(sorted(values)))
                    for name, values in candidate.rule.subject_conditions
                )),
                "object_conditions": repr(tuple(
                    (name, tuple(sorted(values)))
                    for name, values in candidate.rule.object_conditions
                )),
                "constraints": repr(tuple(
                    (constraint.u_attr, constraint.op, constraint.r_attr)
                    for constraint in candidate.rule.constraints
                )),
                "support": candidate.support,
                "request_count": candidate.request_count,
                "batches_seen": candidate.batches_seen,
                "demand_coverage": candidate.demand_coverage,
                "stability": candidate.stability,
                "diversity": candidate.diversity,
                "compacted_by_subsumption": (
                    candidate.candidate_id in compacted_candidate_ids
                ),
                "expansion_risk": candidate.expansion_risk,
                "complexity": candidate.complexity,
                "reliability": candidate.reliability,
                "wsc": candidate.wsc,
                "benefit": candidate.benefit,
                "score": candidate.score,
                "new_allow_count": candidate.new_allow_count,
                "witness_counts": repr(candidate.witness_counts),
                "oracle_valid": oracle_labels[candidate.candidate_id],
                "candidate_class": candidate_class,
                "structural_signature": signature,
                "canonical_signature": canonical_signature,
                "matched_change_batches": ";".join(
                    map(str, change_matches[candidate.candidate_id])
                ),
                "review_decision": decision,
                "review_counterexample": repr(review_witnesses.get(candidate.candidate_id)),
                "counterexample_expires_batch": (
                    batch_id + self.config.feedback_ttl_batches
                    if candidate.candidate_id in review_witnesses else None
                ),
                **{
                    f"weight_{name}": value
                    for name, value in candidate.scoring_weights.items()
                },
                **{
                    f"value_{name}": value
                    for name, value in candidate.scoring_values.items()
                },
                **{
                    f"contribution_{name}": value
                    for name, value
                    in candidate.scoring_contributions.items()
                },
            })

        precision, recall, f1 = semantic_set_quality(
            current_after_review_semantics,
            ground_truth_semantics,
        )
        equivalence = self.bicliques.equivalence(global_index)
        biclique_recall = (
            sum(equivalence.values()) / len(equivalence) if equivalence else 1.0
        )
        triage_true_positive = sum(
            record.ground_truth_label is GroundTruthLabel.UNMET_DEMAND
            for record in triage_result.promoted
        )
        # Oracle approval is the sequential ground-truth label after accounting
        # for rules approved earlier in the same review batch. Candidates that
        # become redundant are therefore not counted as review true positives.
        review_true_positive = len(review.approved)
        recovery = self.recovery.snapshot_semantics(
            batch_id,
            current_after_review_semantics,
        )
        target_permissions = set().union(*(
            set(t["semantics"]) for t in self.holdout_targets
            if t["injection_batch"] <= batch_id
        ))
        return BatchMetrics(
            batch_total_seconds=perf_counter() - batch_started,
            selection_seconds=selection_seconds,
            review_seconds=review_seconds,
            relational_policy_update_seconds=relational_policy_update_seconds,
            review_repeats=review_repeats,
            review_skipped=len(review.skipped),
            feedback_received=len(review.counterexamples),
            feedback_filtered=len(feedback_blocked),
            target_permissions=len(target_permissions),
            recovered_target_permissions=len(target_permissions & current_after_review_semantics),
            batch_id=batch_id,
            records=len(records),
            permits=len(permitted),
            denies=len(denied),
            unmet_denies=sum(
                record.ground_truth_label is GroundTruthLabel.UNMET_DEMAND
                for record in denied
            ),
            correct_denies=sum(
                record.ground_truth_label is GroundTruthLabel.CORRECT_DENY
                for record in denied
            ),
            promoted=len(triage_result.promoted),
            promoted_precision=label_precision(triage_result.promoted),
            pending=triage_result.pending_count,
            demand_edges=sum(graph.number_of_edges() for graph in self.graphs.graphs.values()),
            local_bicliques=sum(len(items) for items in self.bicliques.index.values()),
            global_bicliques=sum(len(items) for items in global_index.values()),
            biclique_recall=biclique_recall,
            candidate_count=len(selected_candidates),
            candidate_recall=candidate_recall,
            reviewed=review.reviewed,
            approved=len(review.approved),
            local_seconds=self.bicliques.last_update_seconds,
            global_seconds=global_seconds,
            local_peak_bytes=local_peak,
            global_peak_bytes=global_peak,
            policy_precision=precision,
            policy_recall=recall,
            policy_f1=f1,
            policy_rules=len(self.current_rules),
            active_heldout_count=recovery.active_heldout_count,
            recovered_heldout_count=recovery.recovered_heldout_count,
            recovered_this_batch=recovery.recovered_this_batch,
            censored_heldout_count=recovery.censored_heldout_count,
            heldout_recovery_rate=recovery.heldout_recovery_rate,
            triage_true_positive=triage_true_positive,
            triage_precision=(
                triage_true_positive / len(triage_result.promoted)
                if triage_result.promoted else 0.0
            ),
            review_true_positive=review_true_positive,
            review_precision=(
                review_true_positive / review.reviewed if review.reviewed else 0.0
            ),
            recovery_latency_batches=recovery.recovery_latency_batches,
            local_bicliques_cumulative=(
                self.bicliques.cumulative_bicliques_generated
            ),
            relational_candidates=len(relational_candidates),
            relational_backlog=(
                self.relational.diagnostics.backlog
                if self.relational is not None else 0
            ),
            relational_truncated=(
                self.relational.diagnostics.truncated
                if self.relational is not None else False
            ),
            relational_seconds=(
                self.relational.diagnostics.update_seconds
                if self.relational is not None else 0.0
            ),
            relational_peak_bytes=relational_peak,
        )

    def _phase_checkpoint(self, name, batch_id):
        now = perf_counter()
        self.phase_timings.append(dict(batch=batch_id,phase=name,seconds=now-self._phase_started))
        self._phase_started = now

    def _prepare_candidates(self, candidates, current, batch_id):
        return candidates

    def _audit_candidates(self, stage, candidates, batch_id):
        pass

    def _observe_batch(self, records, discovery_denied, promoted, batch_id):
        pass

    def _after_review(self, review, batch_id):
        pass

    def _discovery_denials(self, denied, batch_id):
        return denied

    def _order_review_candidates(self, candidates):
        return candidates

    @staticmethod
    def _merge_candidates(static_candidates, relational_candidates):
        """Union branches by canonical rule, keeping stronger evidence."""

        merged = {}
        for candidate in [*static_candidates, *relational_candidates]:
            existing = merged.get(candidate.key)
            if existing is None or (
                candidate.support,
                candidate.batches_seen,
                candidate.source == "relational",
            ) > (
                existing.support,
                existing.batches_seen,
                existing.source == "relational",
            ):
                merged[candidate.key] = candidate
        return list(merged.values())

    def _active_demand_records(self) -> list[AuthorizationDecisionRecord]:
        active: list[AuthorizationDecisionRecord] = []
        for record in self.promoted_records.values():
            request = record.request
            decision, _ = evaluate_policy(
                self.current_rules,
                request.subject_attributes,
                request.object_attributes,
                request.action,
            )
            if decision is Decision.DENY:
                active.append(record)
        return active

    def _build_holdout_targets(self) -> list[dict]:
        """Materialize observable semantic deltas and source-rule metadata."""

        targets: list[dict] = []
        for change in self.scenario.changes:
            rule = change.added_rule
            if rule is None:
                continue
            before = self._policy_semantics(
                self.scenario.ground_truth_rules(change.batch_id - 1)
            )
            delta = self._rule_semantics(rule) - before
            if not delta:
                continue
            targets.append({
                "target_id": len(targets),
                "injection_batch": change.batch_id,
                "rule": rule,
                "semantics": frozenset(delta),
            })
        return targets

    @staticmethod
    def _ratio(numerator: int, denominator: int) -> float:
        return numerator / denominator if denominator else 1.0

    def _trace_holdouts(
        self,
        *,
        batch_id: int,
        denied,
        promoted,
        candidates,
        candidate_semantics,
        current_before,
        current_after,
        approved_ids,
        reviewed_ids,
    ) -> None:
        """Record where each static held-out rule progresses or stalls.

        Matching is semantic, never textual: a fragmented specialization still
        counts toward the held-out delta it covers. Coverage of the *missing*
        delta identifies whether this batch could have completed recovery.
        """

        promoted_ids = {record.request.request_id for record in promoted}
        for target in self.holdout_targets:
            semantics = target["semantics"]
            rule = target["rule"]
            injection_batch = target["injection_batch"]
            active = injection_batch <= batch_id
            missing_before = semantics - current_before if active else set(semantics)

            target_denied = [
                record for record in denied
                if record.request.permission in semantics
            ] if active else []
            target_promoted = [
                record for record in target_denied
                if record.request.request_id in promoted_ids
            ]

            group_details = []
            for record in target_denied:
                for key in self.triage._pattern_keys(record):
                    diagnostic = self.triage.last_group_diagnostics.get(key)
                    if diagnostic is not None:
                        group_details.append(diagnostic)
            best_group = max(
                group_details, key=lambda item: item["score"], default=None
            )

            graph_edges = set()
            biclique_union = set()
            biclique_match_count = 0
            best_biclique_overlap = 0
            for permission in semantics:
                subject_id, object_id, action = permission
                graph = self.graphs.graphs.get(action)
                if graph is not None and graph.has_edge(
                    self.graphs.subject_node(subject_id),
                    self.graphs.object_node(object_id),
                ):
                    graph_edges.add(permission)
            for action, bicliques in self.bicliques.index.items():
                action_target = {
                    permission for permission in semantics
                    if permission[2] == action
                }
                if not action_target:
                    continue
                for biclique in bicliques:
                    overlap = {
                        permission for permission in action_target
                        if self.graphs.subject_node(permission[0]) in biclique.users
                        and self.graphs.object_node(permission[1]) in biclique.resources
                    }
                    if overlap:
                        biclique_match_count += 1
                        biclique_union.update(overlap)
                        best_biclique_overlap = max(
                            best_biclique_overlap, len(overlap)
                        )

            candidate_matches = []
            candidate_overlap_count = 0
            candidate_union = set()
            reviewed_union = set()
            approved_union = set()
            best_candidate_overlap = 0
            best_candidate_rank = None
            best_candidate_score = None
            for rank, candidate in enumerate(candidates, start=1):
                new_allow = candidate_semantics[candidate.candidate_id] - current_before
                overlap = new_allow & missing_before
                if not overlap:
                    continue
                candidate_overlap_count += 1
                if not new_allow.issubset(semantics):
                    continue
                candidate_matches.append(candidate)
                candidate_union.update(overlap)
                if candidate.candidate_id in reviewed_ids:
                    reviewed_union.update(overlap)
                if candidate.candidate_id in approved_ids:
                    approved_union.update(overlap)
                if len(overlap) > best_candidate_overlap:
                    best_candidate_overlap = len(overlap)
                    best_candidate_rank = rank
                    best_candidate_score = candidate.score

            recovered = active and semantics.issubset(current_after)
            if not active:
                stalled_at = "inactive"
            elif recovered:
                stalled_at = "recovered"
            elif not target_denied:
                stalled_at = "no_observed_demand"
            elif not target_promoted:
                stalled_at = "triage"
            elif not biclique_union:
                stalled_at = "biclique_generation"
            elif not candidate_union:
                stalled_at = "candidate_generation"
            elif not missing_before.issubset(candidate_union):
                stalled_at = "candidate_fragmentation"
            elif not missing_before.issubset(reviewed_union):
                stalled_at = "top_k"
            elif not missing_before.issubset(approved_union):
                stalled_at = "oracle_review"
            else:
                stalled_at = "post_review"

            self.holdout_trace.append({
                "batch_id": batch_id,
                "target_id": target["target_id"],
                "rule_id": rule.rule_id,
                "injection_batch": injection_batch,
                "active": active,
                "actions": ";".join(sorted(rule.actions)),
                "rule_complexity": rule.complexity,
                "target_semantic_size": len(semantics),
                "missing_before_count": len(missing_before),
                "denied_target_records": len(target_denied),
                "promoted_target_records": len(target_promoted),
                "triage_best_score": best_group["score"] if best_group else None,
                "triage_score_threshold": (
                    best_group["threshold"] if best_group else None
                ),
                "triage_any_group_qualified": any(
                    item["qualified"] for item in group_details
                ),
                "target_graph_edges": len(graph_edges),
                "target_graph_coverage": self._ratio(len(graph_edges), len(semantics)),
                "matching_bicliques": biclique_match_count,
                "biclique_union_coverage": self._ratio(
                    len(biclique_union), len(semantics)
                ),
                "best_biclique_coverage": self._ratio(
                    best_biclique_overlap, len(semantics)
                ),
                "matching_candidates": len(candidate_matches),
                "overlapping_candidates": candidate_overlap_count,
                "candidate_missing_coverage": self._ratio(
                    len(candidate_union), len(missing_before)
                ),
                "reviewed_missing_coverage": self._ratio(
                    len(reviewed_union), len(missing_before)
                ),
                "approved_missing_coverage": self._ratio(
                    len(approved_union), len(missing_before)
                ),
                "best_candidate_coverage": self._ratio(
                    best_candidate_overlap, len(missing_before)
                ),
                "best_candidate_rank": best_candidate_rank,
                "best_candidate_score": best_candidate_score,
                "review_top_k": self.config.review_top_k,
                "current_target_coverage": self._ratio(
                    len(semantics & current_after), len(semantics)
                ),
                "recovered": recovered,
                "stalled_at": stalled_at,
            })

    def _compact_policy(self) -> int:
        """Remove low-utilisation *accepted* rules to keep the policy lean.

        Only rules with ``source == "accepted"`` are eligible for removal;
        pre-existing rules are always preserved.
        Rules whose observed usage exposure (fraction of their semantic
        coverage that has *never* been exercised) exceeds
        ``config.compaction_exposure_threshold`` are dropped.

        Returns the number of rules removed.
        """
        threshold = self.config.compaction_exposure_threshold
        if threshold >= 1.0:
            return 0   # compaction disabled

        exposure = self.usage.exposure(
            self.current_rules, self.scenario.users, self.scenario.objects
        )
        before = len(self.current_rules)
        self.current_rules = [
            rule for rule in self.current_rules
            if rule.source != "accepted"
            or exposure.get(rule.rule_id, 0.0) < threshold
        ]
        return before - len(self.current_rules)

    def _policy_semantics(self, rules):
        return self.semantic_cache.policy(
            rules, self.scenario.users, self.scenario.objects
        )

    def _rule_semantics(self, rule):
        return self.semantic_cache.rule(
            rule, self.scenario.users, self.scenario.objects
        )
