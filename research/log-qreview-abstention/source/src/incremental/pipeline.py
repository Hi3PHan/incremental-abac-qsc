"""End-to-end incremental ABAC enhancement experiment pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from copy import deepcopy
from collections import Counter
from time import perf_counter
import tracemalloc

from .candidates import CandidateConfig, generate_candidates, rank_candidates
from .scope_pool import generate_pool
from .compaction import compact_semantically_subsumed, compact_extended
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
from .review import oracle_review
from .review import ReviewResult
from .triage import DeniedDecisionTriage, TriageConfig
from .weighting import WeightCalibrator
from .diagnostics import TargetEvidence


@dataclass(frozen=True)
class PipelineConfig:
    review_selection_mode: str = "ahp_global"  # ahp_global | source_alternating_5_5
    q_single_subject_multi_object: bool = False
    use_approval_ranker: bool = False
    stop_low_approval: bool = False
    candidate_pool_mode: str = "m0"  # m0 | q_search | m0_plus_q_search
    completion_trace: bool = False
    review_queue: bool = False
    triage: TriageConfig = TriageConfig()
    candidate: CandidateConfig = CandidateConfig()
    biclique_min_support: int = 2
    review_top_k: int = 10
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
    diagnostics: bool = True
    measure_memory: bool = False
    budget_aware_review: bool = False
    max_expansion_risk: float = 1.0
    union_subsumption: bool = False
    extended_compaction: bool = False
    efficient_review: bool = False
    demand_graph_mode: str = "history"  # history | uncovered
    mining_evidence_mode: str = "current_deny"  # current_deny | initial_gap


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
    review_outcomes: dict
    candidate_generation: list[dict]
    policy_snapshots: list[list]
    compaction_history: list[dict]
    wrapup_seconds: float = 0.0
    mining_evidence_mode: str = "current_deny"

    @property
    def summary(self) -> dict:
        local_time = sum(batch.local_seconds for batch in self.batches)
        global_time = sum(batch.global_seconds for batch in self.batches)
        total_promoted = sum(batch.promoted for batch in self.batches)
        weighted_triage_precision = (
            sum(batch.promoted * batch.promoted_precision for batch in self.batches)
            / total_promoted if total_promoted else 0.0
        ) if self.mining_evidence_mode == "current_deny" else None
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
            "wrapup_seconds": self.wrapup_seconds,
            "total_promoted": total_promoted,
            "triage_precision": weighted_triage_precision,
            "total_reviewed": total_reviewed,
            "total_approved": total_approved,
            "review_outcomes": self.review_outcomes,
            "review_precision": (
                total_review_true_positive / total_reviewed if total_reviewed else 0.0
            ),
            "review_precision_macro": (
                sum(b.review_precision for b in self.batches if b.reviewed)
                / sum(b.reviewed > 0 for b in self.batches)
                if total_reviewed else None
            ),
            "reviewer_effort_per_recovered_rule": (
                total_reviewed / self.batches[-1].recovered_heldout_count
                if self.batches and self.batches[-1].recovered_heldout_count else None
            ),
            "enumeration_truncated": any(b.enumeration_truncated for b in self.batches),
            **{name: sum(getattr(b, name) for b in self.batches) for name in (
                "preparation_seconds", "triage_seconds", "scoring_seconds",
                "review_seconds", "compaction_seconds", "evaluation_seconds",
                "diagnostic_seconds", "processing_seconds",
                "mining_seconds",
            )},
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
                if self.batches and all(b.biclique_recall is not None for b in self.batches) else None
            ),
            "mean_candidate_recall": (
                sum(batch.candidate_recall for batch in self.batches) / len(self.batches)
                if self.batches and all(b.candidate_recall is not None for b in self.batches) else None
            ),
            "local_seconds": local_time,
            "global_seconds": global_time,
            "speedup": global_time / local_time if local_time and global_time else None,
            "local_peak_bytes": max((batch.local_peak_bytes for batch in self.batches), default=0),
            "global_peak_bytes": max((batch.global_peak_bytes for batch in self.batches), default=0),
            "final_policy_precision": self.batches[-1].policy_precision if self.batches else 0.0,
            "final_policy_recall": self.batches[-1].policy_recall if self.batches else 0.0,
            "final_policy_f1": self.batches[-1].policy_f1 if self.batches else 0.0,
            "heldout_recovery_rate": (
                self.batches[-1].heldout_recovery_rate if self.batches else None
            ),
            "target_coverage_macro": self.batches[-1].target_coverage_macro if self.batches else None,
            "target_coverage_micro": self.batches[-1].target_coverage_micro if self.batches else None,
            "target_residual_permissions": self.batches[-1].target_residual_permissions if self.batches else 0,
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
            "final_policy_rules": len(self.current_rules),
            "final_policy_wsc": final_wsc,
            "ground_truth_wsc": self.ground_truth_wsc,
            "wsc_ratio": (
                final_wsc / self.ground_truth_wsc if self.ground_truth_wsc else 0.0
            ),
            "subsumed_rules_removed": self.subsumed_rules_removed,
            "subsumed_wsc_removed": self.subsumed_wsc_removed,
            "final_local_bicliques": final_local_bicliques,
            "graph_edges_pruned": sum(b.graph_edges_pruned for b in self.batches),
            "deletion_rebuilds": sum(b.deletion_rebuilds for b in self.batches),
            "deletion_rebuild_seconds": sum(b.deletion_rebuild_seconds for b in self.batches),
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
        if self.config.review_selection_mode not in {'ahp_global','source_alternating_5_5','q_global'}:
            raise ValueError('unknown review selection mode')
        if self.config.review_selection_mode in {'source_alternating_5_5','q_global'} and (
                self.config.candidate_pool_mode != 'm0_plus_q_search' or not self.config.budget_aware_review
                or self.config.review_top_k != 10 or self.config.review_mode != 'oracle'):
            raise ValueError('balanced pilot requires union pool, native budget-aware oracle review and K10')
        if self.config.stop_low_approval and not self.config.use_approval_ranker:
            raise ValueError('approval stopping requires approval ranker')
        if self.config.use_approval_ranker and (
                self.config.review_selection_mode != 'q_global' or not self.config.budget_aware_review
                or self.config.review_top_k != 10 or self.config.review_mode != 'oracle'):
            raise ValueError('approval selector requires native Q pool and K10')
        if self.config.q_single_subject_multi_object and (
                self.config.candidate_pool_mode != 'm0_plus_q_search' or self.config.review_selection_mode != 'q_global'
                or not self.config.budget_aware_review or self.config.review_top_k != 10 or self.config.review_mode != 'oracle'):
            raise ValueError('QS requires union Q-search, Q-review, native budget-aware oracle and K10')
        if self.config.candidate_pool_mode not in {'m0','q_search','m0_plus_q_search'}:
            raise ValueError('unknown candidate pool mode')
        if self.config.candidate_pool_mode != 'm0' and (self.config.mining_evidence_mode!='current_deny' or self.config.demand_graph_mode!='history'
                or self.config.review_queue or self.config.candidate.new_allow_evidence or self.config.candidate.retain_representations
                or self.config.candidate.partition_seed_mode=='all'):
            raise ValueError('Q pilot cannot be combined with other experimental mechanisms')
        if self.config.review_mode not in {"oracle", "auto_reject", "none"}:
            raise ValueError(f"unknown review mode: {self.config.review_mode}")
        if self.config.maintenance_mode not in {"local", "global_recompute"}:
            raise ValueError(f"unknown maintenance mode: {self.config.maintenance_mode}")
        if self.config.demand_graph_mode not in {"history", "uncovered"}:
            raise ValueError(f"unknown demand graph mode: {self.config.demand_graph_mode}")
        if self.config.mining_evidence_mode not in {"current_deny", "initial_gap"}:
            raise ValueError(f"unknown mining evidence mode: {self.config.mining_evidence_mode}")
        if self.config.mining_evidence_mode == "initial_gap" and self.config.demand_graph_mode != "history":
            raise ValueError("initial_gap requires cumulative history graph mode")
        from .completion import ReviewQueue
        self.completion_frames = []
        self.review_queue = ReviewQueue()
        self.current_rules = scenario.initial_policy()
        self.policy_version = 0
        self.triage = DeniedDecisionTriage(self.config.triage)
        self.graphs = DemandGraphStore()
        self.bicliques = LocalBicliqueMaintainer(self.config.biclique_min_support)
        self.usage = UsageAudit()
        self.semantic_cache = SemanticCache()
        self.evaluation_semantic_cache = SemanticCache()
        self.reviewer_semantic_cache = SemanticCache()
        self.scope_cost_history = []
        self.review_selection_history = []
        self.review_sequence_history = []
        self.cache_accounting_history = []
        self.evidence_history = []
        self.evidence_admission = None
        if self.config.mining_evidence_mode == "initial_gap":
            from .evidence import FrozenEvidenceAdmission
            self.evidence_admission = FrozenEvidenceAdmission(
                self.current_rules, scenario.users, scenario.objects, self.semantic_cache)
        self.recovery = HeldoutRecoveryTracker.from_scenario(
            scenario, self.evaluation_semantic_cache
        )
        self.promoted_records: dict[str, AuthorizationDecisionRecord] = {}
        self.candidate_events: list[dict] = []
        self.holdout_trace: list[dict] = []
        self.review_outcomes = Counter()
        self.candidate_generation = []
        self.policy_snapshots = []
        self.compaction_history = []
        self.holdout_targets = self._build_holdout_targets()
        self.target_evidence = {t["target_id"]: TargetEvidence() for t in self.holdout_targets}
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

    def run(self) -> ExperimentResult:
        metrics: list[BatchMetrics] = []
        for batch_id in range(self.scenario.config.total_batches):
            metrics.append(self.process_batch(batch_id))
            self.policy_snapshots.append(list(self.current_rules))
            # Periodic compaction (if enabled)
            interval = self.config.compaction_interval
            if interval > 0 and (batch_id + 1) % interval == 0:
                self._compact_policy()
        wrapup_start=perf_counter()
        exposure = self.usage.exposure(
            self.current_rules, self.scenario.users, self.scenario.objects,
            semantic_cache=self.semantic_cache if self.config.efficient_review else None,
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
            review_outcomes=dict(self.review_outcomes),
            candidate_generation=self.candidate_generation,
            policy_snapshots=self.policy_snapshots,
            compaction_history=self.compaction_history,
            wrapup_seconds=perf_counter()-wrapup_start,
            mining_evidence_mode=self.config.mining_evidence_mode,
        )

    @property
    def evidence_stats(self):
        return self.evidence_admission.stats() if self.evidence_admission is not None else {}

    def process_batch(self, batch_id: int) -> BatchMetrics:
        started = perf_counter()
        if self.evidence_admission is not None:
            self.evidence_admission.validate_context(initial_rules=self.scenario.initial_policy(),
                users=self.scenario.users, objects=self.scenario.objects, current_rules=self.current_rules)
        records = self.scenario.generate_batch(
            batch_id,
            self.current_rules,
            self.policy_version,
            semantic_cache=self.evaluation_semantic_cache,
        )
        permitted, denied = split_decisions(records)
        self.usage.update(permitted)
        prepared = perf_counter()
        admission_decisions = None
        if self.evidence_admission is None:
            triage_result = self.triage.process(denied)
        else:
            admission_decisions = self.evidence_admission.admission_decisions(records,
                initial_rules=self.scenario.initial_policy(), users=self.scenario.users,
                objects=self.scenario.objects, current_rules=self.current_rules)
            triage_result = self.triage.process(records, admission_decisions=admission_decisions)
        for record in triage_result.promoted:
            self.promoted_records[record.request.request_id] = record
        graph_records = triage_result.promoted
        current_permissions = None
        if self.config.demand_graph_mode == "uncovered":
            current_permissions = self._policy_semantics(self.current_rules)
            graph_records = [r for r in graph_records if r.request.permission not in current_permissions]
        edge_updates = self.graphs.upsert(graph_records)
        triaged = perf_counter()

        removed = self.graphs.prune_covered(current_permissions) if current_permissions is not None else {}

        local_peak = global_peak = 0
        global_seconds = 0.0
        global_index = {}
        if self.config.diagnostics or self.config.maintenance_mode == "local":
            if self.config.measure_memory:
                tracemalloc.start()
            self.bicliques.update(self.graphs.graphs, edge_updates, deleted_actions=removed)
            if self.config.measure_memory:
                _, local_peak = tracemalloc.get_traced_memory()
                tracemalloc.stop()
        if self.config.diagnostics or self.config.maintenance_mode == "global_recompute":
            if self.config.measure_memory:
                tracemalloc.start()
            global_index, global_seconds = self.bicliques.global_recompute(self.graphs.graphs)
            if self.config.measure_memory:
                _, global_peak = tracemalloc.get_traced_memory()
                tracemalloc.stop()
            if not self.config.diagnostics:
                self.bicliques.index = global_index
        mined = perf_counter()

        active_demand = self._active_demand_records()
        if self.evidence_admission is not None and self.config.completion_trace:
            from .evidence import structural_snapshot
            trace_started = perf_counter()
            active_ids = {r.request.request_id for r in active_demand}
            covered_ids = sorted(set(self.promoted_records) - active_ids)
            evidence_frame = dict(batch=batch_id, mode="initial_gap",
                initial_policy_sha256=self.evidence_admission.initial_policy_sha256,
                catalogue_sha256=self.evidence_admission.catalogue_sha256,
                records=[dict(id=r.request.request_id, batch=r.request.batch_id,
                    permission=r.request.permission, operational_decision=r.decision.value,
                    initial_decision=admission_decisions[r.request.request_id].value,
                    admitted=admission_decisions[r.request.request_id] is Decision.DENY
                        and self.triage._data_is_valid(r)) for r in records],
                admission_ids=sorted({r.request.request_id for r in records
                    if admission_decisions[r.request.request_id] is Decision.DENY and self.triage._data_is_valid(r)}),
                promoted_ids=[r.request.request_id for r in triage_result.promoted],
                outstanding_ids=[r.request.request_id for r in active_demand],
                covered_promoted_ids=covered_ids, structural_promoted_count=len(self.promoted_records),
                outstanding_count=len(active_demand), covered_structural_count=len(covered_ids),
                **structural_snapshot(self.graphs, self.bicliques.index))
            self.evidence_history.append(evidence_frame)
            self.evidence_admission.note_trace_seconds(perf_counter() - trace_started)
        generation_diagnostics = {} if (self.config.diagnostics or self.config.completion_trace
            or self.config.review_selection_mode == 'source_alternating_5_5') else None
        scope_costs = {}
        local_candidates = generate_pool(
            self.bicliques.index,
            self.graphs,
            self.scenario.users,
            self.scenario.objects,
            self.current_rules,
            active_demand,
            current_batch=batch_id,
            config=self.config.candidate,
            semantic_cache=self.semantic_cache,
            diagnostics=generation_diagnostics,
            promoted_records=list(self.promoted_records.values()), mode=self.config.candidate_pool_mode,
            risk_limit=self.config.max_expansion_risk,trace=self.config.completion_trace,costs=scope_costs,
            allow_single_subject_multi_object=self.config.q_single_subject_multi_object,
        )
        self.scope_cost_history.append(dict(batch=batch_id,**scope_costs))
        global_candidates = generate_pool(
            global_index,
            self.graphs,
            self.scenario.users,
            self.scenario.objects,
            self.current_rules,
            active_demand,
            current_batch=batch_id,
            config=self.config.candidate,
            semantic_cache=self.semantic_cache,
            promoted_records=list(self.promoted_records.values()),mode=self.config.candidate_pool_mode,
            risk_limit=self.config.max_expansion_risk,trace=False,
            allow_single_subject_multi_object=self.config.q_single_subject_multi_object,
        ) if self.config.diagnostics else local_candidates
        local_keys = {candidate.key for candidate in local_candidates}
        global_keys = {candidate.key for candidate in global_candidates}
        candidate_recall = (
            len(local_keys & global_keys) / len(global_keys) if global_keys else 1.0
        ) if self.config.diagnostics else None
        selected_candidates = (
            global_candidates
            if self.config.maintenance_mode == "global_recompute"
            else local_candidates
        )
        priority_id = None
        if self.config.review_queue:
            selected_candidates, priority_id = self.review_queue.merge(selected_candidates,
                self._policy_semantics(self.current_rules), {r.request.permission for r in active_demand},
                self.scenario.users, self.scenario.objects, self.semantic_cache, batch_id,
                self.config.max_expansion_risk, graph_store=self.graphs)
        if self.config.candidate.new_allow_evidence:
            from .completion import refresh_evidence
            refresh_evidence(selected_candidates, active_demand, self._policy_semantics(self.current_rules),
                self.scenario.users, self.scenario.objects, self.semantic_cache, batch_id)
        if self.candidate_calibrator is not None:
            selected_candidates = rank_candidates(
                selected_candidates,
                self.config.candidate,
                calibrator=self.candidate_calibrator,
                current_batch=batch_id,
            )
        if self.config.review_queue:
            priority_id = self.review_queue.priority(selected_candidates, batch_id)
        scored = perf_counter()
        if generation_diagnostics is not None:
            self.candidate_generation.append(dict(batch_id=batch_id, **generation_diagnostics))

        frame = None
        if self.config.completion_trace:
            from .completion import operational_candidate
            frame = dict(batch_id=batch_id, generation=generation_diagnostics,
                records=[dict(id=r.request.request_id,batch=r.request.batch_id,
                     permission=r.request.permission,decision=r.decision.value) for r in records],
                promoted=[r.request.request_id for r in triage_result.promoted],
                active=[r.request.request_id for r in active_demand],
                graph_permissions=[(self.graphs.subject_id(l if g.nodes[l]['bipartite']==0 else r),
                    self.graphs.object_id(r if g.nodes[r]['bipartite']==1 else l),a)
                    for a,g in sorted(self.graphs.graphs.items()) for l,r in sorted(g.edges)],
                candidates=[operational_candidate(c) for c in selected_candidates],priority_id=priority_id)
            if self.evidence_admission is not None:
                frame['mining_evidence'] = dict(mode='initial_gap',
                    initial_policy_sha256=self.evidence_admission.initial_policy_sha256,
                    catalogue_sha256=self.evidence_admission.catalogue_sha256,
                    structural_promoted_count=len(self.promoted_records), outstanding_count=len(active_demand),
                    covered_structural_count=len(self.promoted_records)-len(active_demand))
        ground_truth_rules = self.scenario.ground_truth_rules(batch_id)
        current_before_review = list(self.current_rules)
        ground_truth_semantics = self.evaluation_semantic_cache.policy(ground_truth_rules,self.scenario.users,self.scenario.objects)
        current_semantics = self._policy_semantics(current_before_review)
        oracle_labels = {}
        candidate_semantics = {}
        change_matches: dict[str, list[int]] = {}
        initial_evidence = {}
        for candidate in selected_candidates:
            candidate_cover = self.evaluation_semantic_cache.rule(candidate.rule,self.scenario.users,self.scenario.objects)
            candidate_semantics[candidate.candidate_id] = candidate_cover
            candidate_new_allow = candidate_cover - current_semantics
            oracle_labels[candidate.candidate_id] = bool(
                candidate_new_allow and candidate_new_allow.issubset(ground_truth_semantics)
            )
            if self.config.diagnostics:
                requested = {r.request.permission for r in active_demand}
                initial_evidence[candidate.candidate_id] = dict(
                    initial_new_allow=len(candidate_new_allow),
                    initial_observed_expansion_ratio=(len(candidate_new_allow-requested) / len(candidate_new_allow)
                                                      if candidate_new_allow else None),
                    initial_true_invalid_fraction=(len(candidate_new_allow-ground_truth_semantics) / len(candidate_new_allow)
                                                   if candidate_new_allow else None),
                )
            change_matches[candidate.candidate_id] = [
                change.batch_id
                for change in self.scenario.changes
                if change.added_rule is not None
                and change.batch_id <= batch_id
                and candidate_new_allow
                and candidate_new_allow.issubset(self._rule_semantics(change.added_rule))
            ] if self.config.diagnostics else []
        labelled = perf_counter()
        selection_log = []
        selection_seconds = 0.0
        select_candidate = None
        stop_candidate = None
        stop_log = {}
        if self.config.review_selection_mode == 'source_alternating_5_5':
            from .review_selection import choose_source
            origins = dict(generation_diagnostics['candidate_origins'])
            def select_candidate(pool, feedback_index):
                nonlocal selection_seconds
                started = perf_counter()
                choice = choose_source(tuple(c.candidate_id for c in pool), origins, feedback_index)
                if self.config.completion_trace:
                    selection_log.append(choice)
                selection_seconds += perf_counter() - started
                return choice['candidate_id']
        if self.config.review_selection_mode == 'q_global':
            from .qreview_selection import choose_q
            def select_candidate(pool, feedback_index, public_counts):
                nonlocal selection_seconds
                started = perf_counter()
                if self.config.use_approval_ranker:
                    from .approval_review import choose_approval
                    choice = choose_approval(pool, public_counts, feedback_index, trace=self.config.completion_trace)
                else:
                    choice = choose_q(pool, public_counts, feedback_index, trace=self.config.completion_trace)
                if self.config.completion_trace:
                    selection_log.append(choice)
                selection_seconds += perf_counter() - started
                return choice['candidate_id']
        if self.config.stop_low_approval:
            from .approval_review import defer_choice
            def stop_candidate(pool, feedback_index, public_counts):
                choice = defer_choice(pool, public_counts, feedback_index, trace=self.config.completion_trace)
                if choice is None:
                    return False
                choice.pop('feedback_position')
                stop_log.update(choice, after_feedback=feedback_index, threshold_probability=0.5, minimum_feedback=1,
                                reason='max_quantized_approval_logit_negative')
                return True
        if self.config.review_mode == "oracle":
            review = oracle_review(
                selected_candidates,
                self.current_rules,
                ground_truth_rules,
                self.scenario.users,
                self.scenario.objects,
                self.config.review_top_k,
                semantic_cache=self.semantic_cache,
                oracle_cache=self.reviewer_semantic_cache,
                budget_aware=self.config.budget_aware_review,
                requested={r.request.permission for r in active_demand},
                max_expansion_risk=self.config.max_expansion_risk,
                efficient=self.config.efficient_review,
                select_candidate=select_candidate,
                stop_candidate=stop_candidate,
                selector_uses_public_counts=self.config.review_selection_mode == 'q_global',
                priority_id=priority_id,
                rerank=lambda pool: self._completion_rerank(
                    pool, active_demand, batch_id,
                ) if self.config.candidate.new_allow_evidence else rank_candidates(
                    pool, self.config.candidate,
                    calibrator=deepcopy(self.candidate_calibrator), current_batch=batch_id,
                ),
            )
        elif self.config.review_mode == "auto_reject":
            rejected = tuple(selected_candidates[:self.config.review_top_k])
            review = ReviewResult(len(rejected), (), rejected)
        else:
            review = ReviewResult(0, (), ())
        self.review_selection_history.append(dict(batch=batch_id, selection_seconds=selection_seconds,
            decisions=selection_log))
        self.review_sequence_history.append(dict(batch=batch_id,review_order=list(review.review_order),outcomes=dict(review.outcomes)))
        if frame is not None:
            frame.update(outcomes=review.outcomes,review_order=list(review.review_order))
            frame['review_selection'] = selection_log
            if self.config.stop_low_approval:
                frame['review_stop'] = dict(stop_log)
            self.completion_frames.append(frame)
        if self.config.review_queue:
            self.review_queue.finish(selected_candidates, review.outcomes,
                self._policy_semantics(self.current_rules),{r.request.permission for r in active_demand},
                self.scenario.users,self.scenario.objects,self.semantic_cache)
        self.review_outcomes.update(review.outcomes.values())
        if review.approved:
            self.policy_version += 1
        approved_ids = {candidate.candidate_id for candidate in review.approved}
        rejected_ids = {candidate.candidate_id for candidate in review.rejected}
        current_after_review_semantics = set(current_semantics)
        for approved_candidate in review.approved:
            current_after_review_semantics.update(self._rule_semantics(approved_candidate.rule))
        reviewed_at = perf_counter()
        compacted_candidate_ids: set[str] = set()
        if review.approved and self.config.semantic_subsumption:
            compaction = compact_semantically_subsumed(
                self.current_rules,
                self.scenario.users,
                self.scenario.objects,
                semantic_cache=self.semantic_cache,
                union_subsumption=self.config.union_subsumption,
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
        compacted_at = perf_counter()
        if review.approved and self.config.extended_compaction:
            stats = compact_extended(self.current_rules, self.scenario.users, self.scenario.objects,
                                     semantic_cache=self.semantic_cache)
            self.compaction_history.append(dict(batch_id=batch_id, **stats))
            compacted_at = perf_counter()
        if self.config.diagnostics:
            self._trace_holdouts(
            batch_id=batch_id,
            records=records,
            denied=denied,
            promoted=triage_result.promoted,
            candidates=selected_candidates,
            candidate_semantics=candidate_semantics,
            current_before=current_semantics,
            current_after=current_after_review_semantics,
            approved_ids=approved_ids,
            reviewed_ids=approved_ids | rejected_ids,
            ground_truth=ground_truth_semantics,
            )
        for rank, candidate in enumerate(selected_candidates if self.config.diagnostics else [], start=1):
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
                else "not_reviewed"
            )
            self.candidate_events.append({
                "batch_id": batch_id,
                "rank": rank,
                "candidate_id": candidate.candidate_id,
                "kind": candidate.kind,
                "action": next(iter(candidate.rule.actions)),
                "subject_conditions": repr(tuple(
                    (name, tuple(sorted(values)))
                    for name, values in candidate.rule.subject_conditions
                )),
                "object_conditions": repr(tuple(
                    (name, tuple(sorted(values)))
                    for name, values in candidate.rule.object_conditions
                )),
                "support": candidate.support,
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
                "oracle_valid": oracle_labels[candidate.candidate_id],
                "candidate_class": candidate_class,
                "structural_signature": signature,
                "canonical_signature": canonical_signature,
                "matched_change_batches": ";".join(
                    map(str, change_matches[candidate.candidate_id])
                ),
                "review_decision": decision,
                "review_outcome": review.outcomes.get(candidate.candidate_id, decision),
                "review_order": (review.review_order.index(candidate.candidate_id) + 1
                                 if candidate.candidate_id in review.review_order else None),
                **initial_evidence[candidate.candidate_id],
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

        traced_at = perf_counter()
        precision, recall, f1 = semantic_set_quality(
            current_after_review_semantics,
            ground_truth_semantics,
        )
        equivalence = self.bicliques.equivalence(global_index)
        biclique_recall = (
            sum(equivalence.values()) / len(equivalence) if equivalence else 1.0
        ) if self.config.diagnostics else None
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
        if self.evidence_admission is not None:
            self.evidence_admission.validate_context(initial_rules=self.scenario.initial_policy(),
                users=self.scenario.users, objects=self.scenario.objects, current_rules=self.current_rules)
        evaluated_at = perf_counter()
        self.cache_accounting_history.append(dict(batch=batch_id,algorithm=self.semantic_cache.info(),
            evaluation=self.evaluation_semantic_cache.info(),reviewer=self.reviewer_semantic_cache.info()))
        return BatchMetrics(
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
            promoted_precision=(label_precision(triage_result.promoted)
                if self.evidence_admission is None else None),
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
            triage_true_positive=triage_true_positive if self.evidence_admission is None else None,
            triage_precision=(
                triage_true_positive / len(triage_result.promoted)
                if triage_result.promoted else 0.0
            ) if self.evidence_admission is None else None,
            review_true_positive=review_true_positive,
            review_precision=(
                review_true_positive / review.reviewed if review.reviewed else 0.0
            ),
            recovery_latency_batches=recovery.recovery_latency_batches,
            local_bicliques_cumulative=(
                self.bicliques.cumulative_bicliques_generated
            ),
            preparation_seconds=prepared - started,
            triage_seconds=triaged - prepared,
            scoring_seconds=scored - mined,
            review_seconds=reviewed_at - labelled,
            compaction_seconds=compacted_at - reviewed_at,
            evaluation_seconds=(labelled - scored) + (evaluated_at - traced_at),
            diagnostic_seconds=traced_at - compacted_at,
            processing_seconds=(evaluated_at - started) - (traced_at - compacted_at),
            mining_seconds=mined-triaged,
            policy_wsc=sum(r.complexity for r in self.current_rules),
            enumeration_truncated=self.bicliques.diagnostics["truncated"],
            graph_edges_pruned=sum(removed.values()),
            deletion_rebuilds=self.bicliques.last_deletion_rebuilds if self.config.maintenance_mode == "local" or self.config.diagnostics else len(removed),
            deletion_rebuild_seconds=self.bicliques.last_deletion_seconds if self.config.maintenance_mode == "local" or self.config.diagnostics else 0.0,
            target_coverage_macro=recovery.target_coverage_macro,
            target_coverage_micro=recovery.target_coverage_micro,
            target_residual_permissions=recovery.target_residual_permissions,
        )

    def _completion_rerank(self, pool, records, batch):
        from .completion import refresh_evidence
        refresh_evidence(pool, records, self._policy_semantics(self.current_rules),
            self.scenario.users,self.scenario.objects,self.semantic_cache,batch)
        return rank_candidates(pool,self.config.candidate,calibrator=deepcopy(self.candidate_calibrator),current_batch=batch)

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
            before = self.evaluation_semantic_cache.policy(
                self.scenario.ground_truth_rules(change.batch_id - 1),self.scenario.users,self.scenario.objects)
            delta = self.evaluation_semantic_cache.rule(rule,self.scenario.users,self.scenario.objects) - before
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
        records,
        denied,
        promoted,
        candidates,
        candidate_semantics,
        current_before,
        current_after,
        approved_ids,
        reviewed_ids,
        ground_truth,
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
                if not new_allow.issubset(ground_truth):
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
            evidence = self.target_evidence[target["target_id"]].update(
                batch_id, injection_batch, semantics, records, promoted, current_after,
                policy_version=(records[0].policy_version if records else self.policy_version),
            )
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
                **evidence,
                # Legacy stalled_at is a within-batch classifier. Keep it for
                # compatibility while reporting independent cumulative flags.
                "failure_never_observed": active and not evidence["cumulative_observed_unique"],
                "failure_never_promoted": active and bool(evidence["cumulative_denied_unique"])
                    and not evidence["cumulative_promoted_unique"],
                "failure_pool_incomplete": active and bool(missing_before)
                    and not missing_before.issubset(candidate_union),
                "failure_review_budget": active and bool(missing_before)
                    and missing_before.issubset(candidate_union)
                    and not missing_before.issubset(reviewed_union),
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
