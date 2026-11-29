"""Meaning and invariance of frozen-P0 structural evidence."""
from copy import deepcopy
from dataclasses import replace
from itertools import product
import unittest

from src.incremental.candidates import CandidateConfig, generate_candidates
from src.incremental.demand_graph import DemandGraphStore
from src.incremental.evidence import FrozenEvidenceAdmission, structural_snapshot
from src.incremental.evolution import EvolutionConfig, EvolutionScenario, PolicyChange
from src.incremental.local_biclique import LocalBicliqueMaintainer
from src.incremental.models import AuthorizationDecisionRecord, AuthorizationRequest, Decision, GroundTruthLabel
from src.incremental.pipeline import IncrementalExperiment, PipelineConfig
from src.incremental.policy import PolicyRule, SemanticCache
from src.incremental.replay import ReplayScenario
from src.incremental.triage import DeniedDecisionTriage, TriageConfig


def rule(identity, action="read", department="A"):
    return PolicyRule(identity, (("department", frozenset({department})),),
                      (("type", frozenset({"doc"})),), frozenset({action}))


def catalogues():
    return ({"u1": {"department": "A"}, "u2": {"department": "A"}},
            {"o1": {"type": "doc"}, "o2": {"type": "doc"}})


def record(identity, users, objects, subject="u1", obj="o1", action="read", batch=0,
           decision=Decision.DENY, label=GroundTruthLabel.CORRECT_DENY):
    return AuthorizationDecisionRecord(
        AuthorizationRequest(str(identity), batch, int(identity), subject, obj, action,
                             dict(users[subject]), dict(objects[obj])), decision, 0,
        ground_truth_label=label)


def small_scenario():
    users, objects = catalogues()
    p0, target = rule("p0", "write"), rule("target")
    source = EvolutionScenario(users, objects, [p0], [PolicyChange(0, added_rule=target)],
                               EvolutionConfig(total_batches=2, requests_per_batch=4))
    tape = [dict(index=b * 4 + i, subject=u, object=o, action="read", truth_permit=True)
            for b in range(2) for i, (u, o) in enumerate(product(users, objects))]
    return source, tape, target


def config(mode="initial_gap", **kwargs):
    return PipelineConfig(mining_evidence_mode=mode, completion_trace=True, diagnostics=False,
                          triage=TriageConfig(mode="no_triage"), review_mode="none", **kwargs)


class FrozenAdmissionTests(unittest.TestCase):
    def setUp(self):
        self.users, self.objects = catalogues()
        self.p0 = [rule("p0", "write")]
        self.state = FrozenEvidenceAdmission(self.p0, self.users, self.objects)

    def decisions(self, records, **kwargs):
        return self.state.admission_decisions(records, initial_rules=kwargs.get("initial_rules", self.p0),
            users=kwargs.get("users", self.users), objects=kwargs.get("objects", self.objects),
            current_rules=kwargs.get("current_rules", self.p0))

    def test_actual_permit_can_be_admitted_without_changing_operational_record(self):
        r = record(1, self.users, self.objects, decision=Decision.PERMIT)
        before = deepcopy(r)
        self.assertEqual(Decision.DENY, self.decisions([r])["1"])
        promoted = DeniedDecisionTriage(TriageConfig(mode="no_triage")).process(
            [r], admission_decisions={"1": Decision.DENY}).promoted
        self.assertEqual((r,), promoted)
        self.assertEqual(before, r)
        self.assertIs(Decision.PERMIT, promoted[0].decision)
        self.assertIs(GroundTruthLabel.CORRECT_DENY, promoted[0].ground_truth_label)

    def test_p0_permitted_observation_is_excluded(self):
        r = record(1, self.users, self.objects, action="write", decision=Decision.PERMIT)
        admitted = self.decisions([r])
        self.assertIs(Decision.PERMIT, admitted["1"])
        self.assertFalse(DeniedDecisionTriage(TriageConfig(mode="no_triage")).process(
            [r], admission_decisions=admitted).promoted)

    def test_duplicate_id_does_not_inflate_graph_or_baseline_evaluations(self):
        r = record(1, self.users, self.objects)
        admitted = self.decisions([r, r])
        triage = DeniedDecisionTriage(TriageConfig(mode="no_triage"))
        promoted = triage.process([r, r], admission_decisions=admitted).promoted
        store = DemandGraphStore(); store.upsert(promoted)
        self.assertEqual(1, store.evidence("read", "u::u1", "r::o1")["count"])
        self.assertFalse(triage.process([r], admission_decisions=self.decisions([r])).promoted)
        self.assertEqual(1, self.state.stats()["baseline_evaluations"])

    def test_distinct_event_ids_for_same_permission_retain_support(self):
        records = [record(i, self.users, self.objects) for i in [1, 2]]
        triage = DeniedDecisionTriage(TriageConfig(mode="no_triage"))
        store = DemandGraphStore()
        store.upsert(triage.process(records, admission_decisions=self.decisions(records)).promoted)
        edge = store.evidence("read", "u::u1", "r::o1")
        self.assertEqual(2, edge["count"])
        self.assertEqual({"1", "2"}, edge["request_ids"])

    def test_conflicting_reused_id_is_rejected_even_across_calls(self):
        self.decisions([record(1, self.users, self.objects)])
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            self.decisions([record(1, self.users, self.objects, obj="o2")])

    def test_missing_admission_and_invalid_mapping_fail_explicitly(self):
        r = record(1, self.users, self.objects)
        triage = DeniedDecisionTriage()
        with self.assertRaisesRegex(ValueError, "Missing"):
            triage.process([r], admission_decisions={})
        with self.assertRaisesRegex(ValueError, "Decision"):
            triage.process([r], admission_decisions={"1": "Deny"})

    def test_catalogue_change_fails_before_admission(self):
        users = deepcopy(self.users); users["u1"]["department"] = "B"
        with self.assertRaisesRegex(ValueError, "catalogue changed"):
            self.decisions([], users=users)

    def test_observation_attribute_change_fails_explicitly(self):
        r = record(1, self.users, self.objects)
        r = replace(r, request=replace(r.request, subject_attributes={"department": "B"}))
        with self.assertRaisesRegex(ValueError, "attributes"):
            self.decisions([r])

    def test_p0_change_fails_and_internal_tuple_is_guarded(self):
        with self.assertRaisesRegex(ValueError, "P0 changed"):
            self.decisions([], initial_rules=[])
        self.state.initial_rules = ()
        with self.assertRaisesRegex(ValueError, "P0 was modified"):
            self.decisions([])

    def test_removing_any_previously_deployed_permissions_fails(self):
        learned = self.p0 + [rule("learned")]
        self.decisions([], current_rules=learned)
        with self.assertRaisesRegex(ValueError, "additive"):
            self.decisions([], current_rules=self.p0)

    def test_correct_deny_evidence_is_not_a_confirmed_authorization_label(self):
        r = record(1, self.users, self.objects, label=GroundTruthLabel.CORRECT_DENY)
        self.assertEqual(Decision.DENY, self.decisions([r])["1"])
        self.assertIs(GroundTruthLabel.CORRECT_DENY, r.ground_truth_label)
        self.assertFalse(hasattr(self.state, "ground_truth"))
        self.assertFalse(hasattr(self.state, "targets"))


class EvidencePipelineTests(unittest.TestCase):
    def experiment(self, mode="initial_gap", **kwargs):
        source, tape, target = small_scenario()
        return IncrementalExperiment(ReplayScenario(source, tape, 4), config(mode, **kwargs)), target

    def test_evidence_is_invariant_to_learned_policy_trajectory(self):
        late, target = self.experiment(); early, _ = self.experiment()
        late.process_batch(0); early.process_batch(0)
        early.current_rules.append(target)
        a, b = late.process_batch(1), early.process_batch(1)
        left, right = late.evidence_history[1], early.evidence_history[1]
        for key in ["admission_ids", "promoted_ids", "graph", "bicliques", "graph_sha256", "biclique_index_sha256"]:
            self.assertEqual(left[key], right[key], key)
        self.assertEqual(0, a.permits)
        self.assertEqual(4, b.permits)
        self.assertTrue(late._active_demand_records())
        self.assertFalse(early._active_demand_records())
        self.assertEqual(8, right["covered_structural_count"])
        self.assertEqual(0, b.candidate_count)
        self.assertTrue(all(r["operational_decision"] == "Permit" and r["initial_decision"] == "Deny"
                            for r in right["records"]))

    def test_m0_operational_lane_remains_trajectory_dependent(self):
        late, target = self.experiment("current_deny"); early, _ = self.experiment("current_deny")
        late.process_batch(0); early.process_batch(0); early.current_rules.append(target)
        late.process_batch(1); early.process_batch(1)
        self.assertNotEqual(structural_snapshot(late.graphs, late.bicliques.index)["graph_sha256"],
                            structural_snapshot(early.graphs, early.bicliques.index)["graph_sha256"])
        self.assertFalse(late.evidence_history)

    def test_label_changes_do_not_change_admission_graph_or_candidates(self):
        first, _ = self.experiment(); second, _ = self.experiment()
        generate = second.scenario.generate_batch
        second.scenario.generate_batch = lambda *a, **k: [replace(r, ground_truth_label=GroundTruthLabel.OVER_PERMIT)
                                                         for r in generate(*a, **k)]
        first.run(); second.run()
        self.assertEqual(first.evidence_history, second.evidence_history)
        self.assertEqual(first.completion_frames, second.completion_frames)

    def test_triage_operational_precision_is_not_reused_for_structural_lane(self):
        experiment, _ = self.experiment(); result = experiment.run()
        self.assertIsNone(result.summary["triage_precision"])
        self.assertTrue(all(b.promoted_precision is None and b.triage_precision is None
                            and b.triage_true_positive is None for b in result.batches))
        m0, _ = self.experiment("current_deny")
        self.assertIsInstance(m0.run().summary["triage_precision"], float)

    def test_trace_toggle_preserves_policy_and_review(self):
        source, tape, _ = small_scenario(); outputs = []
        for trace in [False, True]:
            cfg = replace(config(), completion_trace=trace, review_mode="oracle", budget_aware_review=True,
                          candidate=CandidateConfig(scoring_mode="ahp"))
            exp = IncrementalExperiment(ReplayScenario(source, tape, 4), cfg)
            result = exp.run(); outputs.append(result)
            self.assertEqual(2 if trace else 0, len(exp.evidence_history))
            self.assertTrue(all(b.reviewed <= 10 for b in result.batches))
            self.assertEqual(1., result.summary["final_policy_precision"])
        self.assertEqual(outputs[0].policy_snapshots, outputs[1].policy_snapshots)
        self.assertEqual(outputs[0].review_outcomes, outputs[1].review_outcomes)

    def test_local_global_graphs_policies_and_reviews_match(self):
        source, tape, _ = small_scenario(); outputs = []
        for maintenance in ["local", "global_recompute"]:
            exp = IncrementalExperiment(ReplayScenario(source, tape, 4), replace(config(),
                maintenance_mode=maintenance, review_mode="oracle", budget_aware_review=True,
                semantic_subsumption=True, union_subsumption=True, extended_compaction=True,
                candidate=CandidateConfig(scoring_mode="ahp")))
            result = exp.run(); outputs.append((result.policy_snapshots, exp.completion_frames))
        self.assertEqual(outputs[0], outputs[1])

    def test_invalid_modes_and_pruned_graph_configuration_fail(self):
        source, tape, _ = small_scenario()
        for cfg in [replace(config(), mining_evidence_mode="unknown"), replace(config(), demand_graph_mode="uncovered")]:
            with self.assertRaises(ValueError):
                IncrementalExperiment(ReplayScenario(source, tape, 4), cfg)

    def test_empty_outstanding_demand_cannot_generate_extra_proposals(self):
        exp, target = self.experiment(); exp.current_rules.append(target)
        result = exp.run()
        self.assertTrue(all(b.candidate_count == 0 and b.reviewed == 0 for b in result.batches))
        self.assertTrue(exp.graphs.graphs)
        self.assertTrue(all(h["outstanding_count"] == 0 for h in exp.evidence_history))

    def test_more_edges_can_remove_a_previously_maximal_source(self):
        users, objects = catalogues(); graph = DemandGraphStore(); index = LocalBicliqueMaintainer(2)
        first = [record(i, users, objects, subject=u, obj="o1") for i, u in enumerate(users)]
        index.update(graph.graphs, graph.upsert(first))
        old = set(index.index["read"])
        extra = [record(i + 2, users, objects, subject=u, obj="o2") for i, u in enumerate(users)]
        index.update(graph.graphs, graph.upsert(extra))
        self.assertTrue(old)
        self.assertTrue(old.isdisjoint(index.index["read"]))
        expected, _ = index.global_recompute(graph.graphs)
        self.assertEqual(expected, index.index)


if __name__ == "__main__":
    unittest.main()
