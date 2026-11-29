from dataclasses import replace
import unittest

from src.incremental.diagnostics import TargetEvidence, policy_cost
from src.incremental.models import AuthorizationRequest, AuthorizationDecisionRecord, Decision, GroundTruthLabel
from src.incremental.policy import PolicyRule
from src.incremental.metrics import HeldoutRecoveryTracker
from src.incremental.compaction import compact_extended, simplify_candidate
from src.incremental.policy import policy_semantics


def record(batch, subject="u", decision=Decision.DENY):
    return AuthorizationDecisionRecord(
        AuthorizationRequest(str(batch), batch, batch, subject, "o", "read"),
        decision, 0, (), GroundTruthLabel.UNMET_DEMAND,
    )


class EvidenceTests(unittest.TestCase):
    def test_empty_last_batch_does_not_erase_observed_history(self):
        target = frozenset({("u", "o", "read"), ("v", "o", "read")})
        state = TargetEvidence()
        first = state.update(1, 1, target, [record(1)], [record(1)], {("u", "o", "read")})
        last = state.update(2, 1, target, [], [], {("u", "o", "read")})
        self.assertEqual(1, last["cumulative_observed_unique"])
        self.assertFalse(last["never_observed_since_activation"])
        self.assertTrue(last["no_observation_this_batch"])
        self.assertEqual(1, last["residual_permissions"])
        self.assertEqual(0, first["latency_50"])
        self.assertIsNone(last["latency_100"])

    def test_delayed_promotion_cannot_count_pre_activation_events(self):
        target = frozenset({("u", "o", "read")})
        state = TargetEvidence()
        state.update(0, 1, target, [record(0)], [], set())
        result = state.update(2, 1, target, [], [record(0)], set())
        self.assertEqual(0, result["cumulative_promoted_unique"])
        self.assertTrue(result["never_observed_since_activation"])

    def test_duplicates_and_permitted_events_count_correctly(self):
        target = frozenset({("u", "o", "read")})
        state = TargetEvidence()
        r = record(2, decision=Decision.PERMIT)
        result = state.update(2, 2, target, [r, r], [], set(target))
        self.assertEqual(2, result["cumulative_valid_target_records"])
        self.assertEqual(1, result["cumulative_observed_unique"])
        self.assertEqual(0, result["cumulative_denied_unique"])
        self.assertEqual(0, result["latency_100"])

    def test_policy_epoch_does_not_reset_activation_history(self):
        target = frozenset({("u", "o", "read"), ("v", "o", "read")})
        state=TargetEvidence()
        state.update(1,1,target,[record(1)],[],set(),policy_version=0)
        result=state.update(2,1,target,[record(2,"v")],[],set(),policy_version=1)
        self.assertEqual(2,result["cumulative_observed_unique"])
        self.assertEqual(1,result["observed_unique_since_policy_change"])

    def test_wsc_components_match_actual_cost_and_source(self):
        a = PolicyRule("a", (("team", frozenset({"x", "y"})),), (), frozenset({"r", "w"}))
        b = replace(a, rule_id="b", source="accepted")
        rows = policy_cost([a, b])
        self.assertEqual(8, sum(r["wsc"] for r in rows))
        self.assertEqual([4, 4, 0], [r["wsc"] for r in rows])

    def test_partial_macro_and_union_micro_do_not_double_count_overlap(self):
        a, b, c = ("a", "o", "r"), ("b", "o", "r"), ("c", "o", "r")
        tracker = HeldoutRecoveryTracker([(0, frozenset({a,b})), (1, frozenset({b,c}))])
        first = tracker.snapshot_semantics(0, {a,b})
        last = tracker.snapshot_semantics(1, {a,b})
        self.assertEqual(1, first.target_coverage_micro)
        self.assertEqual(0.75, last.target_coverage_macro)
        self.assertAlmostEqual(2/3, last.target_coverage_micro)
        self.assertEqual(1, last.target_residual_permissions)

    def test_instrumentation_preserves_all_decisions(self):
        from pathlib import Path
        from src.incremental.evolution import EvolutionScenario, EvolutionConfig
        from src.incremental.replay import ReplayScenario, build_tape
        from src.incremental.pipeline import IncrementalExperiment, PipelineConfig
        from src.incremental.candidates import CandidateConfig
        data = Path(__file__).resolve().parents[1]/"datasets/abac-datasets/university.abac"
        source = EvolutionScenario.from_abac_file(data, EvolutionConfig(seed=201), holdout_count=2)
        tape = build_tape(source)
        results = []
        for diagnostics in (False, True):
            result = IncrementalExperiment(ReplayScenario(source,tape,120), PipelineConfig(
                diagnostics=diagnostics, budget_aware_review=True, semantic_subsumption=True,
                union_subsumption=True, candidate=CandidateConfig(scoring_mode="ahp"),
            )).run()
            results.append(result)
        self.assertEqual([r.canonical_key for r in results[0].current_rules],
                         [r.canonical_key for r in results[1].current_rules])
        for k in ("total_reviewed", "total_approved", "final_policy_wsc", "heldout_recovery_rate"):
            self.assertEqual(results[0].summary[k], results[1].summary[k])
        self.assertEqual(8, len(results[1].policy_snapshots))

    def test_extended_compaction_preserves_exact_semantics_and_initial_rules(self):
        users={"u":{"dept":"a","site":"x"},"v":{"dept":"b","site":"y"}}
        objects={"o":{"kind":"document"}}
        initial=PolicyRule("p0",(("dept",frozenset({"b"})),),(),frozenset({"read"}))
        rule=PolicyRule("n",(("dept",frozenset({"a"})),("site",frozenset({"x"}))),
                        (("kind",frozenset({"document"})),),frozenset({"read"}),source="accepted")
        policy=[initial,rule,replace(rule,rule_id="w",actions=frozenset({"write"}))]
        before=policy_semantics(policy,users,objects)
        stats=compact_extended(policy,users,objects)
        self.assertEqual(before,policy_semantics(policy,users,objects))
        self.assertIn(initial,policy)
        self.assertEqual(1,stats["merged_rules"])
        self.assertGreater(stats["removed_conjuncts"],0)
        self.assertLess(stats["wsc_after"],stats["wsc_before"])

    def test_extended_compaction_does_not_drop_necessary_conjunct(self):
        users={"u":{"dept":"a","site":"x"},"v":{"dept":"b","site":"x"},
               "w":{"dept":"a","site":"y"}}
        objects={"o":{}}
        rule=PolicyRule("r",(("dept",frozenset({"a"})),("site",frozenset({"x"}))),
                        (),frozenset({"read"}),source="accepted")
        policy=[rule]
        stats=compact_extended(policy,users,objects)
        self.assertEqual(0,stats["removed_conjuncts"])
        self.assertEqual([rule],policy)

    def test_candidate_simplification_is_catalog_semantic_not_oracle_based(self):
        from src.incremental.policy import SemanticCache
        users={"u":{"dept":"a","alias":"a"},"v":{"dept":"b","alias":"b"}}
        objects={"o":{"type":"document"}}
        rule=PolicyRule("r",(("dept",frozenset({"a"})),("alias",frozenset({"a"}))),
                        (("type",frozenset({"document"})),),frozenset({"read"}),source="candidate")
        simple=simplify_candidate(rule,users,objects,SemanticCache())
        self.assertEqual(policy_semantics([rule],users,objects),policy_semantics([simple],users,objects))
        self.assertLess(simple.complexity,rule.complexity)

    def test_factorized_static_equality_matches_cartesian_semantics(self):
        from itertools import combinations
        from src.incremental.policy import SemanticCache
        users={"a":{"x":"1","alias":"1"},"b":{"x":"2","alias":"2"}}
        objects={"o":{"y":"1"},"p":{"y":"2"}}
        rules=[]
        for side,values in (((),()),((("x",frozenset({"1"})),),()),
                            ((("alias",frozenset({"1"})),),()),
                            ((("x",frozenset({"missing"})),),()),
                            ((),(("y",frozenset({"missing"})),)),
                            ((),(("y",frozenset({"1"})),))):
            rules.append(PolicyRule("r",side,values,frozenset({"read"})))
        cache=SemanticCache()
        for a,b in combinations(rules,2):
            self.assertEqual(cache.rule(a,users,objects)==cache.rule(b,users,objects),
                             cache.static_signature(a,users,objects)==cache.static_signature(b,users,objects))

    def test_simplification_cache_preserves_identity_and_invalidates_by_catalog(self):
        from src.incremental.policy import SemanticCache
        users={"u":{"x":"a","alias":"a"},"v":{"x":"b","alias":"b"}}
        objects={"o":{}}
        rule=PolicyRule("r",(("x",frozenset({"a"})),("alias",frozenset({"a"}))),(),frozenset({"read"}))
        cache=SemanticCache()
        first=simplify_candidate(rule,users,objects,cache)
        again=simplify_candidate(replace(rule,rule_id="other",source="accepted"),users,objects,cache)
        self.assertEqual(first.canonical_key,again.canonical_key)
        self.assertEqual(("other","accepted"),(again.rule_id,again.source))
        self.assertEqual(1,cache.transform_hits)
        users["w"]={"x":"a","alias":"b"}
        changed=simplify_candidate(rule,users,objects,cache,entity_version=1)
        self.assertEqual(policy_semantics([rule],users,objects),policy_semantics([changed],users,objects))
        cache.invalidate()
        self.assertFalse(cache.rule_transforms)


if __name__ == "__main__":
    unittest.main()
