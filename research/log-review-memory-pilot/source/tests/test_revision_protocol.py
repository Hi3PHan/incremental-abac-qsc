from dataclasses import replace
from itertools import product
from pathlib import Path
import unittest
from unittest.mock import patch

from src.abac_parser import Constraint
from src.incremental.policy import PolicyRule, rule_matches, rule_semantics, SemanticCache
from src.incremental.evolution import EvolutionConfig, EvolutionScenario
from src.incremental.replay import ReplayScenario, build_tape, tape_hash
from src.incremental.pipeline import IncrementalExperiment, PipelineConfig
from src.incremental.compaction import compact_semantically_subsumed
from src.incremental.review import oracle_review
from src.incremental.models import Candidate
from src.incremental.survival import discrete_survival, restricted_mean

DATA = Path(__file__).resolve().parents[1] / "datasets/abac-datasets/university.abac"


class RevisionProtocolTests(unittest.TestCase):
    def test_missing_attributes_fail_closed_for_every_operator(self):
        for op in ("eq", "contains", "elem_of", "superset"):
            rule = PolicyRule("r", (), (), frozenset({"read"}), (Constraint("dept", op, "dept"),))
            for left, right in (({}, {}), ({"dept": None}, {"dept": None}), ({"dept": "a"}, {})):
                self.assertFalse(rule_matches(rule, left, right, "read"))
        rule = PolicyRule("r", (("dept", frozenset({None})),), (), frozenset({"read"}))
        self.assertFalse(rule_matches(rule, {"dept": None}, {}, "read"))

    def scenario(self):
        return EvolutionScenario.from_abac_file(DATA, EvolutionConfig(seed=42), holdout_count=2)

    def test_tape_is_policy_independent_and_exactly_960(self):
        source = self.scenario()
        tape = build_tape(source)
        self.assertEqual(tape, build_tape(source))
        for size in (60, 120, 180, 240):
            scenario = ReplayScenario(source, tape, size)
            before, after = [], []
            sizes = []
            for batch in range(scenario.config.total_batches):
                a = scenario.generate_batch(batch, [], 0)
                b = scenario.generate_batch(batch, source.ground_truth_rules(7), 99)
                before.extend(r.request.permission for r in a)
                after.extend(r.request.permission for r in b)
                sizes.append(len(a))
            self.assertEqual(before, after)
            self.assertEqual(960, len(before))
            self.assertEqual(tape_hash(tape), scenario.request_hash)
            if size == 180:
                self.assertEqual([180, 180, 180, 180, 180, 60], sizes)

    def test_fast_semantics_matches_cartesian_evaluator(self):
        scenario = self.scenario()
        for rule in scenario.ground_truth_rules(7):
            expected = {(u, o, a) for u, o, a in product(scenario.users, scenario.objects, rule.actions)
                        if rule_matches(rule, scenario.users[u], scenario.objects[o], a)}
            self.assertEqual(expected, rule_semantics(rule, scenario.users, scenario.objects))
            self.assertEqual(expected, SemanticCache().rule(rule, scenario.users, scenario.objects))

    def test_survival_zero_latency_and_tied_censoring(self):
        obs = [dict(duration=0, event=1), dict(duration=2, event=1), dict(duration=2, event=0)]
        curve = discrete_survival(obs, 3)
        self.assertAlmostEqual(2/3, curve[0]["survival"])
        self.assertAlmostEqual(1/3, curve[2]["survival"])
        self.assertEqual(2, curve[2]["at_risk"])
        self.assertAlmostEqual(4/3, restricted_mean(obs, 2))

    def test_union_subsumption_and_initial_policy_protection(self):
        users = {"a": {"team": "x"}, "b": {"team": "y"}}
        objects = {"o": {}}
        whole = PolicyRule("whole", (), (), frozenset({"read"}), source="accepted")
        left = replace(whole, rule_id="left", subject_conditions=(("team", frozenset({"x"})),), source="existing")
        right = replace(left, rule_id="right", subject_conditions=(("team", frozenset({"y"})),))
        policy = [whole, left, right]
        result = compact_semantically_subsumed(policy, users, objects, union_subsumption=True)
        self.assertEqual((whole,), result.removed)
        self.assertEqual([left, right], policy)

    def test_redundancy_does_not_consume_review_budget(self):
        users, objects = {"u": {}}, {"o": {}}
        r1 = PolicyRule("r1", (), (), frozenset({"read"}))
        r2 = replace(r1, rule_id="r2", actions=frozenset({"write"}))
        candidates = [Candidate(str(i), rule, frozenset(), frozenset())
                      for i, rule in enumerate((r1, r1, r2))]
        current = []
        result = oracle_review(candidates, current, [r1, r2], users, objects, 2, budget_aware=True)
        self.assertEqual(2, len(result.approved))
        self.assertEqual(2, result.reviewed)
        self.assertEqual("redundant_skipped", result.outcomes["1"])

    def test_risk_filter_does_not_consult_ground_truth(self):
        users, objects = {"u": {}}, {"o": {}}
        rule = PolicyRule("r", (), (), frozenset({"read"}))
        candidate = Candidate("c", rule, frozenset(), frozenset())
        result = oracle_review([candidate], [], [rule], users, objects, 10,
                               budget_aware=True, requested=set(), max_expansion_risk=0.9)
        self.assertEqual(0, result.reviewed)
        self.assertEqual("risk_filtered", result.outcomes["c"])

    def test_isolated_local_does_not_run_global(self):
        source = EvolutionScenario.from_abac_file(DATA, EvolutionConfig(total_batches=3, requests_per_batch=30), holdout_count=1)
        scenario = ReplayScenario(source, build_tape(source), 30)
        experiment = IncrementalExperiment(scenario, PipelineConfig(diagnostics=False))
        with patch.object(experiment.bicliques, "global_recompute", side_effect=AssertionError("global ran")):
            result = experiment.run()
        self.assertIsNone(result.summary["mean_biclique_recall"])
        self.assertEqual(90, result.summary["total_records"])

    def test_isolated_global_does_not_run_local(self):
        source = EvolutionScenario.from_abac_file(DATA, EvolutionConfig(total_batches=3, requests_per_batch=30), holdout_count=1)
        scenario = ReplayScenario(source, build_tape(source), 30)
        experiment = IncrementalExperiment(scenario, PipelineConfig(diagnostics=False, maintenance_mode="global_recompute"))
        with patch.object(experiment.bicliques, "update", side_effect=AssertionError("local ran")):
            result = experiment.run()
        self.assertEqual(90, result.summary["total_records"])

    def test_paired_local_global_final_permissions_are_equal(self):
        source = self.scenario()
        tape = build_tape(source)
        results = []
        for mode in ("local", "global_recompute"):
            experiment = IncrementalExperiment(ReplayScenario(source, tape, 120),
                PipelineConfig(diagnostics=False, maintenance_mode=mode, budget_aware_review=True,
                               semantic_subsumption=True, union_subsumption=True))
            result = experiment.run()
            results.append((result.summary, experiment._policy_semantics(result.current_rules)))
        self.assertEqual(results[0][1], results[1][1])
        for metric in ("heldout_recovery_rate", "final_policy_wsc", "total_reviewed"):
            self.assertEqual(results[0][0][metric], results[1][0][metric])

    def test_cache_catalog_version_invalidation(self):
        rule = PolicyRule("r", (("dept", frozenset({"a"})),), (), frozenset({"read"}))
        users, objects = {"u": {"dept": "a"}}, {"o": {}}
        cache = SemanticCache()
        self.assertEqual({("u", "o", "read")}, cache.rule(rule, users, objects))
        users["u"]["dept"] = "b"
        self.assertEqual(set(), cache.rule(rule, users, objects, entity_version=1))
        cache.invalidate()
        self.assertEqual(set(), cache.rule(rule, users, objects))


if __name__ == "__main__":
    unittest.main()
