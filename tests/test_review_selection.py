from pathlib import Path
from unittest import TestCase

from src.abac_parser import Constraint
from src.incremental.candidates import CandidateConfig
from src.incremental.evolution import EvolutionConfig, EvolutionScenario
from src.incremental.metrics import HeldoutRecoveryTracker
from src.incremental.models import Candidate
from src.incremental.pipeline import IncrementalExperiment, PipelineConfig
from src.incremental.policy import PolicyRule, rule_semantics
from src.incremental.relational import RelationalConfig
from src.incremental.review import oracle_review
from src.incremental.selection import CounterexampleMemory, marginal_coverage_order


DATASET = Path(__file__).resolve().parents[1] / 'datasets/relational/ownership-membership-tenant.abac'


def candidate(name, constraints=(), score=1.0):
    rule = PolicyRule(name, (), (), frozenset({'read'}), constraints)
    return Candidate(name, rule, frozenset(), frozenset(), score=score)


class ReviewSelectionTests(TestCase):
    def test_existing_richer_policy_uses_exact_semantics_fallback(self):
        from src.incremental.semantic_index import SemanticIndex
        users = {'u1': {'skills': {'a', 'b'}, 'level': 3}, 'u2': {'skills': {'b'}, 'level': 1}}
        objects = {'o1': {'required': {'a'}, 'min_level': 2}, 'o2': {'required': set(), 'min_level': 1}}
        index = SemanticIndex(users, objects)
        for constraints in [
            (Constraint('skills', 'superset', 'required'),),
            (Constraint('level', 'geq', 'min_level'),),
            (Constraint('skills', 'superset', 'required'), Constraint('level', 'geq', 'min_level')),
        ]:
            rule = candidate('base', constraints).rule
            bitmap, _ = index.rule(rule)
            self.assertEqual(set(bitmap), rule_semantics(rule, users, objects))

    def test_greedy_shortlist_prefers_additional_demand(self):
        a, duplicate, new = [candidate(n, score=s) for n, s in [('a', 3), ('dup', 2), ('new', 1)]]
        sem = {'a': {1, 2}, 'dup': {1, 2}, 'new': {3}}
        ordered = marginal_coverage_order([a, duplicate, new], sem, {1, 2, 3}, set())
        self.assertEqual([c.candidate_id for c in ordered], ['a', 'new', 'dup'])

    def test_feedback_filters_broad_rule_but_keeps_supported_refinement(self):
        broad = candidate('broad')
        narrow = candidate('narrow', (Constraint('dept', 'eq', 'dept'),))
        bad, good = ('u1', 'o2', 'read'), ('u1', 'o1', 'read')
        sem = {'broad': {bad, good}, 'narrow': {good}}
        memory = CounterexampleMemory(2)
        memory.add([('broad', bad)], 0)
        kept, blocked = memory.filter([broad, narrow], sem, set(), 1)
        self.assertEqual(kept, [narrow])
        self.assertEqual(blocked, [broad])
        self.assertIn(bad, memory.active(2))
        self.assertFalse(memory.active(3))

    def test_deployed_permissions_do_not_block_new_additions(self):
        c = candidate('c')
        bad, good = ('u1', 'o2', 'read'), ('u1', 'o1', 'read')
        memory = CounterexampleMemory(2)
        memory.add([('c', bad)], 0)
        kept, _ = memory.filter([c], {'c': {bad, good}}, {bad}, 1)
        self.assertEqual(kept, [c])

    def test_oracle_returns_one_witness_only_for_unsafe_reviewed_rule(self):
        users = {'u': {'dept': 'A'}}
        objects = {'a': {'dept': 'A'}, 'b': {'dept': 'B'}, 'c': {'dept': 'C'}}
        broad = candidate('broad')
        good = candidate('good', (Constraint('dept', 'eq', 'dept'),))
        result = oracle_review([broad, good], [], [good.rule], users, objects, 1, return_counterexamples=True)
        self.assertEqual(result.reviewed, 1)
        self.assertEqual(len(result.counterexamples), 1)
        _, witness = result.counterexamples[0]
        self.assertNotIn(witness, rule_semantics(good.rule, users, objects))
        redundant = oracle_review([good], [good.rule], [good.rule], users, objects, 1, return_counterexamples=True)
        self.assertFalse(redundant.counterexamples)
        self.assertFalse(oracle_review([broad], [], [good.rule], users, objects, 1).counterexamples)

    def test_nonredundant_holdouts_have_real_permission_deltas(self):
        for seed in (42, 7):
            scenario = EvolutionScenario.from_abac_file(
                DATASET, EvolutionConfig(seed=seed), holdout_count=2,
                holdout_scope='relational', holdout_strategy='diverse',
                holdout_seed=seed, require_nonredundant_holdouts=True,
            )
            targets = HeldoutRecoveryTracker.from_scenario(scenario).targets
            self.assertEqual(len(targets), 2)
            self.assertTrue(all(permissions for _, permissions in targets))

    def test_feedback_pipeline_preserves_oracle_safety_and_budget(self):
        scenario = EvolutionScenario.from_abac_file(
            DATASET, EvolutionConfig(total_batches=4, requests_per_batch=40, fixed_request_tape=True),
            holdout_count=2, holdout_scope='relational', require_nonredundant_holdouts=True,
        )
        config = PipelineConfig(
            candidate=CandidateConfig(scoring_mode='ewm_ahp'),
            relational=RelationalConfig(enabled=True),
            review_order='marginal', counterexample_feedback=True, review_top_k=3,
        )
        result = IncrementalExperiment(scenario, config).run()
        self.assertTrue(all(b.reviewed <= 3 and b.feedback_received <= b.reviewed for b in result.batches))
        self.assertTrue(all(b.policy_precision == 1 for b in result.batches))
        self.assertTrue(all(b.batch_total_seconds >= b.selection_seconds for b in result.batches))
        self.assertEqual(result.summary['effective_holdouts'], 2)

    def test_recompute_does_not_run_delta_enumeration(self):
        from unittest.mock import patch
        from src.incremental.relational import RelationalMiner
        scenario = EvolutionScenario.from_abac_file(DATASET, EvolutionConfig(requests_per_batch=10), holdout_count=0)
        miner = RelationalMiner(scenario.users, scenario.objects, RelationalConfig(enabled=True, update_strategy='recompute'))
        records = scenario.generate_batch(0, [], 0)
        miner.apply_policy_transaction([], 0)
        with patch.object(miner, '_pruning_parent', side_effect=AssertionError('delta enumeration ran')):
            miner.update_batch(records, current_rules=[], policy_version=0)
        self.assertEqual(miner.state_signature(), miner.state_signature(recompute=True))
