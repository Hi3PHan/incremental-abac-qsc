from dataclasses import fields
from itertools import permutations
from unittest.mock import patch
import unittest
from src.incremental.approval_review import PublicApproval,rank,choose_approval
from tests.test_qreview_dynamic import candidate

class ApprovalSelectionTests(unittest.TestCase):
    def item(self,identity='a',canonical='x'):
        return PublicApproval(identity,canonical,8,4,3,.1,5,.5,.5,1,1)
    def test_predictor_has_no_labels_targets_ids_or_io_features(self):
        a=self.item();b=self.item('different','different canonical')
        self.assertEqual(a.features,b.features);self.assertEqual(a.logit,b.logit)
        with self.assertRaises(TypeError):PublicApproval('a','b',8,4,3,.1,5,.5,.5,1,1,oracle_valid=True)
        with patch('builtins.open',side_effect=AssertionError('IO')):
            self.assertTrue(0<=self.item().probability<=1)
    def test_total_order_is_permutation_invariant(self):
        items=[self.item('b'),self.item('a'),self.item('c')]
        for order in permutations(items):self.assertEqual([c.candidate_id for c in rank(order)],['a','b','c'])
    def test_native_counts_and_feedback_position_exported(self):
        pool=[candidate('a',['read'])];c=choose_approval(pool,{'a':(2,1)},3,trace=True)
        self.assertEqual(c['feedback_position'],4);self.assertEqual(c['demand_count'],1)
        self.assertEqual(c['ranking'][0]['new_allow_count'],2)
        self.assertEqual(c['approval_score_int'],c['ranking'][0]['approval_score_int'])
        with self.assertRaises(ValueError):choose_approval(pool,{'a':(2,1)},10)
    def test_probability_and_fixed_point_score_are_finite(self):
        import math
        for n,d in [(1,0),(1,1),(100000,0),(100000,100000)]:
            c=PublicApproval('a','a',n,d,4,.1,10,.5,.5,1,1)
            self.assertTrue(math.isfinite(c.logit));self.assertIsInstance(c.score_int,int);self.assertTrue(0<=c.probability<=1)
    def test_pipeline_preserves_oracle_soundness_and_budget(self):
        from tests.test_evidence_core import small_scenario
        from src.incremental.pipeline import IncrementalExperiment,PipelineConfig
        from src.incremental.replay import ReplayScenario
        from src.incremental.triage import TriageConfig
        from src.incremental.candidates import CandidateConfig
        source,tape,_=small_scenario();cfg=PipelineConfig(candidate_pool_mode='m0_plus_q_search',review_selection_mode='q_global',use_approval_ranker=True,
            budget_aware_review=True,efficient_review=True,completion_trace=True,diagnostics=False,triage=TriageConfig(mode='no_triage'),candidate=CandidateConfig(scoring_mode='ahp'))
        result=IncrementalExperiment(ReplayScenario(source,tape,4),cfg).run();self.assertEqual(result.summary['final_policy_precision'],1.)
        self.assertTrue(all(b.reviewed<=10 for b in result.batches))
