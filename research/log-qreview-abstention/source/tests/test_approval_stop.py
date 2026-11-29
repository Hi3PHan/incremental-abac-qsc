from unittest.mock import patch
import unittest
from src.incremental.approval_review import defer_choice
from src.incremental.review import oracle_review
from src.incremental.policy import PolicyRule,SemanticCache
from tests.test_qreview_dynamic import candidate

class ApprovalStopTests(unittest.TestCase):
    def test_floor_one_and_half_probability_boundary(self):
        with patch('src.incremental.approval_review.choose_approval') as choose:
            self.assertIsNone(defer_choice([],{},0));choose.assert_not_called()
            choose.return_value={'approval_score_int':-1};self.assertEqual(defer_choice([],{},1),choose.return_value)
            for score in [0,1]:choose.return_value={'approval_score_int':score};self.assertIsNone(defer_choice([],{},1))
    def review(self,stop):
        pool=[candidate('read',['read']),candidate('write',['write'])];policy=[]
        result=oracle_review(pool,policy,[PolicyRule('truth',(),(),frozenset({'read','write'}))],{'u1':{},'u2':{}},{'o':{}},10,
            semantic_cache=SemanticCache(),oracle_cache=SemanticCache(),budget_aware=True,efficient=True,
            requested={(u,'o',a) for u in ['u1','u2'] for a in ['read','write']},stop_candidate=stop)
        return result,policy
    def test_deferred_is_neither_reviewed_rejected_nor_granted(self):
        result,policy=self.review(lambda pool,index,counts:index>=1)
        self.assertEqual(result.reviewed,1);self.assertEqual(len(result.approved),1);self.assertEqual(len(result.rejected),0)
        self.assertEqual(result.outcomes['write'],'model_deferred');self.assertEqual(result.review_order,('read',));self.assertEqual(len(policy),1)
        self.assertEqual(policy[0].actions,frozenset({'read'}))
    def test_no_stop_is_old_execution(self):
        ordinary,p=self.review(None);kept,q=self.review(lambda *args:False)
        self.assertEqual(ordinary,kept);self.assertEqual(p,q);self.assertEqual(ordinary.reviewed,2)
    def test_deferral_does_not_become_cross_batch_rejection(self):
        first,_=self.review(lambda pool,index,counts:index>=1);second,_=self.review(None)
        self.assertEqual(first.outcomes['write'],'model_deferred');self.assertEqual(second.outcomes['write'],'approved')
    def test_no_public_counts_in_unbudgeted_mode_rejected(self):
        with self.assertRaises(ValueError):oracle_review([],[],[],{}, {},10,stop_candidate=lambda *a:True)
