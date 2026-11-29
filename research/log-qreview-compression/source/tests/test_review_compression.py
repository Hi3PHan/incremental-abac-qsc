from dataclasses import fields
from unittest.mock import patch,Mock
import unittest
from src.incremental.rejection_memory import RejectionMemory
from src.incremental.review import oracle_review
from src.incremental.policy import PolicyRule,SemanticCache
from tests.test_qreview_dynamic import candidate

class CompressionTests(unittest.TestCase):
    def run_review(self,compress,k=3,pool=None,truth=('read',),oracle=None):
        policy=[];indices=[]
        def selector(pool,index,counts):indices.append(index);return pool[0].candidate_id
        if pool is None:pool=[candidate('bad',['noise']),candidate('superset',['noise','read']),candidate('good',['read'])]
        r=oracle_review(pool,policy,[PolicyRule('truth',(),(),frozenset(truth))],{'u1':{},'u2':{}},{'o':{}},k,
            semantic_cache=SemanticCache(),oracle_cache=oracle or SemanticCache(),budget_aware=True,efficient=True,
            requested={(u,'o',a) for u in ['u1','u2'] for a in ['noise','read']},select_candidate=selector,selector_uses_public_counts=True,compress_rejections=compress)
        return r,policy,indices
    def test_whole_scope_not_individual_negative_labels(self):
        m=RejectionMemory();m.rejected('r',{'valid','invalid'},1)
        self.assertIsNone(m.witness({'valid'},set()));self.assertIsNotNone(m.witness({'valid','invalid','other'},set()))
    def test_public_memory_no_truth_or_io(self):
        self.assertEqual([f.name for f in fields(RejectionMemory)],['certificates'])
        m=RejectionMemory()
        with self.assertRaises(ValueError):m.rejected('r',set(),1)
        with patch('builtins.open',side_effect=AssertionError('IO')):
            m.rejected('r',{'x'},1);self.assertIsNotNone(m.witness({'x','y'},set()))
    def test_saved_slot_is_not_refilled_past_nominal_budget(self):
        control,p,_=self.run_review(False,k=2);compressed,q,_=self.run_review(True,k=2)
        self.assertEqual(p,q);self.assertFalse(q);self.assertEqual(control.reviewed,2);self.assertEqual(compressed.reviewed,1)
        self.assertEqual(compressed.nominal_order,control.review_order);self.assertEqual(compressed.outcomes['superset'],'rejection_implied')
        self.assertNotIn('good',compressed.outcomes)
    def test_policy_and_approval_order_equal_complete_control_prefix(self):
        control,p,_=self.run_review(False);compressed,q,_=self.run_review(True)
        self.assertEqual(p,q);self.assertEqual([c.candidate_id for c in control.approved],[c.candidate_id for c in compressed.approved])
        self.assertEqual(compressed.nominal_order,control.review_order);self.assertEqual(compressed.review_order,('bad','good'))
        self.assertEqual((control.reviewed,compressed.reviewed),(3,2))
    def test_selector_indices_remain_nominal(self):
        _,_,a=self.run_review(False);_,_,b=self.run_review(True);self.assertEqual(a,b);self.assertEqual(b,[0,1,2])
    def test_inferred_negative_does_not_query_reviewer_oracle(self):
        oracle=SemanticCache();original=oracle.rule;oracle.rule=Mock(wraps=original)
        r,_,_=self.run_review(True,oracle=oracle)
        self.assertNotIn('superset',[call.args[0].rule_id for call in oracle.rule.call_args_list]);self.assertEqual(r.reviewed,2)
    def test_approvals_shrink_certificate_without_invalidating_proof(self):
        pool=[candidate('bad',['read','noise']),candidate('good',['read']),candidate('rest',['noise'])]
        control,p,_=self.run_review(False,pool=pool)
        pool=[candidate('bad',['read','noise']),candidate('good',['read']),candidate('rest',['noise'])]
        compressed,q,_=self.run_review(True,pool=pool)
        self.assertEqual(p,q);self.assertEqual(compressed.outcomes['rest'],'rejection_implied');self.assertEqual(compressed.rejection_proofs['rest']['residual_rejected_count'],2)
    def test_certificate_expires_at_batch_boundary(self):
        self.run_review(True)
        r,_,_=self.run_review(True,pool=[candidate('bad',['noise'])],truth=('read','noise'))
        self.assertEqual(r.outcomes['bad'],'approved');self.assertFalse(r.rejection_proofs)
    def test_invalid_mode_rejected(self):
        with self.assertRaises(ValueError):oracle_review([],[],[],{}, {},10,compress_rejections=True)
