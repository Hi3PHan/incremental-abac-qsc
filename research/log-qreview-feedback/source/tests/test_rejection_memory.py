"""Sound negative inference, approval refresh, batch expiry and no truth API."""
from dataclasses import fields
from unittest.mock import patch
import unittest
from src.incremental.rejection_memory import RejectionMemory
from src.incremental.review import oracle_review
from src.incremental.policy import PolicyRule, SemanticCache
from tests.test_qreview_dynamic import candidate
from src.incremental.qreview_selection import choose_q

class RejectionInferenceTests(unittest.TestCase):
    def test_negative_set_is_not_a_negative_label_for_every_member(self):
        memory=RejectionMemory();memory.rejected('r',{'valid','invalid'},1)
        self.assertIsNone(memory.witness({'valid'},set()))
        self.assertIsNotNone(memory.witness({'valid','invalid','other'},set()))
        self.assertIsNone(memory.witness({'invalid','other'},set()))
    def test_approved_current_is_subtracted_from_certificate(self):
        memory=RejectionMemory();memory.rejected('r',{'valid','invalid'},1)
        self.assertIsNotNone(memory.witness({'invalid','other'},{'valid'}))
        self.assertIsNone(memory.witness({'valid','other'},{'valid'}))
    def test_no_empty_certificate_and_no_labels_or_io(self):
        self.assertEqual([f.name for f in fields(RejectionMemory)],['certificates'])
        m=RejectionMemory()
        with self.assertRaises(ValueError):m.rejected('empty',set(),1)
        with patch('builtins.open',side_effect=AssertionError('IO')):
            m.rejected('r',{'x'},1);self.assertIsNotNone(m.witness({'x','y'},set()))
    def review(self,pool,truth=('read',),infer=True):
        choices=[]
        def select(pool,i,counts):
            c=choose_q(pool,counts,i,trace=True);choices.append(c);return c['candidate_id']
        result=oracle_review(pool,[],[PolicyRule('truth',(),(),frozenset(truth))],
            {'u1':{},'u2':{}},{'o':{}},10,semantic_cache=SemanticCache(),oracle_cache=SemanticCache(),
            budget_aware=True,requested={(u,'o',a) for u in ['u1','u2'] for a in ['noise','read']},
            efficient=True,select_candidate=select,selector_uses_public_counts=True,infer_rejections=infer)
        return result,choices
    def pool(self):return [candidate('bad',['noise'],0,10),candidate('superset',['noise','read'],100,5),candidate('good',['read'],100,1)]
    def test_implied_rejection_does_not_consume_feedback(self):
        r,c=self.review(self.pool());self.assertEqual(r.review_order,('bad','good'))
        self.assertEqual(r.outcomes['superset'],'rejection_implied');self.assertEqual(r.reviewed,2)
        self.assertEqual(r.rejection_proofs['superset']['rejected_candidate_id'],'bad')
        self.assertEqual(r.rejection_proofs['superset']['after_feedback'],1)
        self.assertEqual([x['feedback_position'] for x in c],[1,2])
    def test_disabled_has_exact_old_review_semantics(self):
        r,_=self.review(self.pool(),infer=False)
        self.assertEqual(r.review_order,('bad','superset','good'));self.assertFalse(r.rejection_proofs)
    def test_new_batch_can_approve_previously_bad_scope(self):
        first,_=self.review(self.pool());self.assertEqual(first.outcomes['bad'],'over_granting')
        second,_=self.review([candidate('bad',['noise'])],truth=('read','noise'))
        self.assertEqual(second.outcomes['bad'],'approved');self.assertFalse(second.rejection_proofs)
    def test_terminal_all_implied_prunes_without_spending_budget(self):
        r,_=self.review([candidate('bad',['noise'],0,10),candidate('superset',['noise','read'],100,5)])
        self.assertEqual(r.reviewed,1);self.assertEqual(r.outcomes['superset'],'rejection_implied')
    def test_unbudgeted_mode_rejected(self):
        with self.assertRaises(ValueError):oracle_review([],[],[],{}, {},10,infer_rejections=True)

if __name__=='__main__':unittest.main()
