from pathlib import Path
import sys,unittest
BASE=Path(__file__).resolve().parent;PROJECT=BASE.parents[1];sys.path[:0]=[str(PROJECT/'vendor/qsc_v1'),str(BASE)]
from types import SimpleNamespace
from src.incremental.models import Candidate
from src.incremental.policy import PolicyRule,SemanticCache
from src.incremental.review import oracle_review
from stress_review import stress_review
from feedback import FeedbackContext,coin

def candidate(i,actions):return Candidate(i,PolicyRule(i,(),(),frozenset(actions)),frozenset({'u1','u2'}),frozenset({'o'}))
class ToyContext:
 def __init__(self,scenario='clean',reject=()):self.scenario=scenario;self.reject=set(reject);self.events=[];self.inferences=[]
 def answer(self,c,new,valid,np,ap,truth):
  self.events.append(c.candidate_id);return valid and c.candidate_id not in self.reject
 def inferred(self,c,new,w,np,ap,truth):self.inferences.append((c.candidate_id,bool(new and new<=truth)))

def review(context,compress=True):
 pool=[candidate('bad',['noise']),candidate('larger',['noise','read']),candidate('good',['read'])];policy=[]
 r=stress_review(pool,policy,[PolicyRule('truth',(),(),frozenset({'read'}))],{'u1':{},'u2':{}},{'o':{}},3,
  semantic_cache=SemanticCache(),oracle_cache=SemanticCache(),budget_aware=True,efficient=True,compress_rejections=compress,feedback_context=context)
 return r,policy
class FeedbackTests(unittest.TestCase):
 def test_clean_adapter_is_native_review(self):
  context=ToyContext();actual,policy=review(context)
  p=[];pool=[candidate('bad',['noise']),candidate('larger',['noise','read']),candidate('good',['read'])]
  native=oracle_review(pool,p,[PolicyRule('truth',(),(),frozenset({'read'}))],{'u1':{},'u2':{}},{'o':{}},3,semantic_cache=SemanticCache(),oracle_cache=SemanticCache(),budget_aware=True,efficient=True,compress_rejections=True)
  self.assertEqual(actual,native);self.assertEqual(policy,p)
 def test_delayed_negative_is_not_available_early(self):
  r,_=review(ToyContext('negative_feedback_lag2'));self.assertEqual(r.review_order,('bad','larger','good'));self.assertFalse(r.rejection_proofs)
 def test_common_random_coin_independent_of_review_count(self):
  key=PolicyRule('r',(),(),frozenset({'read'})).canonical_key
  self.assertEqual(coin(31131,'workforce',1,key),coin(31131,'workforce',1,key))
  self.assertNotEqual(coin(31131,'workforce',1,key),coin(31132,'workforce',1,key))
 def test_false_reject_can_make_a_valid_inference_wrong(self):
  context=ToyContext(reject={'good'});pool=[candidate('good',['read']),candidate('same',['read'])]
  r=stress_review(pool,[],[PolicyRule('truth',(),(),frozenset({'read'}))],{'u1':{},'u2':{}},{'o':{}},2,semantic_cache=SemanticCache(),oracle_cache=SemanticCache(),budget_aware=True,compress_rejections=True,feedback_context=context)
  self.assertEqual(context.inferences,[('same',True)]);self.assertEqual(r.reviewed,1)
 def test_memory_does_not_carry_between_reviews(self):
  review(ToyContext());r,_=review(ToyContext());self.assertEqual(r.review_order[0],'bad')
 def test_stale_truth_uses_previous_batch(self):
  truth=PolicyRule('truth',(),(),frozenset({'read'}));calls=[]
  scenario=SimpleNamespace(users={'u1':{}},objects={'o':{}},ground_truth_rules=lambda b:(calls.append(b) or ([] if b==0 else [truth])))
  engine=SimpleNamespace(scenario=scenario,reviewer_semantic_cache=SemanticCache());ctx=FeedbackContext(engine,'university',31131,'stale_truth_lag1batch');ctx.begin(1);c=candidate('read',['read']);new={('u1','o','read')}
  self.assertFalse(ctx.answer(c,new,True,1,1,new));self.assertEqual(calls,[0]);self.assertTrue(ctx.events[0]['false_rejection'])
 def test_noise_scenarios_5percent_boundary_uses_integer_coin(self):
  from unittest.mock import patch
  engine=SimpleNamespace();c=candidate('r',['read']);new={('u1','o','read')}
  for kind in ['false_reject_5pct','symmetric_flip_5pct']:
   ctx=FeedbackContext(engine,'workforce',31131,kind)
   with patch('feedback.coin',return_value=0):self.assertFalse(ctx.answer(c,new,True,1,1,new))
   with patch('feedback.coin',return_value=2**64-1):self.assertTrue(ctx.answer(c,new,True,1,1,new))
  ctx=FeedbackContext(engine,'workforce',31131,'symmetric_flip_5pct')
  with patch('feedback.coin',return_value=0):self.assertTrue(ctx.answer(c,new,False,1,1,set()))
if __name__=='__main__':unittest.main()
