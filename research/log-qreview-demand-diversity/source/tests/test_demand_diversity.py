"""Public-only novelty scheduling and live within-batch exposure counts."""
from dataclasses import fields
import random,unittest
from src.incremental.models import Candidate
from src.incremental.policy import PolicyRule,SemanticCache
from src.incremental.review import oracle_review
from src.incremental.qreview import PublicCandidate
from src.incremental.qreview_selection import choose_q
from src.incremental.demand_diversity import PublicDiversityCandidate,choose

def candidate(identity,actions,wsc=0):
 return Candidate(identity,PolicyRule(identity,(),(),frozenset(actions)),frozenset({'u1','u2'}),frozenset({'o'}),wsc=wsc,score=.1)
class DemandDiversityTests(unittest.TestCase):
 def run_review(self,pool,diverse=True,policy=(),risk=1.):
  choices=[]
  def select(pool,index,counts):
   value=choose(pool,counts,index,trace=True) if diverse else choose_q(pool,counts,index,trace=True)
   choices.append(value);return value['candidate_id']
  result=oracle_review(pool,list(policy),[PolicyRule('truth',(),(),frozenset({'read','write'}))],{'u1':{},'u2':{}},{'o':{}},10,
   semantic_cache=SemanticCache(),oracle_cache=SemanticCache(),budget_aware=True,efficient=True,
   requested={(u,'o',a) for u in ['u1','u2'] for a in ['read','write']},max_expansion_risk=risk,
   rerank=lambda p:p,select_candidate=select,selector_uses_public_counts=True,diversify_demand=diverse)
  return result,choices
 def test_first_feedback_equals_frozen_Q(self):
  rng=random.Random(42)
  for _ in range(20):
   pool=[candidate(str(i),['read'],rng.randrange(4)) for i in range(20)];counts={}
   for c in pool:
    n=rng.randint(1,30);d=rng.randint(0,n);counts[c.candidate_id]=(n,d)
   self.assertEqual(choose_q(pool,counts,0)['candidate_id'],choose(pool,{i:(n,d,d) for i,(n,d) in counts.items()},0)['candidate_id'])
 def test_rejected_exposure_diversifies_without_negative_permission_labels(self):
  result,choices=self.run_review([candidate('bad1',['read','noise']),candidate('bad2',['read','noise']),candidate('goodA',['read'],3),candidate('goodB',['write'],5)])
  self.assertEqual(result.review_order,('bad1','goodB','bad2','goodA'));self.assertEqual(result.outcomes['goodA'],'approved')
  second={x['candidate_id']:x for x in choices[1]['ranking']}
  self.assertEqual(second['bad2']['novel_count'],0);self.assertEqual(second['goodB']['novel_count'],2)
  self.assertEqual(choices[-1]['novel_q_numerator'],0)
 def test_approval_only_sequence_matches_Q(self):
  make=lambda:[candidate('A',['read']),candidate('B',['write'])]
  a,_=self.run_review(make(),False);b,_=self.run_review(make(),True)
  self.assertEqual(a.review_order,b.review_order);self.assertEqual(a.outcomes,b.outcomes)
 def test_history_is_reset_each_batch_call(self):
  for _ in range(2):
   _,choices=self.run_review([candidate('bad',['read','noise']),candidate('good',['write'],5)])
   self.assertEqual(choices[0]['novel_count'],choices[0]['demand_count'])
 def test_native_skips_do_not_consume_feedback_or_exposure(self):
  old=[PolicyRule('p0',(),(),frozenset({'read'}))]
  result,choices=self.run_review([candidate('old',['read']),candidate('risk',['noise']),candidate('good',['write'])],policy=old,risk=.5)
  self.assertEqual(result.review_order,('good',));self.assertEqual(choices[0]['feedback_position'],1)
  self.assertEqual(choices[0]['novel_count'],2);self.assertEqual(result.outcomes['risk'],'risk_filtered')
 def test_no_novel_demand_falls_back_to_Q_and_keeps_zero(self):
  pool=[candidate('A',['read']),candidate('B',['write'])];counts={'A':(10,2),'B':(2,1)}
  self.assertEqual(choose_q(pool,counts,0)['candidate_id'],choose(pool,{i:(n,d,0) for i,(n,d) in counts.items()},0)['candidate_id'])
  self.assertEqual(choose([pool[0]],{'A':(10,0,0)},0)['novel_q_numerator'],0)
 def test_trace_and_fast_selection_match(self):
  rng=random.Random(7);pool=[candidate(str(i),['read'],rng.randrange(4)) for i in range(50)];counts={}
  for c in pool:
   n=rng.randint(1,30);d=rng.randint(0,n);counts[c.candidate_id]=(n,d,rng.randint(0,d))
  a=choose(pool,counts,4,trace=True);a.pop('ranking');self.assertEqual(a,choose(pool,counts,4,trace=False))
 def test_public_boundary_and_invalid_counts(self):
  self.assertEqual({f.name for f in fields(PublicDiversityCandidate)},{'base','novel_count'})
  base=PublicCandidate('x','x',10,2,1,.1)
  for value in [-1,3,.5]:
   with self.assertRaises(ValueError):PublicDiversityCandidate(base,value)
  with self.assertRaises(TypeError):PublicDiversityCandidate(base,1,truth=True)
 def test_invalid_pipeline_combination(self):
  from tests.test_evidence_core import small_scenario
  from src.incremental.pipeline import IncrementalExperiment,PipelineConfig
  source,_,_=small_scenario()
  with self.assertRaises(ValueError):IncrementalExperiment(source,PipelineConfig(review_selection_mode='q_demand_diverse',candidate_pool_mode='m0'))
 def test_changed_evaluation_labels_leave_W_pipeline_decisions_identical(self):
  from dataclasses import asdict
  from tests.test_evidence_core import small_scenario
  from src.incremental.pipeline import IncrementalExperiment,PipelineConfig
  from src.incremental.replay import ReplayScenario
  from src.incremental.triage import TriageConfig
  from src.incremental.candidates import CandidateConfig
  results=[]
  for flipped in [False,True]:
   source,tape,_=small_scenario()
   if flipped:
    for event in tape:event['truth_permit']=not event['truth_permit']
   cfg=PipelineConfig(candidate_pool_mode='m0_plus_q_search',review_selection_mode='q_demand_diverse',completion_trace=True,diagnostics=False,
    triage=TriageConfig(mode='no_triage'),candidate=CandidateConfig(scoring_mode='ahp'),budget_aware_review=True,efficient_review=True)
   engine=IncrementalExperiment(ReplayScenario(source,tape,4),cfg);engine.run()
   def clean(value):
    if isinstance(value,dict):return {k:clean(v) for k,v in value.items() if 'seconds' not in k}
    if isinstance(value,list):return [clean(v) for v in value]
    return value
   results.append(clean(dict(frames=engine.completion_frames,policy=[asdict(r) for r in engine.current_rules])))
  self.assertEqual(results[0],results[1])
if __name__=='__main__':unittest.main()
