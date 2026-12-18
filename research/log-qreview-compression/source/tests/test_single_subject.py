"""Contracts for the explicit singleton experiment; historical outcomes are not fixtures."""
from dataclasses import replace,asdict
import unittest
from src.incremental.scope_search import generate
from src.incremental.scope_pool import generate_pool,parse_rule
from src.incremental.policy import PolicyRule,SemanticCache
from src.incremental.pipeline import PipelineConfig,IncrementalExperiment
from src.incremental.candidates import CandidateConfig
from src.incremental.models import AuthorizationRequest,AuthorizationDecisionRecord,Decision,GroundTruthLabel
from src.incremental.demand_graph import DemandGraphStore
from src.incremental.local_biclique import LocalBicliqueMaintainer
class SingletonTests(unittest.TestCase):
 def setUp(self):
  self.users={'u1':dict(position='admin',provider='p',id='u1'),'u2':dict(position='worker',provider='p',uid='u2')};self.objects={'o1':dict(type='doc',rid='o1'),'o2':dict(type='doc',id='o2')};self.observed=[('u1','o1','read'),('u1','o2','read')]
 def search(self,observed=None,outstanding=None,enabled=True,rules=(),risk=1.):
  observed=self.observed if observed is None else observed
  return generate(self.users,self.objects,rules,observed,observed if outstanding is None else outstanding,'Q-search',risk,PolicyRule,allow_single_subject_multi_object=enabled)
 def test_attribute_singleton_is_explicit_opt_in(self):
  self.assertFalse(self.search(enabled=False)['candidates']);found=self.search()['candidates'];self.assertTrue(found)
  self.assertTrue(any(SemanticCache().rule(parse_rule(c['rule']),self.users,self.objects)==set(self.observed) for c in found))
  for c in found:self.assertEqual(c['distinct_subjects'],1);self.assertGreaterEqual(len({p[1] for p in c['evidence_permissions']}),2)
 def test_one_object_rejected_even_with_duplicate_permission(self):self.assertFalse(self.search(observed=[self.observed[0]]*5)['candidates'])
 def test_two_subjects_one_object_remains_allowed(self):
  observed=[('u1','o1','read'),('u2','o1','read')]
  self.assertTrue(self.search(observed=observed,enabled=False)['candidates']);self.assertTrue(self.search(observed=observed)['candidates'])
 def test_identity_atoms_excluded(self):
  for c in self.search()['candidates']:
   for key,values in c['rule']['subject_conditions']+c['rule']['object_conditions']:self.assertNotIn(key.lower(),{'id','uid','rid'})
 def test_zero_risk_gate_unchanged(self):
  candidates=self.search(risk=0.)['candidates'];self.assertTrue(candidates)
  for c in candidates:self.assertEqual(c['new_allow_count'],2)
 def test_covered_evidence_supports_second_object_but_not_demand(self):
  old=PolicyRule('p0',(('position',frozenset({'admin'})),),(('rid',frozenset({'o1'})),),frozenset({'read'}));result=self.search(rules=[old],outstanding=[self.observed[1]])
  self.assertTrue(any(c['new_allow_count']==1 and len(c['evidence_permissions'])==2 for c in result['candidates']))
 def pool(self,flip=False):
  records=[]
  for i,(u,o,b) in enumerate([('u1','o1',0),('u1','o2',1),('u1','o1',1)]):records.append(AuthorizationDecisionRecord(AuthorizationRequest(str(i),b,i,u,o,'read',self.users[u],self.objects[o]),Decision.DENY,0,ground_truth_label=GroundTruthLabel.UNMET_DEMAND if flip else GroundTruthLabel.CORRECT_DENY))
  store=DemandGraphStore();index=LocalBicliqueMaintainer(2);index.update(store.graphs,store.upsert(records));diag={}
  pool=generate_pool(index.index,store,self.users,self.objects,[],records,1,CandidateConfig(scoring_mode='ahp'),semantic_cache=SemanticCache(),diagnostics=diag,promoted_records=records,mode='q_search',trace=True,allow_single_subject_multi_object=True)
  return pool,diag
 def test_adapter_preserves_event_support_and_native_features(self):
  pool,diag=self.pool();self.assertTrue(pool)
  for e in diag['q_adapter_evidence']:
   c=next(c for c in pool if c.candidate_id==e['candidate_id']);self.assertEqual(c.support,3);self.assertEqual(c.source_users,{'u1'});self.assertEqual(c.source_objects,{'o1','o2'});self.assertEqual(e['batches'],[0,1]);self.assertAlmostEqual(c.diversity,2**.5/5.)
 def test_evaluator_labels_do_not_change_candidates_or_features(self):
  a,_=self.pool();b,_=self.pool(True);self.assertEqual([asdict(c) for c in a],[asdict(c) for c in b])
 def test_invalid_opt_in_combinations_rejected(self):
  from tests.test_evidence_core import small_scenario
  source,_,_=small_scenario();cfg=PipelineConfig(budget_aware_review=True,q_single_subject_multi_object=True,candidate_pool_mode='m0_plus_q_search',review_selection_mode='q_global');IncrementalExperiment(source,cfg)
  for kwargs in [dict(candidate_pool_mode='m0'),dict(review_selection_mode='ahp_global'),dict(review_top_k=9),dict(review_mode='none'),dict(mining_evidence_mode='initial_gap')]:
   with self.assertRaises(ValueError):IncrementalExperiment(source,replace(cfg,**kwargs))
 def test_full_pipeline_budget_correctness_and_label_noninterference(self):
  from tests.test_evidence_core import small_scenario
  from src.incremental.replay import ReplayScenario
  from src.incremental.triage import TriageConfig
  def clean(x):
   if isinstance(x,dict):return {k:clean(v) for k,v in x.items() if 'seconds' not in k}
   if isinstance(x,(tuple,list)):return [clean(v) for v in x]
   return x
  answers=[]
  for flip in [False,True]:
   source,tape,_=small_scenario()
   if flip:
    for event in tape:event['truth_permit']=not event['truth_permit']
   cfg=PipelineConfig(budget_aware_review=True,q_single_subject_multi_object=True,candidate_pool_mode='m0_plus_q_search',review_selection_mode='q_global',completion_trace=True,diagnostics=True,triage=TriageConfig(mode='no_triage'),candidate=CandidateConfig(scoring_mode='ahp'),efficient_review=True)
   engine=IncrementalExperiment(ReplayScenario(source,tape,4),cfg);result=engine.run();self.assertEqual(result.summary['final_policy_precision'],1.);self.assertTrue(all(b.reviewed<=10 for b in result.batches));answers.append(clean(dict(frames=engine.completion_frames,policy=[asdict(r) for r in result.current_rules])))
  self.assertEqual(*answers)
if __name__=='__main__':unittest.main()
