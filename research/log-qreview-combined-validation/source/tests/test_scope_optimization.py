"""Differential checks against the immutable reference, including relational policy fallback."""
from pathlib import Path
from dataclasses import asdict
import importlib.util,unittest,random
from src.incremental.policy import PolicyRule,SemanticCache
from src.abac_parser import Constraint
from src.incremental.scope_search import generate,ScopeCounter,PARAMETERS,rule_from_atoms
ORIGINAL=Path(__file__).resolve().parents[3]/'log-scope-review-pilot/source/src/incremental/scope_search.py'
spec=importlib.util.spec_from_file_location('immutable_scope_search',ORIGINAL)
frozen=importlib.util.module_from_spec(spec);spec.loader.exec_module(frozen)
FIELDS=['candidates','proposal_trace','counters','search_trace','parameters','profile','labels_used','trace_columns','parent_definition','evidence_scope']

class ScopeOptimizationTests(unittest.TestCase):
 def fixture(self,seed):
  rng=random.Random(seed)
  users={f'u{i}':dict(role=rng.choice(['a','b']),dept=rng.choice(['x','y']),tags=frozenset(rng.sample(['a','b','c'],rng.randint(1,3))),uid=f'u{i}') for i in range(10)}
  objects={f'o{i}':dict(type=rng.choice(['doc','note']),dept=rng.choice(['x','y']),tags=frozenset(rng.sample(['a','b','c'],rng.randint(1,3))),rid=f'o{i}') for i in range(8)}
  users['u0'].pop('dept');objects['o0']['dept']=None
  policies=[PolicyRule('static',(('role',frozenset({'a'})),),(('type',frozenset({'doc'})),),frozenset({'read','write'})),PolicyRule('relation',(),(),frozenset({'read'}),(Constraint('dept','eq','dept'),)),PolicyRule('multi',(('tags',frozenset({'b','c'})),),(('tags',frozenset({'a'})),),frozenset({'write'}))]
  all_permissions=[(u,o,a) for u in users for o in objects for a in ['read','write']]
  observed=rng.sample(all_permissions,40);before=SemanticCache().policy(policies,users,objects)
  return users,objects,policies,observed,set(observed)-before
 def test_all_public_search_outputs_exact_against_frozen(self):
  for seed in range(16):
   u,o,p,observed,demand=self.fixture(seed)
   for profile in ['D0','Q-select','Q-search']:
    limits=dict(PARAMETERS)
    if seed%2:limits.update(beam_per_side_shape=1,max_proposals_per_batch=3,max_intersections_per_batch=30)
    risk=[.3,.95,1.][seed%3]
    a=frozen.generate(u,o,p,observed,demand,profile,risk,PolicyRule,limits);b=generate(u,o,p,observed,demand,profile,risk,PolicyRule,limits)
    for key in FIELDS:self.assertEqual(a[key],b[key],(seed,profile,key))
 def test_exact_policy_bitsets_and_counts_with_constraints(self):
  for seed in range(12):
   u,o,p,observed,demand=self.fixture(seed);sc=ScopeCounter(u,o,p);native=SemanticCache();before=native.policy(p,u,o)
   self.assertIsNone(sc._before)
   for subject in u:
    for obj in o:
     for action in ['read','write']:self.assertEqual(sc.covered((subject,obj,action)),(subject,obj,action) in before)
   self.assertFalse(sc.covered(('unknown','unknown','read')));self.assertEqual(sc.before,before)
   for atoms in [(('subject','role','a'),('object','type','doc')),(('subject','tags','c'),('object','tags','a')),(('subject','role','absent'),('object','type','doc'))]:
    for action in ['read','write']:
     n,sb,ob=sc.measure(action,atoms);rr=rule_from_atoms(atoms,action,PolicyRule);actual=native.rule(rr,u,o)-before
     self.assertEqual(n,len(actual));self.assertEqual(sc.materialize(rr),actual)
     self.assertEqual(sc.signature(action,sb,ob),frozen.ScopeCounter(u,o,p).signature(action,sb,ob))
 def test_empty_outstanding_and_covered_history(self):
  u,o,p,observed,demand=self.fixture(42)
  for obs,out in [([],[]),(observed,[])]:
   a=frozen.generate(u,o,p,obs,out,'Q-search',1.,PolicyRule);b=generate(u,o,p,obs,out,'Q-search',1.,PolicyRule)
   for key in FIELDS:self.assertEqual(a[key],b[key])
 def test_semantic_cache_reuses_equivalent_scopes(self):
  u={'u1':{'a':'x','b':'y'},'u2':{'a':'x','b':'y'}};o={'o1':{'type':'doc'}};sc=ScopeCounter(u,o,[])
  a=sc.measure('read',(('subject','a','x'),('object','type','doc')));b=sc.measure('read',(('subject','b','y'),('object','type','doc')))
  self.assertEqual(a,b);self.assertEqual(sc.semantic_hits,1);self.assertIsNone(sc._before)
 def test_sparse_graph_adapter_keeps_native_evidence(self):
  from tests.test_scope_pool import PoolTests
  from src.incremental.scope_pool import adapt
  spec=importlib.util.spec_from_file_location('src.incremental.frozen_scope_pool',ORIGINAL.with_name('scope_pool.py'))
  old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
  fixture=PoolTests();fixture.setUp()
  public=generate(fixture.users,fixture.objects,[],{r.request.permission for r in fixture.records},{r.request.permission for r in fixture.records},'Q-search',1.,PolicyRule)
  for c in public['candidates']:
   args=(c,fixture.store,fixture.users,fixture.objects,[],fixture.records,fixture.records,1)
   a=old.adapt(*args,SemanticCache(),set());b=adapt(*args,SemanticCache(),set())
   self.assertEqual(asdict(a[0]),asdict(b[0]));self.assertEqual(a[1:3],b[1:3])
 def test_feedback_only_selection_matches_full_ranking(self):
  from src.incremental.models import Candidate
  from src.incremental.qreview_selection import choose_q
  rng=random.Random(42)
  for _ in range(30):
   pool=[];counts={}
   for i in range(40):
    identity=str(i);rr=PolicyRule(identity,(),(),frozenset({'read'}))
    pool.append(Candidate(identity,rr,frozenset(),frozenset(),wsc=float(rng.randrange(5)),score=rng.choice([0.,.1,.5])))
    n=rng.randint(1,100);counts[identity]=(n,rng.randint(0,n))
   a=choose_q(pool,counts,0,trace=True);a.pop('ranking')
   self.assertEqual(a,choose_q(pool,counts,0,trace=False))
if __name__=='__main__':unittest.main()
