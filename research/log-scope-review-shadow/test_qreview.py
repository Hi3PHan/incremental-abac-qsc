"""Public-count, scope and label-boundary fixtures."""
from copy import deepcopy
from itertools import permutations
from fractions import Fraction
from unittest.mock import patch
import unittest
from qreview import PublicCandidate,rank,trace
from native_adapter import extract_public,public_operational,catalogue,rule,SemanticCache,_normalize_array

def c(i,n=10,d=2,w=3,a=.1,key=None):return PublicCandidate(i,key or i,n,d,w,a)
class RankTests(unittest.TestCase):
 def test_narrow_same_demand(self):self.assertEqual(rank([c('broad',100),c('narrow',10)])[0].candidate_id,'narrow')
 def test_demand_can_outweigh_scope(self):self.assertEqual(rank([c('small',2,2),c('large',20,10)])[0].candidate_id,'large')
 def test_complexity(self):self.assertEqual(rank([c('complex',w=9),c('simple',w=2)])[0].candidate_id,'simple')
 def test_zero_demand_retained(self):
  self.assertEqual([x.candidate_id for x in rank([c('z',d=0),c('p')])],['p','z']);self.assertEqual(c('z',d=0).q,0)
 def test_empty(self):self.assertEqual(trace([]),[])
 def test_redundant_is_native_gate_responsibility(self):
  with self.assertRaises(ValueError):c('x',0,0)
 def test_invalid_input(self):
  for n,d,w,a in [(2,3,1,0),(2,-1,1,0),(2.5,1,1,0),(2,1,-1,0),(2,1,1,float('nan'))]:
   with self.assertRaises(ValueError):c('x',n,d,w,a)
 def test_exact_tie_ahp_then_canonical_then_id(self):
  a=c('x',8,4,1,.2,'a');b=c('y',2,2,1,.1,'b');self.assertEqual(a.q,b.q);self.assertEqual(rank([b,a]),[a,b])
  values=[c('z',a=.2,key='a'),c('a',a=.2,key='a'),c('b',a=.2,key='b')]
  self.assertEqual([x.candidate_id for x in rank(values)],['a','z','b'])
 def test_permutation_determinism(self):
  values=[c('a'),c('b',a=.2),c('c',n=20),c('z',d=0)];expected=trace(values)
  for p in permutations(values):self.assertEqual(trace(p),expected)
 def test_semantic_duplicates_kept(self):
  values=[c('m0',key='same'),c('q',key='same')];self.assertEqual(len(rank(values)),2)
  with self.assertRaises(ValueError):rank([values[0],values[0]])
 def test_trace_exact_arithmetic(self):
  t=trace([c('x',19,7)])[0];self.assertEqual(Fraction(t['q_numerator'],t['q_denominator']),Fraction(49,76))
 def test_no_label_source_file_interface(self):
  with self.assertRaises(TypeError):PublicCandidate('x','x',1,1,1,.1,truth=True)
  with self.assertRaises(TypeError):PublicCandidate('x','x',1,1,1,.1,origin='Q')
  with patch('builtins.open',side_effect=AssertionError('file access')):self.assertEqual(rank([c('x')])[0].candidate_id,'x')
 def test_useful_generalization_can_be_missed(self):
  # Observed/noisy narrow evidence may outrank a valid broad generalization.
  self.assertEqual(rank([c('valid_broad',100,2),c('noisy_narrow',2,2)])[0].candidate_id,'noisy_narrow')
class BoundaryTests(unittest.TestCase):
 def setUp(self):
  self.public=dict(users={'u1':{'tags':['a','b']},'u2':{'tags':['b']}},objects={'o1':{'kind':'doc'},'o2':{'kind':'doc'}},
   initial_policy=[dict(rule_id='p0',subject_conditions=[['tags',['a']]],object_conditions=[],actions=['read'],constraints=[])])
 def test_multivalue_partial_policy(self):
  users,objects=catalogue(self.public);cache=SemanticCache()
  r=rule(dict(rule_id='r',subject_conditions=[['tags',['b']]],object_conditions=[['kind',['doc']]],actions=['read'],constraints=[]))
  before=cache.policy([rule(x) for x in self.public['initial_policy']],users,objects);new=cache.rule(r,users,objects)-before
  self.assertEqual(new,{('u2','o1','read'),('u2','o2','read')});self.assertEqual(c('r',len(new),1,r.complexity).q,Fraction(1,8))
 def test_changed_hidden_fields_do_not_cross_boundary(self):
  a=dict(self.public,ground_truth=[True],targets=[{'activation':2,'target_id':0}]);b=dict(self.public,ground_truth=[False],targets=[{'activation':7,'target_id':99}])
  self.assertEqual(extract_public(a),extract_public(b))
  f=dict(batch_id=0,records=[],promoted=[],active=[],graph_permissions=[],candidates=[],outcomes={'a':'approved'},review_order=['a'])
  g=dict(f,outcomes={'a':'over_granting'},review_order=['z']);self.assertEqual(public_operational([f]),public_operational([g]))
  args=[c('x'),c('y',n=20)];self.assertEqual(trace(args),trace(deepcopy(args)))
 def test_native_risk_boundary(self):self.assertFalse((20-1)/20>.95);self.assertTrue((21-1)/21>.95)
 def test_constant_column_frozen_clipping(self):
  a,_=_normalize_array([[2,3],[2,7]],bounds=[(2,2),(4,6)]);self.assertEqual(a.tolist(),[[.5,0],[.5,1]])
 def test_source_not_sort_key(self):self.assertEqual(trace([c('x'),c('y',n=20)]),trace([c('y',n=20),c('x')]))
class EvaluationFixtures(unittest.TestCase):
 def test_whole_newallow_invalid_rule_not_counted(self):
  from analysis import evaluate_top
  R={('u','o','read')};scope={'invalid':R|{('u','other','write')},'valid':set(R)}
  selected,covered=evaluate_top(['invalid'],scope,{'invalid':False,'valid':True},R)
  self.assertEqual(covered,set());self.assertEqual(selected,['invalid'])
 def test_overlap_union_and_top10_limit(self):
  from analysis import evaluate_top
  ids=[str(i) for i in range(12)];R=set(ids);scope={i:{i} for i in ids};scope['1']={'0'}
  selected,covered=evaluate_top(ids,scope,dict.fromkeys(ids,True),R)
  self.assertEqual(len(selected),10);self.assertEqual(len(covered),9)
 def test_empty_residual_still_keeps_selected_candidates(self):
  from analysis import evaluate_top
  selected,covered=evaluate_top(['x'],{'x':{'r'}},{'x':True},set())
  self.assertEqual(selected,['x']);self.assertFalse(covered)
if __name__=='__main__':unittest.main()
