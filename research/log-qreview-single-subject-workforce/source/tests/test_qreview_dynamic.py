"""Dynamic feedback, native gates, public boundary and shared-input fixtures."""
from dataclasses import fields
from fractions import Fraction
from itertools import permutations
from unittest.mock import patch
import unittest
from src.incremental.qreview import PublicCandidate,rank,trace
from src.incremental.qreview_selection import choose_q
from src.incremental.review import oracle_review
from src.incremental.policy import PolicyRule,SemanticCache
from src.incremental.models import Candidate


def candidate(identity,actions,wsc=0,score=1.):
    return Candidate(identity,PolicyRule(identity,(),(),frozenset(actions)),frozenset({'u1','u2'}),frozenset({'o'}),wsc=wsc,score=score)


class QReviewTests(unittest.TestCase):
    def test_exact_ties_and_permutation(self):
        a=PublicCandidate('a','same',8,4,1,.2)
        b=PublicCandidate('b','same',2,2,1,.2)
        z=PublicCandidate('z','z',1,0,0,100.)
        self.assertEqual(a.q,b.q)
        for items in permutations([a,b,z]):self.assertEqual([c.candidate_id for c in rank(items)],['a','b','z'])
        self.assertEqual(trace([z])[0]['q_numerator'],0)
    def test_empty_and_invalid(self):
        self.assertEqual(rank([]),[])
        self.assertIsNone(choose_q([],{},0))
        for n,d,w in [(0,0,1),(1,2,1),(2,-1,1),(2,1,-1)]:
            with self.assertRaises(ValueError):PublicCandidate('x','x',n,d,w,1.)
    def test_public_boundary_excludes_labels_sources_and_io(self):
        self.assertEqual({f.name for f in fields(PublicCandidate)}, {'candidate_id','canonical_key','new_allow_count','demand_count','wsc','ahp_score'})
        for hidden in ['truth','activation','origin','target']:
            with self.assertRaises(TypeError):PublicCandidate('x','x',1,1,1,1.,**{hidden:True})
        with patch('builtins.open',side_effect=AssertionError('IO')):
            self.assertEqual(rank([PublicCandidate('x','x',1,1,1,1.)])[0].candidate_id,'x')
    def review(self,pool,requested,policy=(),risk=1.,truth_actions=('read','write')):
        choices=[];reranks=[]
        def select(pool,index,counts):
            choice=choose_q(pool,counts,index,trace=True);choices.append(choice);return choice['candidate_id']
        def ahp(pool):reranks.append([c.candidate_id for c in pool]);return sorted(pool,key=lambda c:-c.score)
        result=oracle_review(pool,list(policy),[PolicyRule('truth',(),(),frozenset(truth_actions))],
            {'u1':{},'u2':{}},{'o':{}},10,semantic_cache=SemanticCache(),oracle_cache=SemanticCache(),
            budget_aware=True,requested=requested,max_expansion_risk=risk,efficient=True,rerank=ahp,
            select_candidate=select,selector_uses_public_counts=True)
        return result,choices,reranks
    def test_approval_changes_counts_and_second_choice(self):
        requested={('u1','o','read'),('u2','o','read'),('u1','o','write')}
        pool=[candidate('A',['read'],0,.1),candidate('B',['read','write'],3,.9),candidate('C',['write'],0,.2)]
        result,choices,reranks=self.review(pool,requested)
        self.assertEqual(result.review_order,('A','C'))
        self.assertEqual([c['candidate_id'] for c in choices[0]['ranking']],['A','B','C'])
        self.assertEqual([c['candidate_id'] for c in choices[1]['ranking']],['C','B'])
        b0=next(c for c in choices[0]['ranking'] if c['candidate_id']=='B')
        b1=next(c for c in choices[1]['ranking'] if c['candidate_id']=='B')
        self.assertEqual((b0['new_allow_count'],b0['demand_count']),(4,3))
        self.assertEqual((b1['new_allow_count'],b1['demand_count']),(2,1))
        self.assertEqual(result.outcomes['B'],'redundant_skipped')
        self.assertEqual(len(reranks),2)
    def test_zero_demand_not_a_new_gate(self):
        result,choices,_=self.review([candidate('zero',['write'])],set())
        self.assertEqual(result.review_order,('zero',));self.assertEqual(choices[0]['q_numerator'],0)
    def test_native_skips_do_not_consume_feedback(self):
        old=[PolicyRule('p0',(),(),frozenset({'read'}))]
        pool=[candidate('redundant',['read']),candidate('risk',['noise']),candidate('valid',['write'])]
        result,choices,_=self.review(pool,{('u1','o','write'),('u2','o','write')},old,risk=.5)
        self.assertEqual(result.review_order,('valid',));self.assertEqual(choices[0]['feedback_position'],1)
        self.assertEqual(result.outcomes['redundant'],'redundant_skipped');self.assertEqual(result.outcomes['risk'],'risk_filtered')
    def test_rejection_keeps_counts_for_next_choice(self):
        pool=[candidate('bad',['noise'],0,2.),candidate('good',['read'],0,1.)]
        requested={(u,'o',a) for u in ['u1','u2'] for a in ['noise','read']}
        result,choices,_=self.review(pool,requested)
        self.assertEqual(result.outcomes['bad'],'over_granting')
        self.assertEqual(result.review_order,('bad','good'));self.assertEqual(choices[1]['demand_count'],2)
    def test_semantic_aliases_remain_separate(self):
        pool=[candidate('a',['read']),candidate('b',['read'])]
        choice=choose_q(pool,{'a':(2,2),'b':(2,2)},0,trace=True)
        self.assertEqual(len(choice['ranking']),2)
    def test_multivalue_partial_p0_counts(self):
        users={'u1':{'tags':frozenset({'a','b'})},'u2':{'tags':frozenset({'b'})}}
        objects={'o':{'type':'doc'}}
        p0=PolicyRule('p0',(('tags',frozenset({'a'})),),(),frozenset({'read'}))
        rr=PolicyRule('r',(('tags',frozenset({'b'})),),(('type',frozenset({'doc'})),),frozenset({'read'}))
        cache=SemanticCache();new=cache.rule(rr,users,objects)-cache.policy([p0],users,objects)
        self.assertEqual(new,{('u2','o','read')})
    def test_native_pool_unchanged_and_pipeline_safety(self):
        from tests.test_evidence_core import small_scenario
        from src.incremental.pipeline import IncrementalExperiment,PipelineConfig
        from src.incremental.replay import ReplayScenario
        from src.incremental.triage import TriageConfig
        from src.incremental.candidates import CandidateConfig
        initial=[]
        for mode in ['ahp_global','q_global']:
            source,tape,_=small_scenario()
            cfg=PipelineConfig(candidate_pool_mode='m0_plus_q_search',review_selection_mode=mode,completion_trace=True,diagnostics=False,
                triage=TriageConfig(mode='no_triage'),candidate=CandidateConfig(scoring_mode='ahp'),budget_aware_review=True,efficient_review=True)
            engine=IncrementalExperiment(ReplayScenario(source,tape,4),cfg);result=engine.run()
            initial.append(engine.completion_frames[0]['candidates'])
            self.assertEqual(result.summary['final_policy_precision'],1.)
            self.assertTrue(all(b.reviewed<=10 for b in result.batches))
        self.assertEqual(initial[0],initial[1])
    def test_invalid_combinations(self):
        from tests.test_evidence_core import small_scenario
        from src.incremental.pipeline import IncrementalExperiment,PipelineConfig
        source,_,_=small_scenario()
        for changes in [dict(candidate_pool_mode='m0'),dict(review_top_k=8),dict(budget_aware_review=False)]:
            args=dict(candidate_pool_mode='m0_plus_q_search',review_selection_mode='q_global');args.update(changes)
            with self.assertRaises(ValueError):IncrementalExperiment(source,PipelineConfig(**args))

if __name__=='__main__':unittest.main()
