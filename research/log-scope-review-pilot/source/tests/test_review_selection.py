"""Source schedule invariants; generation/features remain frozen."""
import unittest
from src.incremental.review_selection import choose_source
from src.incremental.review import oracle_review
from src.incremental.policy import PolicyRule,SemanticCache
from src.incremental.models import Candidate

def candidate(identity,action='read'):
    rule=PolicyRule(identity,(),(),frozenset({action}))
    return Candidate(identity,rule,frozenset({'u'}),frozenset({'o'}),score=1.)

class SourceScheduleTests(unittest.TestCase):
    def test_fixed_five_each_when_both_available(self):
        ids=[f'q{i}' for i in range(6)]+[f'm{i}' for i in range(6)]
        origins={i:('Q' if i.startswith('q') else 'M0') for i in ids};selected=[]
        for n in range(10):
            x=choose_source(ids,origins,n);selected.append(x);ids.remove(x['candidate_id'])
        self.assertEqual([x['actual_source'] for x in selected],['M0','Q']*5)
        self.assertFalse(any(x['borrowed'] for x in selected))
    def test_highest_native_rank_within_requested_source(self):
        x=choose_source(['q','m2','m1'],{'q':'Q','m1':'M0','m2':'M0'},0)
        self.assertEqual((x['candidate_id'],x['AHP_rank']),('m2',2))
    def test_borrow_from_either_lane(self):
        self.assertTrue(choose_source(['q'],{'q':'Q'},0)['borrowed'])
        self.assertTrue(choose_source(['m'],{'m':'M0'},1)['borrowed'])
    def test_borrow_consumes_current_slot_not_future_slot(self):
        a=choose_source(['q1','q2'],{'q1':'Q','q2':'Q'},0)
        b=choose_source(['m','q2'],{'m':'M0','q2':'Q'},1)
        self.assertEqual([a['candidate_id'],b['candidate_id']],['q1','q2'])
    def test_batch_reset_is_stateless(self):
        for _ in range(3):self.assertEqual(choose_source(['q','m'],{'q':'Q','m':'M0'},0)['requested_source'],'M0')
    def test_empty_invalid_origins_and_index(self):
        self.assertIsNone(choose_source([],{},0))
        for origins in [{},{'x':'oracle'}]:
            with self.assertRaises(ValueError):choose_source(['x'],origins,0)
        for index in [-1,10]:
            with self.assertRaises(ValueError):choose_source(['x'],{'x':'M0'},index)
        with self.assertRaises(ValueError):choose_source(['x','x'],{'x':'M0'},0)
    def run_review(self,pool,origins,policy=(),risk=1.,rerank=None):
        decisions=[];calls=[]
        def select(remaining,index):
            calls.append(index);x=choose_source([c.candidate_id for c in remaining],origins,index)
            decisions.append(x);return x['candidate_id']
        result=oracle_review(pool,list(policy),[PolicyRule('truth',(),(),frozenset({'read','write'}))],
            {'u':{}},{'o':{}},10,semantic_cache=SemanticCache(),oracle_cache=SemanticCache(),
            budget_aware=True,requested={('u','o','read'),('u','o','write')},max_expansion_risk=risk,
            efficient=True,rerank=rerank or (lambda p:p),select_candidate=select)
        return result,decisions,calls
    def test_native_redundant_and_risk_skips_do_not_consume_slot(self):
        pool=[candidate('mread'),candidate('mnoise','noise'),candidate('qwrite','write')]
        old=[PolicyRule('p0',(),(),frozenset({'read'}))]
        r,d,calls=self.run_review(pool,{'mread':'M0','mnoise':'M0','qwrite':'Q'},old,risk=.5)
        self.assertEqual(calls,[0]);self.assertEqual(r.review_order,('qwrite',))
        self.assertEqual(r.outcomes['mread'],'redundant_skipped');self.assertEqual(r.outcomes['mnoise'],'risk_filtered')
        self.assertTrue(d[0]['borrowed'])
    def test_approval_recomputes_newallow(self):
        r,d,calls=self.run_review([candidate('qdup'),candidate('m'),candidate('qwrite','write')],{'qdup':'Q','m':'M0','qwrite':'Q'})
        self.assertEqual(r.review_order,('m','qwrite'));self.assertEqual(calls,[0,1]);self.assertEqual(r.outcomes['qdup'],'redundant_skipped')
    def test_native_reranking_before_source_choice(self):
        seen=[]
        def rank(p):seen.append([c.candidate_id for c in p]);return list(reversed(p))
        r,d,_=self.run_review([candidate('qwrite','write'),candidate('m'),candidate('qread')],{'qwrite':'Q','qread':'Q','m':'M0'},rerank=rank)
        self.assertEqual(r.review_order,('m','qwrite'));self.assertEqual(len(seen),2)
    def test_native_mode_order(self):
        r=oracle_review([candidate('q'),candidate('m','write')],[],[PolicyRule('t',(),(),frozenset({'read','write'}))],{'u':{}},{'o':{}},10,
            budget_aware=True,requested={('u','o','read'),('u','o','write')},rerank=lambda p:p)
        self.assertEqual(r.review_order,('q','m'))
    def test_alias_keeps_m0_origin(self):
        from tests.test_scope_pool import PoolTests
        fixture=PoolTests();fixture.setUp();d={};pool=fixture.pool('m0_plus_q_search',diagnostics=d)
        self.assertTrue(d['q_aliases'])
        for alias in d['q_aliases']:self.assertEqual(d['candidate_origins'][alias['retained_id']],'M0')
        self.assertEqual(choose_source([c.candidate_id for c in pool],d['candidate_origins'],0)['actual_source'],'M0')
    def test_hidden_labels_have_no_selector_interface(self):
        answers=[]
        for hidden_truth,hidden_activation in [(True,1),(False,7)]:
            answers.append([choose_source(['q','m'],{'q':'Q','m':'M0'},i) for i in range(2)])
        self.assertEqual(answers[0],answers[1])
    def test_pipeline_shared_first_pool_and_safety(self):
        from tests.test_evidence_core import small_scenario
        from src.incremental.pipeline import IncrementalExperiment,PipelineConfig
        from src.incremental.replay import ReplayScenario
        from src.incremental.triage import TriageConfig
        from src.incremental.candidates import CandidateConfig
        initial=[]
        for mode in ['ahp_global','source_alternating_5_5']:
            source,tape,_=small_scenario()
            cfg=PipelineConfig(candidate_pool_mode='m0_plus_q_search',review_selection_mode=mode,completion_trace=True,diagnostics=False,
                triage=TriageConfig(mode='no_triage'),candidate=CandidateConfig(scoring_mode='ahp'),budget_aware_review=True,efficient_review=True)
            e=IncrementalExperiment(ReplayScenario(source,tape,4),cfg);result=e.run();initial.append(e.completion_frames[0]['candidates'])
            self.assertEqual(result.summary['final_policy_precision'],1.);self.assertTrue(all(b.reviewed<=10 for b in result.batches))
            self.assertEqual(len(e.review_sequence_history),2)
        self.assertEqual(initial[0],initial[1])
    def test_invalid_pipeline_combinations(self):
        from tests.test_evidence_core import small_scenario
        from src.incremental.pipeline import IncrementalExperiment,PipelineConfig
        source,_,_=small_scenario()
        for changes in [dict(candidate_pool_mode='m0'),dict(review_top_k=8),dict(budget_aware_review=False)]:
            args=dict(candidate_pool_mode='m0_plus_q_search',review_top_k=10,budget_aware_review=True,review_selection_mode='source_alternating_5_5');args.update(changes)
            with self.assertRaises(ValueError):IncrementalExperiment(source,PipelineConfig(**args))

if __name__=='__main__':unittest.main()
