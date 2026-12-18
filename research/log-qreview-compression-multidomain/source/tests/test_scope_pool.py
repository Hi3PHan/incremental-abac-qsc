"""Integration contracts for scope search, native features, and review isolation."""
from copy import deepcopy
from dataclasses import replace
from itertools import product
import unittest
from unittest.mock import patch

from src.incremental.scope_pool import generate_pool,adapt,parse_rule
from src.incremental.scope_search import generate
from src.incremental.policy import PolicyRule,SemanticCache
from src.incremental.models import AuthorizationRequest,AuthorizationDecisionRecord,Decision,GroundTruthLabel
from src.incremental.candidates import CandidateConfig,generate_candidates,rank_candidates
from src.incremental.demand_graph import DemandGraphStore
from src.incremental.local_biclique import LocalBicliqueMaintainer
from src.incremental.weighting import WeightCalibrator
from src.incremental.review import oracle_review


def raw(c):
    return (c.support,c.batches_seen,c.demand_coverage,c.stability,c.diversity,c.expansion_risk,c.wsc,c.source_users,c.source_objects)


class PoolTests(unittest.TestCase):
    def setUp(self):
        self.users={'u1':dict(dept='A',role='employee',tags=frozenset({'shared','one'})),
                    'u2':dict(dept='A',role='employee',tags=frozenset({'shared','two'})),
                    'u3':dict(dept='B',role='employee',tags=frozenset({'shared'}))}
        self.objects={'o1':dict(type='doc',color='red'),'o2':dict(type='doc',color='blue')}
        self.records=[]
        for i,(u,o,b) in enumerate([('u1','o1',0),('u2','o2',0),('u1','o1',1),('u3','o2',1)]):
            self.records.append(AuthorizationDecisionRecord(AuthorizationRequest(str(i),b,i,u,o,'read',self.users[u],self.objects[o]),Decision.DENY,0,ground_truth_label=GroundTruthLabel.CORRECT_DENY))
        self.store=DemandGraphStore();self.index=LocalBicliqueMaintainer(2)
        self.index.update(self.store.graphs,self.store.upsert(self.records))
        self.cfg=CandidateConfig(scoring_mode='ahp')

    def pool(self,mode,policy=(),records=None,diagnostics=None):
        sem=SemanticCache();active=[r for r in self.records if r.request.permission not in sem.policy(policy,self.users,self.objects)]
        return generate_pool(self.index.index,self.store,self.users,self.objects,policy,active,1,self.cfg,
            semantic_cache=sem,diagnostics=diagnostics,promoted_records=self.records if records is None else records,
            mode=mode,risk_limit=1.,trace=True)

    def test_off_native_features_order_scores_exact(self):
        a=self.pool('m0');b=generate_candidates(self.index.index,self.store,self.users,self.objects,[],self.records,1,self.cfg,semantic_cache=SemanticCache())
        self.assertEqual([(c.key,raw(c),c.score) for c in a],[(c.key,raw(c),c.score) for c in b])

    def test_union_preserves_every_m0_candidate_and_raw_feature(self):
        a=self.pool('m0');b=self.pool('m0_plus_q_search')
        self.assertEqual([(c.candidate_id,raw(c)) for c in a],[(c.candidate_id,raw(c)) for c in b[:len(a)]])

    def test_q_only_does_not_invoke_m0_generator(self):
        with patch('src.incremental.scope_pool.generate_candidates',side_effect=AssertionError('M0 called')):
            self.assertTrue(self.pool('q_search'))

    def test_support_counts_events_not_unique_permissions(self):
        diag={};pool=self.pool('q_search',diagnostics=diag)
        found=False
        for e in diag['q_adapter_evidence']:
            if e['support_event_count']>e['unique_permission_count']:found=True
            c=next(c for c in pool if c.candidate_id==e['candidate_id'])
            self.assertEqual(c.support,e['support_event_count'])
        self.assertTrue(found)

    def test_covered_evidence_can_support_structure_but_not_demand(self):
        old=PolicyRule('p0',(('dept',frozenset({'B'})),),(('type',frozenset({'doc'})),),frozenset({'read'}))
        diag={};pool=self.pool('q_search',policy=[old],diagnostics=diag)
        current=SemanticCache().policy([old],self.users,self.objects)
        for c in pool:
            sem=SemanticCache().rule(c.rule,self.users,self.objects);new=sem-current
            d={r.request.permission for r in self.records}-current
            self.assertEqual(c.new_allow_count,len(new));self.assertEqual(c.demand_coverage,len(new&d)/len(d))

    def test_empty_and_all_covered_pool(self):
        old=PolicyRule('all',(),(),frozenset({'read'}))
        self.assertFalse(self.pool('q_search',policy=[old]))

    def test_hidden_labels_do_not_change_pool_features_or_ranking(self):
        a=self.pool('q_search')
        changed=[replace(r,ground_truth_label=GroundTruthLabel.UNMET_DEMAND) for r in self.records]
        b=self.pool('q_search',records=changed)
        ca=WeightCalibrator('ahp',self.cfg.ahp_pairwise_matrix,warmup_batches=3)
        cb=deepcopy(ca)
        a=rank_candidates(a,self.cfg,ca,1);b=rank_candidates(b,self.cfg,cb,1)
        self.assertEqual([(c.key,raw(c),c.score) for c in a],[(c.key,raw(c),c.score) for c in b])

    def test_review_recomputes_newallow_and_never_exceeds_budget(self):
        pool=self.pool('q_search');truth=[PolicyRule('truth',(),(),frozenset({'read'}))]
        result=oracle_review(pool,[],truth,self.users,self.objects,2,semantic_cache=SemanticCache(),oracle_cache=SemanticCache(),
            budget_aware=True,requested={r.request.permission for r in self.records},efficient=True,
            rerank=lambda p:rank_candidates(p,self.cfg,current_batch=1))
        self.assertLessEqual(result.reviewed,2)

    def test_evaluation_cache_does_not_warm_algorithm_cache(self):
        algorithm=SemanticCache();evaluation=SemanticCache()
        r=PolicyRule('truth',(),(),frozenset({'read'}));before=algorithm.info()
        evaluation.rule(r,self.users,self.objects)
        self.assertEqual(before,algorithm.info())

    def test_multivalue_graph_adapter_matches_native(self):
        diag={};pool=self.pool('q_search',diagnostics=diag)
        self.assertTrue(any(k=='tags' for c in pool for k,v in c.rule.subject_conditions))
        for c in pool:
            actual={r.request.subject_id for r in self.records if r.request.permission in SemanticCache().rule(c.rule,self.users,self.objects)}
            self.assertEqual(c.source_users,actual)

    def test_full_pipeline_modes_and_distinct_cache_lanes(self):
        from tests.test_evidence_core import small_scenario
        from src.incremental.pipeline import IncrementalExperiment,PipelineConfig
        from src.incremental.replay import ReplayScenario
        from src.incremental.triage import TriageConfig
        for mode in ['m0','q_search','m0_plus_q_search']:
            source,tape,target=small_scenario()
            cfg=PipelineConfig(candidate_pool_mode=mode,completion_trace=True,diagnostics=False,
                triage=TriageConfig(mode='no_triage'),candidate=CandidateConfig(scoring_mode='ahp'),
                budget_aware_review=True,efficient_review=True)
            experiment=IncrementalExperiment(ReplayScenario(source,tape,4),cfg)
            result=experiment.run()
            self.assertEqual(result.summary['final_policy_precision'],1.)
            self.assertTrue(all(b.reviewed<=10 for b in result.batches))
            self.assertEqual(len(experiment.scope_cost_history),2)
            self.assertEqual(len({id(experiment.semantic_cache),id(experiment.evaluation_semantic_cache),id(experiment.reviewer_semantic_cache)}),3)

    def test_other_mechanism_combinations_are_rejected(self):
        from tests.test_evidence_core import small_scenario
        from src.incremental.pipeline import IncrementalExperiment,PipelineConfig
        source,_,_=small_scenario()
        for kwargs in [dict(review_queue=True),dict(mining_evidence_mode='initial_gap'),dict(demand_graph_mode='uncovered')]:
            with self.assertRaises(ValueError):IncrementalExperiment(source,PipelineConfig(candidate_pool_mode='q_search',**kwargs))


if __name__=='__main__':unittest.main()
