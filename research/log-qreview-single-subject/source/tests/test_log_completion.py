from copy import deepcopy
from dataclasses import replace
import unittest
from src.biclique import Biclique
from src.incremental.candidates import CandidateConfig, generate_candidates
from src.incremental.completion import refresh_evidence, ReviewQueue
from src.incremental.demand_graph import DemandGraphStore
from src.incremental.models import Candidate, GroundTruthLabel
from src.incremental.policy import PolicyRule, SemanticCache
from src.incremental.review import oracle_review
from tests.test_seed_repair import rec


class CompletionTests(unittest.TestCase):
    def setup_scope(self):
        users={'a1':{'dept':'A','region':'X'},'a2':{'dept':'A','region':'X'},
               'b':{'dept':'B','region':'X'},'c':{'dept':'B','region':'Y'}}
        objects={'o':{'kind':'doc'}}
        records=[rec(i,u,'o') for i,u in enumerate(['a1','a2'])]
        store=DemandGraphStore();store.upsert(records)
        index={'read':{Biclique(frozenset({'u::a1','u::a2'}),frozenset({'r::o'}))}}
        return users,objects,records,store,index

    def test_two_equivalent_roots_find_child_missing_from_reduced_root(self):
        u,o,r,g,index=self.setup_scope();cache=SemanticCache()
        cfg=CandidateConfig(drop_one_generalization=True,simplify_before_generalization=True)
        normal=generate_candidates(index,g,u,o,[],r,1,cfg,semantic_cache=cache)
        diag={};expanded=generate_candidates(index,g,u,o,[],r,1,replace(cfg,retain_representations=True),semantic_cache=cache,diagnostics=diag)
        desired={('a1','o','read'),('a2','o','read'),('b','o','read')}
        self.assertFalse(any(cache.rule(c.rule,u,o)==desired for c in normal))
        self.assertTrue(any(cache.rule(c.rule,u,o)==desired for c in expanded))
        self.assertLessEqual(diag['generalizations_attempted'],8)
        self.assertEqual(2,diag['representation_roots'])

    def test_representation_caps_and_label_noninterference(self):
        u,o,r,g,index=self.setup_scope()
        cfg=CandidateConfig(drop_one_generalization=True,simplify_before_generalization=True,
            retain_representations=True,max_generalizations_per_rule=1,max_generalizations_per_batch=1,new_allow_evidence=True)
        diag={};a=generate_candidates(index,g,u,o,[],r,1,cfg,diagnostics=diag)
        b=generate_candidates(index,g,u,o,[],[replace(x,ground_truth_label=GroundTruthLabel.CORRECT_DENY) for x in r],1,cfg)
        self.assertLessEqual(diag['generalizations_attempted'],1)
        self.assertEqual([(c.key,c.score,c.support) for c in a],[(c.key,c.score,c.support) for c in b])
        self.assertEqual(len({c.rule.canonical_key for c in a}),len(a))

    def test_evidence_deduplicates_ids_and_refreshes_after_policy_update(self):
        u,o,r,g,index=self.setup_scope();cache=SemanticCache()
        c=generate_candidates(index,g,u,o,[],r,1,semantic_cache=cache)[0]
        refresh_evidence([c],r+r,set(),u,o,cache,1)
        self.assertEqual(2,c.support)
        current={('a1','o','read')}
        refresh_evidence([c],r,current,u,o,cache,1)
        self.assertEqual(1,c.support);self.assertEqual(1,c.new_allow_count)
        refresh_evidence([c],r,cache.rule(c.rule,u,o),u,o,cache,1)
        self.assertEqual(0,c.support);self.assertEqual(0,c.new_allow_count)

    def test_repeated_real_events_for_same_permission_still_count(self):
        u,o,r,g,index=self.setup_scope();cache=SemanticCache()
        c=generate_candidates(index,g,u,o,[],r,1,semantic_cache=cache)[0]
        extra=rec(99,'a1','o')
        refresh_evidence([c],r+[extra],set(),u,o,cache,10)
        self.assertEqual(3,c.support);self.assertEqual(2,c.batches_seen)

    def test_queue_only_retains_unreviewed_and_discards_covered(self):
        u,o,r,g,index=self.setup_scope();cache=SemanticCache()
        c=generate_candidates(index,g,u,o,[],r,1,semantic_cache=cache)[0]
        q=ReviewQueue();requested={x.request.permission for x in r}
        fresh,priority=q.merge([c],set(),requested,u,o,cache,1,1.)
        self.assertIsNone(priority)
        q.finish(fresh,{},set(),requested,u,o,cache)
        pending,priority=q.merge([],set(),requested,u,o,cache,2,1.)
        self.assertEqual(c.candidate_id,priority)
        q.finish(pending,{c.candidate_id:'over_granting'},set(),requested,u,o,cache)
        self.assertFalse(q.pending)
        q.finish([c],{},set(),requested,u,o,cache)
        pending,_=q.merge([],requested,requested,u,o,cache,3,1.)
        self.assertEqual([],pending)

    def test_priority_uses_existing_review_budget(self):
        u,o,r,g,index=self.setup_scope();cache=SemanticCache()
        base=generate_candidates(index,g,u,o,[],r,1,semantic_cache=cache)[0]
        bad=deepcopy(base);bad.rule=replace(base.rule,subject_conditions=());bad.candidate_id='bad'
        current=[]
        review=oracle_review([bad,base],current,[base.rule],u,o,1,cache,
            budget_aware=True,requested={x.request.permission for x in r},priority_id=base.candidate_id)
        self.assertEqual(1,review.reviewed);self.assertEqual(1,len(review.approved))
        self.assertEqual((base.candidate_id,),review.review_order)

    def test_missing_evidence_cannot_borrow_parent_support(self):
        u,o,r,g,index=self.setup_scope();cache=SemanticCache()
        c=generate_candidates(index,g,u,o,[],r,1,semantic_cache=cache)[0]
        refresh_evidence([c],[],set(),u,o,cache,1)
        self.assertEqual(0,c.support);self.assertEqual(0,c.stability);self.assertEqual(0,c.diversity)

    def test_defaults_disable_new_mechanisms(self):
        from src.incremental.pipeline import PipelineConfig
        c=CandidateConfig();p=PipelineConfig()
        self.assertFalse(c.new_allow_evidence);self.assertFalse(c.retain_representations)
        self.assertFalse(p.review_queue);self.assertFalse(p.completion_trace)

class PipelineCompletionTests(unittest.TestCase):
    def test_combined_profile_is_safe_and_matches_global_recompute(self):
        from pathlib import Path
        from src.incremental.evolution import EvolutionScenario,EvolutionConfig
        from src.incremental.replay import ReplayScenario,build_tape
        from src.incremental.pipeline import PipelineConfig,IncrementalExperiment
        source=EvolutionScenario.from_abac_file(Path(__file__).resolve().parents[1]/'datasets/abac-datasets/university.abac',
            EvolutionConfig(total_batches=8,requests_per_batch=30,seed=42),holdout_count=2)
        tape=build_tape(source,240)
        cfg=PipelineConfig(completion_trace=True,review_queue=True,budget_aware_review=True,efficient_review=True,
            candidate=CandidateConfig(scoring_mode='ahp',new_allow_evidence=True,retain_representations=True,
                drop_one_generalization=True,simplify_before_generalization=True))
        local=IncrementalExperiment(ReplayScenario(source,tape,30),cfg)
        glob=IncrementalExperiment(ReplayScenario(source,tape,30),replace(cfg,maintenance_mode='global_recompute'))
        a,b=local.run(),glob.run()
        self.assertEqual(a.policy_snapshots,b.policy_snapshots)
        self.assertEqual(1.,a.summary['final_policy_precision'])
        self.assertTrue(all(x.reviewed<=10 for x in a.batches))
        self.assertTrue(all('targets' not in f and 'oracle_valid' not in f for f in local.completion_frames))

class EvaluationSerializationTests(unittest.TestCase):
    def test_saved_reference_preserves_relational_and_set_valued_semantics(self):
        import sys,json
        from pathlib import Path
        from dataclasses import asdict
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments'))
        from completion_analysis import rule,evaluation_catalog
        from run_revision import serial
        from src.abac_parser import Constraint
        from src.incremental.policy import policy_semantics
        users={'a':{'groups':frozenset({'x','y'})},'b':{'groups':frozenset({'z'})}}
        objects={'o':{'group':'x'},'p':{'group':'z'}}
        original=PolicyRule('r',(),(),frozenset({'read'}),constraints=(Constraint('groups','contains','group'),))
        ref=json.loads(json.dumps(dict(users=users,objects=objects,rule=asdict(original)),default=serial))
        u,o=evaluation_catalog(ref)
        self.assertEqual(policy_semantics([original],users,objects),policy_semantics([rule(ref['rule'])],u,o))
