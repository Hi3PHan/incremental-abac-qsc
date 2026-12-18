from copy import deepcopy
from dataclasses import asdict,replace
import json
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments'))
from run_workflow_recovery_pilot import config,stable,PROFILES
from recovery_observation import observe
from src.incremental.weighting import WeightCalibrator
from src.incremental.candidates import CandidateConfig,generate_candidates
from src.incremental.policy import SemanticCache
from tests import test_log_completion as completion_tests


class WorkflowRecoveryPilotTests(unittest.TestCase):
    def calibrator(self,interval):
        c=CandidateConfig()
        return WeightCalibrator(mode='ahp',pairwise_matrix=c.ahp_pairwise_matrix,
                                warmup_batches=3,recalibration_interval=interval)

    def test_presets_change_only_two_existing_candidate_fields(self):
        for ds in ['university','workforce','edocument']:
            base=asdict(config(ds,'M0'))
            for profile in PROFILES:
                actual=asdict(config(ds,profile));candidate=actual.pop('candidate');baseline=deepcopy(base);old=baseline.pop('candidate')
                self.assertEqual(actual,baseline)
                changes={k for k in old if candidate[k]!=old[k]}
                allowed=set()
                if profile in {'N','N+P-all'}:allowed.add('recalibration_interval')
                if profile in {'P-all','N+P-all'} and old['partition_seed_mode']!='all':allowed.add('partition_seed_mode')
                self.assertEqual(allowed,changes)
                self.assertEqual(3,candidate['warmup_batches'])
                self.assertEqual('ahp',candidate['scoring_mode'])
                self.assertEqual(stable(asdict(config(ds,profile))),stable(json.loads(json.dumps(asdict(config(ds,profile)),default=lambda x:sorted(x)))))

    def test_bounds_update_between_batches_without_changing_AHP_weights(self):
        old=self.calibrator(0);new=self.calibrator(1)
        first=[[.2,.3,4,.4,.2],[.8,.9,8,.8,.6]]
        later=[[.01,.2,1,.1,.05],[.1,.9,12,.9,.9]]
        for c in [old,new]:c.score(first,2)
        old_bounds=deepcopy(old.bounds)
        _,ow,_=old.score(later,3);_,nw,details=new.score(later,3)
        self.assertEqual(old_bounds,old.bounds)
        self.assertNotEqual(old_bounds,new.bounds)
        np.testing.assert_allclose(ow,nw,rtol=0,atol=1e-12)
        self.assertTrue(details['recalibrated'])
        self.assertEqual(3,new.last_calibrated_batch)

    def test_rerank_after_approval_holds_post_warmup_bounds(self):
        c=self.calibrator(1)
        _,weights,_=c.score([[.2,.5,4,.5,.3],[.8,1.,8,1.,.8]],2)
        bounds=deepcopy(c.bounds)
        after_approval=deepcopy(c)
        _,new_weights,details=after_approval.score([[.05,.4,3,.2,.1]],2)
        self.assertEqual(bounds,after_approval.bounds)
        self.assertFalse(details['recalibrated'])
        np.testing.assert_allclose(weights,new_weights,rtol=0,atol=1e-12)
        self.assertEqual(bounds,c.bounds)

    def test_constant_column_and_empty_pool(self):
        c=self.calibrator(1)
        _,_,d=c.score([[.3,.5,4,.4,.2],[.3,.5,4,.4,.2]],2)
        self.assertTrue(all(abs(v-.5)<1e-12 for row in d['normalized_values'] for v in row))
        scores,weights,detail=c.score(np.empty((0,5)),3)
        self.assertEqual(0,len(scores));self.assertEqual({},detail)

    def test_warmup_remains_inherited_per_call_behavior(self):
        a=self.calibrator(0);b=self.calibrator(1)
        matrix=[[.1,.2,2,.3,.4],[.8,.9,8,.7,.6]]
        for batch in [0,1]:
            sa,wa,_=a.score(matrix,batch);sb,wb,_=b.score(matrix,batch)
            np.testing.assert_allclose(sa,sb);np.testing.assert_allclose(wa,wb)
            self.assertIsNone(a.bounds);self.assertIsNone(b.bounds)

    def test_normalization_never_changes_candidate_semantics_on_same_input(self):
        fixture=completion_tests.CompletionTests();u,o,records,graph,index=fixture.setup_scope()
        cache=SemanticCache();scopes={}
        for p in PROFILES:
            cfg=config('workforce',p).candidate
            pool=generate_candidates(index,graph,u,o,[],records,3,cfg,semantic_cache=cache)
            scopes[p]={frozenset(cache.rule(c.rule,u,o)) for c in pool}
        self.assertEqual(scopes['M0'],scopes['N'])
        self.assertEqual(scopes['P-all'],scopes['N+P-all'])

    def test_observation_preserves_outputs_and_real_bounds_in_review(self):
        from src.incremental.evolution import EvolutionConfig,EvolutionScenario
        from src.incremental.replay import ReplayScenario,build_tape
        from src.incremental.pipeline import IncrementalExperiment
        source=EvolutionScenario.from_abac_file(Path(__file__).resolve().parents[1]/'datasets/abac-datasets/university.abac',
            EvolutionConfig(total_batches=8,requests_per_batch=30,seed=42),holdout_count=2)
        tape=build_tape(source,240);cfg=config('university','N')
        a=IncrementalExperiment(ReplayScenario(source,tape,30),cfg)
        b=IncrementalExperiment(ReplayScenario(source,tape,30),cfg)
        original=a.run()
        with observe(b):instrumented=b.run()
        self.assertEqual(original.policy_snapshots,instrumented.policy_snapshots)
        self.assertEqual(a.completion_frames,b.completion_frames)
        self.assertTrue(b.ranking_observations)
        by_batch={}
        for e in b.ranking_observations:
            if e['stage']=='initial' and e['candidates'] and e['batch']>=2:
                by_batch[e['batch']]=e['normalization']['normalization_bounds']
            if e['stage']=='review' and e['candidates'] and e['batch'] in by_batch:
                self.assertEqual(by_batch[e['batch']],e['normalization']['normalization_bounds'])


if __name__=='__main__':unittest.main()
