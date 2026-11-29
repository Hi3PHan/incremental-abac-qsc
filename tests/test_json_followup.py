from dataclasses import replace
import unittest

from src.incremental.json_balanced import BalancedDiscovery, BalancedOptions
from src.incremental.json_mining import JsonEvolutionScenario
from src.incremental.evolution import EvolutionConfig
from src.incremental.models import GroundTruthLabel
from src.research.json_followup import (FollowupDiscovery, FollowupExperiment,
    FollowupOptions, followup_config, PROFILES)
from tests.test_json_balanced import candidate
from tests.test_json_mining_improvements import sample


class FollowupTests(unittest.TestCase):
    def test_ttl_boundaries_for_all_predeclared_lengths(self):
        from src.incremental.selection import CounterexampleMemory
        for ttl in [2,4,8]:
            memory=CounterexampleMemory(ttl);witness=('u','o','read')
            memory.add([('candidate',witness)],3)
            self.assertEqual({witness},memory.active(3+ttl))
            self.assertEqual(set(),memory.active(4+ttl))

    def test_population_generator_is_public_deterministic_and_preserves_ids(self):
        from copy import deepcopy
        from experiments.evaluate_json_catalogue_robustness import population
        catalogue=dict(subjects={f'u{i}':dict(id=f'u{i}',teaches=['course0']) for i in range(3)},
            objects={f'o{i}':dict(id=f'o{i}',type='material',owner=f'u{i}') for i in range(3)})
        original=deepcopy(catalogue);a=population(catalogue,123)
        self.assertEqual(original,catalogue)
        self.assertEqual(a,population(catalogue,123))
        self.assertEqual(2,len({o['course'] for o in a['objects'].values()}))
        self.assertEqual(2,len({o['department'] for o in a['objects'].values()}))
        self.assertTrue(all(k==v['id'] for k,v in a['subjects'].items()))
        self.assertTrue(all(o['owner'] in a['subjects'] for o in a['objects'].values()))

    def test_residual_features_ignore_covered_and_duplicate_records(self):
        users, objects, records = sample()
        engine = FollowupDiscovery(FollowupOptions(residual_evidence=True), users, objects)
        c = candidate('a', [('role',['reader'])], [('type',['record'])])
        current = {('u0','o0','read')}
        updated = engine.residual_features(c, records+records, current, 2)
        self.assertEqual(3, updated.support)
        self.assertEqual(6, updated.request_count)
        self.assertEqual(3, updated.new_allow_count)
        self.assertEqual(1., updated.reliability)
        self.assertEqual(1., updated.demand_coverage)
        self.assertEqual(c.rule, updated.rule)

    def test_residual_features_do_not_use_evaluation_labels(self):
        u,o,rs=sample();engine=FollowupDiscovery(FollowupOptions(),u,o)
        c=candidate('a',[('role',['reader'])],[('type',['record'])])
        changed=[replace(r,ground_truth_label=GroundTruthLabel.CORRECT_DENY) for r in rs]
        self.assertEqual(engine.residual_features(c,rs,set(),2),
                         engine.residual_features(c,changed,set(),2))

    def test_relational_only_cannot_emit_refinement(self):
        u,o,rs=sample();engine=FollowupDiscovery(FollowupOptions(grammar='relational'),u,o)
        c=candidate('a',[('role',['reader'])],[('type',['record'])])
        out=engine.extra([c],rs,rs,[],set(),{('u0','o0','read')},set(),2,0)
        self.assertFalse(any(x.source=='refinement' for x in out))

    def test_refinement_only_disables_relation_engine(self):
        u,o,rs=sample();engine=FollowupDiscovery(FollowupOptions(grammar='refinement'),u,o)
        self.assertEqual([],engine.relational.update_batch(rs))

    def test_ttl_options_and_legacy_controls_remain_explicit(self):
        u,o,_=sample()
        self.assertEqual(8,followup_config('evidence-v4-ttl8',u,o).feedback_ttl_batches)
        self.assertEqual(2,followup_config('evidence-v2',u,o).feedback_ttl_batches)
        self.assertEqual(2,followup_config('evidence-v3-g',u,o).feedback_ttl_batches)

    def test_every_new_profile_matches_global_and_preserves_safety(self):
        catalogue=dict(format='json-mining-catalogue-v1',
            subjects={f'u{i}':dict(id=f'u{i}',role='reader',department='A') for i in range(2)},
            objects={f'o{i}':dict(id=f'o{i}',type='record',owner=f'u{i}') for i in range(2)},
            contexts=[dict(id='c',attributes={})],actions=['read'])
        cover={('c',f'u{i}',f'o{j}','read') for i in range(2) for j in range(2)}
        target=[dict(id='hidden',source_ids=['hidden'],delta=cover)]
        for profile in PROFILES:
            outputs=[]
            for mode in ['local','global_recompute']:
                sc=JsonEvolutionScenario(catalogue,'c',set(),target,
                    dict(allowed={q[1:] for q in cover},denied=set(),environment={}),
                    EvolutionConfig(seed=42,total_batches=5,requests_per_batch=40))
                config=replace(followup_config(profile,sc.users,sc.objects),maintenance_mode=mode)
                engine=FollowupExperiment(sc,config,profile=profile)
                engine.feedback.add([('x',('u0','o0','read'))],0)
                engine.public_semantics_changed()
                self.assertEqual({},engine.feedback.expires)
                result=engine.run()
                self.assertTrue(all(b.reviewed<=10 for b in result.batches))
                outputs.append(engine.snapshots)
            self.assertEqual(*outputs)

    def test_observation_label_erasure_preserves_full_discovery_and_review(self):
        from tests.test_json_mining import tiny_catalogue
        class Blinded(JsonEvolutionScenario):
            def generate_batch(self,*args,**kwargs):
                return [replace(r,ground_truth_label=None) for r in super().generate_batch(*args,**kwargs)]
        cat=tiny_catalogue()
        base={(f's{i}',f'o{j}','read') for i in range(2) for j in range(2)}
        delta={(f's{i}',f'o{j}','write') for i in range(2,4) for j in range(2,4)}
        for profile in PROFILES:
            outcomes=[]
            for cls in [JsonEvolutionScenario,Blinded]:
                sc=cls(cat,'open',{('open',*q) for q in base},
                    [dict(id='hidden',source_ids=['hidden'],delta={('open',*q) for q in delta})],
                    dict(allowed=base|delta,denied=set(),environment=dict(active=True)),
                    EvolutionConfig(seed=5,total_batches=5,requests_per_batch=40))
                engine=FollowupExperiment(sc,followup_config(profile,sc.users,sc.objects),profile=profile)
                result=engine.run()
                outcomes.append((engine.snapshots,[(r['candidate_id'],r['rank'],r['score'],r['review_decision'])
                                                   for r in result.candidate_events]))
            self.assertEqual(*outcomes,profile)


if __name__=='__main__': unittest.main()
