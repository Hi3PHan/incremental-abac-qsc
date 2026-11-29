from dataclasses import replace
import unittest

from src.abac_parser import Constraint
from src.incremental.json_balanced import (BalancedDiscovery, BalancedOptions, CatalogueSemantics,
                                           reference_aliases)
from src.incremental.models import Candidate, GroundTruthLabel
from src.incremental.policy import PolicyRule, rule_semantics
from src.incremental.review import ReviewResult, oracle_review
from src.incremental.selection import CounterexampleMemory
from tests.test_json_mining_improvements import sample


def candidate(name, sc, oc, source='static'):
    rule=PolicyRule(name,tuple((k,frozenset(v)) for k,v in sc),tuple((k,frozenset(v)) for k,v in oc),frozenset({'read'}))
    return Candidate(name,rule,frozenset(),frozenset(),source=source,wsc=rule.complexity)


class BalancedTests(unittest.TestCase):
    def test_reduction_preserves_entire_catalogue_not_only_observed_pairs(self):
        users,objects,_=sample()
        objects['o2']=dict(rid='o2',type='private',constant='different')
        c=candidate('long',[('role',['reader']),('constant',['same'])],
                    [('type',['record']),('constant',['same'])])
        s=CatalogueSemantics(users,objects);reduced=s.reduce(c)
        self.assertEqual(rule_semantics(c.rule,users,objects),s.cover(reduced.rule))
        self.assertLess(reduced.wsc,c.wsc)
        self.assertTrue(reduced.rule.subject_conditions and reduced.rule.object_conditions)

    def test_equal_additions_are_deduplicated_without_summing_evidence(self):
        u,o,records=sample();runtime=BalancedDiscovery(BalancedOptions(reduce=True),u,o)
        a=candidate('a',[('role',['reader'])],[('type',['record'])])
        b=candidate('b',[('role',['reader']),('constant',['same'])],[('type',['record'])])
        a.support=b.support=4
        result=runtime.prepare([a,b],records,set(),1)
        self.assertEqual(1,len(result));self.assertEqual(4,result[0].support)
        self.assertEqual({'a','b'},runtime.provenance[result[0].candidate_id])

    def test_queue_retains_unreviewed_candidate_and_expires_feedback_only_by_ttl(self):
        u,o,records=sample();runtime=BalancedDiscovery(BalancedOptions(queue=True),u,o)
        c=candidate('a',[('role',['reader'])],[('type',['record'])])
        runtime.prepare([c],records,set(),1)
        retained=runtime.prepare([],records,set(),2)
        self.assertEqual([c.key],[x.key for x in retained])
        memory=CounterexampleMemory(2);memory.add([('a',('u0','o0','read'))],1)
        covers={'a':runtime.semantics.cover(c.rule)}
        self.assertFalse(memory.filter(retained,covers,set(),3)[0])
        self.assertEqual(1,len(memory.filter(retained,covers,set(),4)[0]))
        runtime.reviewed(ReviewResult(1,(),(c,)))
        self.assertFalse(runtime.pending)

    def test_queue_drops_covered_or_unobserved_candidates(self):
        u,o,records=sample();runtime=BalancedDiscovery(BalancedOptions(queue=True),u,o)
        c=candidate('a',[('role',['reader'])],[('type',['record'])])
        self.assertFalse(runtime.prepare([c],[],set(),1))
        runtime.prepare([c],records,set(),1)
        self.assertFalse(runtime.prepare([],records,runtime.semantics.cover(c.rule),2))

    def test_aliases_fix_ownership_without_changing_acl_ids_or_types(self):
        users={'u1':{'uid':'u1'},'u2':{'uid':'u2'}}
        objects={'o':{'rid':'o','owner':'"u1"'}}
        aliased=reference_aliases(users)
        rule=PolicyRule('owned',(),(),frozenset({'read'}),(Constraint('reference_uid','eq','owner'),))
        self.assertEqual({('u1','o','read')},rule_semantics(rule,aliased,objects))
        self.assertEqual('u1',aliased['u1']['uid'])
        self.assertFalse(rule_semantics(rule,aliased,{'o':{'rid':'o'}}))

    def test_refill_counts_calls_and_preserves_legacy_shortlist_behavior(self):
        users={'u':{'role':'reader'}};objects={'a':{'type':'a'},'b':{'type':'b'}}
        a=candidate('a',[('role',['reader'])],[('type',['a'])])
        duplicate=replace(a,candidate_id='dup')
        b=candidate('b',[('role',['reader'])],[('type',['b'])])
        args=([a,duplicate,b],[],[a.rule,b.rule],users,objects,2)
        legacy=oracle_review(*args,reuse_within_batch=True)
        new=oracle_review([a,duplicate,b],[],[a.rule,b.rule],users,objects,2,
                          reuse_within_batch=True,refill_skips=True)
        self.assertEqual(1,legacy.reviewed);self.assertEqual(2,new.reviewed)
        self.assertEqual(2,len(new.approved));self.assertEqual(1,len(new.skipped))

    def test_oldest_slot_and_quota_never_increase_top_k(self):
        u,o,records=sample();runtime=BalancedDiscovery(BalancedOptions(queue=True,novel_slots=3),u,o)
        graph=[candidate(f'g{i}',[('role',['reader'])],[('type',['record'])]) for i in range(12)]
        # Distinct keys are needed to represent distinct pending hypotheses.
        for i,c in enumerate(graph):c.rule=replace(c.rule,actions=frozenset({f'a{i}'}))
        short=[replace(c,candidate_id=f'n{i}',source='static_pattern',rule=replace(c.rule,actions=frozenset({f'n{i}'}))) for i,c in enumerate(graph[:6])]
        runtime.first_seen={c.key:1 for c in graph+short};runtime.first_seen[short[-1].key]=0
        ordered=runtime.order(graph+short,10)
        self.assertEqual(short[-1].key,ordered[0].key)
        self.assertEqual(3,sum(c.source=='static_pattern' for c in ordered[:10]))
        self.assertEqual(18,len({c.candidate_id for c in ordered}))

    def test_label_changes_cannot_change_preparation(self):
        u,o,records=sample();c=candidate('a',[('role',['reader'])],[('type',['record'])])
        wrong=[replace(r,ground_truth_label=GroundTruthLabel.CORRECT_DENY) for r in records]
        outputs=[]
        for rs in (records,wrong):
            runtime=BalancedDiscovery(BalancedOptions(reduce=True,queue=True),u,o)
            outputs.append([(v.key,v.support,v.request_count) for v in runtime.prepare([c],rs,set(),2)])
        self.assertEqual(outputs[0],outputs[1])

    def test_repeated_original_requests_are_not_counted_twice(self):
        u,o,rs=sample();runtime=BalancedDiscovery(BalancedOptions(queue=True),u,o)
        c=candidate('a',[('role',['reader'])],[('type',['record'])])
        result=runtime.prepare([c],rs+rs,set(),2)
        self.assertEqual(len(rs),result[0].request_count)

    def test_refinement_uses_confirmed_witness_and_bounds_extra_hypotheses(self):
        from src.incremental.models import AuthorizationRequest,AuthorizationDecisionRecord,Decision
        u,o,rs=sample()
        for attrs in o.values():attrs['public']='yes'
        o['private']=dict(rid='private',type='record',constant='same',public='no')
        # Rebuild records so their attribute snapshots carry the public predicate.
        rs=[replace(r,request=replace(r.request,object_attributes=o[r.request.object_id])) for r in rs]
        parent=candidate('broad',[('role',['reader'])],[('type',['record'])],'static_pattern')
        witness={('u0','private','read')};outputs=[]
        for records in (rs,[replace(r,ground_truth_label=GroundTruthLabel.CORRECT_DENY) for r in rs]):
            runtime=BalancedDiscovery(BalancedOptions(grammar=True,extra_limit=1),u,o)
            runtime.relational.apply_policy_transaction([],0)
            result=runtime.extra([parent],records,records,[],set(),witness,set(),2,0)
            self.assertEqual(1,len(result))
            self.assertFalse(runtime.semantics.cover(result[0].rule)&witness)
            self.assertLessEqual(len(result[0].rule.subject_conditions)+len(result[0].rule.object_conditions),3)
            outputs.append([c.key for c in result])
        self.assertEqual(outputs[0],outputs[1])

    def test_all_profiles_keep_context_safety_budget_and_local_global_decisions(self):
        from src.incremental.evolution import EvolutionConfig
        from src.incremental.json_balanced import VARIANTS
        from src.incremental.json_improvements import pipeline_for_profile
        from src.incremental.json_mining import JsonEvolutionScenario,JsonIncrementalExperiment
        from tests.test_json_mining import tiny_catalogue
        cat=tiny_catalogue();ctx='open'
        base={(f's{i}',f'o{j}','read') for i in range(2) for j in range(2)}
        target={(f's{i}',f'o{j}','write') for i in range(2,4) for j in range(2,4)}
        forbidden={('s0','o2','write')}
        scenario=JsonEvolutionScenario(cat,ctx,{(ctx,*q) for q in base},
            [dict(id='hidden-group',source_ids=['never-a-feature'],delta={(ctx,*q) for q in target})],
            dict(allowed=base|target,denied=forbidden,environment=dict(active=True)),
            EvolutionConfig(seed=5,total_batches=5,requests_per_batch=40))
        for profile in VARIANTS:
            runs=[]
            for mode in ['local','global_recompute']:
                config=replace(pipeline_for_profile(profile,scenario.users,scenario.objects),maintenance_mode=mode)
                exp=JsonIncrementalExperiment(scenario,config,profile=profile)
                result=exp.run();runs.append(exp.snapshots)
                self.assertTrue(all(b.reviewed<=10 for b in result.batches))
                self.assertTrue(all(not (s&forbidden) for s in exp.snapshots))
                self.assertNotIn('never-a-feature',repr([c['subject_conditions']+c['object_conditions'] for c in result.candidate_events]))
                self.assertEqual(5*len(target),len(exp.permission_trace))
            self.assertEqual(runs[0],runs[1],profile)

    def test_export_with_reference_aliases_round_trips_ownership(self):
        from src.incremental.json_mining import FrozenJsonPolicy,serialize_rule
        from src.incremental.json_semantics import digest
        from tests.test_json_mining import tiny_catalogue
        cat=tiny_catalogue();cat['objects']['o0']['owner']='s0'
        rule=PolicyRule('owned',(),(),frozenset({'read'}),(Constraint('reference_uid','eq','owner'),))
        document=dict(catalogue_sha256=digest(cat),context_id='open',environment=dict(active=True),
            deny_rules=[],constraints=[],rules=[serialize_rule(rule)],reference_aliases=True)
        frozen=FrozenJsonPolicy(document,cat)
        self.assertEqual({('s0','o0','read')},frozen.permissions)
        self.assertEqual('Permit',frozen.decide('s0','o0','read'))
        self.assertEqual('Deny',frozen.decide('s1','o0','read'))

    def test_entire_discovery_and_review_are_invariant_when_observation_labels_are_erased(self):
        from src.incremental.evolution import EvolutionConfig
        from src.incremental.json_balanced import VARIANTS
        from src.incremental.json_improvements import pipeline_for_profile
        from src.incremental.json_mining import JsonEvolutionScenario,JsonIncrementalExperiment
        from tests.test_json_mining import tiny_catalogue
        class BlindedScenario(JsonEvolutionScenario):
            def generate_batch(self,*args,**kwargs):
                return [replace(r,ground_truth_label=None) for r in super().generate_batch(*args,**kwargs)]
        cat=tiny_catalogue();base={(f's{i}',f'o{j}','read') for i in range(2) for j in range(2)}
        delta={(f's{i}',f'o{j}','write') for i in range(2,4) for j in range(2,4)}
        for profile in ['baseline','evidence-v2',*VARIANTS]:
            outcomes=[]
            for cls in [JsonEvolutionScenario,BlindedScenario]:
                scenario=cls(cat,'open',{('open',*q) for q in base},
                    [dict(id='evaluation-only',source_ids=['source-hidden'],delta={('open',*q) for q in delta})],
                    dict(allowed=base|delta,denied=set(),environment=dict(active=True)),
                    EvolutionConfig(seed=5,total_batches=5,requests_per_batch=40))
                exp=JsonIncrementalExperiment(scenario,pipeline_for_profile(profile,scenario.users,scenario.objects),profile=profile)
                result=exp.run()
                outcomes.append((exp.snapshots,[(r['candidate_id'],r['rank'],r['score'],r['review_decision']) for r in result.candidate_events]))
            self.assertEqual(outcomes[0],outcomes[1],profile)

    def test_bounded_relational_branch_discovers_ownership_with_diverse_witnesses(self):
        from src.incremental.models import AuthorizationRequest,AuthorizationDecisionRecord,Decision
        users=reference_aliases({f'u{i}':dict(uid=f'u{i}',role='reader',department='A') for i in range(2)})
        objects={f'o{i}':dict(rid=f'o{i}',type='record',owner=f'"u{i//2}"') for i in range(4)}
        permissions={(f'u{i//2}',f'o{i}','read') for i in range(4)}
        records=[]
        for batch in range(2):
            for index,(u,o,a) in enumerate(sorted(permissions)):
                records.append(AuthorizationDecisionRecord(AuthorizationRequest(f'{batch}:{index}',batch,batch*10+index,
                    u,o,a,users[u],objects[o]),Decision.DENY,0))
        runtime=BalancedDiscovery(BalancedOptions(grammar=True),users,objects)
        runtime.relational.apply_policy_transaction([],0)
        candidates=runtime.extra([],records,records,[],set(),set(),set(),1,0)
        owned=[c for c in candidates if any(k.u_attr=='reference_uid' and k.r_attr=='owner' for k in c.rule.constraints)]
        self.assertTrue(owned)
        self.assertTrue(all(runtime.semantics.cover(c.rule)==permissions for c in owned))
        self.assertTrue(all(min(c.witness_counts.values())>=2 for c in owned))

    def test_course_relation_keeps_two_witness_requirement(self):
        from src.incremental.models import AuthorizationRequest,AuthorizationDecisionRecord,Decision
        for courses,expected in [(1,False),(2,True)]:
            values=frozenset(f'c{i}' for i in range(courses))
            users={f'u{i}':dict(uid=f'u{i}',role='reader',department='A',teaches=values) for i in range(2)}
            objects={f'o{i}':dict(rid=f'o{i}',type='material',course=f'c{i%courses}') for i in range(2)}
            records=[]
            for batch in range(2):
                for u in users:
                    for o in objects:
                        records.append(AuthorizationDecisionRecord(AuthorizationRequest(f'{batch}:{u}:{o}',batch,batch*10,
                            u,o,'read',users[u],objects[o]),Decision.DENY,0))
            runtime=BalancedDiscovery(BalancedOptions(grammar=True),users,objects)
            runtime.relational.apply_policy_transaction([],0)
            result=runtime.extra([],records,records,[],set(),set(),set(),1,0)
            course=[c for c in result if any(k.u_attr=='teaches' and k.op=='contains' and k.r_attr=='course' for k in c.rule.constraints)]
            self.assertEqual(expected,bool(course))


if __name__=='__main__':unittest.main()
