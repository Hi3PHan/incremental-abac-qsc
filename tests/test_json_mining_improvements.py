from dataclasses import replace
from pathlib import Path
import unittest

from src.incremental.candidates import CandidateConfig
from src.incremental.json_improvements import (StructuredEvidenceGate,diverse_review_order,pipeline_for_profile)
from src.incremental.models import (Candidate,AuthorizationRequest,AuthorizationDecisionRecord,Decision,GroundTruthLabel)
from src.incremental.policy import PolicyRule
from src.incremental.relational import RelationalConfig,RelationalMiner


def sample():
    users={f'u{i}':dict(uid=f'u{i}',role='reader',department='A',constant='same') for i in range(2)}
    objects={f'o{i}':dict(rid=f'o{i}',type='record',constant='same') for i in range(2)}
    records=[]
    for batch in range(2):
        for u in users:
            for o in objects:
                req=AuthorizationRequest(f'{batch}:{u}:{o}',batch,batch*100,u,o,'read',users[u],objects[o])
                records.append(AuthorizationDecisionRecord(req,Decision.DENY,0,(),GroundTruthLabel.UNMET_DEMAND))
    return users,objects,records


class EvidenceProfileTests(unittest.TestCase):
    def test_new_options_preserve_legacy_positional_constructor(self):
        config=RelationalConfig(False,'budgeted','incremental')
        self.assertFalse(config.enabled)
        self.assertEqual('budgeted',config.mode)
        self.assertEqual('incremental',config.update_strategy)
        self.assertFalse(config.include_static_patterns)

    def test_gate_uses_schema_not_constant_fields_and_retains_original_records(self):
        users,objects,records=sample();forbidden={('u0','o0','read')}
        gate=StructuredEvidenceGate(users,objects,forbidden)
        self.assertFalse(gate.process(records[:4],0))
        qualified=gate.process(records[4:],1)
        self.assertEqual(6,len(qualified))
        self.assertTrue(all(r.request.permission not in forbidden for r in qualified))
        self.assertEqual(set(r.request.request_id for r in records if r.request.permission not in forbidden),
                         set(r.request.request_id for r in qualified))
        self.assertEqual({0,1},{r.request.batch_id for r in qualified})
        self.assertTrue(all(k[1] in {'role','department'} and k[3]=='type' for k in gate.triage.groups))
        self.assertFalse(gate.process(records[4:],2))
        self.assertEqual(2,sum(t['explicitly_denied'] for t in gate.trace[:2]))

    def test_oracle_labels_do_not_change_qualification_or_pattern_discovery(self):
        users,objects,records=sample()
        wrong=[replace(r,ground_truth_label=GroundTruthLabel.CORRECT_DENY) for r in records]
        outputs=[]
        for source in (records,wrong):
            gate=StructuredEvidenceGate(users,objects,set())
            gate.process(source[:4],0);qualified=gate.process(source[4:],1)
            cfg=pipeline_for_profile('evidence-v2',users,objects).relational
            miner=RelationalMiner(users,objects,cfg)
            miner.apply_policy_transaction([],0)
            candidates=miner.update_batch(qualified,current_rules=[],policy_version=0)
            outputs.append({c.key for c in candidates})
        self.assertEqual(outputs[0],outputs[1])
        self.assertTrue(outputs[0])

    def test_static_patterns_are_opt_in_and_have_both_sides(self):
        users,objects,records=sample()
        default=RelationalConfig(allowed_relations=(),min_witness_values=1)
        for enabled in (False,True):
            miner=RelationalMiner(users,objects,replace(default,include_static_patterns=enabled))
            miner.apply_policy_transaction([],0)
            miner.update_batch(records[:4],current_rules=[],policy_version=0)
            candidates=miner.update_batch(records[4:],current_rules=[],policy_version=0)
            if not enabled:
                self.assertFalse(candidates)
            else:
                self.assertTrue(candidates)
                self.assertTrue(all(c.source=='static_pattern' and c.rule.subject_conditions and
                                    c.rule.object_conditions and not c.rule.constraints for c in candidates))
                self.assertTrue(all(c.support==4 for c in candidates))

    def test_static_pattern_incremental_index_matches_full_history(self):
        users,objects,records=sample()
        cfg=replace(RelationalConfig(allowed_relations=()),include_static_patterns=True)
        miner=RelationalMiner(users,objects,cfg)
        miner.apply_policy_transaction([],0)
        for batch in range(2):
            miner.update_batch(records[batch*4:(batch+1)*4],current_rules=[],policy_version=0)
        reference=miner.recompute_exact(materialize=False)
        self.assertEqual(set(reference),set(miner._states))
        for pattern,state in reference.items():
            self.assertEqual(state.evidence.permissions,miner._states[pattern].evidence.permissions)

    def test_review_quota_keeps_all_candidates_and_never_increases_top_k(self):
        rule=PolicyRule('test',(),(),frozenset({'read'}))
        graph=[Candidate(f'g{i}',rule,frozenset(),frozenset(),source='static') for i in range(20)]
        novel=[Candidate(f'n{i}',rule,frozenset(),frozenset(),source='static_pattern') for i in range(5)]
        ordered=diverse_review_order(novel+graph,10,1)
        self.assertEqual(25,len(ordered))
        self.assertEqual(25,len({c.candidate_id for c in ordered}))
        self.assertEqual(graph[:9]+novel[:1],ordered[:10])
        self.assertEqual(graph,[c for c in ordered if c.source=='static'])
        self.assertEqual(novel,[c for c in ordered if c.source=='static_pattern'])
        self.assertEqual(novel,diverse_review_order(novel,10,1))

    def test_baseline_stays_disabled_and_profile_has_fixed_review_budget(self):
        users,objects,_=sample()
        baseline=pipeline_for_profile('baseline',users,objects)
        improved=pipeline_for_profile('evidence-v2',users,objects)
        self.assertFalse(baseline.relational.enabled)
        self.assertFalse(baseline.counterexample_feedback)
        self.assertTrue(improved.relational.include_static_patterns)
        self.assertEqual(baseline.review_top_k,improved.review_top_k)
        self.assertEqual(4,improved.relational.min_permission_support)
        self.assertEqual(2,improved.relational.min_batches)


if __name__=='__main__':unittest.main()
