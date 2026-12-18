"""Mechanism checks: deletion can expose seeds; attributes partition mixed objects."""
from dataclasses import replace
from itertools import product
import random
import unittest

from src.incremental.candidates import CandidateConfig, generate_candidates
from src.incremental.demand_graph import DemandGraphStore
from src.incremental.local_biclique import LocalBicliqueMaintainer
from src.incremental.models import AuthorizationDecisionRecord, AuthorizationRequest, Decision, GroundTruthLabel
from src.incremental.policy import SemanticCache


def rec(i, u, o, action="read"):
    return AuthorizationDecisionRecord(AuthorizationRequest(str(i), int(i)//10, int(i), u, o, action), Decision.DENY, 0)


class SeedRepairTests(unittest.TestCase):
    def test_deletion_refresh_recovers_previously_nonmaximal_groups(self):
        store=DemandGraphStore();index=LocalBicliqueMaintainer(2)
        records=[rec(i,u,o) for i,(u,o) in enumerate(product(['u1','u2'],['roster','transcript']))]
        index.update(store.graphs,store.upsert(records))
        old=set(index.index['read'])
        removed=store.prune_covered({('u1','transcript','read'),('u2','transcript','read')})
        index.update(store.graphs,[],deleted_actions=removed)
        expected,_=index.global_recompute(store.graphs)
        self.assertEqual(expected['read'],index.index['read'])
        self.assertNotEqual(old,index.index['read'])
        self.assertEqual(1,index.last_deletion_rebuilds)
        self.assertEqual(2,removed['read'])
        self.assertTrue(all(b.resources==frozenset({'r::roster'}) for b in index.index['read']))

    def test_random_insert_delete_history_matches_exact_global_enumeration(self):
        rng=random.Random(83);store=DemandGraphStore();index=LocalBicliqueMaintainer(2)
        for step in range(40):
            additions=[rec(step*10+j,'u'+str(rng.randrange(4)),'o'+str(rng.randrange(4)),rng.choice(['read','write'])) for j in range(4)]
            updates=store.upsert(additions)
            permissions={(f'u{u}',f'o{o}',a) for u,o,a in product(range(4),range(4),['read','write']) if rng.random()<.12}
            removed=store.prune_covered(permissions)
            # Deleted new edges must never be presented as insertion anchors.
            updates=[e for e in updates if store.graphs[e.action].has_edge(e.subject_node,e.object_node)]
            index.update(store.graphs,updates,deleted_actions=removed)
            expected,_=index.global_recompute(store.graphs)
            for action in set(expected)|set(index.index):
                self.assertEqual(expected.get(action,set()),index.index.get(action,set()))

    def setup_mixed(self):
        users={'u1':{'id':'u1','department':'registrar'},'u2':{'id':'u2','department':'registrar'}}
        objects={'roster':{'id':'roster','type':'roster'},'transcript':{'id':'transcript','type':'transcript'}}
        records=[rec(i,u,o) for i,(u,o) in enumerate(product(users,objects))]
        store=DemandGraphStore();index=LocalBicliqueMaintainer(2)
        index.update(store.graphs,store.upsert(records))
        return users,objects,records,store,index

    def test_attribute_partition_rescues_missing_object_condition(self):
        users,objects,records,store,index=self.setup_mixed();cache=SemanticCache()
        self.assertEqual([],generate_candidates(index.index,store,users,objects,[],records,0))
        cfg=CandidateConfig(partition_seed_mode='rejected');d={}
        candidates=generate_candidates(index.index,store,users,objects,[],records,0,cfg,semantic_cache=cache,diagnostics=d)
        rights=set().union(*(cache.rule(c.rule,users,objects) for c in candidates))
        self.assertEqual({r.request.permission for r in records},rights)
        self.assertEqual(2,len(candidates))
        self.assertTrue(all(c.rule.subject_conditions and c.rule.object_conditions for c in candidates))
        self.assertTrue(all('id' not in {k for k,v in c.rule.subject_conditions+c.rule.object_conditions} for c in candidates))
        self.assertTrue(all(c.support==2 for c in candidates))
        self.assertTrue(all(v['kind']=='attribute_partition' for v in d['ancestry'].values()))

    def test_partition_budgets_and_truth_label_noninterference(self):
        users,objects,records,store,index=self.setup_mixed()
        cfg=CandidateConfig(partition_seed_mode='rejected',partition_max_per_source=1,partition_max_per_batch=1)
        d={};a=generate_candidates(index.index,store,users,objects,[],records,0,cfg,diagnostics=d)
        changed=[replace(r,ground_truth_label=GroundTruthLabel.CORRECT_DENY) for r in records]
        b=generate_candidates(index.index,store,users,objects,[],changed,0,cfg)
        self.assertEqual([(c.key,c.score,c.support,c.expansion_risk) for c in a],[(c.key,c.score,c.support,c.expansion_risk) for c in b])
        self.assertLessEqual(d.get('partition_semantic_requests',0),1)
        self.assertLessEqual(d.get('partition_seed_proposals',0),1)

    def test_prune_retains_other_actions_and_evidence(self):
        store=DemandGraphStore();store.upsert([rec(1,'u','o'),rec(2,'u','o','write'),rec(3,'u','o','write')])
        before=dict(store.evidence('write','u::u','r::o'))
        self.assertEqual({'read':1},store.prune_covered({('u','o','read')}))
        self.assertEqual(before,store.evidence('write','u::u','r::o'))
        self.assertEqual(0,store.graphs['read'].number_of_nodes())
