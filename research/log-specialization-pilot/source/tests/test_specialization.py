from dataclasses import replace
from itertools import product
import unittest

from src.biclique import Biclique
from src.incremental.candidates import CandidateConfig, generate_candidates
from src.incremental.demand_graph import DemandGraphStore
from src.incremental.models import Candidate, GroundTruthLabel
from src.incremental.policy import PolicyRule, SemanticCache
from src.incremental.specialization import specialization_children
from tests.test_seed_repair import rec


class SpecializationTests(unittest.TestCase):
    def fixture(self):
        users = {}
        for dept, team, code, h, replica in product('AB', 'AB', 'AB', 'HN', range(2)):
            identity = dept+team+code+h+str(replica)
            users[identity] = dict(uid=identity, dept=dept, team=team, code=code, h=h)
        objects = {'o': {'kind': 'doc'}, 'image': {'kind': 'image'}}
        native = ['AAAH0', 'AAAH1', 'BBBH0', 'BBBH1']
        records = [rec(i, u, 'o') for i, u in enumerate(native)]
        store = DemandGraphStore(); store.upsert(records)
        index = {'read': {Biclique(frozenset('u::'+u for u in native), frozenset({'r::o'}))}}
        cfg = CandidateConfig(drop_one_generalization=True, simplify_before_generalization=True)
        return users, objects, records, store, index, cfg

    def generate(self, cfg, records=None):
        u, o, r, g, index, _ = self.fixture()
        diag = {}; cache = SemanticCache()
        pool = generate_candidates(index, g, u, o, [], r if records is None else records,
                                   0, cfg, semantic_cache=cache, diagnostics=diag)
        return pool, diag, {frozenset(cache.rule(c.rule, u, o)) for c in pool}

    def test_direct_child_reaches_semantics_partition_drop_one_misses(self):
        u, o, r, g, index, cfg = self.fixture()
        target = frozenset((identity, 'o', 'read') for identity, attrs in u.items()
                           if attrs['code'] == 'A' and attrs['h'] == 'H')
        base, _, sem_base = self.generate(cfg)
        _, _, sem_partition = self.generate(replace(cfg, partition_seed_mode='all'))
        expanded, diag, sem_expanded = self.generate(replace(cfg, direct_specialization=True))
        self.assertNotIn(target, sem_base)
        self.assertNotIn(target, sem_partition)
        self.assertIn(target, sem_expanded)
        self.assertTrue({c.key for c in base} <= {c.key for c in expanded})
        self.assertTrue(any(x['outcome'] == 'retained' for x in diag['specialization_trace']))

    def test_caps_determinism_and_truth_label_noninterference(self):
        u, o, r, g, index, cfg = self.fixture()
        cfg = replace(cfg, direct_specialization=True, specialization_max_per_source=2,
                      specialization_max_per_batch=1)
        a, diag, _ = self.generate(cfg)
        b, _, _ = self.generate(cfg, [replace(x, ground_truth_label=GroundTruthLabel.CORRECT_DENY) for x in r])
        signature = lambda pool: [(c.key, c.score, c.support, c.expansion_risk) for c in pool]
        self.assertEqual(signature(a), signature(b))
        self.assertEqual(signature(a), signature(self.generate(cfg)[0]))
        self.assertEqual(1, diag['specialization_proposals'])

    def test_children_are_proper_subsets_with_own_evidence(self):
        u, o, r, g, index, cfg = self.fixture()
        cfg = replace(cfg, direct_specialization=True)
        pool, diag, _ = self.generate(cfg)
        parents = {c.candidate_id: c for c in pool if c.kind != 'SPECIALIZE'}
        cache = SemanticCache()
        for child in pool:
            if child.kind != 'SPECIALIZE': continue
            trace = diag['ancestry'][child.candidate_id]
            parent = parents[trace['parent']]
            cover = cache.rule(child.rule, u, o)
            self.assertLess(cover, cache.rule(parent.rule, u, o))
            matching = [x for x in r if x.request.permission in cover]
            self.assertEqual(len(matching), child.support)
            self.assertGreaterEqual(len({x.request.subject_id for x in matching}), 2)
            self.assertTrue(child.rule.subject_conditions and child.rule.object_conditions)
            self.assertFalse({'id', 'uid', 'rid'} & {k for k, _ in child.rule.subject_conditions+child.rule.object_conditions})

    def test_empty_single_subject_and_existing_semantics_add_nothing(self):
        u, o, r, g, index, cfg = self.fixture()
        cfg = replace(cfg, direct_specialization=True)
        for evidence in [[], r[:1]]:
            pool = generate_candidates(index, g, u, o, [], evidence, 0, cfg)
            self.assertFalse(any(c.kind == 'SPECIALIZE' for c in pool))
        homogeneous = {k: {'dept': 'A', 'uid': k} for k in ['a', 'b']}
        records = [rec(i, k, 'o') for i, k in enumerate(homogeneous)]
        store = DemandGraphStore(); store.upsert(records)
        biclique = {'read': {Biclique(frozenset({'u::a', 'u::b'}), frozenset({'r::o'}))}}
        pool = generate_candidates(biclique, store, homogeneous, {'o': {'kind': 'doc'}}, [], records, 0, cfg)
        self.assertFalse(any(c.kind == 'SPECIALIZE' for c in pool))

    def test_multivalue_and_replayed_event_ids(self):
        u, o, r, g, index, cfg = self.fixture()
        for attrs in u.values(): attrs['tags'] = frozenset({attrs['dept'], 'shared'})
        cfg = replace(cfg, direct_specialization=True, specialization_max_per_source=30)
        cache = SemanticCache(); diag = {}
        pool = generate_candidates(index, g, u, o, [], r+r, 0, cfg, semantic_cache=cache, diagnostics=diag)
        for c in pool:
            if c.kind == 'SPECIALIZE':
                self.assertEqual(len([x for x in r if x.request.permission in cache.rule(c.rule, u, o)]), c.support)
        self.assertFalse(CandidateConfig().direct_specialization)

    def test_generalized_parent_can_restore_missing_side(self):
        u={'a':{'dept':'A'},'b':{'dept':'A'},'c':{'dept':'B'}}
        o={'o':{'kind':'doc'}}
        parent=Candidate('p',PolicyRule('p',(),(('kind',frozenset({'doc'})),),frozenset({'read'})),
                         frozenset(u),frozenset(o),kind='GENERALIZE')
        children=specialization_children([parent],[rec(0,'a','o'),rec(1,'b','o')],set(),u,o,SemanticCache(),0,CandidateConfig())
        self.assertTrue(children)
        self.assertTrue(all(c.rule.subject_conditions and c.rule.object_conditions for c in children))

    def test_unusable_proposal_consumes_budget(self):
        u,o,r,g,index,cfg=self.fixture()
        for attrs in u.values():attrs['aaaa_constant']='same'
        cfg=replace(cfg,direct_specialization=True,specialization_max_per_batch=1)
        diag={}
        pool=generate_candidates(index,g,u,o,[],r,0,cfg,diagnostics=diag)
        self.assertEqual(1,diag['specialization_proposals'])
        self.assertFalse(any(c.kind=='SPECIALIZE' for c in pool))
        self.assertIn(diag['specialization_trace'][0]['outcome'],{'unusable','duplicate_canonical'})

    def test_cross_side_identifiers_are_excluded(self):
        u,o,r,g,index,cfg=self.fixture()
        for identity,attrs in u.items():attrs['rid']=identity
        for identity,attrs in o.items():attrs['uid']=identity
        diag={}
        generate_candidates(index,g,u,o,[],r,0,replace(cfg,direct_specialization=True),diagnostics=diag)
        self.assertFalse({'id','uid','rid'} & {t['attribute'].lower() for t in diag['specialization_trace']})


if __name__ == '__main__':
    unittest.main()
