import copy
import importlib.util
from pathlib import Path
import random
import sys
import unittest

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent/'log-evidence-core-pilot/source'))
from src.incremental.policy import PolicyRule, SemanticCache
from scope_search import generate, PARAMETERS, ScopeCounter, rule_from_atoms

spec = importlib.util.spec_from_file_location('frozen_direct_patterns', ROOT.parent/'log-pool-pattern-shadow/patterns.py')
legacy = importlib.util.module_from_spec(spec); spec.loader.exec_module(legacy)


def records(perms):
    return [dict(request=dict(request_id=str(i), subject_id=u, object_id=o, action=a))
            for i, (u, o, a) in enumerate(perms)]


def project(value, template):
    if isinstance(template, dict):
        return {k: project(value[k], v) for k, v in template.items()}
    if isinstance(template, (list, tuple)):
        assert len(value) == len(template)
        return [project(a, b) for a, b in zip(value, template)]
    return value


class ScopeTests(unittest.TestCase):
    def setUp(self):
        self.users = {f'u{i}': dict(uid=f'u{i}', role='employee', dept='sales' if i<3 else 'hr',
                                  tags=frozenset({'shared', 'red' if i%2 else 'blue'})) for i in range(6)}
        self.objects = {f'o{i}': dict(rid=f'o{i}', type='invoice' if i<3 else 'note',
                                    color='red' if i%2 else 'blue') for i in range(5)}
        self.observed = [('u0','o0','read'), ('u1','o1','read'), ('u2','o0','read'),
                         ('u3','o3','read'), ('u4','o4','write'), ('u5','o4','write')]

    def gen(self, profile='Q-search', observed=None, outstanding=None, policy=(), limits=None):
        p = self.observed if observed is None else observed
        return generate(self.users, self.objects, policy, p, p if outstanding is None else outstanding,
                        profile, 1., PolicyRule, limits)

    def test_d0_matches_frozen_generator(self):
        expected = legacy.generate(self.users, self.objects, [], records(self.observed),
                                   records(self.observed), SemanticCache(), PolicyRule, 1.)
        actual = self.gen('D0')
        for field in ['candidates', 'proposal_trace', 'counters']:
            self.assertEqual(project(actual[field], expected[field]), project(expected[field], expected[field]))

    def test_select_changes_only_final_selection(self):
        old, select = self.gen('D0'), self.gen('Q-select')
        for action, trace in old['search_trace'].items():
            a = [r[:8] for r in trace['rows']]
            b = [r[:8] for r in select['search_trace'][action]['rows']]
            self.assertEqual(a, b)
        self.assertEqual(old['counters']['intersections'], select['counters']['intersections'])

    def test_scope_prefers_narrow_rule_with_equal_demand(self):
        scope = ScopeCounter(self.users, self.objects, [])
        broad = (('subject','role','employee'), ('object','type','invoice'))
        narrow = broad + (('subject','dept','sales'),)
        n1 = scope.measure('read', broad)[0]; n2 = scope.measure('read', narrow)[0]
        d = 3
        self.assertGreater(d*d/(n2*(1+len(narrow)+1)), d*d/(n1*(1+len(broad)+1)))

    def test_scope_proxy_can_disfavor_correct_generalization(self):
        # Both are valid in this fixture's evaluator; observed density still favors the narrow rule.
        broad = rule_from_atoms((('subject','role','employee'),('object','type','invoice')), 'read', PolicyRule)
        narrow = rule_from_atoms((('subject','dept','sales'),('object','type','invoice')), 'read', PolicyRule)
        sem = SemanticCache(); truth = sem.rule(broad, self.users, self.objects)
        self.assertLess(sem.rule(narrow, self.users, self.objects), truth)
        d = len(set(self.observed) & truth)
        self.assertGreater(d*d/len(sem.rule(narrow,self.users,self.objects)), d*d/len(truth))

    def test_all_visited_counts_match_native_semantics(self):
        existing = rule_from_atoms((('subject','dept','sales'),('object','color','blue')), 'read', PolicyRule)
        sem = SemanticCache(); before = sem.policy([existing], self.users, self.objects)
        out = [p for p in self.observed if p not in before]
        result = self.gen(policy=[existing], outstanding=out)
        for action, t in result['search_trace'].items():
            for row in t['rows']:
                if row[1] != 'eligible': continue
                atoms = tuple(tuple(t['atoms'][i]) for i in row[0])
                rule = rule_from_atoms(atoms, action, PolicyRule)
                new = sem.rule(rule,self.users,self.objects)-before
                self.assertEqual(len(new), row[4]); self.assertEqual(len(new&set(out)),row[3])
                self.assertEqual(row[6], len(new)*(1+rule.complexity))

    def test_multivalued_and_partial_policy_signature(self):
        sc = ScopeCounter(self.users,self.objects,[])
        for atoms in [(('subject','tags','shared'),('object','type','invoice')),
                      (('subject','tags','red'),('object','color','blue'))]:
            n,s,o = sc.measure('read',atoms)
            rule = rule_from_atoms(atoms,'read',PolicyRule)
            self.assertEqual(n,len(sc.materialize(rule)))
            self.assertEqual(sum(bits.bit_count() for _,bits in sc.signature('read',s,o)[1]),n)

    def test_same_newallow_deduplicates_different_scope(self):
        before = rule_from_atoms((('subject','dept','hr'),('object','type','invoice')),'read',PolicyRule)
        sc = ScopeCounter(self.users,self.objects,[before])
        a = sc.measure('read',(('subject','role','employee'),('object','type','invoice')))
        b = sc.measure('read',(('subject','dept','sales'),('object','type','invoice')))
        self.assertEqual(sc.signature('read',a[1],a[2]),sc.signature('read',b[1],b[2]))

    def test_determinism_and_duplicate_permissions(self):
        a = self.gen(); b = self.gen(observed=list(reversed(self.observed))+self.observed)
        for field in ['candidates','proposal_trace','counters','search_trace']:
            self.assertEqual(a[field],b[field])

    def test_empty_pool_and_no_outstanding(self):
        self.assertFalse(self.gen(observed=[])['candidates'])
        self.assertFalse(self.gen(outstanding=[])['proposal_trace'])

    def test_no_single_subject_or_identity_predicates(self):
        self.assertFalse(self.gen(observed=[('u0','o0','read'),('u0','o1','read')])['candidates'])
        for c in self.gen()['candidates']:
            r = c['rule']; self.assertTrue(r['subject_conditions'] and r['object_conditions'])
            self.assertTrue(all(k.lower() not in {'id','uid','rid'} for k,_ in r['subject_conditions']+r['object_conditions']))

    def test_caps_and_beam_paths(self):
        limits = dict(PARAMETERS, beam_per_side_shape=1, max_proposals_per_batch=3,
                      max_intersections_per_batch=1000)
        for profile in ['D0','Q-select','Q-search']:
            r = self.gen(profile,limits=limits)
            self.assertLessEqual(r['counters']['intersections'],1000)
            self.assertLessEqual(len(r['proposal_trace']),3)
            self.assertTrue(r['counters']['beam_states_dropped']>0)
            for action,t in r['search_trace'].items():
                available = {tuple(x[0]):x for x in t['rows']}
                for row in t['rows']:
                    if len(row[0])>2:
                        self.assertLessEqual(available[tuple(row[0][:-1])][7],1)

    def test_future_rule_can_be_lost_at_beam_or_selection(self):
        # Exhaustive tiny-space witnesses show these are distinct truncation points.
        limits = dict(PARAMETERS,beam_per_side_shape=1,max_proposals_per_batch=1)
        old = self.gen('D0',limits=limits); select = self.gen('Q-select',limits=limits)
        broad = self.gen('Q-search',limits=dict(PARAMETERS,beam_per_side_shape=1000,max_proposals_per_batch=10000))
        self.assertTrue(any(len(c['literals'])==4 for c in broad['candidates']))
        self.assertGreater(len(broad['candidates']),len(old['candidates']))
        self.assertEqual(len(old['proposal_trace']),len(select['proposal_trace']))
        self.assertEqual({a: [r[:8] for r in t['rows']] for a,t in old['search_trace'].items()},
                         {a: [r[:8] for r in t['rows']] for a,t in select['search_trace'].items()})

    def test_input_contract_excludes_evaluation_labels(self):
        import inspect
        self.assertEqual(list(inspect.signature(generate).parameters),['users','objects','current_rules',
            'promoted_permissions','outstanding_permissions','profile','risk_limit','rule_type','parameters'])
        self.assertEqual(self.gen()['search_trace'],self.gen()['search_trace'])

    def test_public_ingestion_strips_changed_hidden_labels(self):
        from run_scope import public_input
        raw=records(self.observed)
        inputs=dict(users=self.users,objects=self.objects,frames=[dict(batch_records=raw,current_policy=[],
            profiles={'M0':dict(promoted_record_ids=[x['request']['request_id'] for x in raw],outstanding_records=raw)})])
        original=public_input(inputs)
        altered=copy.deepcopy(inputs)
        altered['ground_truth']={'changed':True};altered['activation']=[999]
        for record in altered['frames'][0]['batch_records']:
            record['ground_truth_label']='opposite';record['hidden_target']=42
        self.assertEqual(original,public_input(altered))
        a=self.gen(observed=original['frames'][0]['promoted_permissions'])
        b=self.gen(observed=public_input(altered)['frames'][0]['promoted_permissions'])
        for field in ['candidates','proposal_trace','counters','search_trace']:self.assertEqual(a[field],b[field])

    def test_generation_never_opens_reference_files(self):
        from unittest.mock import patch
        # Native classes are imported before blocking file access.
        with patch('builtins.open',side_effect=AssertionError('generation file access')):
            self.gen()

    def test_d0_empty_cases_match_frozen(self):
        for p,d in [([],[]),(self.observed,[])]:
            expected=legacy.generate(self.users,self.objects,[],records(p),records(d),SemanticCache(),PolicyRule,1.)
            actual=self.gen('D0',observed=p,outstanding=d)
            for f in ['candidates','proposal_trace','counters']:
                self.assertEqual(project(actual[f],expected[f]),project(expected[f],expected[f]))

    def test_random_small_bitset_counts_against_native(self):
        rng=random.Random(42)
        for _ in range(30):
            atoms=tuple(sorted({('subject','dept',rng.choice(['sales','hr'])),
                                ('object','type',rng.choice(['invoice','note']))}))
            old=rule_from_atoms((('subject','tags',rng.choice(['red','blue'])),('object','color','blue')),'read',PolicyRule)
            sc=ScopeCounter(self.users,self.objects,[old]); n,_,_=sc.measure('read',atoms)
            self.assertEqual(n,len(sc.materialize(rule_from_atoms(atoms,'read',PolicyRule))))


if __name__=='__main__': unittest.main()
