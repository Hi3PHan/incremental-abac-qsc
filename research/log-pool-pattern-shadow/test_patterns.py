import sys
from pathlib import Path
import unittest
import json
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'log-evidence-core-pilot/source'))
from src.incremental.policy import PolicyRule,SemanticCache
from patterns import generate,PARAMETERS,rule_from_atoms


def record(identity,u,o):
    return dict(request=dict(request_id=identity,subject_id=u,object_id=o,action='read'))


class PatternTests(unittest.TestCase):
    def setUp(self):
        self.users={'u1':{'uid':'u1','dept':'sales','role':'employee'},
                    'u2':{'uid':'u2','dept':'sales','role':'employee'},
                    'u3':{'uid':'u3','dept':'hr','role':'employee'}}
        self.objects={'o1':{'rid':'o1','type':'invoice','tags':frozenset({'red','shared'})},
                      'o2':{'rid':'o2','type':'invoice','tags':frozenset({'blue','shared'})}}
        self.records=[record('a','u1','o1'),record('b','u2','o2'),record('c','u3','o1')]
    def run_gen(self,records=None,outstanding=None):
        records=self.records if records is None else records
        return generate(self.users,self.objects,[],records,records if outstanding is None else outstanding,
                        SemanticCache(),PolicyRule,1.)
    def test_direct_pattern_survives_heterogeneous_evidence(self):
        pool=self.run_gen()['candidates']
        keys=[c['literals'] for c in pool]
        self.assertTrue(any(('subject','dept','sales') in k and ('object','type','invoice') in k for k in keys))
    def test_grammar_and_identifiers(self):
        for c in self.run_gen()['candidates']:
            self.assertTrue(c['rule']['subject_conditions'] and c['rule']['object_conditions'])
            self.assertTrue(all(atom[1] not in {'uid','rid','id'} for atom in c['literals']))
            self.assertEqual(len(c['literals']),len({a[:2] for a in c['literals']}))
    def test_duplicate_events_do_not_inflate_support(self):
        a=self.run_gen();b=self.run_gen(self.records+[record('repeat','u1','o1')])
        for field in ['candidates','counters']:self.assertEqual(a[field],b[field])
    def test_one_subject_does_not_pass(self):
        self.assertFalse(self.run_gen([record('a','u1','o1'),record('b','u1','o2')])['candidates'])
    def test_no_outstanding_no_proposals(self):
        self.assertFalse(self.run_gen(outstanding=[])['candidates'])
    def test_multivalued_atoms_match_legacy_semantics(self):
        rule=rule_from_atoms((('subject','dept','sales'),('object','tags','shared')),'read',PolicyRule)
        self.assertEqual(len(SemanticCache().rule(rule,self.users,self.objects)),4)
    def test_deterministic_order_and_caps(self):
        a=self.run_gen();b=self.run_gen(list(reversed(self.records)))
        self.assertEqual(a['candidates'],b['candidates']);self.assertEqual(a['counters'],b['counters'])
        self.assertLessEqual(a['counters'].get('proposals',0),128)
        self.assertLessEqual(a['counters'].get('intersections',0),65536)
    def test_same_observations_evaluation_labels_do_not_enter_generation(self):
        a=self.run_gen();self.hidden_truth={'permit':False,'target':123};b=self.run_gen()
        self.assertEqual(a['candidates'],b['candidates'])
    def test_export_is_json_serializable(self):
        self.assertTrue(json.dumps(self.run_gen()))


class FunnelTests(unittest.TestCase):
    def test_categories_partition_missing_with_precedence(self):
        from run_shadow import classify_missing
        values=classify_missing(set(range(9)),{0,1},{0},set(range(3,9)),set(range(4,9)),
            set(range(5,9)),set(range(6,9)),{7,8},{8})
        self.assertEqual(sum(map(len,values.values())),9)
        self.assertTrue(all(len(v)==1 for v in values.values()))
    def test_invalid_scope_and_availability_are_separate(self):
        from run_shadow import classify_missing
        values=classify_missing({1,2},{1},set(),set(),set(),set(),set(),set(),set())
        self.assertEqual(values['covered_only_by_invalid_rules'],{1})
        self.assertEqual(values['unobserved_no_raw_scope'],{2})


if __name__=='__main__':unittest.main()
