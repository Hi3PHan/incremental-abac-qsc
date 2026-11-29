from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiments.evaluate_json_rule_mining import aggregate, run_pair, source_batches
from src.incremental.extracted_json import ExtractionInputError
from src.incremental.json_mining import FrozenJsonPolicy, compile_permissions, materialize
from src.incremental.json_semantics import canonical
from src.incremental.models import Candidate
from src.incremental.policy import PolicyRule
from src.research.json_rule_mining import (FixedReferenceReviewer, JsonRuleMiner, PublicRuleDomain,
    ReceivedRuleAdapter, RuleMiningConfig, biclique_rows, json_candidates, semantic_metrics)
from tests.test_json_mining import atom, rule


def fixture():
    catalogue = dict(format='json-mining-catalogue-v1',
        subjects={f'u{i}': dict(id=f'u{i}', role='reader' if i < 2 else 'editor',
                              department='A' if i < 2 else 'B', completed=['c0'] if i < 2 else ['c1'],
                              credits=i) for i in range(4)},
        objects={f'o{i}': dict(id=f'o{i}', type='record' if i < 2 else 'report',
                             owner=f'u{i}', course='c0' if i < 2 else 'c1') for i in range(4)},
        contexts=[dict(id='open', attributes=dict(active=True, limit=2))], actions=['read', 'write'])
    rules = [rule(1, dict(all=[atom('subject.role', ['reader']), atom('object.type', ['record'])])),
             rule(2, dict(all=[atom('subject.role', ['editor']), atom('object.type', ['report'])]), ['write'])]
    return catalogue, rules


def setup_domain():
    cat, rules = fixture()
    coverage, contexts, verification = materialize(rules, [], cat)
    assert not verification['issues']
    return cat, rules, coverage, contexts, PublicRuleDomain(cat, [], [])


class JsonRuleMiningTests(unittest.TestCase):
    def test_received_semantics_owner_membership_numeric_environment_and_deny(self):
        cat, _ = fixture()
        deny = rule(90, atom('subject.credits', [2], 'GREATER_THAN'), effect='Deny')
        conditions = dict(all=[atom('object.owner', op='EQUALS', ref='subject.id'),
                               atom('object.course', op='IN', ref='subject.completed'),
                               atom('subject.credits', op='LESS_THAN_OR_EQUAL', ref='environment.limit'),
                               atom('environment.active', [True], 'EQUALS')])
        incoming = rule(10, conditions, exclude=[90])
        coverage, _, check = materialize([deny, incoming], [], cat)
        self.assertFalse(check['issues'])
        adapter = ReceivedRuleAdapter(PublicRuleDomain(cat, [deny], []))
        result, fresh = adapter.receive(incoming)
        self.assertTrue(fresh)
        self.assertEqual({('open', *q) for q in result['open']}, coverage[canonical(10)])
        self.assertEqual({('u0', 'o0', 'read'), ('u1', 'o1', 'read'), ('u2', 'o2', 'read')}, set(result['open']))

    def test_public_domain_cannot_accept_future_permits(self):
        cat, rules = fixture()
        with self.assertRaises(ExtractionInputError):
            PublicRuleDomain(cat, rules, [])

    def test_constraints_block_unknown_or_invalid_domain(self):
        cat, _ = fixture()
        constraint = dict(id=99, kind='integrity', when=dict(all=[]),
                          require=atom('object.required', [True], 'EQUALS'))
        with self.assertRaises(ExtractionInputError):
            PublicRuleDomain(cat, [], [constraint])

    def test_source_replay_is_idempotent_and_changed_id_is_rejected(self):
        cat, rules, _, _, domain = setup_domain()
        adapter = ReceivedRuleAdapter(domain)
        first, _ = adapter.receive(rules[0])
        again, fresh = adapter.receive(deepcopy(rules[0]))
        self.assertFalse(fresh)
        self.assertEqual(first, again)
        self.assertEqual(1, adapter.materialization_calls)
        changed = deepcopy(rules[0]); changed['actions'] = ['write']
        with self.assertRaises(ExtractionInputError):
            adapter.receive(changed)

    def test_typed_source_ids_are_distinct(self):
        _, rules, _, _, domain = setup_domain()
        adapter = ReceivedRuleAdapter(domain)
        adapter.receive(rules[0])
        second = deepcopy(rules[0]); second['id'] = '1'
        adapter.receive(second)
        self.assertEqual({'1', '"1"'}, set(adapter.seen))

    def test_duplicate_permissions_keep_provenance_without_inflating_support(self):
        _, rules, _, _, domain = setup_domain()
        adapter = ReceivedRuleAdapter(domain)
        facts, _ = adapter.receive(rules[0])
        miner = JsonRuleMiner(domain, 'open', [], RuleMiningConfig())
        updates = miner.ingest([('1', facts['open']), ('2', facts['open']), ('1', facts['open'])])
        self.assertEqual(4, len(updates))
        self.assertEqual(4, len(miner.graph.permissions))
        self.assertTrue(all(r['source_ids'] == ['1', '2'] for r in miner.graph.document()))
        _, candidates = miner.discover('incremental', updates)
        self.assertTrue(candidates)
        self.assertTrue(all(c.support == 4 and c.request_count == 0 and c.stability == 1 for c in candidates))
        self.assertTrue(all(set(r) == {'permission', 'source_ids'} for r in miner.graph.document()))

    def test_prefix_bicliques_and_candidates_match_full_rebuild_exactly(self):
        _, rules, _, contexts, domain = setup_domain()
        adapter = ReceivedRuleAdapter(domain)
        miner = JsonRuleMiner(domain, 'open', [], RuleMiningConfig())
        for r in rules:
            facts, _ = adapter.receive(r)
            updates = miner.ingest([(canonical(r['id']), facts['open'])])
            index, pool = miner.discover('incremental', updates)
            reference, _ = miner.local.global_recompute(miner.graph.graphs)
            expected = json_candidates(reference, miner.graph, miner.semantics, miner.permissions())
            self.assertEqual(biclique_rows(index), biclique_rows(reference))
            self.assertEqual([c.key for c in pool], [c.key for c in expected])

    def test_discovery_does_not_generate_access_events_or_read_reviewer(self):
        _, rules, _, _, domain = setup_domain()
        adapter = ReceivedRuleAdapter(domain)
        with patch('src.incremental.models.AuthorizationRequest', side_effect=AssertionError('access event fabricated')):
            facts, _ = adapter.receive(rules[0])
            miner = JsonRuleMiner(domain, 'open', [], RuleMiningConfig())
            updates = miner.ingest([('1', facts['open'])])
            with patch.object(FixedReferenceReviewer, 'valid', side_effect=AssertionError('oracle read during discovery')):
                _, pool = miner.discover('incremental', updates)
        self.assertTrue(pool)
        self.assertFalse(hasattr(miner, 'truth'))
        self.assertEqual({'1'}, set(adapter.seen))

    def test_provenance_ids_do_not_change_candidate_keys_or_features(self):
        _, rules, _, _, domain = setup_domain()
        adapter = ReceivedRuleAdapter(domain)
        facts, _ = adapter.receive(rules[0])
        results = []
        for source in ['1', 'unrelated-name']:
            miner = JsonRuleMiner(domain, 'open', [], RuleMiningConfig())
            updates = miner.ingest([(source, facts['open'])])
            _, pool = miner.discover('incremental', updates)
            results.append([(c.key, c.support, c.reliability, c.demand_coverage) for c in pool])
        self.assertEqual(*results)

    def test_reviewer_refills_redundant_and_known_counterexample_skips(self):
        cat, _, _, _, domain = setup_domain()
        miner = JsonRuleMiner(domain, 'open', [], RuleMiningConfig())
        truth = {(f'u{i}', f'o{j}', 'read') for i in range(4) for j in range(2)}
        reviewer = FixedReferenceReviewer(compile_permissions(truth), miner.users, miner.objects, truth)
        broad = PolicyRule('broad', (), (), frozenset({'read'}))
        safe = PolicyRule('safe', (), (('type', frozenset({'"record"'})),), frozenset({'read'}))
        candidates = [Candidate(str(i), r, frozenset(), frozenset()) for i, r in enumerate([broad, broad, safe])]
        current = []
        result = reviewer.review(candidates, current, 2)
        self.assertEqual(2, result.reviewed)
        self.assertEqual(1, len(result.approved))
        self.assertEqual('known_counterexample', result.skipped[0][1])
        candidates = [Candidate(str(i), r, frozenset(), frozenset()) for i, r in enumerate([safe, safe])]
        result = reviewer.review(candidates, current, 2)
        self.assertEqual(0, result.reviewed)
        self.assertEqual(2, len(result.skipped))

    def test_one_shot_global_pass_and_repeatable_paired_outputs(self):
        _, rules, coverage, contexts, domain = setup_domain()
        cfg = RuleMiningConfig(batches=3, review_per_batch=1, holdout_fraction=.5)
        with tempfile.TemporaryDirectory() as tmp:
            first, second = Path(tmp)/'first', Path(tmp)/'second'
            rows, comparison = run_pair(42, rules, [], coverage, contexts, domain, cfg, first)
            again, comp2 = run_pair(42, rules, [], coverage, contexts, domain, cfg, second)
            self.assertEqual(rows, again)
            self.assertEqual(comparison, comp2)
            by_mode = {r['mode']: r for r in rows}
            self.assertEqual(3, by_mode['incremental']['mining_passes'])
            self.assertEqual(1, by_mode['global']['mining_passes'])
            self.assertLessEqual(by_mode['incremental']['reviewed'], 3)
            self.assertLessEqual(by_mode['global']['reviewed'], 3)
            self.assertTrue(all(r['false_positive_permissions'] == 0 for r in rows))
            for mode in ['incremental', 'global']:
                for name in ['policy.json', 'permissions.json', 'provenance.json', 'candidates.json']:
                    self.assertEqual((first/mode/'open'/name).read_bytes(), (second/mode/'open'/name).read_bytes())

    def test_export_round_trip_and_catalogue_scope(self):
        cat, rules, _, _, domain = setup_domain()
        miner = JsonRuleMiner(domain, 'open', compile_permissions({('u0', 'o0', 'read')}), RuleMiningConfig())
        document = miner.export()
        self.assertEqual(miner.permissions(), FrozenJsonPolicy(document, cat).permissions)
        changed = deepcopy(cat); changed['subjects']['u0']['role'] = 'changed'
        with self.assertRaises(ExtractionInputError):
            FrozenJsonPolicy(document, changed)

    def test_batches_preserve_source_groups_and_separate_order_seed(self):
        _, rules, coverage, _, _ = setup_domain()
        groups = [dict(id=k, source_ids=[k], delta=v) for k, v in coverage.items()]
        cfg = RuleMiningConfig(batches=8)
        batches = source_batches(groups, {canonical(r['id']): r for r in rules}, cfg)
        self.assertEqual(8, len(batches))
        self.assertEqual([1, 1, 0, 0, 0, 0, 0, 0], [len(b['group_ids']) for b in batches])
        self.assertEqual({'1', '2'}, {canonical(r['id']) for b in batches for r in b['rules']})
        self.assertEqual(batches, source_batches(list(reversed(groups)), {canonical(r['id']): r for r in rules}, cfg))

    def test_empty_metrics_remain_undefined_instead_of_fabricating_precision(self):
        empty = semantic_metrics(set(), {('u', 'o', 'read')})
        self.assertIsNone(empty['semantic_precision'])
        self.assertEqual(0, empty['semantic_recall'])
        self.assertEqual(0, empty['semantic_f1'])
        self.assertIsNone(semantic_metrics(set(), set())['semantic_f1'])


if __name__ == '__main__':
    unittest.main()
