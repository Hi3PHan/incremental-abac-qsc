from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from src.incremental.models import Candidate
from src.incremental.policy import PolicyRule, SemanticCache
from src.incremental.rejection_memory import RejectionMemory, catalogue_fingerprint
from src.incremental.review import oracle_review
from src.incremental.pipeline import PipelineConfig, IncrementalExperiment
from src.incremental.evolution import EvolutionConfig, EvolutionScenario
from src.incremental.replay import ReplayScenario, build_tape


class RejectionMemoryTests(unittest.TestCase):
    def setUp(self):
        self.users = {u: {'group': u, 'role': 'employee'} for u in 'abc'}
        self.objects = {'o': {'kind': 'doc'}}
        self.a, self.b, self.c = [(u, 'o', 'read') for u in 'abc']
        self.all = frozenset([self.a, self.b, self.c])
        self.demand = {self.a}
        self.broad = self.candidate('broad')
        self.alias = self.candidate('alias', subject=(('role', frozenset({'employee'})),))
        self.safe = self.candidate('safe', subject=(('group', frozenset({'a'})),))
        self.memory = RejectionMemory()

    def candidate(self, identity, subject=()):
        rule = PolicyRule(identity, subject, (('kind', frozenset({'doc'})),), frozenset({'read'}))
        return Candidate(identity, rule, frozenset({'a', 'b'}), frozenset({'o'}))

    def review(self, pool, truth=None, batch=0, current=None, top_k=10, memory=True, requested=None):
        return oracle_review(deepcopy(pool), current if current is not None else [],
            [self.safe.rule] if truth is None else truth, self.users, self.objects, top_k,
            semantic_cache=SemanticCache(), budget_aware=True,
            requested=self.demand if requested is None else requested,
            efficient=True, rerank=lambda p: list(p),
            rejection_memory=self.memory if memory else None, current_batch=batch)

    def remember(self, new=None, evidence=None, batch=0, identity='rejected'):
        self.memory.prepare(batch, self.users, self.objects)
        return self.memory.record_rejection(self.all if new is None else new,
            self.demand if evidence is None else evidence, batch, identity, 1, 0)

    def inspect(self, new=None, evidence=None, batch=0, identity='later', revision=0):
        return self.memory.inspect(self.all if new is None else new,
            self.demand if evidence is None else evidence, batch, identity, 1, revision)

    def test_semantically_equal_different_rules_share_rejection_without_spending_feedback(self):
        first = self.review([self.broad], top_k=1)
        self.assertEqual(('broad',), first.review_order)
        self.assertEqual('over_granting', first.outcomes['broad'])
        second = self.review([self.alias, self.safe], top_k=1)
        self.assertEqual(('safe',), second.review_order)
        self.assertEqual(1, second.reviewed)
        self.assertEqual('rejection_deferred', second.outcomes['alias'])
        self.assertEqual('approved', second.outcomes['safe'])
        self.assertEqual(1, self.memory.stats()['recorded_rejections'])
        self.assertEqual(self.all, next(iter(self.memory._entries.values()))[0].new_allow)

    def test_same_id_changed_new_allow_and_subset_superset_are_eligible(self):
        self.remember({self.a, self.b}, identity='same')
        for identity, new in [('same', {self.a}), ('subset', {self.a}), ('super', self.all)]:
            deferred, event = self.inspect(new, identity=identity)
            self.assertFalse(deferred)
            self.assertEqual('eligible', event['decision'])
        self.assertTrue(self.inspect({self.a, self.b})[0])

    def test_horizon_expires_at_b_plus_two_and_deferral_does_not_renew(self):
        self.remember(batch=5)
        self.assertTrue(self.inspect(batch=5)[0])
        self.memory.prepare(6, self.users, self.objects)
        self.assertTrue(self.inspect(batch=6)[0])
        expiry = self.memory.prepare(7, self.users, self.objects)
        self.assertEqual(['expire'], [e['decision'] for e in expiry])
        self.assertEqual(5, expiry[0]['rejection_batch'])
        self.assertEqual(0, len(self.memory))
        self.assertFalse(self.inspect(batch=7)[0])
        self.assertEqual(1, self.memory.stats()['recorded_rejections'])

    def test_new_unique_demand_reopens_but_repeated_same_permission_does_not(self):
        self.remember()
        repeated = set([self.a, self.a, self.a])
        self.assertTrue(self.inspect(evidence=repeated)[0])
        deferred, event = self.inspect(evidence={self.a, self.b})
        self.assertFalse(deferred)
        self.assertEqual('new_demand', event['reason'])
        self.assertEqual(0, len(self.memory))
        self.assertEqual(1, self.memory.stats()['recorded_rejections'])

    def test_hash_collision_never_substitutes_for_exact_set_equality(self):
        with patch('src.incremental.rejection_memory.permission_fingerprint', return_value='collision'):
            self.remember({self.a})
            self.assertFalse(self.inspect({self.b})[0])
            self.remember({self.b}, identity='other')
            self.assertTrue(self.inspect({self.a})[0])
            self.assertTrue(self.inspect({self.b})[0])
            self.assertEqual(2, len(self.memory))

    def test_catalogue_content_change_resets_without_policy_or_activation_input(self):
        self.remember()
        same = deepcopy(self.users)
        self.assertEqual(catalogue_fingerprint(self.users, self.objects),
                         catalogue_fingerprint(same, self.objects))
        same['a']['group'] = 'new'
        events = self.memory.prepare(1, same, self.objects)
        self.assertEqual('reset', events[0]['decision'])
        self.assertEqual('catalog_changed', events[0]['reason'])
        self.assertEqual(1, events[0]['discarded_entries'])
        self.assertEqual(0, len(self.memory))

    def test_approval_reopens_deferred_candidate_when_new_allow_changes(self):
        result = self.review([self.broad, self.alias, self.safe], top_k=3)
        self.assertEqual(('broad', 'safe', 'alias'), result.review_order)
        alias_events = [e for e in result.memory_events if e['candidate_id'] == 'alias']
        self.assertEqual(['deferred', 'eligible', 'record_rejection'],
                         [e['decision'] for e in alias_events])
        self.assertEqual(0, alias_events[0]['policy_revision'])
        self.assertEqual(1, alias_events[1]['policy_revision'])
        self.assertEqual({self.b, self.c}, {tuple(p) for p in alias_events[1]['new_allow']})

    def test_semantics_preserving_compaction_does_not_reset_rejection(self):
        equivalent = replace(self.safe.rule, rule_id='equivalent', subject_conditions=(
            ('group', frozenset({'a'})), ('role', frozenset({'employee'}))))
        initial = [self.safe.rule, equivalent]
        first = self.review([self.broad], batch=0, current=initial)
        self.assertEqual('over_granting', first.outcomes['broad'])
        # Removing a semantically redundant rule changes representation only.
        result = self.review([self.broad], batch=1, current=[self.safe.rule])
        self.assertEqual(0, result.reviewed)
        self.assertEqual('rejection_deferred', result.outcomes['broad'])
        self.assertEqual(0, result.memory_events[0]['rejection_batch'])

    def test_empty_pool_and_all_deferred_pool_terminate_without_feedback(self):
        self.assertEqual(0, self.review([]).reviewed)
        self.review([self.broad], top_k=1)
        result = self.review([self.alias, self.broad], batch=1)
        self.assertEqual(0, result.reviewed)
        self.assertEqual((), result.review_order)
        self.assertEqual({'rejection_deferred'}, set(result.outcomes.values()))
        self.assertEqual(1, self.memory.stats()['recorded_rejections'])

    def test_all_feedback_is_capped_at_k_and_protected_initial_policy_is_preserved(self):
        current = [self.safe.rule]
        result = self.review([self.broad, self.alias], top_k=1, current=current)
        self.assertLessEqual(result.reviewed, 1)
        self.assertEqual([self.safe.rule], current)
        entry = next(iter(self.memory._entries.values()))[0]
        self.assertEqual({self.b, self.c}, entry.new_allow)

    def test_hidden_truth_change_can_delay_one_batch_then_retries_at_expiry(self):
        self.review([self.broad], batch=0, top_k=1)
        # Same observable proposal/demand, but hidden truth now permits it.
        # The memory must not learn this hidden activation before feedback.
        delayed = self.review([self.broad], truth=[self.broad.rule], batch=1)
        self.assertEqual(0, delayed.reviewed)
        self.assertEqual('rejection_deferred', delayed.outcomes['broad'])
        current = []
        retried = self.review([self.broad], truth=[self.broad.rule], batch=2, current=current)
        self.assertEqual(('broad',), retried.review_order)
        self.assertEqual('approved', retried.outcomes['broad'])
        self.assertEqual(1, len(current))

    def test_fixed_visible_inputs_feedback_prefix_ignore_hidden_evaluation_labels(self):
        self.review([self.broad], batch=0, top_k=1)
        base = deepcopy(self.memory)
        results = []
        for hidden_truth in ([self.safe.rule], [self.broad.rule], []):
            self.memory = deepcopy(base)
            result = self.review([self.alias], truth=hidden_truth, batch=1)
            results.append((result.review_order, result.memory_events))
        self.assertEqual(results[0], results[1])
        self.assertEqual(results[0], results[2])

    def test_distinct_deferrals_do_not_inflate_on_unrelated_policy_revision(self):
        self.remember()
        self.inspect(identity='alias', revision=0)
        self.inspect(identity='alias', revision=1)
        stats = self.memory.stats()
        self.assertEqual(2, stats['deferral_checks'])
        self.assertEqual(1, stats['distinct_deferrals'])
        self.assertGreaterEqual(stats['peak_payload_bytes_estimate'], stats['retained_payload_bytes_estimate'])

    def test_cached_payload_estimate_matches_original_walk_through_lifecycle(self):
        def original_estimate():
            total = (sys.getsizeof(self.memory._entries) + sys.getsizeof(self.memory._candidate_entries)
                     + sys.getsizeof(self.memory._unique_deferrals)
                     + sum(sys.getsizeof(key) for key in self.memory._unique_deferrals))
            for bucket in self.memory._entries.values():
                total += sys.getsizeof(bucket)
                for entry in bucket:
                    total += sys.getsizeof(entry) + sys.getsizeof(entry.new_allow) + sys.getsizeof(entry.evidence)
                    total += sum(sys.getsizeof(p) + sum(sys.getsizeof(v) for v in p) for p in entry.new_allow)
                    total += sum(sys.getsizeof(p) for p in entry.evidence)
            return total

        def check():
            self.assertEqual(original_estimate(), self.memory.stats()['retained_payload_bytes_estimate'])

        check()
        self.remember()
        self.remember({self.a, self.b}, identity='second')
        check()
        self.inspect()
        check()
        self.inspect(evidence={self.a, self.b})  # new demand removes an entry
        check()
        self.memory.prepare(1, self.users, self.objects)  # clears per-batch distinct keys
        check()
        self.memory.prepare(2, self.users, self.objects)  # expiry removes the other entry
        check()
        self.remember(batch=2)
        changed = deepcopy(self.users)
        changed['a']['role'] = 'changed'
        self.memory.prepare(2, changed, self.objects)  # catalogue reset in the same batch
        check()

    def test_trace_toggle_only_changes_memory_event_materialization(self):
        results = []
        counters = []
        for enabled in (True, False):
            self.memory = RejectionMemory(trace=enabled)
            result = self.review([self.broad, self.alias, self.safe])
            results.append((result.review_order, result.outcomes,
                            [c.key for c in result.approved], [c.key for c in result.rejected]))
            counters.append({k: v for k, v in self.memory.stats().items()
                             if not k.endswith('seconds')})
            self.assertEqual(bool(result.memory_events), enabled)
        self.assertEqual(results[0], results[1])
        self.assertEqual(counters[0], counters[1])

    def test_independent_stream_starts_empty_and_records_no_empty_rejection(self):
        self.remember()
        other = RejectionMemory()
        other.prepare(0, self.users, self.objects)
        self.assertFalse(other.inspect(self.all, self.demand, 0, 'broad', 1, 0)[0])
        self.assertIsNone(other.record_rejection(set(), self.demand, 0, 'empty', 1, 0))
        self.assertEqual(0, len(other))

    def test_disabled_memory_has_identical_feedback_and_no_lookup_or_memory_events(self):
        pool = [self.broad, self.alias, self.safe]
        a = self.review(pool, memory=False)
        b = oracle_review(deepcopy(pool), [], [self.safe.rule], self.users, self.objects, 10,
            semantic_cache=SemanticCache(), budget_aware=True, requested=self.demand,
            efficient=True, rerank=lambda p: list(p))
        self.assertEqual(a, b)
        self.assertEqual((), a.memory_events)
        self.assertEqual(0, self.memory.stats().get('semantic_lookups', 0))
        self.assertFalse(PipelineConfig().review_rejection_memory)


class PipelineMemoryTests(unittest.TestCase):
    def test_trace_toggle_keeps_enabled_review_policies_and_feedback_identical(self):
        data = Path(__file__).resolve().parents[1] / 'datasets/abac-datasets/university.abac'
        source = EvolutionScenario.from_abac_file(data,
            EvolutionConfig(total_batches=8, requests_per_batch=30, seed=42), holdout_count=2)
        tape = build_tape(source, 240)
        runs = []
        for trace in (True, False):
            config = PipelineConfig(completion_trace=trace, review_rejection_memory=True,
                                    diagnostics=False, budget_aware_review=True, efficient_review=True)
            experiment = IncrementalExperiment(ReplayScenario(source, tape, 30), config)
            result = experiment.run()
            runs.append((result.policy_snapshots, result.review_outcomes,
                         result.summary['total_reviewed'], result.summary['total_approved']))
            self.assertEqual(bool(experiment.review_memory_history), trace)
            if not trace:
                self.assertEqual([], experiment.completion_frames)
        self.assertEqual(runs[0], runs[1])

    def test_default_off_has_identical_policies_feedback_and_no_memory(self):
        data = Path(__file__).resolve().parents[1] / 'datasets/abac-datasets/university.abac'
        source = EvolutionScenario.from_abac_file(data,
            EvolutionConfig(total_batches=8, requests_per_batch=30, seed=42), holdout_count=2)
        tape = build_tape(source, 240)
        config = PipelineConfig(completion_trace=True, diagnostics=False,
                                budget_aware_review=True, efficient_review=True)
        runs = []
        experiments = []
        for cfg in (config, replace(config, review_rejection_memory=False)):
            experiment = IncrementalExperiment(ReplayScenario(source, tape, 30), cfg)
            experiments.append(experiment)
            runs.append(experiment.run())
        self.assertEqual(runs[0].policy_snapshots, runs[1].policy_snapshots)
        self.assertEqual(experiments[0].completion_frames, experiments[1].completion_frames)
        self.assertEqual({}, experiments[0].review_memory_stats)
        self.assertEqual([], experiments[0].review_memory_history)
        self.assertTrue(all('memory_events' not in f for f in experiments[0].completion_frames))

    def test_enabled_pipeline_exports_one_memory_history_record_per_batch(self):
        data = Path(__file__).resolve().parents[1] / 'datasets/abac-datasets/university.abac'
        source = EvolutionScenario.from_abac_file(data,
            EvolutionConfig(total_batches=8, requests_per_batch=30, seed=42), holdout_count=2)
        config = PipelineConfig(completion_trace=True, review_rejection_memory=True,
                                diagnostics=False, budget_aware_review=True, efficient_review=True)
        experiment = IncrementalExperiment(ReplayScenario(source, build_tape(source, 240), 30), config)
        result = experiment.run()
        self.assertEqual(8, len(experiment.review_memory_history))
        self.assertEqual(list(range(8)), [h['batch'] for h in experiment.review_memory_history])
        self.assertTrue(all('memory_events' in f for f in experiment.completion_frames))
        self.assertTrue(all(b.reviewed <= 10 for b in result.batches))
        self.assertGreaterEqual(experiment.review_memory_stats.get('semantic_lookups', 0), 0)
        self.assertEqual(1., result.summary['final_policy_precision'])


if __name__ == '__main__':
    unittest.main()
