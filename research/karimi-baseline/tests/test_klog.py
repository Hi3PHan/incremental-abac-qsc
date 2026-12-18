import sys
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from klog import KModes, Parameters, Rule, TrainingLog, categorical_data, cluster_rows, mine, simple_matching
from worker import Encoder, NativeCache, catalogue_authorization, decode_native, fns, native_handle, observe_static
from src.incremental.models import Candidate, Decision


class KLogTest(unittest.TestCase):
    def test_toy_log_recovers_two_rules(self):
        positives = np.array([[3, 5], [3, 5], [4, 6], [4, 6]])
        negatives = np.array([[3, 6], [4, 5], [7, 5], [7, 6]])
        ranked, audit = mine(positives, negatives, ('read',) * 4, ('read',) * 4, (), Parameters())
        expected = {
            Rule('read', frozenset({(0, 3, True), (0, 4, False), (1, 5, True), (1, 6, False)})),
            Rule('read', frozenset({(0, 4, True), (0, 3, False), (1, 6, True), (1, 5, False)})),
        }
        self.assertEqual({r for _, r in ranked}, expected)
        self.assertEqual([(round(q, 5), r.key) for q, r in ranked],
                         [(round(ranked[0][0], 5), r.key) for r in sorted(expected, key=lambda r: r.key)])
        self.assertEqual(audit['clustering'][0]['k'], 2)
        self.assertEqual((audit['refinement'][0]['fn'], audit['refinement'][0]['fp']), (0, 0))

    def test_cao_huang_and_silhouette(self):
        rows = np.array([[3, 3], [3, 3], [3, 4], [4, 5], [5, 5], [5, 5]])
        np.testing.assert_array_equal(simple_matching(rows, [3, 3]), [0, 0, 1, 2, 2, 2])
        unique, _, weights = categorical_data(rows)
        model = KModes(unique, weights)
        for initializer in ('cao', 'huang'):
            with self.subTest(initializer=initializer):
                params = Parameters(k_min=2, k_max=2, initialization=initializer)
                labels, k, score = cluster_rows(rows, params)
                self.assertEqual(k, 2)
                if initializer == 'cao':
                    np.testing.assert_array_equal(labels == labels[0], [True, True, True, False, False, False])
                    self.assertAlmostEqual(score, 2 / 3)
                else:
                    np.testing.assert_array_equal(labels, cluster_rows(rows, params)[0])
                    self.assertEqual(set(labels), {0, 1})
                self.assertEqual(model.initial_modes(2, initializer, 0).shape, (2, 2))

    def test_fp_patterns_append_signed_filters(self):
        positive = np.array([[3, 5, 8], [3, 5, 9]])
        negative = np.array([[3, 5, 7]])
        log = TrainingLog(positive, negative, ('read', 'read'), ('read',), (), Parameters())
        original = Rule('read', frozenset({(0, 3, True), (1, 5, True)}))
        pattern = Rule('read', original.filters | {(2, 7, False)})
        self.assertEqual(log.cover(original) & ~log.positive_mask, 4)
        improved = log.refine({original}, {pattern}, false_positives=True)
        self.assertEqual(improved, {pattern})
        self.assertEqual(log.policy_cover(improved), 3)
        self.assertGreater(log.quality(improved), log.quality({original}))

    def test_relations_and_policy_quality_pruning(self):
        positive = np.array([[3, 3], [4, 4]])
        negative = np.array([[3, 4], [4, 3]])
        params = Parameters()
        log = TrainingLog(positive, negative, ('read', 'read'), ('read', 'read'), ((0, 1),), params)
        rule = Rule('read', relations=frozenset({(0, 1, True)}))
        more_restricted = Rule('read', frozenset({(0, 3, True)}), rule.relations)
        self.assertIn((0, 1, True), log.operations['read'][1].extract_rule('read', [0]).relations)
        self.assertEqual(log.prune({rule, more_restricted}), {rule})

    def test_template_encoding_and_exact_native_cover(self):
        users = {'u1': {'dept': 'x', 'tags': {'tag0', 'tag90'}},
                 'u2': {'dept': 'y', 'tags': {'tag0'}},
                 'u3': {'dept': 'y', 'tags': {f'tag{i}' for i in range(90)}}}
        objects = {'o1': {'dept': 'x'}, 'o2': {'dept': 'y'}}
        encoder = Encoder(users, objects)
        subjects = {f.indicator: i for i, f in enumerate(encoder.features) if f.side == 's'}
        subject_dept = subjects[None]
        resource_dept = next(i for i, f in enumerate(encoder.features) if f.side == 'o')
        rows = encoder.rows([('u1', 'o1', 'read'), ('u2', 'o2', 'read')])
        self.assertGreater(subjects['tag90'], 62)
        self.assertEqual(list(rows[:, subjects['tag90']]), [2, 1])
        native = Rule('read', frozenset({(subjects['tag90'], 2, True)}),
                      frozenset({(subject_dept, resource_dept, True)}))
        self.assertEqual(encoder.native_cover(native), {('u1', 'o1', 'read')})

    def test_negated_native_rule_is_reviewed_and_deployed_exactly(self):
        users = {'u1': {'dept': 'x', 'tags': {'other'}}, 'u2': {'dept': 'y', 'tags': {'restricted'}},
                 'u3': {'dept': 'y'}, 'u4': {'tags': {'other'}}}
        objects = {'o1': {'dept': 'x'}, 'o2': {'dept': 'y'}, 'o3': {}}
        encoder = Encoder(users, objects)
        tag = next(i for i, f in enumerate(encoder.features) if f.indicator == 'restricted')
        user_dept, object_dept = [i for i, f in enumerate(encoder.features) if f.name == 'dept']
        mined = Rule('read', frozenset({(tag, 2, False)}), frozenset({(user_dept, object_dept, False)}))
        expected = {('u1', 'o2', 'read'), ('u3', 'o1', 'read')}
        handle = native_handle(mined)
        self.assertEqual(decode_native(handle), mined)
        cover = encoder.native_cover(mined)
        self.assertEqual(cover, expected)
        self.assertEqual(encoder.recompute_cover(mined), expected)
        registry = {handle.canonical_key: cover}
        cache = NativeCache(registry)
        p0 = fns.PolicyRule('p0', (('dept', frozenset({'x'})),), (('dept', frozenset({'y'})),),
                            frozenset({'read'}))
        p0_before = cache.policy([p0], users, objects)
        self.assertEqual(cover - p0_before, {('u3', 'o1', 'read')})
        policy = [p0]
        context = fns.FeedbackContext(None, 'toy', 42, 'clean')
        candidate = Candidate(handle.rule_id, handle, frozenset({'u1', 'u3'}), frozenset({'o1', 'o2'}))
        review = fns.stress_review([candidate], policy, [p0, handle], users, objects, 10,
                                   semantic_cache=cache, feedback_context=context)
        self.assertEqual(review.approved, (candidate,))
        self.assertEqual(context.events[0]['new_allow_count'], 1)
        self.assertEqual(policy[-1], replace(handle, rule_id=f'accepted:{handle.rule_id}', source='accepted'))
        self.assertEqual(cache.policy(policy, users, objects), expected)
        authorize = catalogue_authorization(registry, users, objects)
        for u, subject in users.items():
            for o, resource in objects.items():
                for action in ('read', 'write'):
                    decision, _ = authorize(policy, subject, resource, action)
                    self.assertEqual(decision is Decision.PERMIT, (u, o, action) in expected)

    def test_static_order_survives_the_pinned_observer(self):
        engine = SimpleNamespace(config=SimpleNamespace(completion_trace=True))
        original = fns.pipeline_module.rank_candidates
        with observe_static(engine):
            self.assertEqual(fns.pipeline_module.rank_candidates(('first', 'second')), ['first', 'second'])
        self.assertIs(fns.pipeline_module.rank_candidates, original)


if __name__ == '__main__':
    unittest.main()
