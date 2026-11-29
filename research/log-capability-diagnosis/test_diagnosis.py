import itertools
from types import SimpleNamespace
import unittest

import numpy as np

from solver import maximum_coverage, union
from diagnose import candidate_status, aggregate


def brute(sets, budget):
    return max((len(union([sets[i] for i in ids]))
                for size in range(min(budget, len(sets)) + 1)
                for ids in itertools.combinations(range(len(sets)), size)), default=0)


class MaximumCoverageTests(unittest.TestCase):
    def test_fixtures_match_bruteforce(self):
        fixtures = [([], 10), ([set()], 10), ([{1}, {1}, {2}], 1),
                    ([{1, 2}, {2, 3}, {3, 4}], 1), ([{1}, {2}, {3}], 2),
                    ([{1, 2}, {2, 3}, {3, 4}], 0),
                    ([{1, 2, 3, 4}, {1, 2, 5}, {3, 4, 6}], 2),
                    ([{1, 2}, {3, 4}, {1, 3}, {2, 4}], 2)]
        for sets, k in fixtures:
            with self.subTest(sets=sets, k=k):
                result = maximum_coverage(sets, k, allow_shortcut=False)
                self.assertTrue(result['exact'])
                self.assertEqual(result['lower'], brute(sets, k))
                self.assertEqual(result['upper'], result['lower'])
                self.assertLessEqual(len(result['selected_indices']), k)

    def test_random_small_instances_match_bruteforce(self):
        rng = np.random.default_rng(42)
        for _ in range(30):
            sets = [{j for j in range(12) if rng.random() < .3} for _ in range(7)]
            k = int(rng.integers(1, 5))
            result = maximum_coverage(sets, k, allow_shortcut=False)
            self.assertEqual(result['lower'], brute(sets, k))

    def test_union_certificate_is_exact_without_solver(self):
        def forbidden(*args, **kwargs):
            raise AssertionError('solver unnecessary')
        result = maximum_coverage([{1, 2}, {2, 3}], 2, backend=forbidden)
        self.assertTrue(result['exact'])
        self.assertEqual(result['lower'], 3)

    def test_timeout_retries_same_model_keeps_bounds(self):
        calls = []
        def timeout(c, **kwargs):
            calls.append((c.copy(), kwargs))
            return SimpleNamespace(status=1, message='time limit', x=None, mip_dual_bound=None)
        sets = [{1, 2, 3, 4}, {1, 2, 5}, {3, 4, 6}]
        result = maximum_coverage(sets, 2, backend=timeout)
        self.assertFalse(result['exact'])
        self.assertEqual((result['lower'], result['upper']), (5, 6))
        self.assertEqual([c[1]['options']['time_limit'] for c in calls], [30., 180.])
        np.testing.assert_array_equal(calls[0][0], calls[1][0])

    def test_timeout_dual_and_actual_incumbent_are_preserved(self):
        def timeout(c, **kwargs):
            x = np.zeros(len(c)); x[1:3] = 1
            return SimpleNamespace(status=1, message='time limit', x=x, mip_dual_bound=-6.)
        result = maximum_coverage([{1, 2, 3, 4}, {1, 2, 5}, {3, 4, 6}], 2,
                                  backend=timeout, allow_shortcut=False)
        self.assertFalse(result['exact'])
        self.assertEqual(result['lower'], 6)
        self.assertEqual(result['upper'], 6)


class EligibilityTests(unittest.TestCase):
    def test_entire_newallow_must_be_valid(self):
        gate, valid, _ = candidate_status({1,2}, {1}, {1}, 1.)
        self.assertTrue(gate)
        self.assertFalse(valid)

    def test_observable_gate_does_not_treat_absent_as_invalid(self):
        gate, valid, risk = candidate_status({1,2}, {1,2}, {1}, .95)
        self.assertTrue(gate and valid)
        self.assertEqual(risk, .5)

    def test_university_gate_is_respected(self):
        gate, valid, _ = candidate_status(set(range(100)), set(range(100)), {1}, .95)
        self.assertFalse(gate)
        self.assertTrue(valid)

    def test_empty_newallow_and_no_demand_do_not_pass(self):
        self.assertFalse(candidate_status(set(), {1}, {1}, 1.)[0])
        self.assertFalse(candidate_status({1}, {1}, set(), 1.)[0])

    def test_label_change_only_changes_offline_validity(self):
        a = candidate_status({1,2}, {1}, {1}, .95)
        b = candidate_status({1,2}, {1,2}, {1}, .95)
        self.assertEqual((a[0],a[2]), (b[0],b[2]))
        self.assertNotEqual(a[1],b[1])

    def test_empty_residual_is_NA_not_zero(self):
        rows=[dict(dataset='edocument',seed=31001,strategy='tail',profile='M0',residual_count=0,
                   optimal_proven=True,U_coverage=None,T_lower_coverage=None,T_upper_coverage=None),
              dict(dataset='edocument',seed=31001,strategy='tail',profile='M0',residual_count=5,
                   optimal_proven=True,U_coverage=0.,T_lower_coverage=0.,T_upper_coverage=0.)]
        streams,seeds,_=aggregate(rows)
        self.assertEqual(streams[0]['U_coverage'],0.)
        self.assertEqual(streams[0]['nonempty_snapshots'],1)
        self.assertEqual(next(r for r in seeds if r['dataset']=='edocument' and r['seed']==31001 and r['profile']=='M0')['U_coverage'],0.)


class SolverFailureTests(unittest.TestCase):

    def test_error_not_silently_dropped(self):
        def fail(c, **kwargs):
            return SimpleNamespace(status=2, message='infeasible', x=None, mip_dual_bound=None)
        with self.assertRaises(RuntimeError):
            maximum_coverage([{1}, {2}], 1, backend=fail, allow_shortcut=False)

    def test_nonintegral_incumbent_rejected(self):
        def bad(c, **kwargs):
            return SimpleNamespace(status=1, message='bad', x=np.full(len(c), .5), mip_dual_bound=None)
        with self.assertRaises(RuntimeError):
            maximum_coverage([{1}, {2}], 1, backend=bad, allow_shortcut=False)

    def test_known_feasible_incumbent_respected_on_timeout(self):
        def timeout(c, **kwargs):
            return SimpleNamespace(status=1, message='time limit', x=None, mip_dual_bound=None)
        result = maximum_coverage([{1, 2, 3, 4}, {1, 2, 5}, {3, 4, 6}], 2,
                                  incumbent=[1, 2], backend=timeout, allow_shortcut=False)
        self.assertEqual(result['lower'], 6)


if __name__ == '__main__':
    unittest.main()
