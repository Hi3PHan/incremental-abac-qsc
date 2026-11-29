from __future__ import annotations

import unittest

import numpy as np

from src.incremental.models import Candidate
from src.incremental.policy import PolicyRule
from src.incremental.candidates import CandidateConfig, rank_candidates
from src.incremental.weighting import (
    AHPConsistencyError,
    WeightCalibrator,
    combine_weights,
    compute_ahp_weights,
    compute_ewm_weights,
    min_max_normalize,
    normalization_bounds,
    normalize_with_bounds,
    weighted_scores,
)


class WeightingTests(unittest.TestCase):
    def test_ewm_returns_equal_weights_without_discrimination(self) -> None:
        weights = compute_ewm_weights([[1, 2, 3], [1, 2, 3]])
        np.testing.assert_allclose(weights, [1 / 3, 1 / 3, 1 / 3])

    def test_consistent_ahp_recovers_priority_vector(self) -> None:
        priority = np.array([0.5, 0.3, 0.2])
        pairwise = priority[:, None] / priority[None, :]
        weights, ratio = compute_ahp_weights(pairwise)
        np.testing.assert_allclose(weights, priority, atol=1e-8)
        self.assertLess(ratio, 0.1)

    def test_inconsistent_ahp_raises(self) -> None:
        pairwise = [
            [1.0, 9.0, 1.0 / 9.0],
            [1.0 / 9.0, 1.0, 9.0],
            [9.0, 1.0 / 9.0, 1.0],
        ]
        with self.assertRaises(AHPConsistencyError):
            compute_ahp_weights(pairwise)

    def test_combination_lambda_endpoints(self) -> None:
        objective = np.array([0.8, 0.2])
        subjective = np.array([0.25, 0.75])
        np.testing.assert_allclose(
            combine_weights(objective, subjective, lam=1.0), objective
        )
        np.testing.assert_allclose(
            combine_weights(objective, subjective, lam=0.0), subjective
        )

    def test_calibrators_keep_independent_state(self) -> None:
        matrix = ((1.0, 1.0), (1.0, 1.0))
        first = WeightCalibrator("ewm_ahp", matrix)
        second = WeightCalibrator("ewm_ahp", matrix)
        first.score([[1, 2], [2, 1]], batch_idx=0)
        self.assertIsNotNone(first.weights)
        self.assertIsNone(second.weights)

    def test_min_max_normalization_uses_half_for_constant_column(self) -> None:
        self.assertEqual(
            [[0.0, 0.5], [1.0, 0.5]],
            min_max_normalize([[1.0, 3.0], [5.0, 3.0]]),
        )

    def test_entropy_weights_and_scores_are_bounded(self) -> None:
        scores, weights, entropies, objective = weighted_scores(
            [[1, 1, 4], [2, 1, 2], [8, 1, 1]], (0.4, 0.3, 0.3), 0.5
        )
        self.assertAlmostEqual(1.0, sum(weights))
        self.assertAlmostEqual(1.0, sum(objective))
        self.assertTrue(all(0.0 <= value <= 1.0 for value in scores + entropies))

    def test_frozen_bounds_clip_new_observations(self) -> None:
        bounds = normalization_bounds([[1, 5], [3, 5]])
        self.assertEqual([[1.0, 0.5]], normalize_with_bounds([[10, 5]], bounds))

    def test_entropy_candidate_ranking_penalizes_wsc(self) -> None:
        rule = PolicyRule("r", (), (), frozenset({"read"}))
        compact = Candidate("a", rule, frozenset(), frozenset(), support=5,
                            demand_coverage=1, reliability=1, stability=1,
                            diversity=1, wsc=1)
        complex_rule = Candidate("b", rule, frozenset(), frozenset(), support=5,
                                 demand_coverage=1, reliability=1, stability=1,
                                 diversity=1, wsc=5)
        ranked = rank_candidates(
            [complex_rule, compact], CandidateConfig(scoring_mode="entropy")
        )
        self.assertEqual("a", ranked[0].candidate_id)
        self.assertGreater(ranked[0].score, ranked[1].score)

    def test_ewm_ahp_candidate_ranking_has_explainable_breakdown(self) -> None:
        rule = PolicyRule("r", (), (), frozenset({"read"}))
        candidate = Candidate(
            "a", rule, frozenset(), frozenset(), support=5,
            demand_coverage=1, reliability=1, stability=1,
            diversity=1, wsc=1,
        )
        ranked = rank_candidates(
            [candidate], CandidateConfig(scoring_mode="ewm_ahp")
        )
        self.assertAlmostEqual(1.0, sum(ranked[0].scoring_weights.values()))
        self.assertEqual(
            set(ranked[0].scoring_weights),
            set(ranked[0].scoring_contributions),
        )


if __name__ == "__main__":
    unittest.main()
