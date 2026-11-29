from __future__ import annotations

import unittest

from src.incremental.perturbation import PerturbedScenario


class _Base:
    users = {"u": {"a": "x"}}
    objects = {"o": {"b": "y"}}
    base_rules = []
    changes = []
    config = type("Config", (), {"total_batches": 1})()

    def initial_policy(self): return []
    def ground_truth_rules(self, batch_id): return []
    def generate_batch(self, batch_id, current_rules, policy_version):
        from src.incremental.models import AuthorizationDecisionRecord, AuthorizationRequest, Decision
        return [AuthorizationDecisionRecord(
            AuthorizationRequest("r", 0, 10, "u", "o", "read", {"a": "x"}, {"b": "y"}),
            Decision.DENY, 0,
        )]


class PerturbationTests(unittest.TestCase):
    def test_missing_attribute_and_duplicate_are_deterministic(self):
        scenario = PerturbedScenario(
            _Base(), missing_attribute_fraction=1.0,
            duplicate_fraction=1.0, seed=1,
        )
        records = scenario.generate_batch(0, [], 0)
        self.assertEqual(2, len(records))
        self.assertEqual(
            records[0].request.subject_attributes,
            records[1].request.subject_attributes,
        )


if __name__ == "__main__":
    unittest.main()
