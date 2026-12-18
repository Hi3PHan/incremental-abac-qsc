from __future__ import annotations

import unittest
from pathlib import Path

from src.incremental.evolution import EvolutionConfig, EvolutionScenario, split_decisions
from src.incremental.models import GroundTruthLabel


ROOT = Path(__file__).resolve().parents[1]
UNIVERSITY = ROOT / "datasets" / "abac-datasets" / "university.abac"


class EvolutionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.scenario = EvolutionScenario.from_abac_file(
            UNIVERSITY,
            EvolutionConfig(total_batches=6, requests_per_batch=80, seed=7),
            holdout_count=2,
        )

    def test_records_have_real_actions_and_policy_version(self) -> None:
        current = self.scenario.initial_policy()
        records = self.scenario.generate_batch(0, current, policy_version=3)
        self.assertEqual(80, len(records))
        self.assertNotIn("unknown", {record.request.action for record in records})
        self.assertEqual({3}, {record.policy_version for record in records})

    def test_change_creates_ground_truth_unmet_demand(self) -> None:
        current = self.scenario.initial_policy()
        change_batch = self.scenario.changes[0].batch_id
        records = self.scenario.generate_batch(change_batch, current, policy_version=0)
        _, denied = split_decisions(records)
        self.assertTrue(any(
            record.ground_truth_label is GroundTruthLabel.UNMET_DEMAND
            for record in denied
        ))


if __name__ == "__main__":
    unittest.main()
