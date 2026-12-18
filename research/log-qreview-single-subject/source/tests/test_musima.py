from __future__ import annotations

from pathlib import Path
import unittest

from src.incremental.musima import scenario_from_spec
from src.incremental.pipeline import IncrementalExperiment, PipelineConfig


ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "datasets" / "input5.json"


class MuSimATests(unittest.TestCase):
    def test_static_scenario_and_auto_reject(self) -> None:
        scenario = scenario_from_spec(
            SPEC, subject_size=20, object_size=15,
            total_batches=3, requests_per_batch=40, seed=7,
        )
        self.assertEqual([], scenario.changes)
        self.assertEqual(20, len(scenario.users))
        self.assertEqual(75, len(scenario.objects))
        result = IncrementalExperiment(
            scenario, PipelineConfig(review_mode="auto_reject")
        ).run()
        self.assertEqual(0, result.summary["total_approved"])
        self.assertEqual(1.0, result.summary["final_policy_f1"])

    def test_positive_control_schedules_two_changes(self) -> None:
        scenario = scenario_from_spec(
            SPEC, total_batches=8, requests_per_batch=20,
            unmet_focus_fraction=0.65, holdout_count=2, seed=42,
        )
        self.assertEqual(3, len(scenario.base_rules))
        self.assertEqual([2, 4], [change.batch_id for change in scenario.changes])


if __name__ == "__main__":
    unittest.main()
