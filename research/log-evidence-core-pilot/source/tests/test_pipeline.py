from __future__ import annotations

import unittest
from pathlib import Path

from src.incremental.evolution import EvolutionConfig, EvolutionScenario
from src.incremental.pipeline import IncrementalExperiment, PipelineConfig
from src.incremental.triage import TriageConfig


ROOT = Path(__file__).resolve().parents[1]
UNIVERSITY = ROOT / "datasets" / "abac-datasets" / "university.abac"


class PipelineTests(unittest.TestCase):
    def test_end_to_end_experiment(self) -> None:
        scenario = EvolutionScenario.from_abac_file(
            UNIVERSITY,
            EvolutionConfig(total_batches=6, requests_per_batch=100, seed=11),
            holdout_count=2,
        )
        pipeline = PipelineConfig(
            triage=TriageConfig(
                min_support=3,
                min_batches=2,
                min_subjects=2,
                min_objects=2,
            ),
            biclique_min_support=2,
            review_top_k=10,
        )
        result = IncrementalExperiment(scenario, pipeline).run()
        self.assertEqual(6, len(result.batches))
        self.assertTrue(all(batch.biclique_recall == 1.0 for batch in result.batches))
        self.assertGreater(sum(batch.promoted for batch in result.batches), 0)
        self.assertGreaterEqual(result.summary["final_policy_f1"], 0.8)
        self.assertEqual(2, result.batches[-1].active_heldout_count)
        self.assertGreaterEqual(result.batches[-1].heldout_recovery_rate, 0.0)
        self.assertTrue(all(
            batch.triage_precision == batch.promoted_precision
            for batch in result.batches
        ))
        self.assertTrue(all(
            batch.local_bicliques_cumulative >= 0 for batch in result.batches
        ))
        self.assertEqual(12, len(result.holdout_trace))
        active_trace = [row for row in result.holdout_trace if row["active"]]
        self.assertTrue(active_trace)
        self.assertTrue(all(
            row["stalled_at"] != "inactive" for row in active_trace
        ))
        self.assertTrue(all(
            0.0 <= row["current_target_coverage"] <= 1.0
            for row in result.holdout_trace
        ))

    def test_randomized_injections_are_reproducible(self) -> None:
        config = EvolutionConfig(
            total_batches=8, requests_per_batch=20, seed=3, injection_seed=99
        )
        first = EvolutionScenario.from_abac_file(
            UNIVERSITY, config, holdout_count=2, randomize_injection=True
        )
        second = EvolutionScenario.from_abac_file(
            UNIVERSITY, config, holdout_count=2, randomize_injection=True
        )
        self.assertEqual(
            [change.batch_id for change in first.changes],
            [change.batch_id for change in second.changes],
        )
        self.assertTrue(all(2 <= change.batch_id <= 6 for change in first.changes))

    def test_global_recompute_baseline_runs(self) -> None:
        scenario = EvolutionScenario.from_abac_file(
            UNIVERSITY,
            EvolutionConfig(total_batches=3, requests_per_batch=30, seed=5),
            holdout_count=1,
        )
        result = IncrementalExperiment(
            scenario,
            PipelineConfig(maintenance_mode="global_recompute"),
        ).run()
        self.assertEqual(3, len(result.batches))


if __name__ == "__main__":
    unittest.main()
