"""Run MuSimA with the same positive-control protocol as ABAC-Lab university."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.incremental.musima import scenario_from_spec
from src.incremental.pipeline import IncrementalExperiment, PipelineConfig
from src.incremental.triage import TriageConfig


def _rule_dict(rule) -> dict:
    return {
        "rule_id": rule.rule_id,
        "subject_conditions": {name: sorted(values) for name, values in rule.subject_conditions},
        "object_conditions": {name: sorted(values) for name, values in rule.object_conditions},
        "actions": sorted(rule.actions),
    }


def main() -> None:
    spec = ROOT / "datasets" / "input5.json"
    output = ROOT / "outputs" / "incremental" / "musima_positive_control_seed_42"
    output.mkdir(parents=True, exist_ok=True)
    scenario = scenario_from_spec(
        spec,
        total_batches=8,
        requests_per_batch=120,
        invalid_request_fraction=0.35,
        unmet_focus_fraction=0.65,
        holdout_count=2,
        seed=42,
    )
    pipeline = PipelineConfig(
        triage=TriageConfig(
            mode="proposed", min_support=4, min_batches=2,
            min_subjects=2, min_objects=2, score_threshold=0.75,
        ),
        biclique_min_support=2,
        review_top_k=10,
        review_mode="oracle",
    )
    result = IncrementalExperiment(scenario, pipeline).run()

    with open(output / "summary.json", "w", encoding="utf-8") as stream:
        json.dump(result.summary, stream, indent=2)
    with open(output / "batch_metrics.csv", "w", newline="", encoding="utf-8") as stream:
        rows = [batch.to_dict() for batch in result.batches]
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if result.candidate_events:
        with open(output / "candidate_metrics.csv", "w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(result.candidate_events[0]))
            writer.writeheader()
            writer.writerows(result.candidate_events)

    # Reproducible normalized snapshot: unlike MuSimA's stale output folder,
    # every count, entity, policy rule, and scheduled change comes from this run.
    snapshot = {
        "source_spec": str(spec.resolve()),
        "schema_version": "musima-incremental-v1",
        "seed": 42,
        "subjects": scenario.users,
        "composite_resources": scenario.objects,
        "base_permit_rules": [_rule_dict(rule) for rule in scenario.base_rules],
        "policy_changes": [
            {"batch_id": change.batch_id, "added_rule": _rule_dict(change.added_rule)}
            for change in scenario.changes
        ],
        "action": "access",
        "decision_semantics": "permit-rule match; default deny",
        "explicit_deny_rules_supported": False,
        "timestamp_semantics": "synthetic monotonic batch_id*1000000+offset",
    }
    with open(output / "normalized_dataset.json", "w", encoding="utf-8") as stream:
        json.dump(snapshot, stream, indent=2)
    print(json.dumps(result.summary, indent=2))
    print(f"Results written to: {output}")


if __name__ == "__main__":
    main()
