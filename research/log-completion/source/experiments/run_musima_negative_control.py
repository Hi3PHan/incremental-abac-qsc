"""Run MuSimA negative controls and structural-overlap population pilots."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.incremental.musima import scenario_from_spec
from src.incremental.pipeline import IncrementalExperiment, PipelineConfig
from src.incremental.triage import TriageConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--spec",
        default=str(ROOT / "datasets" / "input5.json"),
    )
    parser.add_argument("--output", default=str(ROOT / "outputs" / "incremental" / "musima_negative_control"))
    parser.add_argument("--seeds", default="11,23,42")
    parser.add_argument("--populations", default="25x25,50x50,100x75,200x150")
    parser.add_argument("--batches", type=int, default=6)
    parser.add_argument("--requests", type=int, default=160)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    populations = [tuple(map(int, item.lower().split("x"))) for item in args.populations.split(",")]
    seeds = [int(item) for item in args.seeds.split(",")]
    rows: list[dict] = []

    for subjects, objects in populations:
        for seed in seeds:
            scenario = scenario_from_spec(
                args.spec, subject_size=subjects, object_size=objects,
                total_batches=args.batches, requests_per_batch=args.requests, seed=seed,
            )
            pipeline = PipelineConfig(
                triage=TriageConfig(
                    mode="proposed", min_support=4, min_batches=2,
                    min_subjects=2, min_objects=2, score_threshold=0.75,
                ),
                biclique_min_support=2,
                review_top_k=10,
                review_mode="auto_reject",
            )
            result = IncrementalExperiment(scenario, pipeline).run()
            run_dir = out / f"s{subjects}_o{objects}_seed{seed}"
            run_dir.mkdir(parents=True, exist_ok=True)
            with open(run_dir / "summary.json", "w", encoding="utf-8") as stream:
                json.dump(result.summary, stream, indent=2)
            if result.candidate_events:
                with open(run_dir / "candidate_metrics.csv", "w", newline="", encoding="utf-8") as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(result.candidate_events[0]))
                    writer.writeheader()
                    writer.writerows(result.candidate_events)
            rows.append({"subjects": subjects, "objects": objects, "seed": seed, **result.summary})

    with open(out / "pilot_results.csv", "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with open(out / "experiment_manifest.json", "w", encoding="utf-8") as stream:
        json.dump({
            "spec": str(Path(args.spec).resolve()),
            "populations": populations,
            "seeds": seeds,
            "review_mode": "auto_reject",
            "policy_changes": 0,
            "environment_mapping": "composite_resource",
        }, stream, indent=2)
    print(f"Results written to: {out}")


if __name__ == "__main__":
    main()
