"""CLI for the incremental ABAC policy-enhancement MVP experiment."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.incremental.candidates import CandidateConfig
from src.incremental.evolution import EvolutionConfig, EvolutionScenario
from src.incremental.metrics import rq1_batch_rows
from src.incremental.pipeline import IncrementalExperiment, PipelineConfig
from src.incremental.triage import TriageConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "experiments" / "incremental_mvp.yaml"))
    parser.add_argument("--output", default=None)
    parser.add_argument("--triage-mode", choices=["proposed", "no_triage", "support_only"], default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--batches", type=int, default=None)
    parser.add_argument("--requests", type=int, default=None)
    parser.add_argument("--holdouts", type=int, default=None)
    parser.add_argument(
        "--semantic-subsumption",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.config, encoding="utf-8") as stream:
        config = yaml.safe_load(stream)

    dataset = Path(args.dataset or config["dataset"])
    if not dataset.is_absolute():
        dataset = (ROOT / dataset).resolve()
    evolution_raw = dict(config.get("evolution", {}))
    if args.seed is not None:
        evolution_raw["seed"] = args.seed
    if args.batches is not None:
        evolution_raw["total_batches"] = args.batches
    if args.requests is not None:
        evolution_raw["requests_per_batch"] = args.requests
    evolution = EvolutionConfig(**evolution_raw)

    triage_raw = dict(config.get("triage", {}))
    if args.triage_mode is not None:
        triage_raw["mode"] = args.triage_mode
    triage = TriageConfig(**triage_raw)
    pipeline = PipelineConfig(
        triage=triage,
        candidate=CandidateConfig(**dict(config.get("candidate", {}))),
        biclique_min_support=int(config.get("biclique_min_support", 2)),
        review_top_k=int(config.get("review_top_k", 10)),
        semantic_subsumption=(
            args.semantic_subsumption
            if args.semantic_subsumption is not None
            else bool(config.get("semantic_subsumption", False))
        ),
    )
    scenario = EvolutionScenario.from_abac_file(
        dataset,
        evolution,
        holdout_count=(
            args.holdouts
            if args.holdouts is not None
            else int(config.get("holdout_count", 2))
        ),
    )
    result = IncrementalExperiment(scenario, pipeline).run()

    output = Path(args.output) if args.output else ROOT / "outputs" / "incremental" / f"seed_{evolution.seed}_{triage.mode}"
    output.mkdir(parents=True, exist_ok=True)
    with open(output / "batch_metrics.csv", "w", newline="", encoding="utf-8") as stream:
        rows = [batch.to_dict() for batch in result.batches]
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with open(output / "rq1_batch_metrics.csv", "w", newline="", encoding="utf-8") as stream:
        rows = rq1_batch_rows(
            result.batches,
            dataset=dataset.name,
            seed=evolution.seed,
            triage_mode=triage.mode,
            weighting_mode=triage.weighting_mode,
        )
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with open(output / "summary.json", "w", encoding="utf-8") as stream:
        json.dump(result.summary, stream, indent=2)
    if result.candidate_events:
        with open(output / "candidate_metrics.csv", "w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(result.candidate_events[0]))
            writer.writeheader()
            writer.writerows(result.candidate_events)
    if result.holdout_trace:
        with open(output / "holdout_trace.csv", "w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=list(result.holdout_trace[0])
            )
            writer.writeheader()
            writer.writerows(result.holdout_trace)
    with open(output / "usage_exposure.json", "w", encoding="utf-8") as stream:
        json.dump(result.usage_exposure, stream, indent=2)
    effective_config = dict(config)
    effective_config["dataset"] = str(dataset)
    effective_config["evolution"] = evolution_raw
    effective_config["holdout_count"] = (
        args.holdouts
        if args.holdouts is not None
        else int(config.get("holdout_count", 2))
    )
    effective_config["python_hash_seed"] = os.environ.get("PYTHONHASHSEED")
    with open(output / "experiment_config.json", "w", encoding="utf-8") as stream:
        json.dump(effective_config, stream, indent=2)
    effective_config["semantic_subsumption"] = pipeline.semantic_subsumption
    with open(output / "triage_weights.json", "w", encoding="utf-8") as stream:
        json.dump(result.triage_weight_history, stream, indent=2)
    with open(output / "candidate_weights.json", "w", encoding="utf-8") as stream:
        json.dump(result.candidate_weight_history, stream, indent=2)

    print(json.dumps(result.summary, indent=2))
    print(f"Results written to: {output}")


if __name__ == "__main__":
    main()
