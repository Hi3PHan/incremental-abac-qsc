"""Profile semantic enumeration in the incremental ABAC pipeline by batch."""

from __future__ import annotations

import argparse
import cProfile
import json
from pathlib import Path
import pstats
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.incremental.evolution import EvolutionConfig, EvolutionScenario
from src.incremental.pipeline import IncrementalExperiment, PipelineConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--batches", type=int, default=4)
    parser.add_argument("--requests", type=int, default=80)
    parser.add_argument("--holdouts", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs" / "semantic_profile",
    )
    return parser.parse_args()


def function_totals(profile: cProfile.Profile, function_name: str) -> dict:
    stats = pstats.Stats(profile)
    calls = primitive_calls = 0
    total_seconds = cumulative_seconds = 0.0
    matches: list[dict] = []
    for (filename, line, name), values in stats.stats.items():
        if name != function_name:
            continue
        cc, nc, tt, ct, _callers = values
        primitive_calls += cc
        calls += nc
        total_seconds += tt
        cumulative_seconds += ct
        matches.append({
            "file": filename,
            "line": line,
            "primitive_calls": cc,
            "calls": nc,
            "total_seconds": tt,
            "cumulative_seconds": ct,
        })
    return {
        "primitive_calls": primitive_calls,
        "calls": calls,
        "total_seconds": total_seconds,
        "cumulative_seconds": cumulative_seconds,
        "matches": matches,
    }


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    scenario = EvolutionScenario.from_abac_file(
        args.dataset,
        EvolutionConfig(
            total_batches=args.batches,
            requests_per_batch=args.requests,
            seed=args.seed,
        ),
        holdout_count=args.holdouts,
        allow_constrained_holdout=False,
    )
    experiment = IncrementalExperiment(scenario, PipelineConfig())
    profile = cProfile.Profile()
    batches: list[dict] = []

    for batch_id in range(args.batches):
        started = time.perf_counter()
        profile.enable()
        metrics = experiment.process_batch(batch_id)
        profile.disable()
        batches.append({
            "batch_id": batch_id,
            "wall_seconds": time.perf_counter() - started,
            "candidate_count": metrics.candidate_count,
            "local_bicliques": metrics.local_bicliques,
            "local_bicliques_cumulative": metrics.local_bicliques_cumulative,
        })
        # Checkpoint after every batch so a later slow batch does not discard
        # the already collected evidence.
        with open(args.output / "batch_profile.json", "w", encoding="utf-8") as stream:
            json.dump(batches, stream, indent=2)

    profile.dump_stats(str(args.output / "semantic_profile.prof"))
    report = {
        "dataset": str(args.dataset.resolve()),
        "batches": batches,
        "rule_semantics": function_totals(profile, "rule_semantics"),
        "policy_semantics": function_totals(profile, "policy_semantics"),
        "generate_candidates": function_totals(profile, "generate_candidates"),
        "oracle_review": function_totals(profile, "oracle_review"),
        # SemanticCache.rule is named ``rule`` in policy.py. No match means the
        # cache was not used at all during the profiled pipeline run.
        "semantic_cache_rule": {
            key: value
            for key, value in function_totals(profile, "rule").items()
            if key != "matches"
        },
        "semantic_cache_info": experiment.semantic_cache.info(),
    }
    report["diagnosis"] = (
        "semantic_cache_not_used"
        if report["semantic_cache_rule"]["calls"] == 0
        else "semantic_cache_used"
    )
    with open(args.output / "semantic_profile.json", "w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
