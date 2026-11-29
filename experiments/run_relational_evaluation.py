"""Run static, recompute, incremental, and budgeted relational comparisons."""

from __future__ import annotations

import argparse
import csv
import json
from itertools import product
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.incremental.candidates import CandidateConfig
from src.incremental.evolution import EvolutionConfig, EvolutionScenario
from src.incremental.pipeline import IncrementalExperiment, PipelineConfig
from src.incremental.relational import RelationalConfig


SEEDS = (42, 7, 123, 2024, 999)
BUDGETS = ((1_000, 50), (10_000, 200), (50_000, 1_000))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets",
        nargs="+",
        type=Path,
        default=[
            ROOT / "datasets" / "abac-datasets" / "university.abac",
            ROOT / "datasets" / "abac-datasets" / "workforce.abac",
            ROOT / "datasets" / "abac-datasets" / "edocument.abac",
            ROOT / "datasets" / "relational" / "ownership-membership-tenant.abac",
        ],
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--batches", type=int, default=8)
    parser.add_argument("--requests", type=int, default=120)
    parser.add_argument("--holdouts", type=int, default=2)
    parser.add_argument(
        "--witness-thresholds", nargs="+", type=int, default=[2, 1]
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs" / "relational" / "evaluation",
    )
    return parser.parse_args()


def method_configs(witness_threshold: int):
    yield "static_only", RelationalConfig(enabled=False), "score"
    yield "relational_recompute_exact", RelationalConfig(
        enabled=True,
        mode="exact",
        update_strategy="recompute",
        min_witness_values=witness_threshold,
    ), "score"
    yield "relational_incremental_exact", RelationalConfig(
        enabled=True,
        mode="exact",
        update_strategy="incremental",
        min_witness_values=witness_threshold,
    ), "score"
    yield "relational_incremental_pareto", RelationalConfig(
        enabled=True,
        mode="exact",
        update_strategy="incremental",
        min_witness_values=witness_threshold,
    ), "pareto"
    for expansions, semantics in BUDGETS:
        yield f"budgeted_{expansions}_{semantics}", RelationalConfig(
            enabled=True,
            mode="budgeted",
            update_strategy="incremental",
            state_expansion_budget=expansions,
            semantics_budget=semantics,
            min_witness_values=witness_threshold,
        ), "score"


def candidate_sets(result, top_k: int = 10):
    all_by_batch = {}
    top_by_batch = {}
    for event in result.candidate_events:
        if event.get("source") != "relational":
            continue
        batch = int(event["batch_id"])
        signature = event["canonical_signature"]
        all_by_batch.setdefault(batch, set()).add(signature)
        if int(event["rank"]) <= top_k:
            top_by_batch.setdefault(batch, set()).add(signature)
    return all_by_batch, top_by_batch


def overlap(candidate, reference) -> float:
    scores = []
    for batch in sorted(set(candidate) | set(reference)):
        expected = reference.get(batch, set())
        actual = candidate.get(batch, set())
        scores.append(len(actual & expected) / len(expected) if expected else 1.0)
    return sum(scores) / len(scores) if scores else 1.0


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for raw_dataset in args.datasets:
        dataset = raw_dataset if raw_dataset.is_absolute() else (ROOT / raw_dataset)
        for seed, witness_threshold in product(
            args.seeds, args.witness_thresholds
        ):
            results = {}
            for method, relational, review_order in method_configs(witness_threshold):
                evolution = EvolutionConfig(
                    total_batches=args.batches,
                    requests_per_batch=args.requests,
                    seed=seed,
                    fixed_request_tape=True,
                )
                try:
                    scenario = EvolutionScenario.from_abac_file(
                        dataset,
                        evolution,
                        holdout_count=args.holdouts,
                        allow_constrained_holdout=True,
                        holdout_scope="relational",
                        holdout_strategy="diverse",
                        holdout_seed=seed,
                    )
                except ValueError as error:
                    rows.append({
                        "dataset": dataset.name,
                        "seed": seed,
                        "method": method,
                        "witness_threshold": witness_threshold,
                        "status": "skipped",
                        "reason": str(error),
                    })
                    continue
                pipeline = PipelineConfig(
                    candidate=CandidateConfig(scoring_mode="ewm_ahp"),
                    relational=relational,
                    review_top_k=10,
                    review_order=review_order,
                )
                result = IncrementalExperiment(scenario, pipeline).run()
                results[method] = result

            exact = results.get("relational_recompute_exact")
            exact_sets, exact_top = candidate_sets(exact) if exact else ({}, {})
            exact_seconds = (
                exact.summary["relational_seconds"] if exact is not None else 0.0
            )
            for method, result in results.items():
                summary = result.summary
                sets, top = candidate_sets(result)
                seconds = summary["relational_seconds"]
                rows.append({
                    "dataset": dataset.name,
                    "seed": seed,
                    "method": method,
                    "witness_threshold": witness_threshold,
                    "status": "ok",
                    "candidate_recall_vs_recompute": overlap(sets, exact_sets),
                    "top10_overlap_vs_recompute": overlap(top, exact_top),
                    "relational_speedup_vs_recompute": (
                        exact_seconds / seconds if seconds else 0.0
                    ),
                    "heldout_recovery_rate": summary["heldout_recovery_rate"],
                    "final_policy_precision": summary["final_policy_precision"],
                    "review_workload": summary["total_reviewed"],
                    "relational_seconds": seconds,
                    "relational_peak_bytes": summary["relational_peak_bytes"],
                    "relational_backlog": summary["relational"].get("backlog", 0),
                    "relational_truncated": summary["relational"].get("truncated", False),
                })

    fieldnames = sorted({key for row in rows for key in row})
    with (args.output / "summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    with (args.output / "run_config.json").open("w", encoding="utf-8") as stream:
        json.dump({
            "datasets": [str(path) for path in args.datasets],
            "seeds": args.seeds,
            "batches": args.batches,
            "requests": args.requests,
            "holdouts": args.holdouts,
            "witness_thresholds": args.witness_thresholds,
            "budgets": BUDGETS,
            "fixed_request_tape": True,
        }, stream, indent=2)
    print(f"Wrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
