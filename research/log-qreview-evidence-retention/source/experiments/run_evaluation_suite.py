"""Unified validity evaluation for incremental ABAC policy enhancement.

This runner keeps published external baselines separate from internal
recomputation/ablation baselines. It emits one row per reproducible run plus a
dataset eligibility report and a manifest containing the exact protocol.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.abac_parser import parse_abac_file
from src.incremental.candidates import CandidateConfig
from src.incremental.evolution import EvolutionConfig, EvolutionScenario
from src.incremental.perturbation import PerturbedScenario
from src.incremental.pipeline import IncrementalExperiment, PipelineConfig
from src.incremental.policy import PolicyRule
from src.incremental.triage import TriageConfig


ABAC_ROOT = ROOT.parents[1] / "Datasets" / "ABAC-Lab" / "DATASETS" / "abac-datasets"
ABAC_DATASETS = {
    "university": ABAC_ROOT / "university.abac",
    "healthcare": ABAC_ROOT / "healthcare.abac",
    "project_management": ABAC_ROOT / "project-management.abac",
    "workforce": ABAC_ROOT / "workforce.abac",
    "edocument": ABAC_ROOT / "edocument.abac",
    "eHospital_numeric": ABAC_ROOT / "eHospital_numeric.abac",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", default=",".join(ABAC_DATASETS))
    parser.add_argument(
        "--abac-root",
        type=Path,
        default=None,
        help="Override the ABAC-Lab dataset directory (useful from a working copy).",
    )
    parser.add_argument("--seeds", default="11,23,42")
    parser.add_argument("--batches", type=int, default=8)
    parser.add_argument("--requests", type=int, default=120)
    parser.add_argument("--holdouts", type=int, default=2)
    parser.add_argument("--output", default=str(ROOT / "outputs" / "evaluation_suite"))
    parser.add_argument("--skip-negative", action="store_true")
    parser.add_argument("--skip-perturbation", action="store_true")
    parser.add_argument("--skip-ablation", action="store_true")
    parser.add_argument(
        "--allow-constrained-holdout",
        action="store_true",
        help="Opt in to relational-constraint holdouts (invalid for the static-only protocol).",
    )
    return parser.parse_args()


def eligibility_rows() -> list[dict]:
    rows: list[dict] = []
    for name, path in ABAC_DATASETS.items():
        users, objects, parsed = parse_abac_file(path)
        rules = [PolicyRule.from_abac_rule(rule, source="ground_truth") for rule in parsed]
        rows.append({
            "dataset": name,
            "source_type": "ABAC-Lab policy/attribute specification",
            "native_event_log": False,
            "derived_event_stream": True,
            "users": len(users),
            "objects": len(objects),
            "rules": len(rules),
            "actions": len({action for rule in rules for action in rule.actions}),
            "static_holdout_eligible": sum(
                not rule.constraints and bool(rule.subject_conditions) and bool(rule.object_conditions)
                for rule in rules
            ),
            "general_holdout_eligible": sum(
                bool(rule.subject_conditions or rule.object_conditions or rule.constraints)
                for rule in rules
            ),
            "timestamp_origin": "synthetic monotonic",
            "eligible_for_workflow": True,
            "qualification": "derived synthetic event stream with ground truth",
        })
    supplementary = {
        "mNCat": ROOT.parent / "datasets" / "mNCat" / "access_log.csv",
        "large_bank": ROOT.parent / "datasets" / "large_bank" / "access_log.csv",
        "edocs": ROOT.parent / "datasets" / "edocs" / "access_log.csv",
    }
    for name, path in supplementary.items():
        if path.exists():
            with open(path, newline="", encoding="utf-8") as stream:
                header = next(csv.reader(stream))
        else:
            header = []
        lowered = {item.lower() for item in header}
        has_timestamp = "timestamp" in lowered
        rows.append({
            "dataset": name,
            "source_type": "CSV access log",
            "native_event_log": has_timestamp,
            "derived_event_stream": False,
            "users": "",
            "objects": "",
            "rules": "",
            "actions": "",
            "static_holdout_eligible": "",
            "general_holdout_eligible": "",
            "timestamp_origin": "native" if has_timestamp else "missing",
            "eligible_for_workflow": has_timestamp,
            "qualification": (
                "direct" if has_timestamp
                else "unavailable in working copy" if not path.exists()
                else "ineligible: timestamp missing"
            ),
        })
    return rows


def scenario(name: str, seed: int, args, *, holdouts: int, randomized: bool = True):
    return EvolutionScenario.from_abac_file(
        ABAC_DATASETS[name],
        EvolutionConfig(
            total_batches=args.batches,
            requests_per_batch=args.requests,
            invalid_request_fraction=0.35,
            unmet_focus_fraction=0.65,
            seed=seed,
            injection_seed=seed + 10_000,
        ),
        holdout_count=holdouts,
        randomize_injection=randomized,
        allow_constrained_holdout=args.allow_constrained_holdout,
    )


def pipeline(mode="proposed", maintenance="local", review="oracle") -> PipelineConfig:
    return PipelineConfig(
        triage=TriageConfig(
            mode=mode,
            min_support=4,
            min_batches=2,
            min_subjects=2,
            min_objects=2,
            score_threshold=0.75,
            weighting_mode="entropy" if mode == "proposed" else "legacy",
        ),
        candidate=CandidateConfig(scoring_mode="entropy" if mode == "proposed" else "legacy"),
        biclique_min_support=2,
        review_top_k=10,
        review_mode=review,
        maintenance_mode=maintenance,
    )


def detection_metrics(events: list[dict], changes) -> dict:
    delays: list[int] = []
    detected = 0
    for change in changes:
        appearances = [
            int(event["batch_id"])
            for event in events
            if change.batch_id in [
                int(item) for item in str(event.get("matched_change_batches", "")).split(";") if item
            ]
        ]
        if appearances:
            detected += 1
            delays.append(min(appearances) - change.batch_id)
    return {
        "changes": len(changes),
        "detected_changes": detected,
        "detection_rate": detected / len(changes) if changes else "",
        "mean_detection_delay_batches": statistics.mean(delays) if delays else "",
        "max_detection_delay_batches": max(delays) if delays else "",
        "censored_changes": len(changes) - detected,
    }


def execute(label: str, dataset: str, seed: int, sc, cfg: PipelineConfig, **extra) -> dict:
    started = time.perf_counter()
    result = IncrementalExperiment(sc, cfg).run()
    wall = time.perf_counter() - started
    return {
        "experiment": label,
        "dataset": dataset,
        "stream_seed": seed,
        "injection_seed": seed + 10_000,
        "injection_batches": ";".join(str(change.batch_id) for change in sc.changes),
        "triage_mode": cfg.triage.mode,
        "weighting_mode": cfg.triage.weighting_mode,
        "maintenance_mode": cfg.maintenance_mode,
        "review_mode": cfg.review_mode,
        "wall_seconds": wall,
        **extra,
        **result.summary,
        **detection_metrics(result.candidate_events, sc.changes),
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = sorted({key for row in rows for key in row})
    with open(path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    global ABAC_ROOT, ABAC_DATASETS
    args = parse_args()
    if args.abac_root is not None:
        ABAC_ROOT = args.abac_root.resolve()
        ABAC_DATASETS = {
            "university": ABAC_ROOT / "university.abac",
            "healthcare": ABAC_ROOT / "healthcare.abac",
            "project_management": ABAC_ROOT / "project-management.abac",
            "workforce": ABAC_ROOT / "workforce.abac",
            "edocument": ABAC_ROOT / "edocument.abac",
            "eHospital_numeric": ABAC_ROOT / "eHospital_numeric.abac",
        }
    selected = [item for item in args.datasets.split(",") if item]
    unknown = set(selected) - set(ABAC_DATASETS)
    if unknown:
        raise ValueError(f"unknown datasets: {sorted(unknown)}")
    seeds = [int(item) for item in args.seeds.split(",")]
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    eligibility = eligibility_rows()
    write_csv(out / "dataset_eligibility.csv", eligibility)
    eligibility_by_dataset = {
        row["dataset"]: row for row in eligibility if row["dataset"] in ABAC_DATASETS
    }

    rows: list[dict] = []
    skipped: list[dict] = []
    def checkpoint(row: dict) -> None:
        rows.append(row)
        write_csv(out / "runs.csv", rows)

    for name in selected:
        eligible_field = (
            "general_holdout_eligible"
            if args.allow_constrained_holdout else "static_holdout_eligible"
        )
        eligible_count = int(eligibility_by_dataset[name][eligible_field])
        if eligible_count == 0:
            skipped.append({
                "dataset": name,
                "reason": "held_out_count=0 under static-only protocol",
                "static_holdout_only": not args.allow_constrained_holdout,
            })
            continue
        dataset_holdouts = min(args.holdouts, eligible_count)
        for seed in seeds:
            positive = scenario(name, seed, args, holdouts=dataset_holdouts)
            checkpoint(execute("cross_dataset", name, seed, positive, pipeline()))
            if not args.skip_negative:
                negative = scenario(name, seed, args, holdouts=0)
                checkpoint(execute(
                    "negative_control", name, seed, negative,
                    pipeline(review="auto_reject"),
                ))

    if not args.skip_ablation and "university" in selected:
        for seed in seeds:
            for triage_mode in ("proposed", "support_only", "no_triage"):
                for maintenance in ("local", "global_recompute"):
                    sc = scenario("university", seed, args, holdouts=args.holdouts)
                    checkpoint(execute(
                        "ablation_baseline", "university", seed, sc,
                        pipeline(triage_mode, maintenance),
                    ))

    if not args.skip_perturbation and "university" in selected:
        perturbations = [
            ("clean", {}),
            ("missing_05", {"missing_attribute_fraction": 0.05}),
            ("missing_10", {"missing_attribute_fraction": 0.10}),
            ("timestamp_jitter_10pct_batch", {"timestamp_jitter": 100_000}),
            ("shuffle_10", {"shuffle_fraction": 0.10}),
            ("duplicate_05", {"duplicate_fraction": 0.05}),
        ]
        for seed in seeds:
            for perturbation, kwargs in perturbations:
                base = scenario("university", seed, args, holdouts=args.holdouts)
                sc = PerturbedScenario(base, seed=seed + 20_000, **kwargs)
                checkpoint(execute(
                    "perturbation", "university", seed, sc, pipeline(),
                    perturbation=perturbation,
                ))

    write_csv(out / "runs.csv", rows)
    write_csv(out / "dataset_skips.csv", skipped)
    with open(out / "manifest.json", "w", encoding="utf-8") as stream:
        json.dump({
            "datasets": selected,
            "seeds": seeds,
            "batches": args.batches,
            "requests_per_batch": args.requests,
            "holdouts": args.holdouts,
            "static_holdout_only": not args.allow_constrained_holdout,
            "skipped_datasets": skipped,
            "published_external_baselines": {
                "Xu_Stoller": "not_run: implementation/protocol mapping required",
                "Batra_et_al": "not_run: implementation/protocol mapping required",
            },
            "internal_baselines": ["global_recompute", "support_only", "no_triage"],
        }, stream, indent=2)
    print(f"Wrote {len(rows)} runs to {out}")


if __name__ == "__main__":
    main()
