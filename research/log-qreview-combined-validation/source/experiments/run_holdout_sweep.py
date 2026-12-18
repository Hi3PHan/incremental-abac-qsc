"""Run hold-out sweep experiment (Priority 1) with D6 enabled."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
import os
from pathlib import Path
import statistics
import sys
import time

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.incremental.candidates import CandidateConfig
from src.incremental.evolution import EvolutionConfig, EvolutionScenario
from src.incremental.pipeline import IncrementalExperiment, PipelineConfig
from src.incremental.triage import TriageConfig

DEFAULT_DATASET_ROOT = ROOT / "datasets" / "abac-datasets"
if not DEFAULT_DATASET_ROOT.exists():
    DEFAULT_DATASET_ROOT = (
        ROOT.parent / "Datasets" / "ABAC-Lab" / "DATASETS" / "abac-datasets"
    )
DATASET_FILES = {
    "university": "university.abac",
    "workforce": "workforce.abac",
    "edocument": "edocument.abac",
}
SEEDS = (42, 7, 123, 2024, 999)
METRICS = (
    "heldout_recovery_rate",
    "recovery_latency_batches",
    "triage_precision",
    "review_precision",
    "wsc_ratio",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "experiments" / "incremental_ewm_ahp.yaml",
    )
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--datasets", default=",".join(DATASET_FILES))
    parser.add_argument("--holdouts", default="2,3,5,8")
    parser.add_argument("--holdout-strategy", default="diverse")
    parser.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs" / "holdout_sweep",
    )
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = sorted({key for row in rows for key in row})
    with open(path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run_one(spec: dict) -> dict:
    output = Path(spec["output"])
    output.mkdir(parents=True, exist_ok=True)
    summary_path = output / "summary.json"
    if summary_path.exists() and not spec["force"]:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        return {**spec["metadata"], **summary, "resumed": True}

    base = spec["base_config"]
    evolution_raw = dict(base["evolution"])
    evolution_raw["seed"] = spec["seed"]
    
    # Scale total_batches so that holdouts have enough time to be observed
    holdout_count = spec["holdout_count"]
    evolution_raw["total_batches"] = max(base["evolution"].get("total_batches", 8), 2 * holdout_count)
    
    evolution = EvolutionConfig(**evolution_raw)
    
    # We only run ewm_ahp for this sweep
    mode = "ewm_ahp"
    
    triage_raw = dict(base["triage"])
    triage_raw["weighting_mode"] = mode
    candidate_raw = dict(base["candidate"])
    candidate_raw["scoring_mode"] = mode
    
    scenario = EvolutionScenario.from_abac_file(
        spec["dataset_path"],
        evolution,
        holdout_count=holdout_count,
        holdout_strategy=spec["holdout_strategy"],
        allow_constrained_holdout=False,
    )
    pipeline = PipelineConfig(
        triage=TriageConfig(**triage_raw),
        candidate=CandidateConfig(**candidate_raw),
        biclique_min_support=int(base.get("biclique_min_support", 2)),
        review_top_k=int(base.get("review_top_k", 10)),
        semantic_subsumption=True,
    )
    started = time.perf_counter()
    result = IncrementalExperiment(scenario, pipeline).run()
    wall_seconds = time.perf_counter() - started
    summary = result.summary
    summary_path.write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    rows = [batch.to_dict() for batch in result.batches]
    write_csv(output / "batch_metrics.csv", rows)
    effective_config = {
        "dataset": spec["dataset_path"],
        "seed": spec["seed"],
        "weighting_mode": mode,
        "semantic_subsumption": True,
        "static_holdout_only": True,
        "python_hash_seed": os.environ.get("PYTHONHASHSEED"),
        "evolution": evolution_raw,
        "triage": triage_raw,
        "candidate": candidate_raw,
        "holdout_count": holdout_count,
        "holdout_strategy": spec["holdout_strategy"],
        "review_top_k": int(base.get("review_top_k", 10)),
    }
    (output / "experiment_config.json").write_text(
        json.dumps(effective_config, indent=2), encoding="utf-8"
    )
    return {
        **spec["metadata"],
        **summary,
        "wall_seconds": wall_seconds,
        "resumed": False,
    }


def mean_std(values: list[float]) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0


def aggregate(rows: list[dict]) -> list[dict]:
    result: list[dict] = []
    datasets = sorted(list(set(row["dataset"] for row in rows)))
    holdout_counts = sorted(list(set(row["holdout_count"] for row in rows)))
    
    for dataset in datasets:
        for n in holdout_counts:
            group = [
                row for row in rows
                if row["dataset"] == dataset and row["holdout_count"] == n
            ]
            if not group:
                continue
            item = {
                "dataset": dataset,
                "holdout_count": n,
                "n_runs": len(group),
                "recovered_holdouts_total": sum(
                    row["recovered_heldout_count"] for row in group
                ),
                "censored_holdouts_total": sum(
                    row["censored_heldout_count"] for row in group
                ),
            }
            for metric in METRICS:
                values = [
                    float(row[metric]) for row in group
                    if row.get(metric) is not None
                ]
                mean, std = mean_std(values)
                item[f"{metric}_mean"] = mean
                item[f"{metric}_std"] = std
                item[f"{metric}_observed_runs"] = len(values)
            result.append(item)
    return result


def display(mean, std) -> str:
    return "—" if mean is None else f"{mean:.3f} ± {std:.3f}"


def write_report(path: Path, rows: list[dict], seeds: list[int]) -> None:
    seed_label = ", ".join(map(str, seeds))
    lines = [
        "# Priority 1 — Recovery Rate vs N Hold-out",
        "",
        f"Seed: {seed_label}; Strategy: diverse; Mode: ewm_ahp.",
        "",
        "| Dataset | N | Recovery | Latency* | Triage precision | Review precision | WSC ratio | Censored |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {dataset} | {n} | {recovery} | {latency} | {triage} | "
            "{review} | {wsc} | {censored} |".format(
                dataset=row["dataset"],
                n=row["holdout_count"],
                recovery=display(
                    row["heldout_recovery_rate_mean"],
                    row["heldout_recovery_rate_std"],
                ),
                latency=display(
                    row["recovery_latency_batches_mean"],
                    row["recovery_latency_batches_std"],
                ),
                triage=display(
                    row["triage_precision_mean"], row["triage_precision_std"]
                ),
                review=display(
                    row["review_precision_mean"], row["review_precision_std"]
                ),
                wsc=display(row["wsc_ratio_mean"], row["wsc_ratio_std"]),
                censored=row["censored_holdouts_total"],
            )
        )
    lines.extend([
        "",
        "*Latency mean ± sample std chỉ dùng các run có ít nhất một hold-out recovered.*",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    base = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    datasets = [item.strip() for item in args.datasets.split(",") if item.strip()]
    holdouts = [int(item) for item in args.holdouts.split(",") if item.strip()]
    seeds = [int(item) for item in args.seeds.split(",") if item.strip()]
    unknown_datasets = set(datasets) - set(DATASET_FILES)
    if unknown_datasets:
        raise ValueError(f"unknown datasets={unknown_datasets}")
    args.output.mkdir(parents=True, exist_ok=True)
    
    specs = []
    for dataset in datasets:
        for n in holdouts:
            # University only supports N <= 3 (it has 3 static rules)
            if dataset == "university" and n > 3:
                continue
                
            for seed in seeds:
                run_dir = args.output / dataset / f"n_{n}" / f"seed_{seed}"
                specs.append({
                    "base_config": base,
                    "dataset_path": str(args.dataset_root / DATASET_FILES[dataset]),
                    "dataset": dataset,
                    "holdout_count": n,
                    "holdout_strategy": args.holdout_strategy,
                    "seed": seed,
                    "output": str(run_dir),
                    "force": args.force,
                    "metadata": {
                        "dataset": dataset,
                        "holdout_count": n,
                        "holdout_strategy": args.holdout_strategy,
                        "seed": seed,
                        "run_dir": str(run_dir),
                    },
                })
                
    rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as executor:
        futures = {executor.submit(run_one, spec): spec for spec in specs}
        for completed, future in enumerate(as_completed(futures), start=1):
            row = future.result()
            rows.append(row)
            rows.sort(key=lambda item: (
                item["dataset"], item["holdout_count"], item["seed"]
            ))
            write_csv(args.output / "runs.csv", rows)
            print(
                f"[{completed}/{len(specs)}] {row['dataset']} "
                f"N={row['holdout_count']} seed={row['seed']}",
                flush=True,
            )
            
    summary = aggregate(rows)
    write_csv(args.output / "holdout_sweep_summary.csv", summary)
    write_report(args.output / "report.md", summary, seeds)
    print(f"Results written to: {args.output}")


if __name__ == "__main__":
    main()
