"""Run offline baseline experiment (Priority 2)."""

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

from src.incremental.candidates import CandidateConfig, generate_candidates, rank_candidates
from src.incremental.evolution import EvolutionConfig, EvolutionScenario, split_decisions
from src.incremental.pipeline import IncrementalExperiment, PipelineConfig
from src.incremental.triage import DeniedDecisionTriage, TriageConfig
from src.incremental.demand_graph import DemandGraphStore
from src.incremental.local_biclique import LocalBicliqueMaintainer
from src.incremental.policy import SemanticCache
from src.incremental.review import oracle_review
from src.incremental.metrics import HeldoutRecoveryTracker
from src.incremental.weighting import WeightCalibrator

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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "experiments" / "incremental_ewm_ahp.yaml",
    )
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--datasets", default=",".join(DATASET_FILES))
    parser.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    parser.add_argument("--holdouts", default="2")
    parser.add_argument("--holdout-strategy", default="tail")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs" / "offline_baseline",
    )
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields = sorted({key for row in rows for key in row})
    with open(path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


class OfflineExperiment:
    def __init__(self, scenario: EvolutionScenario, config: PipelineConfig):
        self.scenario = scenario
        self.config = config
        self.semantic_cache = SemanticCache()

    def run(self) -> dict:
        started = time.perf_counter()
        
        current_rules = self.scenario.initial_policy()
        records = []
        for batch_id in range(self.scenario.config.total_batches):
            batch_records = self.scenario.generate_batch(
                batch_id,
                current_rules,
                policy_version=0,
                semantic_cache=self.semantic_cache,
            )
            records.extend(batch_records)

        _, denied = split_decisions(records)
        triage = DeniedDecisionTriage(self.config.triage)
        triage_result = triage.process(denied)
        
        graphs = DemandGraphStore()
        graphs.upsert(triage_result.promoted)
        
        bicliques = LocalBicliqueMaintainer(self.config.biclique_min_support)
        global_index, _ = bicliques.global_recompute(graphs.graphs)
        
        candidates = generate_candidates(
            global_index,
            graphs,
            self.scenario.users,
            self.scenario.objects,
            current_rules,
            triage_result.promoted,
            current_batch=self.scenario.config.total_batches - 1,
            config=self.config.candidate,
            semantic_cache=self.semantic_cache,
        )
        
        if self.config.candidate.scoring_mode in {"ewm", "ahp", "ewm_ahp", "critic_ahp"}:
            calibrator = WeightCalibrator(
                mode=self.config.candidate.scoring_mode,
                pairwise_matrix=self.config.candidate.ahp_pairwise_matrix,
                lam=self.config.candidate.weight_lambda,
                criterion_types=("benefit",) * 5,
                warmup_batches=1,
            )
            candidates = rank_candidates(
                candidates,
                self.config.candidate,
                calibrator=calibrator,
                current_batch=self.scenario.config.total_batches - 1,
            )
            
        final_ground_truth = self.scenario.ground_truth_rules(self.scenario.config.total_batches - 1)
        
        review = oracle_review(
            candidates,
            current_rules,
            final_ground_truth,
            self.scenario.users,
            self.scenario.objects,
            top_k=len(candidates), # review all
            semantic_cache=self.semantic_cache,
        )
        
        current_semantics = self.semantic_cache.policy(current_rules, self.scenario.users, self.scenario.objects)
        after_review_semantics = set(current_semantics)
        for cand in review.approved:
            after_review_semantics.update(self.semantic_cache.rule(cand.rule, self.scenario.users, self.scenario.objects))
            
        tracker = HeldoutRecoveryTracker.from_scenario(self.scenario, self.semantic_cache)
        recovery = tracker.snapshot_semantics(self.scenario.config.total_batches - 1, after_review_semantics)
        
        wall_time = time.perf_counter() - started
        
        return {
            "offline_recovery_rate": recovery.heldout_recovery_rate,
            "offline_recovered": recovery.recovered_heldout_count,
            "offline_censored": recovery.censored_heldout_count,
            "offline_wall_seconds": wall_time,
            "offline_triage_promoted": len(triage_result.promoted),
            "offline_candidates_generated": len(candidates),
            "offline_candidates_approved": len(review.approved),
        }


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
    evolution = EvolutionConfig(**evolution_raw)
    mode = "ewm_ahp"
    
    triage_raw = dict(base["triage"])
    triage_raw["weighting_mode"] = mode
    candidate_raw = dict(base["candidate"])
    candidate_raw["scoring_mode"] = mode
    
    # 1. Incremental Run
    scenario_inc = EvolutionScenario.from_abac_file(
        spec["dataset_path"],
        evolution,
        holdout_count=spec["holdout_count"],
        holdout_strategy=spec["holdout_strategy"],
        allow_constrained_holdout=False,
    )
    pipeline_inc = PipelineConfig(
        triage=TriageConfig(**triage_raw),
        candidate=CandidateConfig(**candidate_raw),
        biclique_min_support=int(base.get("biclique_min_support", 2)),
        review_top_k=int(base.get("review_top_k", 10)),
        semantic_subsumption=True,
    )
    
    started_inc = time.perf_counter()
    result_inc = IncrementalExperiment(scenario_inc, pipeline_inc).run()
    wall_seconds_inc = time.perf_counter() - started_inc
    summary_inc = result_inc.summary
    
    # 2. Offline Run
    scenario_off = EvolutionScenario.from_abac_file(
        spec["dataset_path"],
        evolution,
        holdout_count=spec["holdout_count"],
        holdout_strategy=spec["holdout_strategy"],
        allow_constrained_holdout=False,
    )
    pipeline_off = PipelineConfig(
        triage=TriageConfig(**triage_raw),
        candidate=CandidateConfig(**candidate_raw),
        biclique_min_support=int(base.get("biclique_min_support", 2)),
    )
    
    offline_exp = OfflineExperiment(scenario_off, pipeline_off)
    summary_off = offline_exp.run()
    
    summary = {
        "inc_recovery_rate": summary_inc.get("heldout_recovery_rate"),
        "inc_recovered": summary_inc.get("recovered_heldout_count"),
        "inc_censored": summary_inc.get("censored_heldout_count"),
        "inc_wall_seconds": wall_seconds_inc,
        "inc_latency": summary_inc.get("recovery_latency_batches"),
        **summary_off
    }
    
    summary_path.write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    
    return {
        **spec["metadata"],
        **summary,
        "resumed": False,
    }


def mean_std(values: list[float]) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0


def display(mean, std) -> str:
    return "—" if mean is None else f"{mean:.3f} ± {std:.3f}"


def aggregate(rows: list[dict]) -> list[dict]:
    result: list[dict] = []
    datasets = sorted(list(set(row["dataset"] for row in rows)))
    
    metrics = [
        "inc_recovery_rate", "offline_recovery_rate",
        "inc_wall_seconds", "offline_wall_seconds",
        "inc_latency"
    ]
    
    for dataset in datasets:
        group = [row for row in rows if row["dataset"] == dataset]
        if not group:
            continue
        item = {
            "dataset": dataset,
            "n_runs": len(group),
        }
        for metric in metrics:
            values = [
                float(row[metric]) for row in group
                if row.get(metric) is not None
            ]
            mean, std = mean_std(values)
            item[f"{metric}_mean"] = mean
            item[f"{metric}_std"] = std
        result.append(item)
    return result


def write_report(path: Path, rows: list[dict], seeds: list[int]) -> None:
    seed_label = ", ".join(map(str, seeds))
    lines = [
        "# Priority 2 — Offline Baseline vs Incremental",
        "",
        f"Seed: {seed_label}; Mode: ewm_ahp.",
        "",
        "| Dataset | Incr Recovery | Offline Recovery | Incr Wall Time (s) | Offline Wall Time (s) | Incr Latency |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {dataset} | {inc_rec} | {off_rec} | {inc_time} | {off_time} | {inc_lat} |".format(
                dataset=row["dataset"],
                inc_rec=display(row["inc_recovery_rate_mean"], row["inc_recovery_rate_std"]),
                off_rec=display(row["offline_recovery_rate_mean"], row["offline_recovery_rate_std"]),
                inc_time=display(row["inc_wall_seconds_mean"], row["inc_wall_seconds_std"]),
                off_time=display(row["offline_wall_seconds_mean"], row["offline_wall_seconds_std"]),
                inc_lat=display(row["inc_latency_mean"], row["inc_latency_std"]),
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    base = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    datasets = [item.strip() for item in args.datasets.split(",") if item.strip()]
    seeds = [int(item) for item in args.seeds.split(",") if item.strip()]
    unknown_datasets = set(datasets) - set(DATASET_FILES)
    if unknown_datasets:
        raise ValueError(f"unknown datasets={unknown_datasets}")
    args.output.mkdir(parents=True, exist_ok=True)
    
    specs = []
    for dataset in datasets:
        for seed in seeds:
            run_dir = args.output / dataset / f"seed_{seed}"
            specs.append({
                "base_config": base,
                "dataset_path": str(args.dataset_root / DATASET_FILES[dataset]),
                "dataset": dataset,
                "holdout_count": int(args.holdouts),
                "holdout_strategy": args.holdout_strategy,
                "seed": seed,
                "output": str(run_dir),
                "force": args.force,
                "metadata": {
                    "dataset": dataset,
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
                item["dataset"], item["seed"]
            ))
            write_csv(args.output / "comparison.csv", rows)
            print(
                f"[{completed}/{len(specs)}] {row['dataset']} "
                f"seed={row['seed']}",
                flush=True,
            )
            
    summary = aggregate(rows)
    write_csv(args.output / "offline_baseline_summary.csv", summary)
    write_report(args.output / "report.md", summary, seeds)
    print(f"Results written to: {args.output}")


if __name__ == "__main__":
    main()
