"""Compare EWM, AHP, EWM+AHP and CRITIC+AHP on identical scenarios."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, pstdev
import sys
from time import perf_counter
import tracemalloc

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.incremental.candidates import CandidateConfig
from src.incremental.evolution import EvolutionConfig, EvolutionScenario
from src.incremental.pipeline import IncrementalExperiment, PipelineConfig
from src.incremental.triage import TriageConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "experiments" / "incremental_mvp.yaml"))
    parser.add_argument("--output", default=str(ROOT / "outputs" / "incremental" / "weighting_comparison"))
    parser.add_argument("--seeds", default="7,42,99")
    parser.add_argument("--modes", default="ewm,ahp,ewm_ahp,critic_ahp")
    parser.add_argument("--lambda", type=float, default=0.5, dest="entropy_lambda")
    parser.add_argument("--warmup-batches", type=int, default=3)
    parser.add_argument("--entropy-threshold", type=float, default=0.5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.config, encoding="utf-8") as stream:
        base = yaml.safe_load(stream)
    dataset = Path(base["dataset"])
    if not dataset.is_absolute():
        dataset = (ROOT / dataset).resolve()

    seeds = [int(value) for value in args.seeds.split(",")]
    modes = [value.strip() for value in args.modes.split(",")]
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    weight_logs: dict[str, list[dict]] = {}
    candidate_weight_logs: dict[str, list[dict]] = {}

    for seed in seeds:
        for mode in modes:
            evolution_raw = dict(base.get("evolution", {}))
            evolution_raw["seed"] = seed
            triage_raw = dict(base.get("triage", {}))
            triage_raw.update({
                "weighting_mode": mode,
                "entropy_lambda": args.entropy_lambda,
                "weight_lambda": args.entropy_lambda,
                "warmup_batches": args.warmup_batches,
                "entropy_score_threshold": args.entropy_threshold,
            })
            candidate_raw = dict(base.get("candidate", {}))
            candidate_raw.update({
                "scoring_mode": mode,
                "entropy_lambda": args.entropy_lambda,
                "weight_lambda": args.entropy_lambda,
            })
            scenario = EvolutionScenario.from_abac_file(
                dataset,
                EvolutionConfig(**evolution_raw),
                holdout_count=int(base.get("holdout_count", 2)),
            )
            experiment = IncrementalExperiment(
                scenario,
                PipelineConfig(
                    triage=TriageConfig(**triage_raw),
                    candidate=CandidateConfig(**candidate_raw),
                    biclique_min_support=int(base.get("biclique_min_support", 2)),
                    review_top_k=int(base.get("review_top_k", 10)),
                ),
            )
            tracemalloc.start()
            started = perf_counter()
            result = experiment.run()
            wall_seconds = perf_counter() - started
            _, outer_peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            accepted = [
                event for event in result.candidate_events
                if event["review_decision"] == "approved"
            ]
            summary = result.summary
            peak_bytes = max(
                outer_peak_bytes,
                int(summary["local_peak_bytes"]),
                int(summary["global_peak_bytes"]),
            )
            row = {
                "seed": seed,
                "weighting_mode": mode,
                "wall_seconds": wall_seconds,
                "process_peak_bytes": peak_bytes,
                "accepted_mean_wsc": mean([event["wsc"] for event in accepted]) if accepted else 0.0,
                **summary,
            }
            rows.append(row)
            weight_logs[f"seed_{seed}_{mode}"] = result.triage_weight_history
            candidate_weight_logs[f"seed_{seed}_{mode}"] = [
                {
                    "batch_id": event["batch_id"],
                    **{
                        key: value for key, value in event.items()
                        if key.startswith("weight_")
                    },
                }
                for event in result.candidate_events
                if event["rank"] == 1
            ]
            print(f"finished seed={seed} mode={mode} f1={row['final_policy_f1']:.4f}")

    with open(output / "runs.csv", "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    metric_names = [
        "final_policy_precision", "final_policy_recall", "final_policy_f1",
        "final_policy_rules", "final_policy_wsc", "triage_precision",
        "review_precision", "total_promoted", "total_approved",
        "accepted_mean_wsc", "wall_seconds", "process_peak_bytes",
    ]
    summaries: list[dict] = []
    for mode in modes:
        selected = [row for row in rows if row["weighting_mode"] == mode]
        summary: dict = {"weighting_mode": mode, "runs": len(selected)}
        for metric in metric_names:
            values = [float(row[metric]) for row in selected]
            summary[f"{metric}_mean"] = mean(values)
            summary[f"{metric}_std"] = pstdev(values)
        summaries.append(summary)
    with open(output / "summary.csv", "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    with open(output / "triage_weights.json", "w", encoding="utf-8") as stream:
        json.dump(weight_logs, stream, indent=2)
    with open(output / "candidate_weights.json", "w", encoding="utf-8") as stream:
        json.dump(candidate_weight_logs, stream, indent=2)
    with open(output / "comparison_config.json", "w", encoding="utf-8") as stream:
        json.dump(vars(args), stream, indent=2)
    print(f"Comparison written to: {output}")


if __name__ == "__main__":
    main()
