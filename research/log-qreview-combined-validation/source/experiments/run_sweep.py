"""Run reproducible triage and threshold ablations for the incremental MVP."""

from __future__ import annotations

import argparse
import csv
from itertools import product
from pathlib import Path
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.incremental.evolution import EvolutionConfig, EvolutionScenario
from src.incremental.pipeline import IncrementalExperiment, PipelineConfig
from src.incremental.triage import TriageConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "experiments" / "incremental_mvp.yaml"))
    parser.add_argument("--output", default=str(ROOT / "outputs" / "incremental" / "sweep_results.csv"))
    parser.add_argument("--seeds", default="7,42,99")
    parser.add_argument("--modes", default="proposed,no_triage,support_only")
    parser.add_argument("--supports", default="3,4")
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
    supports = [int(value) for value in args.supports.split(",")]
    rows: list[dict] = []

    for seed, mode, min_support in product(seeds, modes, supports):
        evolution_raw = dict(base.get("evolution", {}))
        evolution_raw["seed"] = seed
        triage_raw = dict(base.get("triage", {}))
        triage_raw["mode"] = mode
        triage_raw["min_support"] = min_support
        scenario = EvolutionScenario.from_abac_file(
            dataset,
            EvolutionConfig(**evolution_raw),
            holdout_count=int(base.get("holdout_count", 2)),
        )
        result = IncrementalExperiment(
            scenario,
            PipelineConfig(
                triage=TriageConfig(**triage_raw),
                biclique_min_support=int(base.get("biclique_min_support", 2)),
                review_top_k=int(base.get("review_top_k", 10)),
            ),
        ).run()
        rows.append({
            "seed": seed,
            "mode": mode,
            "min_support": min_support,
            **result.summary,
        })
        print(f"finished seed={seed} mode={mode} min_support={min_support}")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Sweep written to: {output}")


if __name__ == "__main__":
    main()
