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
from src.incremental.relational import RelationalConfig
from src.incremental.triage import TriageConfig
from src.incremental.json_improvements import PROFILES


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-mode", choices=["log", "json-integrate", "json-mine"], default=None,
                        help="Explicit mode; omission preserves the existing command behaviour")
    parser.add_argument("--repairs-json", type=Path, default=None,
                        help="Source-bound semantic audit manifest for json-mine")
    parser.add_argument("--catalogue-json", type=Path, default=None,
                        help="Frozen entities and contexts for json-mine")
    parser.add_argument("--max-verification-queries", type=int, default=2_000_000)
    parser.add_argument("--mining-profile", choices=PROFILES, default="baseline",
                        help="Opt-in evidence qualification and short hypotheses for json-mine")
    parser.add_argument("--input-json", type=Path, default=None,
                        help="Integrate extracted policy rows instead of synthesizing access logs")
    parser.add_argument("--initial-policy-json", type=Path, default=None,
                        help="P0 as an array in the same extracted-rule format")
    parser.add_argument("--policy-state", type=Path, default=None,
                        help="Resume JSON rule integration from a previous state.json")
    parser.add_argument("--rule-batch-size", type=int, default=None,
                        help="Number of extracted rows per update, default 10")
    parser.add_argument("--replace-rule-ids", action="store_true",
                        help="Explicitly allow revisions of an existing extracted source id")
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
    if args.input_mode == "json-mine":
        from src.incremental.extracted_json import ExtractionInputError
        from src.incremental.json_mining import run_json_mining
        if not all((args.input_json, args.repairs_json, args.catalogue_json)):
            raise SystemExit("json-mine requires --input-json, --repairs-json and --catalogue-json")
        if any((args.initial_policy_json, args.policy_state, args.rule_batch_size is not None,
                args.replace_rule_ids, args.dataset, args.holdouts is not None,
                args.triage_mode, args.semantic_subsumption is not None,
                args.config != str(ROOT / "experiments" / "incremental_mvp.yaml"))):
            raise SystemExit("json-mine uses its audited split and fixed comparison protocol; incompatible options supplied")
        output = Path(args.output) if args.output else ROOT / "outputs" / "incremental" / "json_mining"
        try:
            result = run_json_mining(args.input_json, args.repairs_json, args.catalogue_json, output,
                                    seed=args.seed if args.seed is not None else 42,
                                    batches=args.batches if args.batches is not None else 8,
                                    requests=args.requests if args.requests is not None else 120,
                                    max_queries=args.max_verification_queries,profile=args.mining_profile)
        except (ExtractionInputError, OSError) as exc:
            raise SystemExit(str(exc)) from exc
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    if args.repairs_json or args.catalogue_json:
        raise SystemExit("audit/catalogue options require --input-mode json-mine")
    if args.max_verification_queries != 2_000_000:
        raise SystemExit("verification limit requires --input-mode json-mine")
    if args.mining_profile != "baseline":
        raise SystemExit("mining profiles require --input-mode json-mine")
    if args.input_mode == "log" and args.input_json:
        raise SystemExit("--input-mode log cannot use --input-json")
    if args.input_mode == "json-integrate" and not args.input_json:
        raise SystemExit("json-integrate requires --input-json")
    if args.input_json is not None:
        from src.incremental.extracted_json import ExtractionInputError, integrate_extracted_file

        log_options = [name for name in (
            "triage_mode", "seed", "dataset", "batches", "requests", "holdouts",
            "semantic_subsumption",
        ) if getattr(args, name) is not None]
        if log_options:
            raise SystemExit("JSON rules cannot use log-benchmark options: " + ", ".join(log_options))
        output = Path(args.output) if args.output else ROOT / "outputs" / "incremental" / "extracted_json"
        try:
            summary = integrate_extracted_file(
                args.input_json, output,
                batch_size=args.rule_batch_size if args.rule_batch_size is not None else 10,
                policy_path=args.initial_policy_json, state_path=args.policy_state,
                replace_existing=args.replace_rule_ids,
            )
        except (ExtractionInputError, OSError) as exc:
            raise SystemExit(str(exc)) from exc
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        print(f"Results written to: {output}")
        return
    if (args.initial_policy_json is not None or args.policy_state is not None
            or args.rule_batch_size is not None or args.replace_rule_ids):
        raise SystemExit("JSON policy options require --input-json")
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
        relational=RelationalConfig(**dict(config.get("relational", {"enabled": False}))),
        biclique_min_support=int(config.get("biclique_min_support", 2)),
        review_top_k=int(config.get("review_top_k", 10)),
        review_order=str(config.get("review_order", "score")),
        reuse_within_batch=bool(config.get("reuse_within_batch", False)),
        semantic_union_compaction=bool(config.get("semantic_union_compaction", False)),
        counterexample_feedback=bool(config.get("counterexample_feedback", False)),
        feedback_ttl_batches=int(config.get("feedback_ttl_batches", 2)),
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
        allow_constrained_holdout=pipeline.relational.enabled,
        holdout_scope=config.get("holdout_scope"),
        require_nonredundant_holdouts=bool(config.get("require_nonredundant_holdouts", False)),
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
