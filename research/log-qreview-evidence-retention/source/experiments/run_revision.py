"""Reproducible static-manuscript experiments on main, protocol revision v2.

Run stages in order: pilot, dev, validation, sensitivity, diagnostics, timing.
All stages checkpoint each run; cached results require the same source hash.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict, replace
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import random
import statistics
import subprocess
import sys
import time
import csv
import zipfile

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.incremental.candidates import CandidateConfig
from src.incremental.evolution import EvolutionConfig, EvolutionScenario
from src.incremental.pipeline import IncrementalExperiment, PipelineConfig
from src.incremental.policy import rule_semantics
from src.incremental.replay import ReplayScenario, build_tape, tape_hash
from src.incremental.survival import cluster_rmst, discrete_survival, quantile
from src.incremental.triage import TriageConfig

DATASETS = ("university", "workforce", "edocument")
DEV = list(range(101, 106))
TEST = list(range(201, 211))


def serial(value):
    if isinstance(value, (set, frozenset)):
        return sorted(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, default=serial), encoding="utf-8")
    temporary.replace(path)


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def sha_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def optional_version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def provenance():
    files = sorted([*ROOT.glob("src/**/*.py"), *ROOT.glob("experiments/*.py"), *ROOT.glob("experiments/*.yaml")])
    hashes = {str(p.relative_to(ROOT)): sha_file(p) for p in files}
    return dict(
        protocol="static-main-revision-v2", commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        branch=subprocess.check_output(["git", "branch", "--show-current"], cwd=ROOT, text=True).strip(),
        source_sha256=hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest(), source_files=hashes,
        python=sys.version, executable=sys.executable, platform=platform.platform(), processor=platform.processor(),
        packages={p: optional_version(p) for p in ("numpy", "networkx", "PyYAML", "pandas")},
        python_hash_seed=os.environ.get("PYTHONHASHSEED"), dev_seeds=DEV, test_seeds=TEST,
        legacy_results="Pre-existing outputs retained unchanged; not pooled with this protocol.",
        external_baselines={"Xu-Stoller": "not_run", "Batra": "not_run"},
    )


def configuration(mode="ewm_ahp", method="baseline", risk=1.0, top_k=10, diagnostics=False):
    base = yaml.safe_load((ROOT / "experiments/incremental_ewm_ahp.yaml").read_text())
    triage = TriageConfig(**{**base["triage"], "weighting_mode": mode})
    candidate = CandidateConfig(**{**base["candidate"], "scoring_mode": mode,
                                  "drop_one_generalization": method == "generalize"})
    return PipelineConfig(
        triage=triage, candidate=candidate, review_top_k=top_k,
        semantic_subsumption=method != "no_compaction",
        budget_aware_review=method in {"budget", "risk", "union", "generalize", "selected"},
        union_subsumption=method in {"union", "generalize", "selected"},
        max_expansion_risk=risk, diagnostics=diagnostics,
    )


class Runner:
    def __init__(self, output, manifest):
        self.output, self.manifest = output, manifest
        self.sources = {}
        self.rows = []

    def source(self, dataset, seed, total, holdouts, strategy):
        key = dataset, seed, total, holdouts, strategy
        if key in self.sources:
            return self.sources[key]
        path = ROOT / "datasets/abac-datasets" / f"{dataset}.abac"
        config = EvolutionConfig(total_batches=math.ceil(total/120), requests_per_batch=120, seed=seed)
        source = EvolutionScenario.from_abac_file(path, config, holdout_count=holdouts,
                                                  holdout_strategy=strategy, holdout_seed=seed + 50_000)
        tape = build_tape(source, total)
        # Replay needs the catalogs and scheduled changes, not the full UxOxOP
        # materialization retained by the legacy generator.
        source.universe = []
        key_text = f"{dataset}_s{seed}_n{total}_h{holdouts}_{strategy}"
        tape_path = self.output / "tapes" / (key_text + ".json")
        write_json(tape_path, tape)
        meta = dict(dataset_sha256=sha_file(path), request_sha256=tape_hash(tape), tape_path=str(tape_path),
                    changes=[dict(rule_id=c.added_rule.rule_id, request_offset=c.batch_id*120,
                                  canonical_key=c.added_rule.canonical_key) for c in source.changes])
        self.sources[key] = source, tape, meta
        return source, tape, meta

    def run(self, stage, dataset, seed, method="baseline", mode="ewm_ahp", risk=1.0,
            maintenance="local", total=960, batch_size=120, top_k=10, holdouts=2,
            strategy="tail", diagnostics=False, repetition=0):
        spec = dict(stage=stage, dataset=dataset, seed=seed, method=method, mode=mode,
                    risk=risk, maintenance=maintenance, total=total, batch_size=batch_size,
                    top_k=top_k, holdouts=holdouts, strategy=strategy, diagnostics=diagnostics, repetition=repetition)
        identity = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:14]
        folder = self.output / "runs" / stage / f"{dataset}_{seed}_{method}_{identity}"
        checkpoint = folder / "summary.json"
        if checkpoint.exists():
            row = json.loads(checkpoint.read_text())
            if row["source_sha256"] == self.manifest["source_sha256"]:
                self.rows.append(row)
                return row
        try:
            source, tape, tape_meta = self.source(dataset, seed, total, holdouts, strategy)
        except ValueError as error:
            if "enough static rules" not in str(error):
                raise
            write_json(folder / "skipped.json", {**spec, "status": "skipped", "reason": str(error),
                                                  "source_sha256": self.manifest["source_sha256"]})
            print(f"{stage}: {dataset} N={holdouts} skipped: {error}", flush=True)
            return None
        scenario = ReplayScenario(source, tape, batch_size)
        config = replace(configuration(mode, method, risk, top_k, diagnostics), maintenance_mode=maintenance)
        start = time.perf_counter()
        experiment = IncrementalExperiment(scenario, config)
        init_seconds = time.perf_counter() - start
        result = experiment.run()
        wall = time.perf_counter() - start
        row = {**spec, **result.summary, **tape_meta, "source_sha256": self.manifest["source_sha256"],
               "init_seconds": init_seconds, "wall_seconds": wall, "folder": str(folder)}
        row["candidate_diagnostics_collected"] = diagnostics
        if not diagnostics:
            for metric in ("structural_candidate_count", "noise_candidate_count", "candidate_false_positive_rate",
                           "unique_structural_signatures", "candidate_duplicate_rate"):
                row[metric] = None
        if row["total_records"] != total:
            raise AssertionError("incorrect event count")
        if row["enumeration_truncated"]:
            raise RuntimeError("truncated enumeration: do not interpret as an exact comparison")
        if row["final_policy_precision"] != 1.0:
            raise AssertionError("oracle run over-grants permissions")
        if holdouts == 0 and row["total_approved"]:
            raise AssertionError("false update in no-change control")
        observations = []
        for i, (activation, semantics) in enumerate(experiment.recovery.targets):
            if activation >= scenario.config.total_batches:
                continue
            recovered = experiment.recovery.first_recovery_batch.get(i)
            observations.append(dict(seed=seed, target=i, activation=activation,
                duration=(recovered if recovered is not None else scenario.config.total_batches-1)-activation,
                followup=scenario.config.total_batches-1-activation, event=int(recovered is not None),
                target_size=len(semantics), observed_unique=len({(x['subject'],x['object'],x['action']) for x in tape} & semantics)))
        write_csv(folder / "batch_metrics.csv", [b.to_dict() for b in result.batches])
        write_csv(folder / "holdouts.csv", observations)
        if diagnostics:
            write_csv(folder / "holdout_trace.csv", result.holdout_trace)
            write_csv(folder / "candidate_metrics.csv", result.candidate_events)
        write_json(folder / "config.json", {**spec, "pipeline": asdict(config), "tape": tape_meta})
        write_json(folder / "final_policy.json", [asdict(r) for r in result.current_rules])
        write_json(folder / "weights.json", dict(triage=result.triage_weight_history, candidate=result.candidate_weight_history))
        write_json(checkpoint, row)
        self.rows.append(row)
        print(f"{stage}: {dataset} seed={seed} {method}/{mode}/{maintenance} risk={risk} recovery={row['heldout_recovery_rate']} WSC={row['final_policy_wsc']} reviews={row['total_reviewed']} wall={wall:.3f}s", flush=True)
        return row


def selection(output, source_hash):
    rows = [json.loads(p.read_text()) for p in (output / "runs/dev").glob("*/summary.json")]
    choices = {}
    for dataset in DATASETS:
        grouped = defaultdict(list)
        for r in rows:
            if r["dataset"] == dataset and r["source_sha256"] == source_hash:
                grouped[r["mode"], r["risk"]].append(r)
        eligible = {k:v for k,v in grouped.items() if sorted(r["seed"] for r in v) == DEV}
        if not eligible:
            raise ValueError(f"run complete dev stage first: {dataset}")
        # Prespecified lexicographic criterion; test outcomes never enter selection.
        best = min(eligible, key=lambda k: (
            -statistics.mean(r["heldout_recovery_rate"] for r in eligible[k]),
            statistics.mean(r["final_policy_wsc"] for r in eligible[k]),
            statistics.mean(r["total_reviewed"] for r in eligible[k]),
            k,
        ))
        choices[dataset] = dict(mode=best[0], risk=best[1], dev_seeds=DEV,
                               dev_recovery=statistics.mean(r["heldout_recovery_rate"] for r in eligible[best]))
    write_json(output / "selected_config.json", choices)
    return choices


def report(output, source_hash):
    rows = [json.loads(p.read_text()) for p in (output / "runs").glob("*/*/summary.json")]
    rows = [r for r in rows if r["source_sha256"] == source_hash]
    flat = [{k:v for k,v in r.items() if not isinstance(v, (dict,list))} for r in rows]
    write_csv(output / "runs.csv", flat)
    skipped=[json.loads(p.read_text()) for p in (output / "runs").glob("*/*/skipped.json")]
    write_csv(output / "skipped.csv",[r for r in skipped if r["source_sha256"]==source_hash])
    groups = defaultdict(list)
    keys = ("stage", "dataset", "method", "mode", "risk", "maintenance", "total", "batch_size", "top_k", "holdouts", "strategy")
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    aggregated, survival_rows, rmst_rows = [], [], []
    for key, group in sorted(groups.items()):
        record = dict(zip(keys, key))
        record["n_runs"] = len(group)
        for metric in ("heldout_recovery_rate", "review_precision", "review_precision_macro", "triage_precision",
                       "final_policy_wsc", "wsc_ratio", "wall_seconds", "processing_seconds", "total_reviewed",
                       "recovery_latency_batches", "censored_heldout_count"):
            values = [r[metric] for r in group if r[metric] is not None]
            record[metric+"_mean"] = statistics.mean(values) if values else None
            record[metric+"_sd"] = statistics.stdev(values) if len(values)>1 else None
            record[metric+"_median"] = statistics.median(values) if values else None
            if values and len(values)>1:
                rng = random.Random(314159)
                statistic = statistics.median if record["stage"] == "timing" else statistics.mean
                samples = [statistic(rng.choices(values, k=len(values))) for _ in range(1000)]
                record[metric+"_ci_low"] = quantile(samples,.025)
                record[metric+"_ci_high"] = quantile(samples,.975)
        aggregated.append(record)
        if record["stage"] in {"validation", "sensitivity"}:
            observations = []
            for r in group:
                with (Path(r["folder"]) / "holdouts.csv").open() as stream:
                    observations.extend({k:int(v) for k,v in o.items()} for o in csv.DictReader(stream))
            if observations:
                horizon = min(o["followup"] for o in observations)
                labels = dict(zip(keys, key))
                rmst_rows.append({**labels, **cluster_rmst(observations, horizon)})
                survival_rows.extend({**labels, **r} for r in discrete_survival(observations, max(o["followup"] for o in observations)))
    write_csv(output / "aggregate.csv", aggregated)
    write_csv(output / "survival.csv", survival_rows)
    write_csv(output / "rmst.csv", rmst_rows)
    paired = []
    for dataset in DATASETS:
        baseline = {r["seed"]:r for r in rows if r["stage"]=="validation" and r["dataset"]==dataset
                    and r["method"]=="baseline" and r["maintenance"]=="local"}
        selected = {r["seed"]:r for r in rows if r["stage"]=="validation" and r["dataset"]==dataset
                    and r["method"]=="selected" and r["maintenance"]=="local"}
        seeds=sorted(set(baseline)&set(selected))
        for metric in ("heldout_recovery_rate","final_policy_wsc","review_precision","total_reviewed"):
            differences=[selected[s][metric]-baseline[s][metric] for s in seeds]
            if differences:
                rng=random.Random(314159)
                bootstrap=[statistics.mean(rng.choices(differences,k=len(differences))) for _ in range(2000)]
                paired.append(dict(dataset=dataset,metric=metric,n=len(seeds),
                    delta_selected_minus_baseline=statistics.mean(differences),
                    ci_low=quantile(bootstrap,.025),ci_high=quantile(bootstrap,.975),
                    positive=sum(x>0 for x in differences),zero=sum(x==0 for x in differences),negative=sum(x<0 for x in differences)))
    write_csv(output / "paired_comparison.csv",paired)
    equivalence=[]
    for r in rows:
        if r["stage"] not in {"validation","pilot"} or r["maintenance"] != "local":
            continue
        other=next((s for s in rows if all(s[k]==r[k] for k in keys if k != "maintenance")
                    and s["seed"]==r["seed"] and s["maintenance"]=="global_recompute"),None)
        if other:
            fields=("request_sha256","heldout_recovery_rate","final_policy_wsc","total_reviewed","total_approved")
            equivalence.append(dict(stage=r["stage"],dataset=r["dataset"],seed=r["seed"],method=r["method"],
                                    **{k+"_equal":r[k]==other[k] for k in fields}))
    write_csv(output / "local_global_equivalence.csv",equivalence)
    lines = ["# Static ABAC experiment revision — 2026-10-14", "",
             f"Completed configurations (current source hash): {len(rows)}.",
             "All runs use saved method-independent tapes, fail-closed missing values, static hold-outs and a perfect review oracle.",
             "Legacy outputs are excluded. Latency is conditional on recovery; RMST uses each group's common follow-up horizon and seed-cluster bootstrap 95% intervals.",
             "Timing includes initialization and evaluation but excludes tape generation. Only the requested mining method runs when diagnostics=false. Diagnostic runs must not be used for speed claims.", "",
             "| Stage | Dataset | Method | Mode | Risk | Mining | n | Recovery mean | Review precision | WSC | Wall median s |", "|---|---|---|---|---:|---|---:|---:|---:|---:|---:|"]
    for r in aggregated:
        if r["stage"] in {"pilot", "validation", "timing"}:
            def fmt(k):
                v=r.get(k)
                return "NA" if v is None else f"{v:.3f}"
            lines.append(f"| {r['stage']} | {r['dataset']} | {r['method']} | {r['mode']} | {r['risk']} | {r['maintenance']} | {r['n_runs']} | {fmt('heldout_recovery_rate_mean')} | {fmt('review_precision_mean')} | {fmt('final_policy_wsc_mean')} | {fmt('wall_seconds_median')} |")
    lines += ["", "Full configuration-level data: runs.csv; all ablations: aggregate.csv; censoring: holdouts.csv in each run, survival.csv and rmst.csv.",
              "Uncertainty: percentile bootstrap by run/seed (paired for selected minus baseline); timing intervals bootstrap the median of repeated runs. Five timing repetitions are exploratory. No Bayesian signed-rank analysis has been performed.",
              "External published baselines and relational candidate discovery were not run. No claim of superiority follows from a pilot or unpaired legacy numbers."]
    (output / "REPORT.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["pilot","dev","validation","sensitivity","diagnostics","timing","report"], required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/revision_20261014")
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=DATASETS)
    args=parser.parse_args()
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise SystemExit("Set PYTHONHASHSEED=0 before launching the interpreter")
    args.output.mkdir(parents=True, exist_ok=True)
    manifest=provenance()
    write_json(args.output / "manifest.json", manifest)
    snapshot=args.output / "source_snapshots" / (manifest["source_sha256"]+".zip")
    if not snapshot.exists():
        snapshot.parent.mkdir(parents=True,exist_ok=True)
        with zipfile.ZipFile(snapshot,"w",zipfile.ZIP_DEFLATED) as archive:
            for filename in manifest["source_files"]:
                archive.write(ROOT / filename,filename)
            archive.writestr("manifest.json",json.dumps(manifest,indent=2))
    (args.output / "requirements.lock.txt").write_text(
        "\n".join(f"{name}=={version}" for name,version in manifest["packages"].items())+"\n")
    runner=Runner(args.output, manifest)
    if args.stage == "pilot":
        for dataset in args.datasets:
            for method in ("baseline", "budget", "risk", "union", "generalize", "no_compaction"):
                runner.run("pilot", dataset, 42, method=method, risk=.99 if method == "risk" else 1.0)
            runner.run("pilot", dataset, 42, maintenance="global_recompute")
            runner.run("pilot", dataset, 42, holdouts=0)
    elif args.stage == "dev":
        for dataset in args.datasets:
            for seed in DEV:
                for mode in ("ewm_ahp", "ewm", "ahp", "critic_ahp"):
                    for risk in (1.0, .99, .95):
                        runner.run("dev", dataset, seed, method="selected", mode=mode, risk=risk)
        selection(args.output, manifest["source_sha256"])
    elif args.stage in {"validation", "sensitivity", "diagnostics", "timing"}:
        chosen=selection(args.output, manifest["source_sha256"])
        for dataset in args.datasets:
            selected={k:chosen[dataset][k] for k in ("mode","risk")}
            if args.stage == "validation":
                for seed in TEST:
                    for maintenance in ("local", "global_recompute"):
                        runner.run("validation", dataset, seed, maintenance=maintenance)
                        runner.run("validation", dataset, seed, method="selected", maintenance=maintenance, **selected)
                    for method in ("budget", "union", "no_compaction"):
                        runner.run("validation", dataset, seed, method=method)
            elif args.stage == "sensitivity":
                for seed in TEST[:5]:
                    common=dict(stage="sensitivity",dataset=dataset,seed=seed,method="selected", **selected)
                    for size in (60,120,180,240):
                        runner.run(**common,batch_size=size)
                    for k in (20,40):
                        runner.run(**common,top_k=k)
                    for total in (480,1920,3840):
                        runner.run(**common,total=total)
                    for strategy in ("tail","diverse","random"):
                        for holdouts in (1,2,4):
                            runner.run(**common,strategy=strategy,holdouts=holdouts)
                        runner.run(**{**common,"method":"generalize"},strategy=strategy)
            elif args.stage == "diagnostics":
                for seed in (42,201):
                    for method in ("baseline","selected","generalize"):
                        runner.run("diagnostics",dataset,seed,method=method,diagnostics=True,
                                   **(selected if method != "baseline" else {}))
                    runner.run("diagnostics",dataset,seed,holdouts=0,diagnostics=True)
            elif args.stage == "timing":
                # Warm up each method, then alternate order to reduce drift bias.
                for maintenance in ("local","global_recompute"):
                    runner.run("warmup",dataset,201,method="selected",maintenance=maintenance,**selected)
                for repetition in range(5):
                    order=("local","global_recompute") if repetition%2==0 else ("global_recompute","local")
                    for maintenance in order:
                        runner.run("timing",dataset,201,method="selected",maintenance=maintenance,repetition=repetition,**selected)
    report(args.output,manifest["source_sha256"])


if __name__ == "__main__":
    main()
