"""Portable, checkpointed recovery/WSC/time study; truth is evaluation-only.

The published revision runner is retained unchanged. This runner freezes the
published comparators, saves full raw artifacts, and uses a new seed split.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from datetime import datetime,timezone
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import statistics
import sys
import time
import zipfile

from run_revision import ROOT, Runner, configuration, provenance, serial, write_csv, write_json, sha_file
from src.incremental.diagnostics import policy_cost
from src.incremental.pipeline import IncrementalExperiment
from src.incremental.replay import ReplayScenario
from src.incremental.exposure import exposure_tape, WindowReplayScenario

BASE = "b42e4c50ec195049a825766e70387f91caa9da78"
DATASETS = ("university", "workforce", "edocument")
SELECTED = {"university": dict(mode="ahp", risk=0.95),
            "workforce": dict(mode="ahp", risk=1.0), "edocument": dict(mode="ahp", risk=1.0)}
DEV = list(range(301, 306))
CONFIRM = list(range(401, 411))


def stable_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=serial).encode()).hexdigest()


def manifest(output):
    m = provenance()
    m.update(protocol="recovery-mechanisms-v1", published_base=BASE,
             dev_seeds=DEV, confirmation_seeds=CONFIRM,
             historical_seeds="42 and 201–210 are replication/exploration only",
             comparators=SELECTED, python_hash_seed=os.environ.get("PYTHONHASHSEED"))
    for p in ROOT.glob("tests/*.py"):
        m["source_files"][p.relative_to(ROOT).as_posix()] = sha_file(p)
    protocol=ROOT/"docs/RECOVERY_STUDY_2026-10-18.md"
    if protocol.exists():
        m["source_files"][protocol.relative_to(ROOT).as_posix()] = sha_file(protocol)
    m["source_sha256"] = stable_hash(m["source_files"])
    snapshot = output / "source_snapshots" / (m["source_sha256"] + ".zip")
    if not snapshot.exists():
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(snapshot, "w", zipfile.ZIP_DEFLATED) as z:
            for name in sorted(m["source_files"]):
                z.write(ROOT / name, name)
    write_json(output / "manifests" / (m["source_sha256"] + ".json"), m)
    write_json(output / "manifest.json", m)
    return m


def study_config(dataset, method, diagnostics):
    repair = method
    if method in {"seed_prune", "seed_partition", "seed_combined", "seed_partition_all"}:
        method = "efficient_simplified_generalize_compact"
    efficient=method.startswith("efficient_")
    if efficient:
        method=method.removeprefix("efficient_")
    if method not in {"baseline","union","selected","generalize","no_triage","onesided",
                      "no_risk","all_review","compact","generalize_compact",
                      "simplified_generalize","simplified_generalize_compact",
                      "reversed_sources","reversed_predicates"}:
        raise ValueError(f"unknown study method: {method}")
    args = SELECTED[dataset] if method not in {"baseline", "union"} else {}
    c = configuration(method=("generalize" if method in {"generalize", "generalize_compact",
                                                         "simplified_generalize","simplified_generalize_compact",
                                                         "reversed_sources","reversed_predicates"} else
                              "baseline" if method == "baseline" else
                              "union" if method == "union" else "selected"),
                      diagnostics=diagnostics, **args)
    if method == "no_triage":
        c = replace(c, triage=replace(c.triage, mode="no_triage"))
    if method == "onesided":
        c = replace(c, candidate=replace(c.candidate, require_both_sides=False))
    if method == "no_risk":
        c = replace(c, max_expansion_risk=1.0)
    if method == "all_review":
        c = replace(c, review_top_k=100000)
    if method in {"compact", "generalize_compact", "simplified_generalize_compact"}:
        c = replace(c, extended_compaction=True)
    if method in {"simplified_generalize","simplified_generalize_compact"}:
        c = replace(c,candidate=replace(c.candidate,simplify_before_generalization=True))
    if efficient:
        c = replace(c,efficient_review=True)
    if method in {"reversed_sources","reversed_predicates"}:
        c = replace(c,candidate=replace(c.candidate,generalization_order=(
            "reverse_sources" if method=="reversed_sources" else "reverse_predicates")))
    if repair in {"seed_prune", "seed_combined"}:
        c = replace(c, demand_graph_mode="uncovered")
    if repair in {"seed_partition", "seed_combined", "seed_partition_all"}:
        c = replace(c, candidate=replace(c.candidate,
            partition_seed_mode="all" if repair == "seed_partition_all" else "rejected"))
    return c


class Study:
    def __init__(self, output, m):
        self.output, self.m = output, m
        self.base = Runner(output, m)

    def run(self, stage, dataset, seed, method, strategy="tail", diagnostics=False,
             maintenance="local", repetition=0, total=960, holdouts=2, timeout=180, exposure=None):
        c = replace(study_config(dataset, method, diagnostics), maintenance_mode=maintenance)
        spec = dict(stage=stage, dataset=dataset, seed=seed, method=method, strategy=strategy,
                    diagnostics=diagnostics, maintenance=maintenance, repetition=repetition,
                    total=total, holdouts=holdouts, batch_size=120)
        spec["exposure"] = exposure
        identity = stable_hash(spec)[:16]
        folder = self.output / "runs" / stage / self.m["source_sha256"][:12] / identity
        checkpoint = folder / "summary.json"
        if checkpoint.exists():
            row = json.loads(checkpoint.read_text())
            tape = self.output / row["tape_path"]
            if (row["source_sha256"] == self.m["source_sha256"] and
                row["pipeline_sha256"] == stable_hash(asdict(c)) and tape.exists() and
                all((folder/name).exists() and sha_file(folder/name)==digest
                    for name,digest in row.get("artifact_hashes", {}).items()) and row.get("artifact_hashes") and
                row["dataset_sha256"] == sha_file(ROOT / "datasets/abac-datasets" / f"{dataset}.abac")):
                from src.incremental.replay import tape_hash
                if tape_hash(json.loads(tape.read_text())) == row["request_sha256"]:
                    return row
        def expired(*_):
            raise TimeoutError(f"configuration exceeded {timeout} seconds")
        old = signal.signal(signal.SIGALRM, expired)
        signal.alarm(timeout)
        try:
            if len(self.base.sources) > 3:
                self.base.sources.clear()
            source, tape, meta = self.base.source(dataset, seed, total, holdouts, strategy)
            if exposure is not None:
                from src.incremental.replay import tape_hash
                tape = exposure_tape(source,tape,exposure)
                tape_path = self.output/"tapes"/f"{dataset}_s{seed}_{strategy}_exposure{exposure}.json"
                write_json(tape_path,tape)
                meta = dict(meta,tape_path=str(tape_path),request_sha256=tape_hash(tape))
            meta = dict(meta, tape_path=Path(meta["tape_path"]).relative_to(self.output).as_posix())
            scenario = WindowReplayScenario(source,tape) if exposure is not None else ReplayScenario(source,tape,120)
            measurement_started_utc=datetime.now(timezone.utc).isoformat()
            started = time.perf_counter()
            experiment = IncrementalExperiment(scenario, c)
            init_seconds = time.perf_counter() - started
            result = experiment.run()
            wall = time.perf_counter() - started
            if result.summary["enumeration_truncated"]:
                raise RuntimeError("incomplete enumeration")
            assert result.summary["final_policy_precision"] == 1.0
            assert result.summary["total_records"] == len(tape)
            assert all(b.reviewed <= c.review_top_k and b.approved <= b.reviewed for b in result.batches)
            # Audit against every batch's event-time ground truth, not only the final policy.
            assert all(b.policy_precision == 1.0 for b in result.batches)
            row = dict(spec, **result.summary, **meta, status="completed",
                       source_sha256=self.m["source_sha256"], pipeline_sha256=stable_hash(asdict(c)),
                       init_seconds=init_seconds, wall_seconds=wall,
                       measurement_started_utc=measurement_started_utc,
                       folder=folder.relative_to(self.output).as_posix())
            row.update(reference_total=total,total=len(tape),clock="logical_windows" if exposure is not None else "count_batches")
            targets = []
            final_sem = experiment._policy_semantics(result.current_rules)
            for target in experiment.holdout_targets:
                i, activation, delta = target["target_id"], target["injection_batch"], target["semantics"]
                offset = activation * 120
                observations = [x for x in tape if x.get("logical_batch",x["index"]//120) >= activation and x["truth_permit"]
                                and (x["subject"], x["object"], x["action"]) in delta]
                unique = {(x["subject"], x["object"], x["action"]) for x in observations}
                covered = delta & final_sem
                full = experiment.recovery.first_recovery_batch.get(i)
                targets.append(dict(target_id=i, rule_id=target["rule"].rule_id, activation=activation,
                    delta_size=len(delta), full_rule_size=len(experiment._rule_semantics(target["rule"])),
                    partial_recovery=len(covered)/len(delta), residual_permissions=len(delta-covered),
                    observed_unique=len(unique), valid_events=len(observations), log_coverage=len(unique)/len(delta),
                    event=int(full is not None), duration=(full if full is not None else scenario.config.total_batches-1)-activation,
                    followup=scenario.config.total_batches-1-activation,
                    **{f"latency_{int(t*100)}": experiment.recovery.first_coverage_batch.get((i, t), None)-activation
                       if (i, t) in experiment.recovery.first_coverage_batch else None for t in (0.5, 0.9, 1.0)}))
            write_csv(folder / "targets.csv", targets)
            row["observable_targets"] = len(targets)
            if not targets:
                assert row["total_approved"]==0,"no-change control mutated policy"
            write_csv(folder / "batch_metrics.csv", [b.to_dict() for b in result.batches])
            write_csv(folder / "wsc_breakdown.csv", policy_cost(result.current_rules))
            write_csv(folder / "compaction_history.csv", result.compaction_history)
            if diagnostics:
                write_csv(folder / "holdout_trace.csv", result.holdout_trace)
                write_csv(folder / "candidate_metrics.csv", result.candidate_events)
                write_json(folder / "candidate_generation.json", result.candidate_generation)
            write_json(folder / "batch_policies.json", [[asdict(r) for r in policy] for policy in result.policy_snapshots])
            write_json(folder / "config.json", asdict(c))
            if c.completion_trace:
                import gzip
                payload = json.dumps(experiment.completion_frames, default=serial, sort_keys=True).encode()
                with gzip.GzipFile(filename=str(folder / 'operational_trace.json.gz'),mode='wb',mtime=0) as stream:
                    stream.write(payload)
            write_json(folder / "final_policy.json", [asdict(r) for r in result.current_rules])
            row["artifact_hashes"] = {p.name: sha_file(p) for p in folder.iterdir()
                                      if p.is_file() and p.name not in {"summary.json", "failure.json"}}
            write_json(folder / "summary.json", row)
            (folder/"failure.json").unlink(missing_ok=True)
            partial=f"{row['target_coverage_macro']:.3f}" if row['target_coverage_macro'] is not None else "NA"
            print(f"{stage} {dataset} s{seed} {strategy} {method}: recovery={row['heldout_recovery_rate']} "
                  f"partial={partial} WSC={row['final_policy_wsc']} {wall:.2f}s", flush=True)
            return row
        except (TimeoutError, ValueError, RuntimeError) as error:
            status = "timeout" if isinstance(error, TimeoutError) else "error"
            row = dict(spec, status=status, reason=str(error), source_sha256=self.m["source_sha256"])
            write_json(folder / "failure.json", row)
            print(row, flush=True)
            return row
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old)


def report(output):
    rows = []
    for p in (output / "runs").glob("*/*/*/summary.json"):
        rows.append(json.loads(p.read_text()))
    write_csv(output / "run_inventory.csv", [{k:v for k,v in r.items() if not isinstance(v, (dict,list))} for r in rows])
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=["replication", "diagnostics", "interventions", "exposure", "dev", "verification", "confirmation", "report"], required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=DATASETS)
    p.add_argument("--seeds", nargs="+", type=int)
    p.add_argument("--methods", nargs="+")
    p.add_argument("--strategies", nargs="+", default=["tail", "diverse", "random"])
    p.add_argument("--coverage-levels", nargs="+",type=float,default=[0.1,0.25,0.5,1.0])
    args = p.parse_args()
    if os.environ.get("PYTHONHASHSEED")!="0":
        p.error("launch with PYTHONHASHSEED=0 to preserve the request-tape protocol")
    args.output = args.output.resolve()
    m = manifest(args.output)
    study = Study(args.output, m)
    if args.stage=="confirmation":
        frozen=json.loads((args.output/"frozen_protocol.json").read_text())
        if frozen["source_sha256"]!=m["source_sha256"]:
            p.error("source changed after freeze; do not silently reuse the confirmation cohort")
        if args.seeds or args.methods or args.datasets!=list(DATASETS) or args.strategies!=["tail","diverse","random"]:
            p.error("confirmation must execute the complete frozen matrix")
    if args.stage == "report":
        report(args.output)
        return
    methods = args.methods or (["baseline", "selected", "union"] if args.stage == "replication" else
                               ["selected", "generalize"] if args.stage == "diagnostics" else
                               ["selected", "generalize"] if args.stage == "exposure" else
                               ["selected", "generalize", "simplified_generalize", "simplified_generalize_compact"] if args.stage == "dev" else
                               ["efficient_simplified_generalize","efficient_simplified_generalize_compact"] if args.stage=="verification" else
                               frozen["methods"] if args.stage=="confirmation" else
                               ["selected", "no_triage", "onesided", "all_review", "no_risk"])
    plan = [dict(dataset=dataset, strategy=strategy, seed=seed, method=method)
            for dataset in args.datasets
            for strategy in (["tail"] if args.stage == "replication" else args.strategies)
            for seed in (args.seeds or ([42,201] if args.stage == "replication" else CONFIRM if args.stage=="confirmation" else DEV))
            for method in methods]
    if args.stage=="exposure":
        plan=[dict(spec,exposure=level) for spec in plan for level in args.coverage_levels]
    plan_hash = stable_hash(plan)
    write_json(args.output / "plans" / f"{args.stage}_{m['source_sha256'][:12]}_{plan_hash[:12]}.json",
               dict(stage=args.stage, source_sha256=m["source_sha256"], configurations=plan,
                    configured_before_execution=True))
    for spec in plan:
        if args.stage=="confirmation":
            actual=stable_hash(asdict(study_config(spec["dataset"],spec["method"],False)))
            if actual!=frozen["pipelines"][spec["dataset"]][spec["method"]]:
                raise RuntimeError("pipeline differs from preregistered confirmation configuration")
        study.run(args.stage, **spec, diagnostics=args.stage not in {"replication","dev","verification","confirmation"})
    report(args.output)


if __name__ == "__main__":
    main()
