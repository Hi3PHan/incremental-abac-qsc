"""Post-run evaluation of the P0-gap evidence lane; never used by discovery.

Operational decisions, baseline-gap admissions, structural evidence and current
outstanding demand have different meanings. Reference labels are joined here
only after generation/review, and no P0 denial is called confirmed demand.
"""
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
import csv
import gzip
import hashlib
import json
import statistics
import time

import numpy as np

from completion_analysis import aggregate, audit_operational, evaluation_catalog, rule
from run_revision import serial, sha_file, write_csv, write_json
from src.incremental.policy import SemanticCache
from src.incremental.survival import restricted_mean


PROFILES = ["M0", "E"]
DOMAINS = ["university", "workforce", "edocument"]
STRATEGIES = ["tail", "diverse", "random"]
METRICS = ["heldout_recovery_rate", "target_coverage_micro", "review_precision", "rmst_h3", "final_policy_wsc"]


def gz(path):
    with Path(path).open("rb") as raw, gzip.GzipFile(fileobj=raw) as stream:
        return json.loads(stream.read())


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), default=serial).encode()).hexdigest()


def write_gz(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with gzip.GzipFile(filename=str(temporary), mode="wb", mtime=0) as stream:
        stream.write(json.dumps(value, sort_keys=True, default=serial).encode())
    temporary.replace(path)


def reference(experiment):
    return dict(users=experiment.scenario.users, objects=experiment.scenario.objects,
                initial_policy=[asdict(r) for r in experiment.scenario.initial_policy()],
                ground_truth=[[asdict(r) for r in experiment.scenario.ground_truth_rules(batch)]
                              for batch in range(experiment.scenario.config.total_batches)],
                targets=[dict(target_id=t["target_id"], activation=t["injection_batch"], delta=sorted(t["semantics"]))
                         for t in experiment.holdout_targets])


def normalize_row(output, row):
    output = Path(output)
    audit = audit_operational(output, row)
    assert all(audit[key] for key in ["semantics_preserved", "all_batches_safe", "review_budget_respected", "protected_P0"])
    targets = read_csv(output / row["folder"] / "targets.csv")
    assert all(int(t["followup"]) >= 3 for t in targets)
    normalized = dict(row, profile=row["method"], _output=str(output), correctness_passed=True,
                      review_precision=row["total_approved"] / row["total_reviewed"] if row["total_reviewed"] else None,
                      rmst_h3=restricted_mean([dict(duration=int(t["duration"]), event=int(t["event"])) for t in targets], 3)
                      if targets else None)
    if row["method"] == "E":
        normalized["triage_precision"] = None
        normalized["triage_precision_scope"] = "Not defined over the structural P0-gap lane; see evidence metrics"
    return normalized


def comparisons(output, rows, seeds, stage):
    paired, regressions = [], []
    lookup = {(r["dataset"], r["seed"], r["strategy"], r["profile"]): r for r in rows}
    for dataset in DOMAINS:
        for metric in METRICS:
            variants = {r["seed"]: r[metric] for r in seeds if r["dataset"] == dataset and r["profile"] == "E"}
            controls = {r["seed"]: r[metric] for r in seeds if r["dataset"] == dataset and r["profile"] == "M0"}
            shared = [seed for seed in sorted(variants) if variants[seed] is not None and controls[seed] is not None]
            deltas = np.array([variants[seed] - controls[seed] for seed in shared])
            if not len(deltas):
                continue
            rng = np.random.default_rng(42)
            draws = deltas[rng.integers(0, len(deltas), size=(10000, len(deltas)))].mean(axis=1)
            paired.append(dict(dataset=dataset, profile="E", against="M0", metric=metric,
                               delta=float(deltas.mean()), ci_low=float(np.quantile(draws, .025)),
                               ci_high=float(np.quantile(draws, .975)), seeds=len(deltas),
                               positive=sum(float(d) > 1e-12 for d in deltas),
                               negative=sum(float(d) < -1e-12 for d in deltas),
                               ties=sum(abs(float(d)) <= 1e-12 for d in deltas),
                               inference="Exploratory paired seed percentile bootstrap;10000 draws;RNG42;not simultaneous or confirmation"))
            for seed in shared:
                for strategy in STRATEGIES:
                    av, bv = lookup[dataset, seed, strategy, "E"][metric], lookup[dataset, seed, strategy, "M0"][metric]
                    if av is None or bv is None:
                        continue
                    delta = av - bv
                    regressions.append(dict(dataset=dataset, seed=seed, strategy=strategy, profile="E", against="M0",
                                            metric=metric, delta=delta,
                                            adverse=delta > 1e-12 if metric in {"rmst_h3", "final_policy_wsc"} else delta < -1e-12))
    write_csv(output / f"{stage}_paired_confidence_intervals.csv", paired)
    write_csv(output / f"{stage}_all_regressions.csv", regressions)


def decision(output, rows, summary, seeds, stage):
    by = {(r["dataset"], r["profile"]): r for r in summary}
    gain = by["edocument", "E"]["target_coverage_micro"] - by["edocument", "M0"]["target_coverage_micro"]
    pairs = {(r["seed"], r["profile"]): r for r in seeds if r["dataset"] == "edocument"}
    seed_ids = sorted({seed for seed, _ in pairs})
    positive = sum(pairs[seed, "E"]["target_coverage_micro"] > pairs[seed, "M0"]["target_coverage_micro"] + 1e-12
                   for seed in seed_ids)
    correctness = len(rows) == 108 and all(r["correctness_passed"] and r["status"] == "completed" for r in rows)
    tradeoffs = {}
    for dataset in DOMAINS:
        tradeoffs[dataset] = {metric: by[dataset, "E"][metric] - by[dataset, "M0"][metric]
                             if by[dataset, "E"][metric] is not None and by[dataset, "M0"][metric] is not None else None
                             for metric in METRICS}
    proceed = stage == "dev" and correctness and gain > 1e-12 and positive >= 2
    eligible = stage == "pilot" and correctness and gain >= .01 - 1e-12 and positive >= 4
    result = dict(stage=stage, status=stage + "_complete", profile="E", correctness_passed=correctness,
                  edocument_permission_gain_pp=100 * gain, positive_edocument_seeds=positive,
                  proceed=proceed, eligible=eligible, selected_for_timing="E" if eligible else None,
                  tradeoffs=tradeoffs, quality_nonregression_guards_applied=False,
                  defaults_changed=False, workflow_changed=False, validation_run=False, confirmation_run=False)
    write_json(output / f"{stage}_decision.json", result)
    return result


def _stream(output, row):
    started = time.perf_counter()
    folder = output / row["folder"]
    frames = gz(folder / "operational_trace.json.gz")
    ref = gz(folder / "evaluation_reference.json.gz")
    users, objects = evaluation_catalog(ref)
    cache = SemanticCache()
    semantics = lambda rules: cache.policy([rule(r) for r in rules], users, objects)
    policies = json.loads((folder / "batch_policies.json").read_text())
    initial = set(semantics(ref["initial_policy"]))
    final = set(semantics(policies[-1]))
    before = set(initial)
    observed = {}
    promoted_ids = set()
    batches, feedback = [], []
    evidence_path = folder / "evidence_trace.json.gz"
    evidence = gz(evidence_path) if evidence_path.exists() else []
    if isinstance(evidence, dict):
        evidence = evidence.get("history", evidence.get("batches", []))
    assert len(frames) == len(policies) == 8
    if row["profile"] == "E":
        assert len(evidence) == 8, "E requires a complete label-free admission/evidence trace"
    for batch, frame in enumerate(frames):
        observed.update({r["id"]: r for r in frame["records"]})
        promoted_ids.update(frame["promoted"])
        actual_denied = sum(r["decision"] == "Deny" for r in frame["records"])
        initial_gap = [r for r in frame["records"] if tuple(r["permission"]) not in initial]
        admitted = initial_gap if row["profile"] == "E" else [r for r in frame["records"] if r["decision"] == "Deny"]
        structural = {tuple(observed[identity]["permission"]) for identity in promoted_ids}
        outstanding = {tuple(observed[identity]["permission"]) for identity in frame["active"]}
        assert outstanding == structural - before, "Outstanding demand differs from promoted evidence minus P_t"
        graph = {tuple(p) for p in frame["graph_permissions"]}
        batches.append(dict(dataset=row["dataset"], seed=row["seed"], strategy=row["strategy"], profile=row["profile"],
                            batch=batch, incoming_events=len(frame["records"]), operational_denied_events=actual_denied,
                            operational_permitted_events=len(frame["records"]) - actual_denied,
                            P0_gap_events=len(initial_gap), admitted_events=len(admitted),
                            admitted_actual_permit_events=sum(r["decision"] == "Permit" for r in admitted),
                            newly_promoted_event_ids=len(frame["promoted"]), cumulative_promoted_event_ids=len(promoted_ids),
                            promoted_unique_permissions=len(structural), already_covered_promoted_permissions=len(structural & before),
                            outstanding_unique_permissions=len(outstanding), graph_permissions=len(graph),
                            graph_already_covered_permissions=len(graph & before),
                            candidate_count=len(frame["candidates"]),
                            scope="Admission is operational-deny or P0-gap; no authorization truth inferred"))
        candidates = {c["candidate_id"]: c for c in frame["candidates"]}
        for ordinal, identity in enumerate(frame["review_order"], 1):
            candidate = candidates[identity]
            new = set(cache.rule(rule(candidate["rule"]), users, objects) - before)
            outcome = frame["outcomes"][identity]
            feedback.append(dict(batch=batch, ordinal=ordinal, candidate_id=identity, outcome=outcome,
                                 new_permissions=frozenset(new) if outcome == "approved" else frozenset()))
            if outcome == "approved":
                before.update(new)
        assert before == semantics(policies[batch]), "Compaction altered approved permission union"
    all_target = set().union(*({tuple(p) for p in t["delta"]} for t in ref["targets"])) if ref["targets"] else set()
    return dict(folder=folder, row=row, frames=frames, ref=ref, users=users, objects=objects, initial=initial, final=final,
                policies=policies, batches=batches, feedback=feedback, all_target=all_target,
                evidence=evidence, offline_evidence_analysis_seconds=time.perf_counter() - started)


def _witness(stream, permission):
    event = next(e for e in stream["feedback"] if permission in e["new_permissions"])
    frame = stream["frames"][event["batch"]]
    candidate = next(c for c in frame["candidates"] if c["candidate_id"] == event["candidate_id"])
    return dict(batch=event["batch"], review_ordinal=event["ordinal"], candidate_id=event["candidate_id"],
                rule=candidate["rule"], source_subjects=candidate["source_subjects"], source_objects=candidate["source_objects"],
                ancestry=frame["generation"].get("ancestry", {}).get(event["candidate_id"]))


def paired_mechanisms(output, rows, stage):
    lookup = {(r["dataset"], r["seed"], r["strategy"], r["profile"]): r for r in rows}
    reviews, candidates_changed, targets, rights, examples, evidence_rows, costs = [], [], [], [], [], [], []
    source_changes, decompositions = [], []
    for dataset, seed, strategy, profile in sorted(lookup):
        if profile != "E":
            continue
        base, variant = (_stream(output, lookup[dataset, seed, strategy, p]) for p in PROFILES)
        key = dict(dataset=dataset, seed=seed, strategy=strategy, profile="E")
        for stream in (base, variant):
            evidence_rows.extend(stream["batches"])
            costs.append(dict(dataset=dataset, seed=seed, strategy=strategy, profile=stream["row"]["profile"],
                              offline_evidence_analysis_seconds=stream["offline_evidence_analysis_seconds"]))
        cache = SemanticCache()
        sem = lambda rs: cache.policy([rule(r) for r in rs], variant["users"], variant["objects"])
        bf = {(e["batch"], e["candidate_id"]): e for e in base["feedback"]}
        vf = {(e["batch"], e["candidate_id"]): e for e in variant["feedback"]}
        for batch, (bframe, eframe) in enumerate(zip(base["frames"], variant["frames"])):
            bp = base["initial"] if batch == 0 else sem(base["policies"][batch - 1])
            ep = variant["initial"] if batch == 0 else sem(variant["policies"][batch - 1])
            truth = sem(variant["ref"]["ground_truth"][batch])
            bc = {c["candidate_id"]: (rank + 1, c) for rank, c in enumerate(bframe["candidates"])}
            ec = {c["candidate_id"]: (rank + 1, c) for rank, c in enumerate(eframe["candidates"])}
            same = dict(same_policy_before_review=bp == ep,
                        same_graph=fingerprint(sorted(bframe["graph_permissions"])) == fingerprint(sorted(eframe["graph_permissions"])),
                        same_ID_pool=bc.keys() == ec.keys(),
                        same_ranked_candidates=fingerprint(bframe["candidates"]) == fingerprint(eframe["candidates"]),
                        same_active_event_ids=bframe["active"] == eframe["active"])
            for identity in sorted(set(bc) | set(ec)):
                b, e = bc.get(identity), ec.get(identity)
                if b is not None and e is not None and b == e:
                    continue
                current = e[1] if e else b[1]
                new = cache.rule(rule(current["rule"]), variant["users"], variant["objects"]) - ep
                candidates_changed.append(dict(**key, batch=batch, candidate_id=identity,
                    status="shared_changed" if b and e else "E_only" if e else "M0_only",
                    M0_rank=b[0] if b else None, E_rank=e[0] if e else None,
                    M0_features=json.dumps(b[1], sort_keys=True) if b else None,
                    E_features=json.dumps(e[1], sort_keys=True) if e else None,
                    valid_under_E_policy=bool(new and new <= truth), **same))
            for identity in sorted(set(bframe["review_order"]) | set(eframe["review_order"])):
                b, e = bf.get((batch, identity)), vf.get((batch, identity))
                if b and e and b["ordinal"] == e["ordinal"] and b["outcome"] == e["outcome"]:
                    continue
                reviews.append(dict(**key, batch=batch, candidate_id=identity, M0_reviewed=b is not None, E_reviewed=e is not None,
                    M0_ordinal=b["ordinal"] if b else None, E_ordinal=e["ordinal"] if e else None,
                    M0_outcome=b["outcome"] if b else None, E_outcome=e["outcome"] if e else None, **same,
                    interpretation="Observed feedback; trajectory divergence prevents causal slot-replacement attribution"))
            bs = {fingerprint(s): s for s in bframe["generation"].get("source_trace", [])}
            es = {fingerprint(s): s for s in eframe["generation"].get("source_trace", [])}
            for identity in sorted(set(bs) ^ set(es)):
                source_changes.append(dict(**key, batch=batch, status="E_only" if identity in es else "M0_only",
                                           source_sha256=identity, source=json.dumps(es.get(identity, bs.get(identity)), sort_keys=True),
                                           interpretation="Sources can disappear when maximal bicliques enlarge; not a pool-superset guarantee"))
        gained = (variant["final"] - base["final"]) & variant["all_target"]
        lost = (base["final"] - variant["final"]) & variant["all_target"]
        rights.append(dict(**key, gained_target_permissions=sorted(gained), lost_target_permissions=sorted(lost)))
        for name, permissions, stream in [("gained", gained, variant), ("lost", lost, base)]:
            if permissions:
                permission = sorted(permissions)[0]
                examples.append(dict(**key, kind=name, permission=permission, witness_profile="E" if name == "gained" else "M0",
                                     target_ids=[t["target_id"] for t in variant["ref"]["targets"] if permission in {tuple(p) for p in t["delta"]}],
                                     **_witness(stream, permission)))
        bt = {t["target_id"]: t for t in read_csv(base["folder"] / "targets.csv")}
        et = {t["target_id"]: t for t in read_csv(variant["folder"] / "targets.csv")}
        assert bt.keys() == et.keys()
        for identity in sorted(bt, key=int):
            b, e = bt[identity], et[identity]
            targets.append(dict(**key, target_id=identity, M0_full=int(b["event"]), E_full=int(e["event"]),
                                M0_duration=int(b["duration"]), E_duration=int(e["duration"]), followup=int(e["followup"]),
                                M0_partial=float(b["partial_recovery"]), E_partial=float(e["partial_recovery"])))
        ba, br = base["row"]["total_approved"], base["row"]["total_reviewed"]
        ea, er = variant["row"]["total_approved"], variant["row"]["total_reviewed"]
        numerator = (ea - ba) / br if br and er else None
        denominator = ea * (1 / er - 1 / br) if br and er else None
        if numerator is not None:
            assert abs(numerator + denominator - (ea / er - ba / br)) < 1e-12
        decompositions.append(dict(**key, M0_approved=ba, E_approved=ea, M0_reviewed=br, E_reviewed=er,
                                   delta_approved=ea - ba, delta_reviewed=er - br,
                                   RP_numerator_effect=numerator, RP_denominator_effect=denominator,
                                   scope="Algebraic numerator-then-denominator decomposition; not causal"))
    write_csv(output / f"{stage}_candidate_changes.csv", candidates_changed)
    write_csv(output / f"{stage}_review_changes.csv", reviews)
    write_csv(output / f"{stage}_source_changes.csv", source_changes)
    write_csv(output / f"{stage}_target_changes.csv", targets)
    write_csv(output / f"{stage}_review_precision_decomposition.csv", decompositions)
    write_csv(output / f"{stage}_evidence_batch_metrics.csv", evidence_rows)
    write_csv(output / f"{stage}_offline_analysis_costs.csv", costs)
    write_gz(output / f"{stage}_permission_changes.json.gz", rights)
    write_json(output / f"{stage}_permission_examples.json", examples)
    summary = [dict(dataset=dataset, profile="E",
                    gained_right_occurrences=sum(len(r["gained_target_permissions"]) for r in rights if r["dataset"] == dataset),
                    lost_right_occurrences=sum(len(r["lost_target_permissions"]) for r in rights if r["dataset"] == dataset))
               for dataset in DOMAINS]
    write_csv(output / f"{stage}_permission_change_summary.csv", summary)
    return dict(candidate_changes=len(candidates_changed), review_changes=len(reviews), source_changes=len(source_changes),
                permission_changes=summary, attribution_limit="Permission counts deduplicate within stream only; retrospective, not independent rights across streams")


def _summarize_evidence(output, stage):
    rows = read_csv(output / f"{stage}_evidence_batch_metrics.csv")
    metrics = ["incoming_events", "operational_denied_events", "P0_gap_events", "admitted_events", "admitted_actual_permit_events",
               "newly_promoted_event_ids", "graph_permissions", "graph_already_covered_permissions", "outstanding_unique_permissions"]
    groups = defaultdict(list)
    for row in rows:
        groups[row["dataset"], int(row["seed"]), row["strategy"], row["profile"]].append(row)
    streams = [dict(dataset=ds, seed=seed, strategy=strategy, profile=profile,
                    **{metric: statistics.mean(float(r[metric]) for r in rs) for metric in metrics},
                    admitted_actual_permit_events_total=sum(int(r["admitted_actual_permit_events"]) for r in rs))
               for (ds, seed, strategy, profile), rs in sorted(groups.items())]
    write_csv(output / f"{stage}_evidence_stream_metrics.csv", streams)
    groups = defaultdict(list)
    for row in streams:
        groups[row["dataset"], row["seed"], row["profile"]].append(row)
    seeds = [dict(dataset=ds, seed=seed, profile=profile,
                  **{metric: statistics.mean(r[metric] for r in rs) for metric in metrics})
             for (ds, seed, profile), rs in sorted(groups.items())]
    groups = defaultdict(list)
    for row in seeds:
        groups[row["dataset"], row["profile"]].append(row)
    summary = [dict(dataset=ds, profile=profile,
                    **{metric: statistics.mean(r[metric] for r in rs) for metric in metrics},
                    pooled_admitted_actual_permit_events=sum(r["admitted_actual_permit_events_total"] for r in streams
                                                             if r["dataset"] == ds and r["profile"] == profile))
               for (ds, profile), rs in sorted(groups.items())]
    write_csv(output / f"{stage}_evidence_summary.csv", summary)


def analyze(output, rows, stage):
    output = Path(output)
    assert stage in {"dev", "pilot"}
    assert len(rows) == 108
    assert all(r["method"] in PROFILES for r in rows)
    seeds = sorted({r["seed"] for r in rows})
    assert len(seeds) == 6
    assert {(r["dataset"], r["seed"], r["strategy"], r["method"]) for r in rows} == {
        (ds, seed, strategy, profile) for ds in DOMAINS for seed in seeds for strategy in STRATEGIES for profile in PROFILES}
    normalized = [normalize_row(output, row) for row in rows]
    normalized.sort(key=lambda r: (r["dataset"], r["seed"], r["strategy"], r["profile"]))
    seed_rows, summary = aggregate(normalized)
    write_json(output / f"{stage}_index.json", dict(rows=normalized))
    write_csv(output / f"{stage}_seed_metrics.csv", seed_rows)
    write_csv(output / f"{stage}_summary.csv", summary)
    comparisons(output, normalized, seed_rows, stage)
    mechanism = paired_mechanisms(output, normalized, stage)
    _summarize_evidence(output, stage)
    write_json(output / f"{stage}_mechanism_analysis.json", mechanism)
    phases, semantics, evidence_costs = [], [], []
    for row in normalized:
        folder = output / row["folder"]
        batches = read_csv(folder / "batch_metrics.csv")
        offline = json.loads((folder / "offline_diagnostic.json").read_text())
        key = dict(dataset=row["dataset"], seed=row["seed"], strategy=row["strategy"], profile=row["profile"])
        phases.append(dict(**key, **{name: sum(float(batch[name]) for batch in batches) for name in
            ["preparation_seconds", "triage_seconds", "mining_seconds", "scoring_seconds", "review_seconds", "compaction_seconds", "evaluation_seconds", "diagnostic_seconds"]},
            observation_seconds=row.get("observation_seconds", 0), offline_operational_verification_seconds=offline["offline_verification_seconds"],
            caveat="Concurrent instrumented quality timing; overlapping evidence/trace costs must not be added again or used for speedup"))
        cache = row["semantic_cache"]
        semantics.append(dict(**key, main_cache_requests=cache["hits"] + cache["misses"], main_cache_hits=cache["hits"],
                              main_cache_misses=cache["misses"], main_cache_evictions=cache["evictions"],
                              scope="Main engine cache includes shared reference/evaluation/reviewer work; independent audit cache excluded"))
        stats_path = folder / "evidence_stats.json"
        stats = json.loads(stats_path.read_text()) if stats_path.exists() else row.get("evidence_stats", {})
        evidence_costs.append(dict(**key, **{k: json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else v for k, v in stats.items()}))
    write_csv(output / f"{stage}_phase_costs.csv", phases)
    write_csv(output / f"{stage}_semantic_calls.csv", semantics)
    write_csv(output / f"{stage}_evidence_costs.csv", evidence_costs)
    return decision(output, normalized, summary, seed_rows, stage)


def timing_analysis(output, rows):
    output = Path(output)
    groups = defaultdict(list)
    for row in rows:
        groups[row["dataset"], row["seed"], row["method"]].append(row["wall_seconds"])
    write_csv(output / "timing_seed_medians.csv", [dict(dataset=ds, seed=seed, profile=profile, repeats=len(values),
               median_seconds=statistics.median(values)) for (ds, seed, profile), values in sorted(groups.items())])
    ratios = []
    for dataset in DOMAINS:
        values = [statistics.median(v) / statistics.median(groups[dataset, seed, "M0"])
                  for (ds, seed, profile), v in groups.items() if ds == dataset and profile == "E"]
        arr = np.log(values)
        rng = np.random.default_rng(42)
        draws = np.exp(arr[rng.integers(0, len(arr), size=(10000, len(arr)))].mean(axis=1))
        ratios.append(dict(dataset=dataset, profile="E", ratio=float(np.exp(arr.mean())),
                           ci_low=float(np.quantile(draws, .025)), ci_high=float(np.quantile(draws, .975)), seeds=len(values)))
    write_csv(output / "timing_ratios.csv", ratios)


def _snapshot_section(output, gate):
    lines = ["", "## Năng lực khai phá trên cùng snapshot", "",
             "| Domain | Correct-pool M0 | Correct-pool E | Δ E−M0 (pp) | Seed eDocument có quyền đúng mới |",
             "|---|---:|---:|---:|---|"]
    for row in gate["datasets"]:
        means = row["means"]
        percent = lambda v: "NA" if v is None else f"{100 * v:.3f}%"
        delta = "NA" if row["delta_E_M0"] is None else f"{100 * row['delta_E_M0']:+.3f}"
        lines.append(f"| {row['dataset']} | {percent(means['M0'])} | {percent(means['E'])} | {delta} | {row['exclusive_seeds']} |")
    lines += ["", f"Đã đánh giá {gate['snapshots']} snapshot/{gate['generator_cells']} lượt generator. Mean batch có residual trong stream → mean strategy trong seed → mean seed; batch không phải mẫu độc lập.", "",
              "Cửa snapshot yêu cầu candidate đúng của E phủ thêm residual ngoài M0 ở ít nhất hai seed eDocument và mean correct-pool E vượt M0. **Đi tiếp: " + str(gate["gate_passed"]) + ".**",
              "Validity được ghép theo chuẩn tại batch đề xuất sau khi generation hoàn tất. Quyền mới được so theo Sem/NewAllow, không theo số biểu thức rule hoặc số cạnh.", "",
              "Graph bằng chứng ổn định không bảo đảm pool là tập cha: thêm cạnh có thể làm maximal biclique lớn lên và loại source nhỏ. Các source/candidate mất, lỗi grammar và trần search được giữ trong ledger."]
    for filename, label in [("historical_snapshot_comparison.csv", "Từng snapshot"),
                            ("historical_snapshot_index.json", "Index snapshot và native artifacts"),
                            ("new_rights_evidence.json.gz", "Quyền đúng tăng/mất và witness"),
                            ("evidence_invariance.json", "Bằng chứng độc lập với trajectory"),
                            ("case910_evidence.json", "Case request910")]:
        if (output / filename).exists():
            lines.append(f"- [{label}]({filename}).")
    index = output / "historical_snapshot_index.json"
    if index.exists():
        groups = json.loads(index.read_text())["groups"]
        witness = None
        source_counts = Counter()
        for group in sorted(groups, key=lambda r: (r["dataset"] != "edocument", r["dataset"], r["seed"], r["strategy"])):
            folder = Path(group["folder"])
            if not folder.is_absolute():
                folder = output / folder
            ledger = folder / "new_rights_ledger.json.gz"
            if ledger.exists() and witness is None:
                for entry in gz(ledger):
                    if entry["witnesses"]:
                        witness = dict(group=group, batch=entry["batch"], witness=entry["witnesses"][0])
                        break
            sources = folder / "source_changes.json.gz"
            if sources.exists():
                for entry in gz(sources):
                    source_counts["gained"] += len(entry["gained_sources"])
                    source_counts["lost"] += len(entry["lost_sources"])
        lines += ["", f"Ledger source ghi {source_counts['gained']} lượt source E có thêm và {source_counts['lost']} lượt source M0 không còn trong E. Đây là source×snapshot, không phải số source độc lập hoặc lợi thế recovery."]
        if witness:
            g, w = witness["group"], witness["witness"]
            lines += ["", f"Ví dụ candidate đúng phủ residual mới: {g['dataset']}, seed{g['seed']}, {g['strategy']}, batch{witness['batch']}, `{w['candidate_id']}`; quyền ví dụ `{list(w['extra_residual_permissions'][0])}`. Rule/ancestry và mọi quyền mới nằm trong ledger; chưa phải feedback đã duyệt thêm."]
    comparison = output / "historical_snapshot_comparison.csv"
    if comparison.exists():
        rows = read_csv(comparison)
        lines += ["", "Chi phí generator trên snapshot (mean mỗi lượt, có capture/evaluation; không phải benchmark serial):", "",
                  "| Domain | Profile | Semantic cache requests | Generator (ms) | Grammar rejected | Generalization attempts |",
                  "|---|---|---:|---:|---:|---:|"]
        for dataset in DOMAINS:
            for profile in PROFILES:
                selected = [r for r in rows if r["dataset"] == dataset and r["profile"] == profile]
                if not selected:
                    continue
                mean = lambda key: statistics.mean(float(r[key]) for r in selected)
                lines.append(f"| {dataset} | {profile} | {mean('semantic_requests'):.1f} | {1000 * mean('generator_seconds'):.3f} | {mean('grammar_rejected'):.2f} | {mean('generalizations_attempted'):.2f} |")
        lines += ["", "Các request cache này đo lời gọi generator cụ thể; chi phí dựng lane E/admission/graph có trong diagnostic_cost của native snapshot. Không coi cache nóng/lạnh khác nhau là speedup; không bỏ qua chi phí dựng graph lớn hơn."]
    return lines


def report(output):
    output = Path(output)
    gate = json.loads((output / "historical_snapshot_audit.json").read_text())
    decisions = {stage: json.loads((output / f"{stage}_decision.json").read_text())
                 for stage in ["dev", "pilot"] if (output / f"{stage}_decision.json").exists()}
    if not gate["gate_passed"]:
        conclusion = "Ổn định bằng chứng chưa tạo lợi thế pool đúng theo cửa đã khóa; dừng ở snapshot."
    elif "pilot" in decisions:
        conclusion = ("Recovery tăng lặp lại đủ cửa pilot; chỉ đề xuất xác nhận độc lập, chưa chọn flow chính."
                      if decisions["pilot"]["eligible"] else "E chưa qua cửa recovery trên pilot độc lập; giữ kết quả và mọi đánh đổi.")
    elif "dev" in decisions:
        conclusion = ("Dev đạt cửa đi tiếp, pilot độc lập chưa hoàn tất." if decisions["dev"]["proceed"]
                      else "Pool đúng có mở rộng nhưng recovery dev chưa đủ cửa đi tiếp; dừng trước seed mới.")
    else:
        conclusion = "Pool đúng đạt cửa snapshot; dev toàn pipeline chưa hoàn tất."
    lines = ["# Pilot cải thiện lõi bằng chứng của flow log", "", "**Kết luận:** " + conclusion, "",
             "M0 là đối chứng lịch sử, chưa được xác lập là flow chính đủ tốt. E giữ khung log→triage→graph/biclique→sinh rule→EWM–AHP→review→cập nhật policy; chỉ đổi thu nhận bằng chứng. Các nhánh R/N/S và tổ hợp cũ không tham gia.", "",
             "## Ý nghĩa ba lớp bằng chứng", "",
             "Quyết định vận hành luôn do Pₜ đánh giá và được giữ nguyên. E dùng P₀ bất biến, công khai để thu nhận request mà P₀ chưa cho phép; Permit theo Pₜ vẫn có thể hỗ trợ cấu trúc. Sau triage, graph giữ bằng chứng tích lũy, còn outstanding demand chỉ gồm quyền promoted hiện Pₜ chưa cho phép. P₀-denied là điều kiện thu nhận, không phải nhãn xác nhận quyền hợp lệ hoặc nhu cầu thật.", "",
             "Không biến Permit thực tế thành Deny, không dùng ground truth/activation/target để admission hoặc generation. Catalogue/P₀ cố định và cập nhật cộng thêm là phạm vi pilot; thay đổi công khai phải dừng rõ ràng. Chưa thay mặc định, Word/draw.io hoặc chạy confirmation."]
    lines += _snapshot_section(output, gate)
    for stage in ["dev", "pilot"]:
        if stage not in decisions:
            continue
        choice = decisions[stage]
        summary = read_csv(output / f"{stage}_summary.csv")
        lines += ["", "## " + ("Dev lịch sử31001–31006" if stage == "dev" else "Pilot sáu seed mới"), "",
                  "| Domain | Profile | Full | Permission | RP | Approved/reviewed pooled | RMST H=3 | WSC |",
                  "|---|---|---:|---:|---:|---:|---:|---:|"]
        for row in summary:
            percent = lambda k: "NA" if row[k] in {"", None} else f"{100 * float(row[k]):.3f}%"
            scalar = lambda k: "NA" if row[k] in {"", None} else f"{float(row[k]):.3f}"
            lines.append(f"| {row['dataset']} | {row['profile']} | {percent('heldout_recovery_rate')} | {percent('target_coverage_micro')} | {percent('review_precision')} | {row['pooled_approved']}/{row['pooled_reviewed']} | {scalar('rmst_h3')} | {scalar('final_policy_wsc')} |")
        lines += ["", "Các tỷ lệ chính là mean strategy trong seed rồi mean seed; pooled ratios/counts có cột riêng trong summary. Hai holdout là số yêu cầu; delta rỗng không được tính thành công.", "",
                  f"Δ permission eDocument **{choice['edocument_permission_gain_pp']:+.3f} điểm phần trăm**, dương ở {choice['positive_edocument_seeds']}/6 seed. Correctness: {choice['correctness_passed']}. " +
                  (f"Cửa dev: mean gain dương và dương≥2 seed. Đi tiếp: **{choice['proceed']}**." if stage == "dev" else
                   f"Cửa pilot: gain≥1pp và dương≥4/6 seed. Đủ điều kiện: **{choice['eligible']}**."), "",
                  "RP/full/RMST/WSC và chi phí được báo là đánh đổi, không dùng làm bộ lọc không-thua-kém sau khi đã chọn recovery làm mục tiêu chính. Safety, P₀, Sem compaction và K10 vẫn là điều kiện bắt buộc.", "",
                  f"- [Từng seed]({stage}_seed_metrics.csv), [CI ghép cặp thăm dò]({stage}_paired_confidence_intervals.csv), [mọi regression]({stage}_all_regressions.csv).",
                  f"- [Source tăng/mất]({stage}_source_changes.csv), [candidate/features/rank thay đổi]({stage}_candidate_changes.csv), [feedback thực nhận]({stage}_review_changes.csv).",
                  f"- [Target]({stage}_target_changes.csv), [quyền tăng/mất]({stage}_permission_changes.json.gz), [witness rule và nguồn]({stage}_permission_examples.json)."]
        evidence = read_csv(output / f"{stage}_evidence_summary.csv")
        lines += ["", "### Admission, cấu trúc và nhu cầu còn thiếu", "",
                  "| Domain | Profile | Admission/batch | Admission đang Permit, pooled events | Graph edges/batch | Graph đã được Pₜ phủ/batch | Outstanding quyền/batch |",
                  "|---|---|---:|---:|---:|---:|---:|"]
        for row in evidence:
            lines.append(f"| {row['dataset']} | {row['profile']} | {float(row['admitted_events']):.2f} | {row['pooled_admitted_actual_permit_events']} | {float(row['graph_permissions']):.2f} | {float(row['graph_already_covered_permissions']):.2f} | {float(row['outstanding_unique_permissions']):.2f} |")
        lines += ["", "Triage precision dựa trên operational UNMET_DEMAND không được áp cho toàn lane E. Bảng trên mô tả bằng chứng và độ phủ hiện tại, không gán nhãn đúng/sai từ admission. [Từng batch]({0}_evidence_batch_metrics.csv).".format(stage)]
        changes = read_csv(output / f"{stage}_permission_change_summary.csv")
        lines += ["", "| Domain | Lượt quyền mục tiêu tăng | Lượt quyền mục tiêu mất |", "|---|---:|---:|"]
        for row in changes:
            lines.append(f"| {row['dataset']} | {row['gained_right_occurrences']} | {row['lost_right_occurrences']} |")
        examples = json.loads((output / f"{stage}_permission_examples.json").read_text())
        examples.sort(key=lambda r: (r["dataset"] != "edocument", r["dataset"], r["seed"], r["strategy"], r["kind"]))
        for kind in ["gained", "lost"]:
            ex = next((r for r in examples if r["kind"] == kind), None)
            if ex:
                lines += ["", f"- Ví dụ {'phục hồi thêm' if kind == 'gained' else 'bỏ lỡ so M0'}: {ex['dataset']}, seed{ex['seed']}, {ex['strategy']}, `{list(ex['permission'])}`, target {ex['target_ids']}. Profile {ex['witness_profile']} cấp lần đầu ở batch{ex['batch']}, slot{ex['review_ordinal']} qua `{ex['candidate_id']}`."]
        lines += ["", "Số quyền khử trùng trong stream trước khi cộng, không phải quyền nghiệp vụ độc lập giữa các stream. Các thay đổi review khi policy/graph đã phân kỳ là quan sát trajectory, không tự chứng minh tác động riêng một feature. Batch đánh số từ0.", "",
                  f"[Phân rã tử/mẫu RP]({stage}_review_precision_decomposition.csv) giúp phân biệt approval tăng với reviewed giảm; RP tăng không tự chứng minh recovery tăng.", "",
                  f"[Chi phí từng khối]({stage}_phase_costs.csv), [semantic cache]({stage}_semantic_calls.csv), [admission/evidence overhead]({stage}_evidence_costs.csv), [hậu kiểm độc lập]({stage}_offline_analysis_costs.csv)."]
        evidence_costs = read_csv(output / f"{stage}_evidence_costs.csv")
        phases = read_csv(output / f"{stage}_phase_costs.csv")
        lines += ["", "Chi phí lane E quan sát được: mean mỗi stream, graph/state cố định; container bytes là shallow estimate không phải RSS:", "",
                  "| Domain | P₀ evaluations | Admission (ms) | Context guard (ms) | Shallow semantic sets max (KiB) | Review M0→E (s) |",
                  "|---|---:|---:|---:|---:|---:|---|"]
        for dataset in DOMAINS:
            es = [r for r in evidence_costs if r["dataset"] == dataset and r["profile"] == "E"]
            get = lambda key: statistics.mean(float(r.get(key) or 0) for r in es)
            review = {p: statistics.mean(float(r["review_seconds"]) for r in phases if r["dataset"] == dataset and r["profile"] == p)
                      for p in PROFILES}
            shallow = max(float(r.get("retained_semantic_set_shallow_bytes") or 0) for r in es)
            lines.append(f"| {dataset} | {get('baseline_evaluations'):.1f} | {1000 * get('admission_seconds'):.3f} | {1000 * get('context_guard_seconds'):.3f} | {shallow / 1024:.3f} | {review['M0']:.3f}→{review['E']:.3f} |")
    lines += ["", "## Chi phí, kiểm chứng và giới hạn", ""]
    if (output / "timing_index.json").exists():
        lines += ["Panel timing serial: M0/E, ba seed mới đầu, tail, ba domain;18 warm-up và126 phép đo. [Ratios](timing_ratios.csv) báo riêng, không ghép thành Pareto runtime cho cohort chất lượng toàn strategy."]
    else:
        lines += ["Chưa chạy panel timing serial; chỉ mở khi pilot mới đạt cửa recovery. Quality chạy đồng thời và có trace không dùng để tuyên bố speedup. Các semantic evaluation theo P₀, graph/biclique lớn hơn và bộ nhớ đều thuộc chi phí phương pháp."]
    lines += ["", "Main cache có cả semantic checks của thuật toán và reference/evaluation/reviewer mô phỏng dùng chung cache; không gọi toàn bộ counter là generator-only calls. Hậu kiểm dùng cache riêng; time trace/evidence có thể nằm trong phase engine, không cộng lại để tạo tổng."]
    for filename, label in [("study_design.json", "Thiết kế đã khóa"), ("snapshot_protocol.json", "Protocol trước snapshot"),
                            ("dev_protocol.json", "Protocol trước dev"), ("pilot_protocol.json", "Protocol trước seed mới"),
                            ("seed_registry.json", "Seed registry"), ("regression_audit.json", "Baseline54 ô"),
                            ("local_global_verification.json", "Local/global18 cặp"), ("historical_m0_audit.json", "M0 khớp lịch sử"),
                            ("unit_tests.log", "Unit tests")]:
        if (output / filename).exists():
            lines.append(f"- [{label}]({filename}).")
    lines.append("- [Audit bàn giao độc lập](independent_delivery_audit.json).")
    if not gate["gate_passed"]:
        lines += ["", "Không chạy dev/pilot mới, không dành seed mới hoặc timing sau khi snapshot gate không đạt. Kết quả là bác bỏ điều kiện đi tiếp của giả thuyết này trong panel đã kiểm tra, không chứng minh mọi thiết kế thu nhận bằng chứng đều vô ích."]
    elif "dev" in decisions and not decisions["dev"]["proceed"]:
        lines += ["", "Không dành seed mới hay chạy pilot/timing sau khi dev gate không đạt. Pool đúng mở rộng nhưng chưa chuyển thành recovery lặp lại đủ điều kiện."]
    lines += ["", "Ba catalogue cố định, request tape sinh/phát lại và perfect simulated reviewer. Bằng chứng độc lập với learned policy chỉ được kiểm tra khi cùng request/catalogue/P₀; không chứng minh request của deployment thực không bị policy ảnh hưởng. Không kết luận cho entity mới, policy xóa/quyền thay đổi hoặc reviewer người.", "",
              "Vượt M0 trong pilot không tự xác lập flow chính. Báo cáo giữ toàn bộ case giảm; không đổi seed/domain/threshold sau khi nhìn kết quả và không chạy confirmation trong vòng này."]
    (output / "BAO_CAO_PILOT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
