"""Evaluation-only analysis of the frozen M0/exact-rejection-memory pilot.

No function in this module participates in discovery, ranking, or scheduling.
Reference labels are joined to already recorded observable decisions only.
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
from run_revision import serial, write_csv, write_json
from src.incremental.policy import SemanticCache
from src.incremental.survival import restricted_mean


PROFILES = ["M0", "R"]
DOMAINS = ["university", "workforce", "edocument"]
METRICS = ["heldout_recovery_rate", "target_coverage_micro", "review_precision", "rmst_h3", "final_policy_wsc"]


def gz(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), default=serial).encode()).hexdigest()


def permission_fingerprint(permissions):
    return hashlib.sha256(json.dumps(sorted(permissions), separators=(",", ":")).encode()).hexdigest()


def write_gz(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with gzip.GzipFile(filename=str(temporary), mode="wb", mtime=0) as stream:
        stream.write(json.dumps(value, sort_keys=True, default=serial).encode())
    temporary.replace(path)


def reference(experiment):
    return dict(
        users=experiment.scenario.users,
        objects=experiment.scenario.objects,
        initial_policy=[asdict(r) for r in experiment.scenario.initial_policy()],
        ground_truth=[[asdict(r) for r in experiment.scenario.ground_truth_rules(b)]
                      for b in range(experiment.scenario.config.total_batches)],
        targets=[dict(target_id=t["target_id"], activation=t["injection_batch"], delta=sorted(t["semantics"]))
                 for t in experiment.holdout_targets],
    )


def normalize_row(output, row):
    output = Path(output)
    audit_operational(output, row)
    targets = read_csv(output / row["folder"] / "targets.csv")
    assert all(int(t["followup"]) >= 3 for t in targets)
    return dict(
        row, profile=row["method"], _output=str(output),
        review_precision=row["total_approved"] / row["total_reviewed"] if row["total_reviewed"] else None,
        rmst_h3=restricted_mean([dict(duration=int(t["duration"]), event=int(t["event"])) for t in targets], 3)
        if targets else None,
    )


def comparisons(output, rows, seeds, stage):
    paired, regressions = [], []
    lookup = {(r["dataset"], r["seed"], r["strategy"], r["profile"]): r for r in rows}
    for dataset in DOMAINS:
        for metric in METRICS:
            variants = {r["seed"]: r[metric] for r in seeds if r["dataset"] == dataset and r["profile"] == "R"}
            controls = {r["seed"]: r[metric] for r in seeds if r["dataset"] == dataset and r["profile"] == "M0"}
            shared = [s for s in sorted(variants) if variants[s] is not None and controls[s] is not None]
            deltas = np.array([variants[s] - controls[s] for s in shared])
            if not len(deltas):
                continue
            rng = np.random.default_rng(42)
            draws = deltas[rng.integers(0, len(deltas), size=(10000, len(deltas)))].mean(axis=1)
            paired.append(dict(dataset=dataset, profile="R", against="M0", metric=metric,
                               delta=float(deltas.mean()), ci_low=float(np.quantile(draws, .025)),
                               ci_high=float(np.quantile(draws, .975)), seeds=len(deltas),
                               positive=sum(float(d) > 1e-12 for d in deltas),
                               negative=sum(float(d) < -1e-12 for d in deltas),
                               ties=sum(abs(float(d)) <= 1e-12 for d in deltas),
                               inference="Exploratory paired seed percentile bootstrap;10000 samples;RNG42;not simultaneous or confirmation"))
            for seed in shared:
                for strategy in ["tail", "diverse", "random"]:
                    variant = lookup[dataset, seed, strategy, "R"][metric]
                    control = lookup[dataset, seed, strategy, "M0"][metric]
                    if variant is None or control is None:
                        continue
                    delta = variant - control
                    regressions.append(dict(dataset=dataset, seed=seed, strategy=strategy, profile="R", against="M0",
                                            metric=metric, delta=delta,
                                            adverse=delta > 1e-12 if metric in {"rmst_h3", "final_policy_wsc"} else delta < -1e-12))
    write_csv(output / f"{stage}_paired_confidence_intervals.csv", paired)
    write_csv(output / f"{stage}_all_regressions.csv", regressions)
    return paired


def memory_events(folder, frames):
    path = folder / "review_memory_trace.json.gz"
    if path.exists():
        history = gz(path)
        if isinstance(history, dict):
            history = history.get("history", history.get("batches", []))
        if history and "events" in history[0]:
            return {int(entry["batch"]): entry["events"] for entry in history}
        grouped = defaultdict(list)
        for event in history:
            grouped[int(event["batch"])].append(event)
        return dict(grouped)
    return {int(frame["batch_id"]): frame.get("memory_events", []) for frame in frames}


def stream_evidence(output, row):
    """Reconstruct actual feedback semantics; never simulate replacement feedback.

    Historical M0 feedback remains actual feedback in this reconstruction and
    therefore can renew a prior rejection. Duplicate counts are opportunities
    on each profile's actual trajectory, not a counterfactual saved-work count.
    """
    started = time.perf_counter()
    folder = output / row["folder"]
    frames = gz(folder / "operational_trace.json.gz")
    ref = gz(folder / "evaluation_reference.json.gz")
    users, objects = evaluation_catalog(ref)
    cache = SemanticCache()
    semantics = lambda rules: cache.policy([rule(r) for r in rules], users, objects)
    policies = json.loads((folder / "batch_policies.json").read_text())
    after = [set(semantics(policy)) for policy in policies]
    initial = set(semantics(ref["initial_policy"]))
    final = after[-1]
    events_by_batch = memory_events(folder, frames)
    all_target = set().union(*({tuple(p) for p in t["delta"]} for t in ref["targets"])) if ref["targets"] else set()
    current = set(initial)
    observed_records, rejections, rejected_ids = {}, {}, set()
    counts = Counter()
    duplicate_ledger, deferred_ledger, feedback_ledger = [], [], []
    state_before, demands = {}, {}
    distinct = set()
    reopen_counts = Counter()
    for batch, frame in enumerate(frames):
        state_before = {}
        observed_records.update({r["id"]: tuple(r["permission"]) for r in frame["records"]})
        requested = {observed_records[identity] for identity in frame["active"]}
        demands[batch] = requested
        candidates = {c["candidate_id"]: c for c in frame["candidates"]}
        truth = semantics(ref["ground_truth"][batch])
        active_target = set().union(*({tuple(p) for p in t["delta"]}
                                     for t in ref["targets"] if int(t["activation"]) <= batch))
        for ordinal, identity in enumerate(frame["review_order"], 1):
            state_before[batch, ordinal] = frozenset(current)
            candidate = candidates[identity]
            new = frozenset(cache.rule(rule(candidate["rule"]), users, objects) - current)
            evidence = frozenset(new & requested)
            outcome = frame["outcomes"][identity]
            counts["reviewed"] += 1
            counts["approved"] += outcome == "approved"
            counts["repeat_same_id_reviews"] += identity in rejected_ids
            previous = rejections.get(new)
            is_duplicate = bool(previous is not None and batch <= previous[0] + 1 and not evidence - previous[1])
            if is_duplicate:
                counts["repeated_rejection_reviews"] += 1
                duplicate_ledger.append(dict(dataset=row["dataset"], seed=row["seed"], strategy=row["strategy"],
                                             profile=row["profile"], batch=batch, review_ordinal=ordinal,
                                             candidate_id=identity, prior_rejection_batch=previous[0],
                                             new_allow_sha256=permission_fingerprint(new), new_allow_count=len(new),
                                             feedback_outcome=outcome))
            feedback_ledger.append(dict(batch=batch, review_ordinal=ordinal, candidate_id=identity, outcome=outcome,
                                        new_allow=frozenset(new) if outcome == "approved" else frozenset(),
                                        new_allow_sha256=permission_fingerprint(new),
                                        repeated_rejection_review=is_duplicate))
            if outcome == "approved":
                current.update(new)
            elif outcome == "over_granting" and new:
                rejections[new] = (batch, evidence)
                rejected_ids.add(identity)
        state_before[batch, len(frame["review_order"]) + 1] = frozenset(current)
        assert current == after[batch], "Operational approvals and compacted policy disagree"
        for event in events_by_batch.get(batch, []):
            if event["decision"] == "eligible" and event["reason"] != "fresh":
                reopen_counts[event["reason"]] += 1
            if event["decision"] != "deferred":
                continue
            counts["deferral_inspections"] += 1
            identity = event["candidate_id"]
            ordinal = int(event["review_ordinal"])
            before = state_before[batch, ordinal]
            new = frozenset(tuple(p) for p in event["new_allow"])
            expected = frozenset(cache.rule(rule(candidates[identity]["rule"]), users, objects) - before)
            assert new == expected, "Deferral NewAllow does not match recorded review position"
            key = (batch, identity, permission_fingerprint(new))
            if key in distinct:
                continue
            distinct.add(key)
            counts["distinct_deferred_proposals"] += 1
            valid = bool(new and new <= truth)
            counts["valid_distinct_deferred_proposals"] += valid
            target_new = new & active_target
            unresolved_in_batch = target_new - after[batch]
            missing_at_end = target_new - final
            if valid:
                counts["valid_deferred_target_right_occurrences"] += len(target_new)
                counts["valid_deferred_target_rights_not_covered_end_of_batch"] += len(unresolved_in_batch)
                counts["valid_deferred_target_rights_missing_final"] += len(missing_at_end)
            deferred_ledger.append(dict(dataset=row["dataset"], seed=row["seed"], strategy=row["strategy"],
                                        profile=row["profile"], batch=batch, review_ordinal=ordinal,
                                        policy_revision=event.get("policy_revision"), candidate_id=identity,
                                        rejection_batch=event.get("rejection_batch"),
                                        new_allow_sha256=permission_fingerprint(new), new_allow_count=len(new),
                                        valid_at_deferral=valid, active_target_permissions=sorted(target_new),
                                        target_permissions_not_covered_end_of_batch=sorted(unresolved_in_batch),
                                        target_permissions_missing_final=sorted(missing_at_end),
                                        rule=candidates[identity]["rule"],
                                        interpretation="Observed after actual scheduling; missing/late rights are not automatically caused by this deferral"))
    assert counts["reviewed"] == row["total_reviewed"] and counts["approved"] == row["total_approved"]
    if row["profile"] == "M0":
        assert counts["deferral_inspections"] == 0
    keys = ["reviewed", "approved", "repeated_rejection_reviews", "repeat_same_id_reviews", "deferral_inspections",
            "distinct_deferred_proposals", "valid_distinct_deferred_proposals", "valid_deferred_target_right_occurrences",
            "valid_deferred_target_rights_not_covered_end_of_batch", "valid_deferred_target_rights_missing_final"]
    metrics = dict(dataset=row["dataset"], seed=row["seed"], strategy=row["strategy"], profile=row["profile"],
                   **{key: counts[key] for key in keys}, reopens=dict(reopen_counts),
                   offline_memory_analysis_seconds=time.perf_counter() - started)
    return dict(metrics=metrics, duplicates=duplicate_ledger, deferrals=deferred_ledger, feedback=feedback_ledger,
                frames=frames, reference=ref, after=after, initial=initial, final=final, demands=demands,
                all_target=all_target)


def decision(output, summary, seed_rows, memory_seed_rows, stage):
    by = {(r["dataset"], r["profile"]): r for r in summary}
    gain = by["edocument", "R"]["target_coverage_micro"] - by["edocument", "M0"]["target_coverage_micro"]
    edoc = {(r["seed"], r["profile"]): r for r in seed_rows if r["dataset"] == "edocument"}
    seeds = sorted({seed for seed, _ in edoc})
    positive = sum(edoc[seed, "R"]["target_coverage_micro"] > edoc[seed, "M0"]["target_coverage_micro"] + 1e-12
                   for seed in seeds)
    duplicate_by = {(r["seed"], r["profile"]): r for r in memory_seed_rows if r["dataset"] == "edocument"}
    duplicate_reductions = sum(duplicate_by[seed, "R"]["repeated_rejection_reviews"] <
                               duplicate_by[seed, "M0"]["repeated_rejection_reviews"] - 1e-12 for seed in seeds)
    guards = {}
    for dataset in DOMAINS:
        base, variant = by[dataset, "M0"], by[dataset, "R"]
        guards[dataset] = {}
        for name, metric in [("full", "heldout_recovery_rate"), ("permission", "target_coverage_micro"),
                             ("RP", "review_precision"), ("RMST", "rmst_h3")]:
            av, bv = variant[metric], base[metric]
            guards[dataset][name] = av is not None and bv is not None and (av <= bv + 1e-12 if name == "RMST" else av >= bv - 1e-12)
    guard_pass = all(all(g.values()) for g in guards.values())
    if stage == "dev":
        proceed = duplicate_reductions >= 2 and gain > 1e-12 and guard_pass
        eligible = False
    else:
        eligible = gain >= .01 - 1e-12 and positive >= 4 and guard_pass
        proceed = False
    result = dict(stage=stage, status="dev_complete" if stage == "dev" else "pilot_complete", profile="R",
                  edocument_permission_gain_pp=100 * gain, positive_edocument_seeds=positive,
                  duplicate_reduction_seeds=duplicate_reductions, guards=guards,
                  proceed=proceed, eligible=eligible,
                  selected_for_timing="R" if stage == "pilot" and eligible else None,
                  defaults_changed=False, workflow_changed=False, validation_run=False, confirmation_run=False)
    write_json(output / f"{stage}_decision.json", result)
    return result


def paired_mechanisms(output, rows, stage):
    lookup = {(r["dataset"], r["seed"], r["strategy"], r["profile"]): r for r in rows}
    review_changes, target_changes, rights, decompositions, permission_examples = [], [], [], [], []
    memory_rows, duplicate_ledger, deferred_ledger = [], [], []
    for dataset, seed, strategy, profile in sorted(lookup):
        if profile != "R":
            continue
        base_key = dataset, seed, strategy, "M0"
        variant_key = dataset, seed, strategy, "R"
        control_row, variant_row = lookup[base_key], lookup[variant_key]
        # Keep only one matched pair's catalogues, semantic sets and frames in
        # memory; full policies can cover a large fraction of a catalogue.
        base, variant = stream_evidence(output, control_row), stream_evidence(output, variant_row)
        for stream in (base, variant):
            memory_rows.append(stream["metrics"])
            duplicate_ledger.extend(stream["duplicates"])
            deferred_ledger.extend(stream["deferrals"])
        keyfields = dict(dataset=dataset, seed=seed, strategy=strategy, profile="R")
        base_feedback = {(e["batch"], e["candidate_id"]): e for e in base["feedback"]}
        variant_feedback = {(e["batch"], e["candidate_id"]): e for e in variant["feedback"]}
        r_only_approved = r_only_rejected = m0_only_approved = 0
        for batch, (bf, vf) in enumerate(zip(base["frames"], variant["frames"])):
            bcurrent = base["initial"] if batch == 0 else base["after"][batch - 1]
            vcurrent = variant["initial"] if batch == 0 else variant["after"][batch - 1]
            same_policy = bcurrent == vcurrent
            same_pool = {c["candidate_id"] for c in bf["candidates"]} == {c["candidate_id"] for c in vf["candidates"]}
            same_ranked = fingerprint(bf["candidates"]) == fingerprint(vf["candidates"])
            same_demand = base["demands"][batch] == variant["demands"][batch]
            same_review_input = same_policy and same_ranked and same_demand
            for identity in sorted(set(bf["review_order"]) | set(vf["review_order"])):
                b, v = base_feedback.get((batch, identity)), variant_feedback.get((batch, identity))
                if b is not None and v is not None and b["outcome"] == v["outcome"] and b["review_ordinal"] == v["review_ordinal"]:
                    continue
                r_only_approved += b is None and v is not None and v["outcome"] == "approved"
                r_only_rejected += b is None and v is not None and v["outcome"] != "approved"
                m0_only_approved += v is None and b is not None and b["outcome"] == "approved"
                review_changes.append(dict(**keyfields, batch=batch, candidate_id=identity,
                                           M0_reviewed=b is not None, R_reviewed=v is not None,
                                           M0_outcome=b["outcome"] if b else None, R_outcome=v["outcome"] if v else None,
                                           M0_ordinal=b["review_ordinal"] if b else None, R_ordinal=v["review_ordinal"] if v else None,
                                           same_policy_before_review=same_policy, same_candidate_ID_pool=same_pool,
                                           same_initial_ranked_candidates=same_ranked, same_active_demand=same_demand,
                                           same_observable_review_input=same_review_input,
                                           interpretation="Matched feedback differences; after trajectory divergence these are not causal replacement counts"))
        gained = (variant["final"] - base["final"]) & variant["all_target"]
        lost = (base["final"] - variant["final"]) & variant["all_target"]
        rights.append(dict(**keyfields, gained_target_permissions=sorted(gained), lost_target_permissions=sorted(lost)))
        for name, permissions, witness_stream in [("gained", gained, variant), ("lost", lost, base)]:
            if not permissions:
                continue
            permission = sorted(permissions)[0]
            witness = next(e for e in witness_stream["feedback"] if e["outcome"] == "approved" and permission in e["new_allow"])
            frame = witness_stream["frames"][witness["batch"]]
            candidate = next(c for c in frame["candidates"] if c["candidate_id"] == witness["candidate_id"])
            permission_examples.append(dict(**keyfields, kind=name, permission=permission,
                                             witness_profile="R" if name == "gained" else "M0",
                                             batch=witness["batch"], candidate_id=witness["candidate_id"], rule=candidate["rule"],
                                             target_ids=[t["target_id"] for t in variant["reference"]["targets"]
                                                         if permission in {tuple(p) for p in t["delta"]}]))
        bt = {t["target_id"]: t for t in read_csv(output / control_row["folder"] / "targets.csv")}
        vt = {t["target_id"]: t for t in read_csv(output / variant_row["folder"] / "targets.csv")}
        assert bt.keys() == vt.keys()
        for identity in sorted(bt, key=int):
            b, v = bt[identity], vt[identity]
            target_changes.append(dict(**keyfields, target_id=identity, M0_full=int(b["event"]), R_full=int(v["event"]),
                                       M0_duration=int(b["duration"]), R_duration=int(v["duration"]), followup=int(v["followup"]),
                                       M0_partial=float(b["partial_recovery"]), R_partial=float(v["partial_recovery"])))
        ba, br = control_row["total_approved"], control_row["total_reviewed"]
        va, vr = variant_row["total_approved"], variant_row["total_reviewed"]
        numerator = (va - ba) / br if br and vr else None
        denominator = va * (1 / vr - 1 / br) if br and vr else None
        if numerator is not None:
            assert abs(numerator + denominator - (va / vr - ba / br)) < 1e-12
        decompositions.append(dict(**keyfields, M0_approved=ba, R_approved=va, M0_reviewed=br, R_reviewed=vr,
                                   delta_approved=va - ba, delta_reviewed=vr - br,
                                   RP_numerator_effect=numerator, RP_denominator_effect=denominator,
                                   R_only_feedback_approved=r_only_approved, R_only_feedback_rejected=r_only_rejected,
                                   M0_only_feedback_approved=m0_only_approved,
                                   decomposition="First change approvals at baseline denominator, then change denominator holding R approvals; algebra, not causal attribution"))
        for deferred in variant["deferrals"]:
            target_rights = {tuple(p) for p in deferred["active_target_permissions"]}
            deferred["target_permissions_covered_by_M0_same_batch"] = sorted(target_rights & base["after"][deferred["batch"]])
            deferred["target_permissions_in_final_R_loss_vs_M0"] = sorted(target_rights & lost)
    write_csv(output / f"{stage}_review_changes.csv", review_changes)
    write_csv(output / f"{stage}_target_changes.csv", target_changes)
    write_csv(output / f"{stage}_review_precision_decomposition.csv", decompositions)
    write_gz(output / f"{stage}_permission_changes.json.gz", rights)
    write_json(output / f"{stage}_permission_examples.json", permission_examples)
    permission_summary = []
    for dataset in DOMAINS:
        selected = [r for r in rights if r["dataset"] == dataset]
        permission_summary.append(dict(dataset=dataset, profile="R",
                                       gained_right_occurrences=sum(len(r["gained_target_permissions"]) for r in selected),
                                       lost_right_occurrences=sum(len(r["lost_target_permissions"]) for r in selected)))
    write_csv(output / f"{stage}_permission_change_summary.csv", permission_summary)
    return (dict(review_changes=len(review_changes), permission_changes=permission_summary,
                 attribution_limit="Permission counts deduplicate within stream only; observational feedback differences are not causal saved-review estimates"),
            memory_rows, duplicate_ledger, deferred_ledger)


def analyze(output, rows, stage):
    output = Path(output)
    assert stage in {"dev", "pilot"}
    normalized = [normalize_row(output, row) for row in rows]
    normalized.sort(key=lambda r: (r["dataset"], r["seed"], r["strategy"], r["profile"]))
    seed_rows, summary = aggregate(normalized)
    write_json(output / f"{stage}_index.json", dict(rows=normalized))
    write_csv(output / f"{stage}_seed_metrics.csv", seed_rows)
    write_csv(output / f"{stage}_summary.csv", summary)
    comparisons(output, normalized, seed_rows, stage)
    mechanism, memory_rows, duplicates, deferred = paired_mechanisms(output, normalized, stage)
    write_csv(output / f"{stage}_memory_stream_metrics.csv",
              [{k: json.dumps(v, sort_keys=True) if isinstance(v, dict) else v for k, v in row.items()} for row in memory_rows])
    numeric_keys = [k for k in memory_rows[0] if k not in {"dataset", "seed", "strategy", "profile", "reopens"}]
    groups = defaultdict(list)
    for row in memory_rows:
        groups[row["dataset"], row["seed"], row["profile"]].append(row)
    memory_seed_rows = [dict(dataset=dataset, seed=seed, profile=profile,
                             **{key: statistics.mean(r[key] for r in rs) for key in numeric_keys})
                        for (dataset, seed, profile), rs in sorted(groups.items())]
    write_csv(output / f"{stage}_memory_seed_metrics.csv", memory_seed_rows)
    groups = defaultdict(list)
    for row in memory_seed_rows:
        groups[row["dataset"], row["profile"]].append(row)
    memory_summary = []
    for (dataset, profile), rs in sorted(groups.items()):
        physical = [r for r in memory_rows if r["dataset"] == dataset and r["profile"] == profile]
        memory_summary.append(dict(dataset=dataset, profile=profile,
                                   **{key: statistics.mean(r[key] for r in rs) for key in numeric_keys},
                                   **{"pooled_" + key: sum(r[key] for r in physical) for key in numeric_keys if not key.endswith("seconds")}))
    write_csv(output / f"{stage}_memory_summary.csv", memory_summary)
    outcome = decision(output, summary, seed_rows, memory_seed_rows, stage)
    write_csv(output / f"{stage}_duplicate_review_ledger.csv", duplicates)
    write_gz(output / f"{stage}_deferred_proposals.json.gz", deferred)
    write_csv(output / f"{stage}_deferred_proposals.csv",
              [{k: json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else v for k, v in r.items()} for r in deferred])
    write_json(output / f"{stage}_mechanism_analysis.json", mechanism)
    phases, semantic_rows, memory_stats_rows = [], [], []
    memory_by = {(r["dataset"], r["seed"], r["strategy"], r["profile"]): r for r in memory_rows}
    for row in normalized:
        folder = output / row["folder"]
        batches = read_csv(folder / "batch_metrics.csv")
        offline = json.loads((folder / "offline_diagnostic.json").read_text())
        keyfields = dict(dataset=row["dataset"], seed=row["seed"], strategy=row["strategy"], profile=row["profile"])
        phases.append(dict(**keyfields,
                           **{key: sum(float(batch[key]) for batch in batches) for key in
                              ["preparation_seconds", "triage_seconds", "mining_seconds", "scoring_seconds", "review_seconds",
                               "compaction_seconds", "evaluation_seconds", "diagnostic_seconds"]},
                           observation_seconds=row.get("observation_seconds", 0),
                           offline_operational_verification_seconds=offline["offline_verification_seconds"],
                           offline_memory_analysis_seconds=memory_by[row["dataset"], row["seed"], row["strategy"], row["profile"]]["offline_memory_analysis_seconds"],
                           caveat="Concurrent instrumented quality runs; memory/trace overhead may already be inside engine phase windows; do not add it again or infer speedup"))
        main_cache = row["semantic_cache"]
        semantic_rows.append(dict(**keyfields, main_cache_requests=main_cache["hits"] + main_cache["misses"],
                                  main_cache_hits=main_cache["hits"], main_cache_misses=main_cache["misses"],
                                  main_cache_evictions=main_cache["evictions"],
                                  scope="Main engine cache includes shared reference/evaluation/simulated-review work; independent audit caches excluded"))
        stats = row.get("review_memory_stats", {})
        memory_stats_rows.append(dict(**keyfields, memory_enabled=row["profile"] == "R", **stats))
    write_csv(output / f"{stage}_phase_costs.csv", phases)
    write_csv(output / f"{stage}_semantic_calls.csv", semantic_rows)
    write_csv(output / f"{stage}_memory_costs.csv", memory_stats_rows)
    return outcome


def timing_analysis(output, rows):
    output = Path(output)
    groups = defaultdict(list)
    for row in rows:
        groups[row["dataset"], row["seed"], row["method"]].append(row["wall_seconds"])
    medians = [dict(dataset=dataset, seed=seed, profile=profile, median_seconds=statistics.median(values), repeats=len(values))
               for (dataset, seed, profile), values in sorted(groups.items())]
    write_csv(output / "timing_seed_medians.csv", medians)
    ratios = []
    for dataset in DOMAINS:
        values = [statistics.median(times) / statistics.median(groups[dataset, seed, "M0"])
                  for (ds, seed, profile), times in groups.items() if ds == dataset and profile == "R"]
        arr = np.log(values)
        rng = np.random.default_rng(42)
        draws = np.exp(arr[rng.integers(0, len(arr), size=(10000, len(arr)))].mean(axis=1))
        ratios.append(dict(dataset=dataset, profile="R", ratio=float(np.exp(arr.mean())),
                           ci_low=float(np.quantile(draws, .025)), ci_high=float(np.quantile(draws, .975)), seeds=len(values)))
    write_csv(output / "timing_ratios.csv", ratios)


def report(output):
    output = Path(output)
    dev = json.loads((output / "dev_decision.json").read_text())
    pilot_exists = (output / "pilot_decision.json").exists()
    pilot = json.loads((output / "pilot_decision.json").read_text()) if pilot_exists else None
    final_stage = "pilot" if pilot_exists else "dev"
    conclusion = ("R đủ điều kiện đề xuất một vòng xác nhận độc lập; chưa đổi mặc định."
                  if pilot and pilot["eligible"] else
                  "R chưa đạt cửa chất lượng pilot; giữ M0." if pilot else
                  "Dừng ở dev vì R chưa đạt cửa đi tiếp; giữ M0." if not dev["proceed"] else
                  "Dev đạt cửa đi tiếp; pilot trên seed mới chưa hoàn tất.")
    lines = ["# Pilot bộ nhớ rejection trong workflow M0", "", "**Kết luận:** " + conclusion, "",
             "R chỉ trì hoãn proposal có cùng NewAllow đã bị từ chối, trong batch nhận rejection và một batch kế tiếp, nếu chưa có thêm quyền demand promoted mới. Từ b+2 được xét lại; NewAllow/catalogue thay đổi hoặc demand mới mở lại sớm. Rejection của cả proposal không gán nhãn âm cho quyền riêng lẻ.", "",
             "M0/R dùng cùng bộ sinh, AHP, normalization, grammar, K=10 và compaction. Các thay đổi nằm trong bản thử nghiệm riêng. Không chạy confirmation và không tự thay mặc định."]
    for stage in ["dev"] + (["pilot"] if pilot_exists else []):
        decision_row = dev if stage == "dev" else pilot
        summary = read_csv(output / f"{stage}_summary.csv")
        memory = read_csv(output / f"{stage}_memory_summary.csv")
        lines += ["", "## " + ("Dev trên seed31001–31006" if stage == "dev" else "Pilot trên sáu seed mới"), "",
                  "| Domain | Profile | Full | Permission | RP | Approved/reviewed pooled | RMST H=3 | WSC |",
                  "|---|---|---:|---:|---:|---:|---:|---:|"]
        for row in summary:
            percent = lambda key: "NA" if row[key] in {"", None} else f"{100 * float(row[key]):.3f}%"
            scalar = lambda key: "NA" if row[key] in {"", None} else f"{float(row[key]):.3f}"
            lines.append(f"| {row['dataset']} | {row['profile']} | {percent('heldout_recovery_rate')} | {percent('target_coverage_micro')} | {percent('review_precision')} | {row['pooled_approved']}/{row['pooled_reviewed']} | {scalar('rmst_h3')} | {scalar('final_policy_wsc')} |")
        lines += ["", "Tỷ lệ chính là mean strategy trong seed rồi mean sáu seed; pooled ratios/counts nằm riêng trong summary. Hai holdout là số yêu cầu; target delta rỗng không được tính là thành công.", "",
                  f"Δ permission eDocument: **{decision_row['edocument_permission_gain_pp']:+.3f} điểm phần trăm**; dương ở {decision_row['positive_edocument_seeds']}/6 seed. Số seed eDocument giảm review trùng đúng định nghĩa: {decision_row['duplicate_reduction_seeds']}/6.", "",
                  "| Domain | Full không giảm | Permission không giảm | RP không giảm | RMST không tăng |",
                  "|---|---|---|---|---|"]
        for dataset, guards in decision_row["guards"].items():
            lines.append("| " + dataset + " | " + " | ".join("Đạt" if guards[key] else "Không đạt" for key in ["full", "permission", "RP", "RMST"]) + " |")
        if stage == "dev":
            lines += ["", "Cửa dev yêu cầu giảm review trùng ở ít nhất hai seed eDocument, mean permission eDocument tăng và toàn bộ guard đạt. **Đi tiếp: " + str(decision_row["proceed"]) + ".**"]
        else:
            lines += ["", "Cửa pilot yêu cầu gain permission eDocument ≥1pp và dương ≥4/6 seed, cùng toàn bộ guard. **Đủ điều kiện: " + str(decision_row["eligible"]) + ".**"]
        lines += ["", "| Domain | Profile | Review trùng rejection pooled | Trì hoãn: số lần kiểm tra | Proposal trì hoãn phân biệt | Proposal hợp lệ bị trì hoãn |",
                  "|---|---|---:|---:|---:|---:|"]
        for row in memory:
            lines.append(f"| {row['dataset']} | {row['profile']} | {float(row['pooled_repeated_rejection_reviews']):g} | {float(row['pooled_deferral_inspections']):g} | {float(row['pooled_distinct_deferred_proposals']):g} | {float(row['pooled_valid_distinct_deferred_proposals']):g} |")
        lines += ["", "Review trùng được dựng lại tại từng feedback thực nhận: cùng NewAllow với rejection trước, trong b..b+1, chưa thêm quyền demand promoted thuộc NewAllow. Proposal trì hoãn phân biệt theo batch/candidate/tập NewAllow; không đếm lại do kiểm tra nhiều lần. Lịch sử M0 vẫn nhận feedback thật và có thể gia hạn rejection: đây là so sánh trajectory thực tế, không phải mô phỏng số feedback chắc chắn tiết kiệm.", "",
                  f"- [Từng seed]({stage}_seed_metrics.csv), [paired CI thăm dò]({stage}_paired_confidence_intervals.csv), [mọi regression]({stage}_all_regressions.csv).",
                  f"- [Review thay đổi]({stage}_review_changes.csv), [phân rã numerator/denominator RP]({stage}_review_precision_decomposition.csv), [rejection lặp]({stage}_duplicate_review_ledger.csv).",
                  f"- [Proposal bị trì hoãn và nhãn ghép hậu kiểm]({stage}_deferred_proposals.csv), [target thay đổi]({stage}_target_changes.csv), [quyền tăng/mất]({stage}_permission_changes.json.gz)."]
    final_summary = read_csv(output / f"{final_stage}_summary.csv")
    final_by = {(r["dataset"], r["profile"]): r for r in final_summary}
    lines += ["", "## Feedback thực nhận và RP", "",
              "| Domain | Δ approvals pooled | Δ reviewed pooled | Giải thích |", "|---|---:|---:|---|"]
    for dataset in DOMAINS:
        b, v = final_by[dataset, "M0"], final_by[dataset, "R"]
        da = int(v["pooled_approved"]) - int(b["pooled_approved"])
        dr = int(v["pooled_reviewed"]) - int(b["pooled_reviewed"])
        explanation = "approval tăng" if da > 0 else "approval không tăng"
        if dr < 0:
            explanation += "; reviewed giảm, cần đọc riêng tác dụng mẫu số"
        lines.append(f"| {dataset} | {da:+d} | {dr:+d} | {explanation} |")
    lines += ["", "Phân rã RP từng stream dùng thứ tự cố định: đổi approvals tại denominator M0, rồi đổi denominator giữ approvals R. Đây là đẳng thức đại số, không phải quy kết nhân quả. Mean các thành phần theo strategy/seed khớp mean ΔRP; pooled được báo riêng.", "",
              "Lượt feedback khác nhau được ghép theo stream/batch/candidate ID, không đếm thay đổi thứ tự của candidate được cả hai profile review như một lượt mới:", "",
              "| Domain | Chỉ M0 review (approved) | Chỉ R review (approved) | Chỉ R: cùng policy đầu batch | Chỉ R: cùng pool ID đầu batch | Chỉ R: toàn bộ review input trùng |",
              "|---|---:|---:|---:|---:|---:|"]
    changed_reviews = read_csv(output / f"{final_stage}_review_changes.csv")
    for dataset in DOMAINS:
        rs = [r for r in changed_reviews if r["dataset"] == dataset]
        only_m0 = [r for r in rs if r["M0_reviewed"] == "True" and r["R_reviewed"] == "False"]
        only_r = [r for r in rs if r["R_reviewed"] == "True" and r["M0_reviewed"] == "False"]
        m0_approved = sum(r["M0_outcome"] == "approved" for r in only_m0)
        r_approved = sum(r["R_outcome"] == "approved" for r in only_r)
        matched = [sum(r[key] == "True" for r in only_r) for key in
                   ["same_policy_before_review", "same_candidate_ID_pool", "same_observable_review_input"]]
        lines.append(f"| {dataset} | {len(only_m0)} ({m0_approved}) | {len(only_r)} ({r_approved}) | {matched[0]} | {matched[1]} | {matched[2]} |")
    lines += ["", "Cùng pool ID chưa bảo đảm cùng features/ranking; cột toàn bộ input còn yêu cầu policy, tập demand và danh sách candidate ban đầu kèm features/score trùng nhau. Ngay cả khi đầu batch trùng, các approval trong batch có thể làm hai trajectory phân kỳ. Các số trên mô tả feedback đã chuyển sang candidate nào và được approved bao nhiêu, không được gọi là số feedback tiết kiệm có quan hệ nhân quả sau khi trajectory khác nhau.", "",
              "## Quyền phục hồi thêm và bị bỏ lỡ", "",
              "| Domain | Lượt quyền tăng | Lượt quyền mất |", "|---|---:|---:|"]
    for row in read_csv(output / f"{final_stage}_permission_change_summary.csv"):
        lines.append(f"| {row['dataset']} | {row['gained_right_occurrences']} | {row['lost_right_occurrences']} |")
    examples = json.loads((output / f"{final_stage}_permission_examples.json").read_text())
    examples.sort(key=lambda r: (r["dataset"] != "edocument", r["dataset"], r["seed"], r["strategy"], r["kind"]))
    for kind in ["gained", "lost"]:
        example = next((e for e in examples if e["kind"] == kind), None)
        if example:
            label = "phục hồi thêm" if kind == "gained" else "bỏ lỡ so M0"
            lines += ["", f"- Ví dụ **{label}**: {example['dataset']}, seed{example['seed']}, {example['strategy']}, quyền `{list(example['permission'])}`, target {example['target_ids']}. Profile {example['witness_profile']} cấp lần đầu ở batch{example['batch']} qua `{example['candidate_id']}`. Rule và các ví dụ đầy đủ ở [{final_stage}_permission_examples.json]({final_stage}_permission_examples.json)."]
    deferred = gz(output / f"{final_stage}_deferred_proposals.json.gz")
    valid = sorted([r for r in deferred if r["valid_at_deferral"]], key=lambda r: (r["dataset"] != "edocument", r["dataset"], r["seed"], r["strategy"], r["batch"], r["candidate_id"]))
    if valid:
        example = valid[0]
        lines += ["", f"Có {len(valid)} proposal hợp lệ tại thời điểm bị trì hoãn. Ví dụ {example['dataset']}, seed{example['seed']}, {example['strategy']}, batch{example['batch']}, `{example['candidate_id']}`: {len(example['target_permissions_not_covered_end_of_batch'])} quyền target của proposal chưa được phủ cuối batch và {len(example['target_permissions_missing_final'])} quyền còn thiếu cuối stream. Đây là quan sát hậu kiểm; phải đọc cùng target/review ledger để đánh giá độ trễ, không tự coi mọi thiếu hụt là do bộ nhớ gây ra."]
    else:
        lines += ["", "Không quan sát proposal hợp lệ bị trì hoãn trong cohort này; không suy ra cơ chế an toàn với mọi thay đổi quyền. Fixture activation sau rejection vẫn kiểm tra nguy cơ chậm một batch."]
    lines += ["", "Số quyền được khử trùng trong từng stream rồi mới cộng; các lượt quyền giữa stream không phải quan sát nghiệp vụ độc lập. Review khác nhau sau khi policy phân kỳ không được gọi là feedback thay thế có quan hệ nhân quả.", "",
              "## Chi phí và kiểm chứng", ""]
    if (output / "timing_index.json").exists():
        lines += ["Đã đo serial M0/R trên ba seed mới đầu, tail, ba domain:18 warm-up và126 phép đo. [Timing ratios](timing_ratios.csv) được báo riêng; không ghép panel này thành Pareto runtime của toàn cohort chất lượng."]
    else:
        lines += ["Không chạy timing serial vì chưa có profile qua cửa chất lượng pilot. Chi phí quality chạy đồng thời và có instrumentation chỉ mô tả hoạt động, không dùng tuyên bố speedup."]
    memory_cost = read_csv(output / f"{final_stage}_memory_costs.csv")
    phase_cost = read_csv(output / f"{final_stage}_phase_costs.csv")
    lines += ["", "Chi phí quan sát được: lookup và thời gian là mean mỗi stream R; payload là max trong cohort. Thời gian review là mean mỗi stream, có instrumentation và chạy đồng thời:", "",
              "| Domain | Semantic lookups bộ nhớ/stream R | Memory overhead (ms/stream R) | Peak retained payload (KiB) | Review M0→R (s/stream) |",
              "|---|---:|---:|---:|---:|"]
    for dataset in DOMAINS:
        stats = [r for r in memory_cost if r["dataset"] == dataset and r["profile"] == "R"]
        # Missing enabled-memory measurements are not silently filled by zero.
        assert stats and all(r.get("semantic_lookups") not in {"", None} and
                             r.get("memory_seconds") not in {"", None} and
                             r.get("peak_payload_bytes_estimate") not in {"", None} for r in stats)
        lookups = statistics.mean(float(r["semantic_lookups"]) for r in stats)
        milliseconds = 1000 * statistics.mean(float(r["memory_seconds"]) for r in stats)
        peak_kib = max(float(r["peak_payload_bytes_estimate"]) for r in stats) / 1024
        times = {profile: statistics.mean(float(r["review_seconds"]) for r in phase_cost
                                         if r["dataset"] == dataset and r["profile"] == profile)
                 for profile in PROFILES}
        lines.append(f"| {dataset} | {lookups:.1f} | {milliseconds:.3f} | {peak_kib:.3f} | {times['M0']:.3f}→{times['R']:.3f} |")
    lines += ["", f"- [Chi phí từng phase và hậu kiểm riêng]({final_stage}_phase_costs.csv), [semantic calls/cache chính]({final_stage}_semantic_calls.csv), [lookup/thời gian/bộ nhớ rejection]({final_stage}_memory_costs.csv).",
              "- Cache chính chứa cả semantic checks bắt buộc của thuật toán và reference/evaluation/reviewer mô phỏng dùng chung cache; không coi toàn bộ là chi phí riêng generator. Hậu kiểm độc lập dùng cache khác. Thời gian memory/trace có thể đã nằm trong phase engine, không cộng lại để tạo tổng. Payload memory là ước lượng Python, không phải process RSS."]
    for filename, label in [("dev_protocol.json", "Protocol dev"), ("pilot_protocol.json", "Protocol khóa trước seed mới"),
                            ("seed_registry.json", "Seed registry"), ("regression_audit.json", "Baseline54 ô"),
                            ("historical_m0_audit.json", "M0 khớp54 trace lịch sử"),
                            ("local_global_verification.json", "Local/global18 cặp"),
                            ("common_input_verification.json", "Pool/features/ranking chung đầu vào"),
                            ("unit_tests.log", "Unit tests")]:
        if (output / filename).exists():
            lines.append(f"- [{label}]({filename}).")
    lines.append("- [Audit bàn giao độc lập](independent_delivery_audit.json).")
    lines += ["", "Ba catalogue cố định, log sinh/phát lại và perfect simulated reviewer. Bộ nhớ không học nhãn từng quyền từ rejection. Không kết luận cho production logs, reviewer người hoặc entity mới; không tuning lại thời hạn, seed, domain hay ngưỡng bằng kết quả dev/pilot.", "",
              "Giảm review lặp mà recovery không tăng được ghi nhận là hiệu quả review, không phải tăng khả năng khai phá. Pilot dừng tại báo cáo; mọi case giảm được giữ nguyên."]
    (output / "BAO_CAO_PILOT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
