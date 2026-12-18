"""Freeze scientific choices after dev and exact efficient-review verification."""
import argparse
from dataclasses import asdict
from datetime import datetime,timezone
import json
from pathlib import Path
import statistics

from run_recovery_study import manifest,study_config,stable_hash,write_json,DATASETS,DEV,CONFIRM


METHODS=["baseline","selected","union","efficient_simplified_generalize","efficient_simplified_generalize_compact"]


def scientific_files(m):
    return {k:v for k,v in m["source_files"].items() if k.startswith("src/") or k.endswith(".yaml")
            or k=="experiments/run_revision.py"}


def freeze(output):
    m=manifest(output)
    target=output/"frozen_protocol.json"
    if target.exists():
        old=json.loads(target.read_text())
        if old["source_sha256"]!=m["source_sha256"]:
            raise RuntimeError("a freeze exists for another source; preserve it and the unused/used cohort history")
        return old
    if any((output/"runs/confirmation").glob("*/*/summary.json")):
        raise RuntimeError("confirmation has already been inspected; cannot preregister retroactively")
    old_source="55ad00056fd7ac9fa624a8f064a9d69a88211b4fce12b5330305e6003094bd56"
    old=[json.loads(p.read_text()) for p in (output/"runs/dev"/old_source[:12]).glob("*/summary.json")]
    # Analysis/reporting scripts may be added after verification. Require the
    # exact scientific code/config generator instead of rerunning an algorithm
    # because an unrelated report file changed.
    eligible=[]
    for f in (output/"manifests").glob("*.json"):
        vm=json.loads(f.read_text())
        if scientific_files(vm)==scientific_files(m):
            group=[json.loads(p.read_text()) for p in (output/"runs/verification"/vm["source_sha256"][:12]).glob("*/summary.json")]
            if len(group)==90:eligible.append((f.stat().st_mtime,vm["source_sha256"],group))
    if not eligible:raise RuntimeError("no complete verification cohort for the current scientific code")
    _,verification_source,new=max(eligible,key=lambda x:x[0])
    if len(old)!=180 or len(new)!=90:
        raise RuntimeError(f"incomplete dev/equivalence matrices: {len(old)}/180, {len(new)}/90")
    equivalence=[]
    for row in new:
        assert row["pipeline_sha256"]==stable_hash(asdict(study_config(row["dataset"],row["method"],False)))
        original=next(r for r in old if all(r[k]==row[k] for k in ("dataset","strategy","seed"))
                      and r["method"]==row["method"].removeprefix("efficient_"))
        assert row["request_sha256"]==original["request_sha256"]
        assert json.loads((output/row["folder"]/"batch_policies.json").read_text())==json.loads((output/original["folder"]/"batch_policies.json").read_text())
        for k in ("total_reviewed","total_approved","heldout_recovery_rate","target_coverage_macro","final_policy_wsc"):
            assert row[k]==original[k],(k,row["dataset"],row["seed"])
        equivalence.append(dict(dataset=row["dataset"],strategy=row["strategy"],seed=row["seed"],method=row["method"],all_batch_policies_equal=True))
    gate=[]
    for ds in DATASETS:
        for strategy in ("tail","diverse","random"):
            base=[r for r in old if r["dataset"]==ds and r["strategy"]==strategy and r["method"]=="selected"]
            revised=[r for r in old if r["dataset"]==ds and r["strategy"]==strategy and r["method"]=="simplified_generalize_compact"]
            delta=statistics.mean(r["heldout_recovery_rate"] for r in revised)-statistics.mean(r["heldout_recovery_rate"] for r in base)
            assert delta>=0,(ds,strategy,"dev regression")
            gate.append(dict(dataset=ds,strategy=strategy,dev_delta_recovery=delta))
    verification_audit=json.loads((output/"audit_verification.json").read_text())
    assert verification_audit["status"]=="passed" and verification_audit["checked_runs"]==90
    result=dict(frozen_at_utc=datetime.now(timezone.utc).isoformat(),source_sha256=m["source_sha256"],
        commit=m["commit"],scientific_source_files=scientific_files(m),verification_source_sha256=verification_source,
        methods=METHODS,seeds=CONFIRM,datasets=list(DATASETS),strategies=["tail","diverse","random"],
        total=960,batch_size=120,top_k=10,holdouts=2,expected_runs=450,
        pipelines={ds:{method:stable_hash(asdict(study_config(ds,method,False))) for method in METHODS} for ds in DATASETS},
        selection="Fixed simplified-generalization R and online-compacted R+C; efficient review verified identical. No tuning on 401–410.",
        dev_source_sha256=old_source,dev_gates=gate,uncertainty="Paired seed-cluster bootstrap within dataset/strategy; no independent-domain inference.",
        primary_comparison="R+C versus selected, report each dataset and strategy and equal-strategy dataset averages",
        primary_metrics=["heldout_recovery_rate","target_coverage_macro","final_policy_wsc"],
        secondary_metrics=["review_precision","total_reviewed","RMST/common horizon","runtime"],
        rope=dict(recovery_absolute=0.05,wsc_relative=0.05,runtime_relative=0.05),
        bayesian=dict(implementation="baycomp 1.0.3 SignedRankTest",samples=50000,prior_strength=0.5,prior_location=0,random_state=271828,
                      units="one strategy-average paired gain per request seed in a fixed policy domain"),
        acceptance="Safety mandatory; no silent cap/timeout. Require nonnegative dataset-mean full-recovery differences for a common recovery-priority recommendation, and report CI uncertainty and every stratum/seed loss. RP/time regressions are explicit trade-offs and prevent an all-metrics-superiority claim; retain every baseline.",
        missing_targets="Recovery is undefined for zero observable deltas. Pairwise comparisons omit those matched seeds; equal-strategy recovery averages require every strategy defined in that seed. Report eligibility and effective n; retain WSC/time and no-change controls.",
        constraints="Perfect oracle, static mining, fixed catalog and three policy domains; full recovery is not permission recall.")
    write_json(output/"efficient_review_equivalence.json",dict(status="passed",pairs=equivalence))
    write_json(target,result)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",type=Path,required=True)
    args=p.parse_args();r=freeze(args.output.resolve());print(r["source_sha256"],r["expected_runs"],"confirmation configurations frozen")
