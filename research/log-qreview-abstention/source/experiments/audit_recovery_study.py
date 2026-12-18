"""Independent saved-artifact checks, including event truth and target coverage."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import traceback
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.abac_parser import Constraint, parse_abac_file
from src.incremental.policy import PolicyRule, SemanticCache


def digest(b):
    return hashlib.sha256(b).hexdigest()


def decode(raw):
    return PolicyRule(raw["rule_id"], tuple((k, frozenset(v)) for k,v in raw["subject_conditions"]),
                      tuple((k, frozenset(v)) for k,v in raw["object_conditions"]),
                      frozenset(raw["actions"]), tuple(Constraint(**c) for c in raw["constraints"]), raw["source"])


def load_csv(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def audit(output,stages=None):
    checked_sources = set()
    tapes_checked = set()
    catalogs = {}
    rows, failures = [], []
    for path in sorted((output/"runs").glob("*/*/*/summary.json")):
        r = json.loads(path.read_text())
        if stages and r["stage"] not in stages:
            continue
        try:
            source_hash = r["source_sha256"]
            if source_hash not in checked_sources:
                m = json.loads((output/"manifests"/(source_hash+".json")).read_text())
                assert digest(json.dumps(m["source_files"],sort_keys=True).encode()) == source_hash
                with zipfile.ZipFile(output/"source_snapshots"/(source_hash+".zip")) as z:
                    assert z.testzip() is None
                    assert all(digest(z.read(name)) == h for name,h in m["source_files"].items())
                checked_sources.add(source_hash)
            folder = output/r["folder"]
            for name,h in r.get("artifact_hashes",{}).items():
                assert digest((folder/name).read_bytes()) == h, name
            dataset = r["dataset"]
            dataset_path = ROOT/"datasets/abac-datasets"/(dataset+".abac")
            assert digest(dataset_path.read_bytes()) == r["dataset_sha256"]
            if dataset not in catalogs:
                users,objects,raw = parse_abac_file(dataset_path)
                catalogs[dataset] = users, objects, [PolicyRule.from_abac_rule(x) for x in raw]
            users,objects,all_rules = catalogs[dataset]
            cache = SemanticCache()
            added_ids = {str(c["rule_id"]) for c in r["changes"]}
            initial = [x for x in all_rules if x.rule_id not in added_ids]
            by_id = {x.rule_id:x for x in all_rules}
            truth = []
            for batch in range(r["batches"]):
                rules = initial+[by_id[str(c["rule_id"])] for c in r["changes"] if c["request_offset"]<=batch*120]
                truth.append(cache.policy(rules,users,objects))
            tape = json.loads((output/r["tape_path"]).read_text())
            assert digest(json.dumps(tape,sort_keys=True,separators=(",",":")).encode()) == r["request_sha256"]
            if r["request_sha256"] not in tapes_checked:
                assert len(tape)==r["total"] and [x["index"] for x in tape]==list(range(len(tape)))
                assert all(x["truth_permit"] == ((x["subject"],x["object"],x["action"]) in truth[x.get("logical_batch",x["index"]//120)]) for x in tape)
                tapes_checked.add(r["request_sha256"])
            config = json.loads((folder/"config.json").read_text())
            assert digest(json.dumps(config,sort_keys=True).encode())==r["pipeline_sha256"]
            batches = load_csv(folder/"batch_metrics.csv")
            assert sum(int(b["records"]) for b in batches)==r["total"]
            assert all(0<=int(b["approved"])<=int(b["reviewed"])<=config["review_top_k"] for b in batches)
            assert sum(int(b["approved"]) for b in batches)==r["total_approved"]
            assert sum(int(b["reviewed"]) for b in batches)==r["total_reviewed"]
            final = [decode(x) for x in json.loads((folder/"final_policy.json").read_text())]
            final_sem = cache.policy(final,users,objects)
            assert final_sem <= truth[-1]
            assert sum(x.complexity for x in final)==r["final_policy_wsc"]
            protected = {x.canonical_key for x in initial}
            assert protected <= {x.canonical_key for x in final}
            policies_path = folder/"batch_policies.json"
            if policies_path.exists():
                policies = json.loads(policies_path.read_text())
                assert len(policies)==r["batches"]
                for batch,raw in enumerate(policies):
                    rules = [decode(x) for x in raw]
                    assert cache.policy(rules,users,objects) <= truth[batch]
                    assert len(rules)==int(batches[batch]["policy_rules"])
                    if "policy_wsc" in batches[batch]:
                        assert sum(x.complexity for x in rules)==int(batches[batch]["policy_wsc"])
                    assert protected <= {x.canonical_key for x in rules}
            targets = load_csv(folder/"targets.csv")
            deltas=[]
            for target in targets:
                rule = by_id[target["rule_id"]]
                activation = int(target["activation"])
                before = truth[activation-1] if activation else cache.policy(initial,users,objects)
                delta = cache.rule(rule,users,objects)-before
                deltas.append(delta)
                assert len(delta)==int(target["delta_size"])
                observed = {(x["subject"],x["object"],x["action"]) for x in tape
                            if x.get("logical_batch",x["index"]//120)>=activation and x["truth_permit"]} & delta
                assert len(observed)==int(target["observed_unique"])
                assert abs(len(delta&final_sem)/len(delta)-float(target["partial_recovery"]))<1e-12
                assert len(delta-final_sem)==int(target["residual_permissions"])
                assert int(delta<=final_sem)==int(target["event"])
                trace_path = folder/"holdout_trace.csv"
                if trace_path.exists():
                    traces=[t for t in load_csv(trace_path) if t["rule_id"]==target["rule_id"]]
                    for t in traces:
                        batch=int(t["batch_id"])
                        seen={(x["subject"],x["object"],x["action"]) for x in tape
                              if activation<=x.get("logical_batch",x["index"]//120)<=batch and x["truth_permit"]} & delta
                        assert int(t["cumulative_observed_unique"])==len(seen)
            if deltas:
                macro=sum(len(d&final_sem)/len(d) for d in deltas)/len(deltas)
                union=set().union(*deltas)
                assert abs(r["target_coverage_macro"]-macro)<1e-12
                assert abs(r["target_coverage_micro"]-len(union&final_sem)/len(union))<1e-12
                assert r["target_residual_permissions"]==len(union-final_sem)
            else:
                assert r["target_coverage_macro"] is None and r["heldout_recovery_rate"] is None
                assert r["total_approved"]==0
            if "mining_seconds" in batches[0]:
                fields=("preparation_seconds","triage_seconds","mining_seconds","scoring_seconds",
                        "review_seconds","compaction_seconds","evaluation_seconds")
                assert all(abs(sum(float(b[f]) for f in fields)-float(b["processing_seconds"]))<1e-8 for b in batches)
            rows.append(r)
        except Exception as error:
            failures.append(dict(path=str(path.relative_to(output)),error=f"{type(error).__name__}: {error}",
                                 line=traceback.extract_tb(error.__traceback__)[-1].lineno))
    plans=[]
    for p in sorted((output/"plans").glob("*.json")):
        plan=json.loads(p.read_text())
        if stages and plan["stage"] not in stages:
            continue
        completed=sum(any(r["source_sha256"]==plan["source_sha256"] and r["stage"]==plan["stage"]
                          and all(r[k]==v for k,v in spec.items()) for r in rows)
                      for spec in plan["configurations"])
        plans.append(dict(plan=p.name,expected=len(plan["configurations"]),completed=completed))
    status="failed" if failures else "passed" if all(p["expected"]==p["completed"] for p in plans) else "incomplete"
    result=dict(status=status,checked_runs=len(rows),checked_source_snapshots=len(checked_sources),
                checked_tapes=len(tapes_checked),failures=failures,plans=plans,
                stages=sorted(stages) if stages else "all",
                auditor_sha256=digest(Path(__file__).read_bytes()))
    filename="audit_"+"_".join(sorted(stages))+".json" if stages else "audit.json"
    encoded=json.dumps(result,indent=2)+"\n"
    (output/filename).write_text(encoded)
    (output/"audits").mkdir(exist_ok=True)
    (output/"audits"/(digest(encoded.encode())+".json")).write_text(encoded)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--stages",nargs="+")
    args=parser.parse_args()
    result=audit(args.output.resolve(),args.stages)
    print(json.dumps(result,indent=2))
    if result["failures"]:
        raise SystemExit(1)
