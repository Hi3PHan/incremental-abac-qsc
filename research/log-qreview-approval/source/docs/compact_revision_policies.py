"""D4 ablation: exact action merging and conjunct simplification at final state.

This postprocessing experiment does not replace the policies used in the online
matrix. Equality is verified over the frozen entity catalog after every edit.
Initial policy rules are protected. New entities require re-verification.
"""
from dataclasses import asdict,replace
from pathlib import Path
import hashlib
import json
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT / "outputs/revision_20261014"
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT / "experiments"))
from run_revision import write_csv,write_json
from src.abac_parser import Constraint,parse_abac_file
from src.incremental.policy import PolicyRule,SemanticCache
from src.incremental.compaction import compact_semantically_subsumed


def decode_rule(raw):
    return PolicyRule(raw["rule_id"],tuple((k,frozenset(v)) for k,v in raw["subject_conditions"]),
        tuple((k,frozenset(v)) for k,v in raw["object_conditions"]),frozenset(raw["actions"]),
        tuple(Constraint(**c) for c in raw["constraints"]),raw["source"])


def compact_extended(rules,users,objects):
    cache=SemanticCache()
    before=cache.policy(rules,users,objects)
    merged=[]
    groups={}
    merge_count=drop_count=0
    for rule in rules:
        if rule.source!="accepted":
            merged.append(rule)
            continue
        key=(rule.subject_conditions,rule.object_conditions,tuple((c.u_attr,c.op,c.r_attr) for c in rule.constraints))
        if key in groups:
            index=groups[key]
            candidate=replace(merged[index],actions=merged[index].actions|rule.actions)
            assert cache.rule(candidate,users,objects)==cache.rule(merged[index],users,objects)|cache.rule(rule,users,objects)
            merged[index]=candidate
            merge_count+=1
        else:
            groups[key]=len(merged)
            merged.append(rule)
    for i,rule in enumerate(merged):
        if rule.source!="accepted":
            continue
        original=cache.rule(rule,users,objects)
        for side in ("subject_conditions","object_conditions"):
            index=0
            while index<len(getattr(rule,side)):
                conditions=getattr(rule,side)
                candidate=replace(rule,**{side:conditions[:index]+conditions[index+1:]})
                if not (candidate.subject_conditions or candidate.object_conditions or candidate.constraints):
                    index+=1
                    continue
                if cache.rule(candidate,users,objects)==original:
                    rule=candidate
                    drop_count+=1
                else:
                    index+=1
        merged[i]=rule
    compaction=compact_semantically_subsumed(merged,users,objects,semantic_cache=cache,union_subsumption=True)
    assert cache.policy(merged,users,objects)==before
    assert all(r in merged for r in rules if r.source!="accepted")
    return merged,dict(merged_rules=merge_count,removed_conjuncts=drop_count,
                       removed_subsumed=compaction.removed_count,semantic_equal=True)


def main():
    source_hash=json.loads((OUT / "manifest.json").read_text())["source_sha256"]
    catalogs={d:parse_abac_file(ROOT / "datasets/abac-datasets" / (d+".abac"))[:2]
              for d in ("university","workforce","edocument")}
    rows=[]
    for path in (OUT / "runs/validation").glob("*/summary.json"):
        row=json.loads(path.read_text())
        if row["source_sha256"]!=source_hash or row["maintenance"]!="local" or row["method"] not in {"baseline","selected"}:
            continue
        rules=[decode_rule(r) for r in json.loads((path.parent / "final_policy.json").read_text())]
        started=time.perf_counter()
        compacted,stats=compact_extended(rules,*catalogs[row["dataset"]])
        elapsed=time.perf_counter()-started
        rows.append(dict(dataset=row["dataset"],seed=row["seed"],method=row["method"],**stats,
                         wsc_before=sum(r.complexity for r in rules),wsc_after=sum(r.complexity for r in compacted),
                         rules_before=len(rules),rules_after=len(compacted),seconds=elapsed))
        write_json(OUT / "extended_compaction" / (path.parent.name+".json"),[asdict(r) for r in compacted])
    write_csv(OUT / "extended_compaction.csv",rows)
    write_json(OUT / "extended_compaction_manifest.json",dict(source_sha256=source_hash,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),runs=len(rows),
        scope="Post-hoc final-state D4 ablation; not substituted into online results; fixed-catalog semantics verified"))
    print(f"Compacted {len(rows)} final policies; all semantic invariants passed")


if __name__=="__main__":
    main()
