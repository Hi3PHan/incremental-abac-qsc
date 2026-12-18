"""Validate and time the Cartesian evaluator versus indexed cached semantics.

This is a microbenchmark, not an end-to-end speedup claim. Each cold sample
includes index construction; warm lookup samples reuse the same rule cache.
"""
from __future__ import annotations
import argparse
from itertools import product
from pathlib import Path
import statistics
import sys
from time import perf_counter

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.incremental.evolution import EvolutionScenario
from src.incremental.policy import rule_matches, SemanticCache
from run_revision import write_csv, write_json, provenance


def cartesian(rule, users, objects):
    return {(u,o,a) for u,o,a in product(users,objects,rule.actions)
            if rule_matches(rule,users[u],objects[o],a)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=ROOT / "outputs/revision_20261014/semantics_benchmark")
    args=parser.parse_args()
    rows=[]
    characteristics=[]
    for dataset in ("university","workforce","edocument"):
        scenario=EvolutionScenario.from_abac_file(ROOT / "datasets/abac-datasets" / f"{dataset}.abac")
        rules=scenario.ground_truth_rules(7)
        expected=[cartesian(r,scenario.users,scenario.objects) for r in rules]
        cache=SemanticCache()
        actual=[cache.rule(r,scenario.users,scenario.objects) for r in rules]
        assert expected==actual, dataset
        characteristics.append(dict(dataset=dataset,subjects=len(scenario.users),objects=len(scenario.objects),
            actions=len(scenario.actions),rules=len(rules),static_rules=sum(not r.constraints for r in rules),
            relational_rules=sum(bool(r.constraints) for r in rules),
            mean_conditions=statistics.mean(len(r.subject_conditions)+len(r.object_conditions)+len(r.constraints) for r in rules),
            permission_count=len(set().union(*expected)),
            subject_attribute_values=len({(k,str(v)) for x in scenario.users.values() for k,v in x.items()}),
            object_attribute_values=len({(k,str(v)) for x in scenario.objects.values() for k,v in x.items()})))
        # Above equality evaluation also warms up each implementation.
        for repeat in range(5):
            for method in (("cartesian","indexed_cold","cache_warm") if repeat%2==0 else ("cache_warm","indexed_cold","cartesian")):
                start=perf_counter()
                if method=="cartesian":
                    result=[cartesian(r,scenario.users,scenario.objects) for r in rules]
                else:
                    active=SemanticCache() if method=="indexed_cold" else cache
                    result=[active.rule(r,scenario.users,scenario.objects) for r in rules]
                duration=perf_counter()-start
                assert result==expected
                rows.append(dict(dataset=dataset,method=method,repetition=repeat,seconds=duration))
        print(dataset, "verified", flush=True)
    write_csv(args.output / "runs.csv",rows)
    write_csv(args.output.parent / "dataset_characteristics.csv",characteristics)
    write_json(args.output / "manifest.json",provenance())


if __name__=="__main__":
    main()
