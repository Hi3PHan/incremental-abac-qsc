"""Transfer check for A2 on already viewed populations; no confirmation claim."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.research.baselines import author_permissions
from src.research.evaluate import Evaluator
from src.research.io import rule_from_json,rule_json
from src.research.log_adapter import load_catalogue,file_hash
from src.research.parser import parse
from src.research.relational_refinement import simplify_verified,policy_complexity
from src.research.reporting import oral_catalogue_text,oral_rules_text
from experiments.evaluate_relational_population_transfer import rebind_guards,semantic_metrics
from experiments.run_relational_log_ab import write_json


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('multi_population',type=Path)
    ap.add_argument('--output',type=Path,required=True);args=ap.parse_args();out=args.output.resolve();base=args.multi_population.resolve()
    if out.exists():raise ValueError('use new output folder')
    write_json(out/'manifest.json',dict(kind='A2_development_population_transfer',source_manifest_sha256=file_hash(base/'manifest.json'),
        variants=['frozen_baseline','verified_simplification'],scope='same historically viewed populations as the multi-population development study',
        independent_test=False,selection='no target-based reselection',code_sha256=file_hash(Path(__file__))))
    frozen=[];models=[]
    for family in ['eWorkforce','e-doc']:
        target=load_catalogue(base/'data'/family/'population_2.json')
        for count in [1,2]:
            source_folder=base/'training'/family/f'{count}_populations';source=load_catalogue(source_folder/'graph.json')
            for method in ['A','B']:
                policy=source_folder/method/'learned/policy.json';original=[rule_from_json(r) for r in json.loads(policy.read_text())['rules']]
                reduced,report,trace=simplify_verified(original,source);e=Evaluator(source)
                if e.policy(original)!=e.policy(reduced):raise ValueError('source equivalence failed')
                folder=out/'frozen'/family/f'{count}_populations'/method
                write_json(folder/'policy.json',dict(rules=[rule_json(r) for r in reduced]))
                write_json(folder/'transformation_trace.json',trace);write_json(folder/'simplification.json',report)
                frozen.append(dict(family=family,train_populations=count,method=method,source_policy_sha256=file_hash(policy),
                    transformed_policy_sha256=file_hash(folder/'policy.json'),wsc_before=sum(r.wsc for r in original),wsc_after=sum(r.wsc for r in reduced),
                    checks=report['checks'],permissions_preserved=True,status=report['status']))
                models.append((family,count,method,original,reduced,source,target))
    write_json(out/'frozen_models.json',frozen);rows=[]
    for family,count,method,original,reduced,source,target in models:
        truth_rules=parse(base/'namespace_checks'/family/'population_2/reference.oral').reference_rules;e=Evaluator(target);truth=e.policy(truth_rules)
        baseline=rebind_guards(original,source,target);rules=rebind_guards(reduced,source,target)
        folder=out/'evaluation'/family/f'{count}_populations'/method;folder.mkdir(parents=True)
        combined=folder/'combined.oral';combined.write_text(oral_catalogue_text(target)+oral_rules_text(rules))
        predicted=e.policy(rules);native,process=author_permissions(combined,'ORAL2',folder/'java',timeout=120)
        if e.permission_bits(native)!=predicted:raise ValueError('A2 Java mismatch')
        row=dict(family=family,train_populations=count,method=method,baseline=semantic_metrics(e.policy(baseline),truth,e.all_bits),
            simplified=semantic_metrics(predicted,truth,e.all_bits),target_grants_removed=(e.policy(baseline)&~predicted).bit_count(),
            target_grants_added=(predicted&~e.policy(baseline)).bit_count(),native_matched=True,
            training_complexity_before=policy_complexity(original,source),training_complexity_after=policy_complexity(reduced,source))
        rows.append(row);write_json(folder/'result.json',row)
    write_json(out/'results.json',rows);print(json.dumps(dict(transformations=len(frozen),evaluations=len(rows),native_checks=len(rows))))


if __name__=='__main__':main()
