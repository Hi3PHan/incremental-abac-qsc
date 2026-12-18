"""Separate development study: one versus two disjoint-ID train populations."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.research.baselines import author_permissions
from src.research.evaluate import Evaluator,positions
from src.research.io import rule_json
from src.research.log_adapter import catalogue_document,file_hash,load_catalogue,read_log,scoped_observations
from src.research.model import Observation,Label
from src.research.parser import parse
from src.research.relational_populations import namespace_catalogue,namespace_rules,merge_catalogues
from src.research.reporting import oral_catalogue_text,oral_rules_text
from src.research.relational_refinement import coverage_report,policy_complexity
from experiments.run_relational_label_budget import fit_model
from experiments.run_relational_log_ab import write_json,write_log
from experiments.evaluate_relational_population_transfer import rebind_guards,semantic_metrics


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
    out=args.output.resolve()
    if out.exists():raise ValueError('use a new output folder')
    base=ROOT/'outputs/research/relational_baseline_2026-10-08_v1/data'
    transfer=ROOT/'outputs/research/relational_population_transfer_2026-10-08_v2/evaluation'
    registry=json.loads((ROOT/'datasets/benchmark_sources/research_registry.json').read_text())['datasets']
    specs=[]
    for family in ['eWorkforce','e-doc']:
        size=5 if family=='eWorkforce' else 75
        entries=[next(e for e in registry if e['family']==family and e['group']=='rebac_oral_full'
            and e['size_parameter']==size and e['source_replica']==replica) for replica in range(3)]
        specs.append(dict(family=family,entries=entries,train_replicas=[0,1],evaluation_replica=2))
    write_json(out/'manifest.json',dict(kind='development_multi_population_disjoint_ID',populations=specs,
        variants=['one_train_population','two_train_populations'],methods=['A','B'],algorithm='locked baseline, fixed search budgets',
        training_labels='saved source log for replica 0; union of three previously evaluated synthetic logs for replica 1',
        target='previously evaluated replica 2, renamed with a distinct typed namespace',
        role='development only; distinct problem from single-graph subject-heldout',independent_test=False,
        selection='predeclared comparison, no model selection from target scores',
        namespace='reference fields/implicit IDs renamed by type; primitive fields untouched; no topology synthesized',
        code_sha256=file_hash(Path(__file__))))
    for file in [Path(__file__),ROOT/'src/research/relational_populations.py']:
        dest=out/'frozen_source'/file.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(file,dest)
    models={};graphs={};maps={};frozen=[]
    for spec in specs:
        family=spec['family'];entries=spec['entries'];training=[];renamed=[]
        for replica,entry in enumerate(entries):
            graph_path=base/family/'graph.json' if replica==0 else transfer/entry['id']/'public_graph.json'
            graph=load_catalogue(graph_path);namespaced,mapping=namespace_catalogue(graph,f'pop{replica}')
            graphs[(family,replica)]=namespaced;maps[(family,replica)]=mapping
            write_json(out/'data'/family/f'population_{replica}.json',catalogue_document(namespaced))
            if replica<2:
                paths=[base/family/'observed_log.jsonl'] if replica==0 else sorted((transfer/entry['id']).glob('evaluation_log_*.jsonl'))
                if replica==0:
                    observations,_=scoped_observations(read_log(paths[0]),graph,as_of=0,policy_epoch='0')
                else:
                    # Legacy evaluation logs predate the timestamp/epoch event schema.
                    # Their decisions are explicitly reference-evaluator labels, not deployed-policy decisions.
                    unique={}
                    for path in paths:
                        for line in path.read_text().splitlines():
                            record=json.loads(line)
                            if record['provenance']!='isolated_reference_evaluator' or record['graph_version']!=entry['id']:
                                raise ValueError('legacy log lacks verified label provenance')
                            permission=tuple(record[k] for k in ['subject','resource','action']);label=Label(record['decision'])
                            if permission in unique and unique[permission].confirmed_label!=label:raise ValueError('conflicting saved labels')
                            unique[permission]=Observation(permission,label,label,0,'0',record['provenance'])
                    observations=list(unique.values())
                training.append([Observation((mapping[o.permission[0]],mapping[o.permission[1]],o.permission[2]),
                    o.observed_decision,o.confirmed_label,0,'0',o.provenance) for o in observations]);renamed.append(namespaced)
        for count in [1,2]:
            graph=merge_catalogues(renamed[:count]);train=[o for population in training[:count] for o in population]
            folder=out/'training'/family/f'{count}_populations';graph_path=folder/'graph.json';train_path=folder/'train.jsonl'
            write_json(graph_path,catalogue_document(graph));write_log(train_path,train)
            write_json(folder/'coverage_report.json',coverage_report(graph,train))
            for method in ['A','B']:
                model,audit=fit_model(graph_path,train_path,folder/method,method,'baseline');models[(family,count,method)]=(model,graph)
                frozen.append(dict(family=family,train_populations=count,method=method,graph_sha256=file_hash(graph_path),
                    train_sha256=file_hash(train_path),policy_sha256=file_hash(folder/method/'learned/policy.json'),audit=audit,
                    subject_class_counts={kind:sum(n['__type__']==kind for n in graph.users.values()) for kind in sorted({n['__type__'] for n in graph.users.values()})}))
    # All learner policies are frozen before this process opens any reference source.
    write_json(out/'frozen_models.json',frozen);checks=[];rows=[]
    for spec in specs:
        family=spec['family'];target_truth=None
        for replica,entry in enumerate(spec['entries']):
            source=ROOT/entry['path']
            if file_hash(source)!=entry['sha256']:raise ValueError('source changed')
            dataset=parse(source,allow_source_repairs=True);original=Evaluator(dataset.catalogue);graph=graphs[(family,replica)];e=Evaluator(graph)
            namespaced_rules=namespace_rules(dataset.reference_rules,dataset.catalogue,maps[(family,replica)])
            truth=e.policy(namespaced_rules)
            remapped=[(maps[(family,replica)][s],maps[(family,replica)][r],a)
                for i in positions(original.policy(dataset.reference_rules)) for s,r,a in [original.permission(i)]]
            if e.permission_bits(remapped)!=truth:raise ValueError('namespace transform changed authorization')
            folder=out/'namespace_checks'/family/f'population_{replica}';folder.mkdir(parents=True)
            combined=folder/'reference.oral';combined.write_text(oral_catalogue_text(graph)+oral_rules_text(namespaced_rules))
            native,process=author_permissions(combined,'ORAL2',folder/'java',timeout=120)
            if e.permission_bits(native)!=truth:raise ValueError('namespace Java mismatch')
            checks.append(dict(family=family,replica=replica,native_matched=True,primitive_attributes_preserved=True,
                permissions=truth.bit_count(),universe=e.n,subjects=len(e.users),resources=len(e.resources),process=process))
            if replica==2:target_truth=truth
        target=graphs[(family,2)];e=Evaluator(target)
        for count in [1,2]:
            for method in ['A','B']:
                model,source=models[(family,count,method)];rules=rebind_guards(model.rules,source,target)
                folder=out/'evaluation'/family/f'{count}_populations'/method;folder.mkdir(parents=True)
                combined=folder/'combined.oral';combined.write_text(oral_catalogue_text(target)+oral_rules_text(rules))
                predicted=e.policy(rules);native,process=author_permissions(combined,'ORAL2',folder/'java',timeout=120)
                if e.permission_bits(native)!=predicted:raise ValueError('learned Java mismatch')
                row=dict(family=family,train_populations=count,method=method,full_universe=semantic_metrics(predicted,target_truth,e.all_bits),
                    training_complexity=policy_complexity(model.rules,source),target_complexity=policy_complexity(rules,target),
                    native_learned_matched=True,source_target_subject_ID_overlap=len(set(source.users)&set(target.users)),
                    source_target_resource_ID_overlap=len(set(source.resources)&set(target.resources)),
                    role='development population transfer, separate from subject-heldout')
                rows.append(row);write_json(folder/'result.json',row)
        print(f'{family}: namespace verified and one/two-population development comparison complete',flush=True)
    write_json(out/'namespace_checks.json',checks);write_json(out/'results.json',rows)
    print(json.dumps(dict(fits=len(frozen),evaluations=len(rows),native_reference_checks=len(checks),native_learned_checks=len(rows))))


if __name__=='__main__':main()
