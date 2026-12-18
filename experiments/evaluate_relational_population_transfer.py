"""Frozen source-population rules evaluated on other authors' object populations.

Only this evaluation process opens reference policies. Isolated learning workers
receive the original policy-free graph and saved training log, never target data.
No target labels choose or modify learned rule conditions. Exact-type guards are
recompiled from the public target graph, preserving the logical rule's type.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.research.baselines import author_permissions,run_process
from src.research.dtrm_rules import canonical_rule
from src.research.evaluate import Evaluator,positions
from src.research.io import rule_from_json,rule_json
from src.research.log_adapter import catalogue_document,file_hash,load_catalogue
from src.research.parser import parse
from src.research.relational_log import type_guards
from src.research.reporting import oral_catalogue_text,oral_rules_text
from experiments.run_relational_local_ablation import code_hash
from experiments.run_relational_log_ab import write_json


def rebind_guards(rules,source,target):
    # JSON graphs encode field specs as lists; the parser returns tuples.
    if json.dumps(source.schema,sort_keys=True)!=json.dumps(target.schema,sort_keys=True):
        raise ValueError('this transfer protocol requires the same class model')
    rebound=[]
    for rule in rules:
        st=next(a.value[0] for a in rule.atoms if a.side=='subject' and a.op=='isa')
        rt=next(a.value[0] for a in rule.atoms if a.side=='resource' and a.op=='isa')
        old=type_guards(source,st,rt);new=type_guards(target,st,rt)
        rebound.append(canonical_rule([*new,*[a for a in rule.atoms if a not in old]],rule.actions,'ORAL2'))
    return tuple(rebound)


def semantic_metrics(predicted,truth,domain):
    predicted&=domain;truth&=domain
    tp=(predicted&truth).bit_count();fp=(predicted&~truth).bit_count();fn=(truth&~predicted).bit_count()
    tn=domain.bit_count()-tp-fp-fn
    return dict(tp=tp,fp=fp,tn=tn,fn=fn,universe=domain.bit_count(),
        recovery=tp/(tp+fn) if tp+fn else None,precision=tp/(tp+fp) if tp+fp else None,
        fpr=fp/(fp+tn) if fp+tn else None,jaccard=tp/(tp+fp+fn) if tp+fp+fn else 1.,
        exact_semantic_equivalence=fp==fn==0)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--baseline',type=Path,default=ROOT/'outputs/research/relational_baseline_2026-10-08_v1')
    ap.add_argument('--validation',type=Path,default=ROOT/'outputs/research/relational_local_ablation_2026-10-08_v1')
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args();out=args.output.resolve()
    if out.exists():raise ValueError('use a new output folder')
    out.mkdir(parents=True)
    registry=json.loads((ROOT/'datasets/benchmark_sources/research_registry.json').read_text())['datasets']
    # Selection depends only on registry family/size/replica, before reading target policies.
    targets=[]
    for family in ['eWorkforce','e-doc']:
        pool=[e for e in registry if e['group']=='rebac_oral_full' and e['family']==family]
        size=min(e['size_parameter'] for e in pool)
        targets.extend(sorted([e for e in pool if e['size_parameter']==size and e['source_replica'] in {1,2,3,4}],key=lambda e:e['source_replica']))
    if len(targets)!=8:raise ValueError('expected four held-out registry replicas per family')
    manifest=dict(kind='zero_shot_population_transfer_with_public_type_guard_compilation',targets=targets,
        source_population='previous baseline minimum-size replica 0; refit on its full saved labelled development corpus',
        target_population_selection='minimum source size, replicas 1..4, selected before target evaluation',
        variants=['baseline','alias_guard'],methods=['A','B'],log_seeds=[7101,7103,7109],
        validation_summary_sha256=file_hash(args.validation/'summary.json'),implementation_sha256=code_hash(),
        evaluation_code_sha256=file_hash(Path(__file__)),
        target_policy_use='evaluator only: truth, synthetic evaluation logs, full-universe scoring and Java checks',
        worker_inputs='source graph and source saved log only; no target graph, target labels, source policy or reference ACL',
        transfer='no fitting on target populations; only exact-type guards rebound using target graph',
        hypothesis='alias_guard decreases eWorkforce FP; retain baseline comparison and report any recall loss',
        universe='Cartesian product of catalogue subjects, resources and actions; includes all type/action combinations',
        interpretive_limit='four other populations of the same published policy family; not unseen schema or new organization')
    write_json(out/'manifest.json',manifest)
    source_models={};source_graphs={};training=[]
    for family in ['eWorkforce','e-doc']:
        folder=args.baseline/'data'/family;graph=folder/'graph.json';log=folder/'observed_log.jsonl'
        source_graphs[family]=load_catalogue(graph)
        for method in ['A','B']:
            for variant in ['baseline','alias_guard']:
                job=out/'training'/family/(method+'_'+variant);config=job/'worker.json'
                write_json(config,dict(graph=str(graph.resolve()),train_log=str(log.resolve()),output=str(job/'learned'),
                    method=method,variant=variant,config=dict(path_limit=3,constraint_limit=6,max_features=20000,
                        beam_width=24,max_atoms=8,max_expansions=200000),implementation_sha256=code_hash(),
                    graph_sha256=file_hash(graph),train_log_sha256=file_hash(log)))
                process=run_process([sys.executable,str(ROOT/'experiments/run_relational_local_ablation.py'),'--worker',config],
                    job,cwd=ROOT,timeout=120,memory_gib=2)
                if process['status']!='completed':raise RuntimeError(f'source training failed: {job}')
                audit=json.loads((job/'learned/access_audit.json').read_text())
                if audit['blocked_reads']:raise ValueError('worker attempted forbidden reads')
                policy=job/'learned/policy.json'
                source_models[(family,method,variant)]=[rule_from_json(r) for r in json.loads(policy.read_text())['rules']]
                training.append(dict(family=family,method=method,variant=variant,policy_sha256=file_hash(policy),
                    graph_sha256=file_hash(graph),train_log_sha256=file_hash(log),audit=audit,process=process))
    # All rules and choices are fixed before loading any target's reference policy.
    write_json(out/'frozen_models.json',training)
    rows=[];source_checks=[];seen_graphs={f:{hashlib.sha256(json.dumps(catalogue_document(g),sort_keys=True).encode()).hexdigest()}
                                        for f,g in source_graphs.items()}
    for entry in targets:
        source=ROOT/entry['path']
        if file_hash(source)!=entry['sha256']:raise ValueError('changed reference source')
        dataset=parse(source,allow_source_repairs=True);graph=dataset.catalogue;evaluator=Evaluator(graph)
        doc=catalogue_document(graph);graph_hash=hashlib.sha256(json.dumps(doc,sort_keys=True).encode()).hexdigest()
        if graph_hash in seen_graphs[entry['family']]:raise ValueError('target graph duplicates training or another target')
        seen_graphs[entry['family']].add(graph_hash)
        truth=evaluator.policy(dataset.reference_rules);target=out/'evaluation'/entry['id']
        write_json(target/'public_graph.json',doc)
        permissions,process=author_permissions(source,'ORAL2',target/'reference_java',timeout=120)
        native=evaluator.permission_bits(permissions)
        if native!=truth:raise ValueError('reference semantics disagree with native evaluator')
        source_checks.append(dict(id=entry['id'],graph_sha256=graph_hash,source_sha256=file_hash(source),
            native_reference_matched=True,universe=evaluator.n,permits=truth.bit_count(),repairs=dataset.repairs,
            process=process))
        positives=list(positions(truth));negatives_mask=evaluator.all_bits&~truth
        logs={}
        for seed in manifest['log_seeds']:
            rng=random.Random(seed);ps=rng.sample(positives,min(len(positives),max(1,round(.2*len(positives)))))
            ns=set();count=min(100,negatives_mask.bit_count())
            while len(ns)<count:
                i=rng.randrange(evaluator.n)
                if (negatives_mask>>i)&1:ns.add(i)
            bits=evaluator.permission_bits(evaluator.permission(i) for i in [*ps,*sorted(ns)])
            logs[seed]=bits
            records=[]
            for i in sorted([*ps,*ns]):
                s,r,a=evaluator.permission(i);label='PERMIT' if (truth>>i)&1 else 'DENY'
                records.append(dict(subject=s,resource=r,action=a,decision=label,provenance='isolated_reference_evaluator',
                    graph_version=entry['id']))
            (target/f'evaluation_log_{seed}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
        for method in manifest['methods']:
            for variant in manifest['variants']:
                rules=rebind_guards(source_models[(entry['family'],method,variant)],source_graphs[entry['family']],graph)
                predicted=evaluator.policy(rules);folder=target/(method+'_'+variant);folder.mkdir(parents=True)
                combined=folder/'combined.oral';combined.write_text(oral_catalogue_text(graph)+oral_rules_text(rules))
                write_json(folder/'policy.json',dict(rules=[rule_json(r) for r in rules],compilation='public target exact-type guards only'))
                native_permissions,process=author_permissions(combined,'ORAL2',folder/'java',timeout=120)
                if evaluator.permission_bits(native_permissions)!=predicted:raise ValueError('compiled learner semantics differ from Java')
                row=dict(population=entry['id'],family=entry['family'],replica=entry['source_replica'],method=method,
                    variant=variant,full_universe=semantic_metrics(predicted,truth,evaluator.all_bits),
                    log_metrics={str(seed):semantic_metrics(predicted,truth,bits) for seed,bits in logs.items()},
                    wsc=sum(r.wsc for r in rules),rules=len(rules),native_learned_matched=True,
                    graph_sha256=graph_hash,policy_sha256=file_hash(folder/'policy.json'))
                rows.append(row);write_json(folder/'result.json',row)
        write_json(out/'results.json',rows);write_json(out/'source_checks.json',source_checks)
        print(f'transfer {len(source_checks)}/8 populations; {len(rows)}/32 frozen-model evaluations',flush=True)
    print(json.dumps(dict(populations=len(source_checks),evaluations=len(rows),source_native_checks=len(source_checks),learned_native_checks=len(rows))))


if __name__=='__main__':main()
