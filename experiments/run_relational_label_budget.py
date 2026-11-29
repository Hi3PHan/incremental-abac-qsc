"""Shared label-blind batch queries with a separate request-only label service."""
from __future__ import annotations

import argparse
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.research.baselines import run_process
from src.research.io import rule_from_json
from src.research.log_adapter import file_hash,load_catalogue,read_log,scoped_observations,catalogue_document
from src.research.model import Label,Observation
from src.research.relational_log import RowEvaluator,classification_metrics
from src.research.relational_log_worker import ReadGuard,implementation_hash
from src.research.relational_queries import QueryScheduler
from src.research.relational_refinement import coverage_report
from experiments.run_relational_log_ab import write_json,write_log,split_rows
from experiments.run_relational_recovery import CONFIG,SEEDS,TASKS,VARIANTS,metrics_from_counts


def campaign_hash():
    return hashlib.sha256(implementation_hash().encode()+Path(__file__).read_bytes()+
        (ROOT/'src/research/relational_queries.py').read_bytes()).hexdigest()


def oracle(config):
    """Only the separate label-service process opens the reference source."""
    spec=json.loads(config.read_text())
    if set(spec)!={'source','source_sha256','graph_semantic_sha256','requests','output'}:raise ValueError('invalid label-service interface')
    out=Path(spec['output']);out.mkdir(parents=True,exist_ok=True)
    guard=ReadGuard(inputs=[config,spec['source']],output=out);sys.addaudithook(guard.hook)
    try:
        if file_hash(spec['source'])!=spec['source_sha256']:raise ValueError('changed label source')
        from src.research.parser import parse
        dataset=parse(spec['source'],allow_source_repairs=True);row=RowEvaluator(dataset.catalogue)
        public_hash=hashlib.sha256(json.dumps(catalogue_document(dataset.catalogue),sort_keys=True).encode()).hexdigest()
        if public_hash!=spec['graph_semantic_sha256']:raise ValueError('label source graph differs from public learner graph')
        requests=[tuple(r) for r in spec['requests']]
        if len(set(requests))!=len(requests):raise ValueError('duplicate label request')
        response=[]
        for request in requests:
            s,r,a=request
            if s not in dataset.catalogue.users or r not in dataset.catalogue.resources or a not in dataset.catalogue.actions:
                raise ValueError('out-of-universe query')
            response.append(dict(request=request,label='PERMIT' if row.policy(request,dataset.reference_rules) else 'DENY',
                provenance='isolated_request_only_benchmark_label_service',source_sha256=spec['source_sha256']))
        write_json(out/'labels.json',response)
    finally:write_json(out/'access_audit.json',dict(data_reads=sorted(guard.reads),blocked_reads=guard.blocked,
        only_requested_labels_returned=True,requests=len(spec['requests']),source_policy_available_to_learner=False))


def fit_model(graph,train_path,folder,method,variant):
    guard,simplify=VARIANTS[variant];config=folder/'worker.json'
    write_json(config,dict(graph=str(graph),train_log=str(train_path),output=str(folder/'learned'),method=method,
        feature_mode='all',config=dict(CONFIG,guard_selection=guard,simplify_policy=simplify),
        implementation_sha256=implementation_hash(),graph_sha256=file_hash(graph),train_log_sha256=file_hash(train_path)))
    process=run_process([sys.executable,'-m','src.research.relational_log_worker','--config',config],folder,cwd=ROOT,timeout=180,memory_gib=2)
    if process['status']!='completed':raise RuntimeError(f'learning failed: {folder}: {process["status"]}')
    learned=folder/'learned';audit=json.loads((learned/'access_audit.json').read_text())
    if audit['blocked_reads']:raise ValueError('forbidden worker read')
    policy=json.loads((learned/'policy.json').read_text());report=json.loads((learned/'report.json').read_text());parts=[]
    for sub in sorted(learned.glob('partition_*')):
        metadata=json.loads((sub/'pre_filter_metadata.json').read_text())
        features=[rule_from_json(dict(atoms=[m['atom']],actions=[],language='ORAL2')).atoms[0] for m in metadata]
        matrix=np.load(sub/'pre_filter_matrix.npz')['X'];labels=np.load(sub/'matrix.npz')['y']
        key=tuple(json.loads((sub/'learner.json').read_text())['partition'])
        parts.append(SimpleNamespace(key=key,raw_features=features,raw_matrix=matrix,labels=labels))
    return SimpleNamespace(rules=tuple(rule_from_json(r) for r in policy['rules']),partitions=parts,report=report),audit


def timeline(job,code):
    if campaign_hash()!=code:raise ValueError('campaign changed after freeze')
    graph=Path(job['graph']);catalogue=load_catalogue(graph);train_path=Path(job['train']);validation_path=Path(job['validation'])
    train,_=scoped_observations(read_log(train_path),catalogue,as_of=0,policy_epoch='0')
    validation,_=scoped_observations(read_log(validation_path),catalogue,as_of=0,policy_epoch='0')
    all_known={tuple(r) for r in job['excluded']};folder=Path(job['folder']);folder.mkdir(parents=True,exist_ok=True)
    selector=QueryScheduler(catalogue,strategy=job['strategy'],seed=job['seed'],excluded=all_known,
        held_subjects=job['split_metadata'].get('held_subjects',[]),held_resources=job['split_metadata'].get('held_resources',[]),budget=200)
    models={};rows=[];received=Counter();supplemented=set();trace=[];initial={selector.partition(o.permission) for o in train}
    for budget in range(0,201,25):
        if budget:
            requests=selector.select_batch([models['A'],models['B']],train,size=25)
            if not requests:break
            batch=folder/f'batch_{budget:03d}';config=batch/'label_service.json';response=batch/'response'
            write_json(config,dict(source=job['source'],source_sha256=job['source_sha256'],
                graph_semantic_sha256=hashlib.sha256(json.dumps(catalogue_document(catalogue),sort_keys=True).encode()).hexdigest(),
                requests=requests,output=str(response)))
            process=run_process([sys.executable,str(Path(__file__)),'--oracle',config],batch,cwd=ROOT,timeout=120,memory_gib=2)
            if process['status']!='completed':raise RuntimeError('label service failed')
            labels=json.loads((response/'labels.json').read_text())
            if [tuple(r['request']) for r in labels]!=requests:raise ValueError('label response does not match requests')
            for label,selected in zip(labels,selector.trace[-len(requests):]):
                request=tuple(label['request']);decision=Label(label['label']);received[decision.value]+=1;supplemented.add(selector.partition(request))
                trace.append(dict(selected,label=decision.value,provenance=label['provenance'],source_sha256=label['source_sha256'],
                    budget_used=len(trace)+1,batch=budget,shared_by_learners=['A','B']))
                train.append(Observation(request,decision,decision,0,'0',label['provenance']))
            write_json(folder/'query_trace.json',trace)
        stage=folder/f'budget_{len(trace):03d}';augmented=stage/'train.jsonl';write_log(augmented,train)
        for method in ['A','B']:
            models[method],audit=fit_model(graph,augmented,stage/method,method,job['choices'][method])
        if len(trace) in {0,50,100,200}:
            for method,model in models.items():
                metric=classification_metrics(RowEvaluator(catalogue),model.rules,validation)
                row=dict(family=job['family'],split=job['split'],seed=job['seed'],strategy=job['strategy'],method=method,
                    budget=len(trace),status='completed',locked_variant=job['choices'][method],validation_metrics=metric,
                    learning=model.report,labels_received=dict(received),partitions_supplemented=len(supplemented),
                    new_partitions_seen=len(supplemented-initial),coverage_report=coverage_report(catalogue,train,validation,model.rules),
                    query_trace_sha256=file_hash(folder/'query_trace.json') if trace else None,
                    train_sha256=file_hash(augmented),worker=str(stage/method/'worker.json'),graph=str(graph),
                    key=f'{job["family"]}/{job["split"]}/seed_{job["seed"]}/{job["strategy"]}/budget_{len(trace):03d}/{method}',
                    pool_size=len(selector.pool),evaluation_role='development_validation',reference_policy_reads_by_learner=0)
                rows.append(row)
        if len(trace)<budget:break
    if trace:
        assert len(trace)<=200 and len({tuple(t['request']) for t in trace})==len(trace)
        assert not {tuple(t['request']) for t in trace}&all_known
    write_json(folder/'results.json',rows)
    write_json(folder/'query_summary.json',dict(queried=len(trace),pool_size=len(selector.pool),labels_received=dict(received),
        partitions_supplemented=len(supplemented),status='budget_complete' if len(trace)==200 else 'pool_exhausted',
        forbidden_intersections=0,prefix_shared=True,learner_queries_identical=True))
    return rows


def summarize(rows):
    groups=defaultdict(list);cells=[]
    for r in rows:groups[(r['family'],r['split'],r['method'],r['strategy'],r['budget'])].append(r)
    for key,group in sorted(groups.items()):
        counts={k:sum(r['validation_metrics'][k] for r in group) for k in ['tp','fp','tn','fn']}
        cells.append(dict(family=key[0],split=key[1],method=key[2],strategy=key[3],budget=key[4],completed=len(group),
            **counts,**metrics_from_counts(counts),wsc_mean=sum(r['learning']['wsc'] for r in group)/len(group),
            permits_received=sum(r['labels_received'].get('PERMIT',0) for r in group),
            denies_received=sum(r['labels_received'].get('DENY',0) for r in group),
            partitions_supplemented=sum(r['partitions_supplemented'] for r in group),
            new_partitions_seen=sum(r['new_partitions_seen'] for r in group),
            coverage_fn={k:sum(r['coverage_report'][k] for r in group)
                for k in ['fn_unseen_partition','fn_seen_partition','fn_absent_subject_class']}))
    choices=[]
    for task in sorted({(r['family'],r['split'],r['method']) for r in rows}):
        candidates=[c for c in cells if (c['family'],c['split'],c['method'])==task]
        base=next(c for c in candidates if c['budget']==0)
        for c in candidates:
            c['quality_noninferior']=bool(c['completed']==5 and all(c[k] is not None and base[k] is not None for k in ['recovery','precision','fpr','jaccard'])
                and all(c[k]>=base[k] for k in ['recovery','precision','jaccard']) and c['fpr']<=base['fpr'])
            c['quality_improved']=bool(c['quality_noninferior'] and (any(c[k]>base[k] for k in ['recovery','precision','jaccard']) or c['fpr']<base['fpr']))
            c['joint_goal']=bool(c['quality_improved'] and c['wsc_mean']<base['wsc_mean'])
        safe=[c for c in candidates if c['quality_noninferior']]
        selected=min(safe,key=lambda c:(c['wsc_mean'],c['budget'],c['strategy'])) if safe else base
        choices.append(dict(family=task[0],split=task[1],method=task[2],strategy=selected['strategy'],budget=selected['budget'],
            reason='lowest WSC among quality-noninferior predeclared budgets',dual_goal=selected['joint_goal']))
    return dict(cells=cells,locked_budget_choices=choices,scope='development overlapping folds; labels counted per strategy/seed, not unique global requests',independent_test=False)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--oracle',type=Path)
    ap.add_argument('--track-a',type=Path);ap.add_argument('--output',type=Path);ap.add_argument('--workers',type=int,default=3)
    args=ap.parse_args()
    if args.oracle:oracle(args.oracle.resolve());return
    if args.track_a is None or args.output is None:ap.error('--track-a and --output required')
    out=args.output.resolve();track=args.track_a.resolve()
    if out.exists():raise ValueError('use new campaign folder')
    summary=json.loads((track/'summary.json').read_text())
    if summary['failures']:raise ValueError('track A incomplete; cannot lock')
    locked={(r['family'],r['split'],r['method']):r['locked_variant'] for r in summary['locked_choices']}
    registry=json.loads((ROOT/'datasets/benchmark_sources/research_registry.json').read_text())['datasets']
    jobs=[];code=campaign_hash()
    for family,mode in TASKS:
        source=next(e for e in registry if e['group']=='rebac_oral_full' and e['family']==family and e['source_replica']==0
                    and e['size_parameter']==(5 if family=='eWorkforce' else 75))
        graph=ROOT/'outputs/research/relational_baseline_2026-10-08_v1/data'/family/'graph.json';catalogue=load_catalogue(graph)
        corpus=graph.parent/'observed_log.jsonl';observations,_=scoped_observations(read_log(corpus),catalogue,as_of=0,policy_epoch='0')
        for seed in SEEDS:
            train,validation,meta=split_rows(observations,catalogue,seed,mode)
            fold=out/'data'/family/mode/f'seed_{seed}';write_log(fold/'train.jsonl',train);write_log(fold/'validation.jsonl',validation)
            for strategy in ['random','directed']:
                jobs.append(dict(family=family,split=mode,seed=seed,strategy=strategy,graph=str(graph),
                    train=str(fold/'train.jsonl'),validation=str(fold/'validation.jsonl'),split_metadata=meta,
                    excluded=[o.permission for o in observations],source=str(ROOT/source['path']),source_sha256=source['sha256'],
                    choices={m:locked[(family,mode,m)] for m in ['A','B']},folder=str(out/'jobs'/family/mode/f'seed_{seed}'/strategy)))
    write_json(out/'manifest.json',dict(kind='label_budget_B',jobs=jobs,budgets=[0,50,100,200],batch_size=25,
        track_A_summary_sha256=file_hash(track/'summary.json'),locked_configurations=summary['locked_choices'],implementation_sha256=code,
        query_pool='public Cartesian train region, excluding entire saved labelled corpus and held endpoints; no truth-based filtering',
        label_service='separate subprocess; only labels for submitted requests, provenance and source hash returned',
        directed='alternating least-evidence exact-type/action partition and new full prefilter feature vector among union A/B permits; fallback random',
        validation_use='only score predeclared budgets after fits; never selector input',independent_test=False))
    for file in [*(ROOT/'src/research').glob('*.py'),Path(__file__)]:
        target=out/'frozen_source'/file.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(file,target)
    rows=[]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(timeline,job,code):job for job in jobs}
        for i,future in enumerate(as_completed(futures),1):
            rows.extend(future.result());write_json(out/'results.json',rows)
            print(f'{i}/{len(jobs)} query timelines; {len(rows)} budget evaluations',flush=True)
    write_json(out/'summary.json',summarize(rows))
    print(json.dumps(dict(timelines=len(jobs),evaluations=len(rows),labels_per_timeline=200)))


if __name__=='__main__':main()
