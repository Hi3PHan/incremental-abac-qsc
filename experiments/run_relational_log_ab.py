"""A/B observed-log benchmark with no source policy or hidden-ACL reads.

Reuses existing saved labelled logs and policy-free public graphs. Splits and
evaluation use those log labels only. No new labels, oracle, or ACL complement.
"""
from __future__ import annotations

import argparse
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import sys
from time import perf_counter

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from src.research.baselines import run_process
from src.research.io import rule_from_json
from src.research.log_adapter import (catalogue_document,file_hash,load_catalogue,read_log,scoped_observations)
from src.research.model import Label
from src.research.relational_log import RowEvaluator,classification_metrics
from src.research.relational_log_worker import implementation_hash,ReadGuard

FAMILIES=['healthcare','project-management','university','eWorkforce','e-doc']
ARMS={'A_all':('A','all'),'B_all':('B','all'),'A_unary':('A','unary'),
      'A_relational':('A','relational'),'B_relational':('B','relational'),
      'A_unary_paths':('A','unary_paths')}


def write_json(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(data,indent=2)+'\n');temp.replace(path)


def log_row(o):
    s,r,a=o.permission
    return dict(subject=s,resource=r,action=a,timestamp=0,graph_version='0',policy_epoch='0',
                decision=o.observed_decision.value,confirmed_label=o.confirmed_label.value,
                provenance=o.provenance)


def write_log(path,observations):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(''.join(json.dumps(log_row(o))+'\n' for o in observations))


def split_rows(observations,catalogue,seed,mode):
    if mode not in {'request','entity','subject','resource'}:raise ValueError('invalid split mode')
    rng=random.Random(seed);train=[];test=[];excluded=[];metadata={}
    if mode=='request':
        groups=defaultdict(list)
        for o in observations:
            s,r,a=o.permission
            groups[(catalogue.users[s]['__type__'],catalogue.resources[r]['__type__'],a,o.confirmed_label.value)].append(o)
        for _,group in sorted(groups.items()):
            group=sorted(group,key=lambda o:o.permission);rng.shuffle(group)
            # Singleton strata remain train-only and are reported, not invented.
            count=max(1,min(len(group)-1,round(.8*len(group)))) if len(group)>1 else 1
            train.extend(group[:count]);test.extend(group[count:])
        metadata['stratification']='exact subject/resource type, action and observed label; 80/20'
        metadata['singleton_train_only_strata']=sum(len(v)==1 for v in groups.values())
    elif mode=='entity':
        held_users=set(rng.sample(sorted(catalogue.users),max(1,round(.2*len(catalogue.users)))))
        held_resources=set(rng.sample(sorted(catalogue.resources),max(1,round(.2*len(catalogue.resources)))))
        for o in observations:
            s,r,_=o.permission
            if s not in held_users and r not in held_resources:train.append(o)
            elif s in held_users and r in held_resources:test.append(o)
            else:excluded.append(o)
        metadata.update(held_subjects=sorted(held_users),held_resources=sorted(held_resources),
                        definition='train neither endpoint held; test both held; one-held rows excluded',
                        graph_visible_during_training=True)
    else:
        entities=catalogue.users if mode=='subject' else catalogue.resources
        held=set(rng.sample(sorted(entities),max(1,round(.2*len(entities)))))
        index=0 if mode=='subject' else 1
        for o in observations:
            (test if o.permission[index] in held else train).append(o)
        metadata.update(held_subjects=sorted(held) if mode=='subject' else [],
                        held_resources=sorted(held) if mode=='resource' else [],
                        definition=f'train nonheld {mode}; test held {mode}; other endpoint unrestricted',
                        graph_visible_during_training=True)
    train=sorted(train,key=lambda o:o.permission);test=sorted(test,key=lambda o:o.permission)
    if {o.permission for o in train}&{o.permission for o in test}:raise ValueError('request leakage')
    return train,test,dict(metadata,excluded_rows=len(excluded))


def prepare(args,inputs):
    code=implementation_hash();jobs=[];datasets=[]
    for family in args.families:
        graph_path,logs=inputs[family];catalogue=load_catalogue(graph_path)
        if catalogue.graph_version!='0':raise ValueError('this fixed-epoch campaign expects graph 0')
        events=[e for path in logs for e in read_log(path)]
        observations,scope=scoped_observations(events,catalogue,policy_epoch='0',as_of=0)
        if any(o.confirmed_label==Label.UNKNOWN for o in observations):raise ValueError('clean labelled logs required')
        data=args.output/'data'/family;data.mkdir(parents=True,exist_ok=True)
        graph=data/'graph.json';write_json(graph,catalogue_document(catalogue))
        write_log(data/'observed_log.jsonl',observations)
        dataset=dict(family=family,graph_sha256=file_hash(graph),
            sources=[dict(path=str(p),sha256=file_hash(p)) for p in [graph_path,*logs]],
            unique_requests=len(observations),labels=dict(Counter(o.confirmed_label.value for o in observations)),
            scope=scope,source_kind='previously saved synthetic logs; no new truth-based generation',
            graph_roles='provided public subject/resource/action catalogue, not inferred from labels')
        datasets.append(dataset)
        for seed in args.seeds:
            for split in args.splits:
                train,test,details=split_rows(observations,catalogue,seed,split)
                fold=data/split/f'seed_{seed}';train_path=fold/'train.jsonl';test_path=fold/'test.jsonl'
                write_log(train_path,train);write_log(test_path,test)
                split_metadata=dict(details,train=len(train),test=len(test),
                    train_labels=dict(Counter(o.confirmed_label.value for o in train)),
                    test_labels=dict(Counter(o.confirmed_label.value for o in test)),
                    train_sha256=file_hash(train_path),test_sha256=file_hash(test_path))
                write_json(fold/'split.json',split_metadata)
                for arm in args.arms:
                    method,features=ARMS[arm];key=f'{family}/{split}/seed_{seed}/{arm}'
                    folder=args.output/'jobs'/key;worker=folder/'worker.json'
                    spec=dict(graph=str(graph.resolve()),train_log=str(train_path.resolve()),
                        output=str((folder/'learned').resolve()),method=method,feature_mode=features,
                        config=dict(path_limit=3,constraint_limit=6,beam_width=args.beam_width,
                                    max_atoms=args.max_atoms,max_expansions=args.max_expansions),
                        implementation_sha256=code,graph_sha256=file_hash(graph),train_log_sha256=file_hash(train_path))
                    write_json(worker,spec)
                    jobs.append(dict(key=key,family=family,split=split,seed=seed,arm=arm,
                        worker=str(worker.resolve()),graph=str(graph.resolve()),
                        train=str(train_path.resolve()),test=str(test_path.resolve()),split_metadata=split_metadata))
    manifest=dict(kind='observed_log_relational_AB',implementation_sha256=code,jobs=jobs,datasets=datasets,
        config=dict(vars(args),input_data=str(args.input_data),output=str(args.output)),
        groundtruth_policy_reads=0,acl_complement_labels_created=0,test_labels_source='held-out saved log rows',
        timing='parallel throughput; per-worker timings affected by concurrent load' if args.workers>1 else 'serial subprocess pipeline',
        protocol_version='relational_log_baseline_v1',
        role='fixed-config baseline; existing corpus, no independent population claim',
        source_files={str(p.relative_to(ROOT)):file_hash(args.output/'frozen_source'/p.relative_to(ROOT)) for p in
                      [Path(__file__),ROOT/'experiments/summarize_relational_log_ab.py']},
        hardware=dict(platform=platform.platform(),cpus=os.cpu_count(),python=sys.version))
    write_json(args.output/'manifest.json',manifest)
    return manifest


def evaluate_job(job,process):
    row=dict(job,status=process['status'],process=process)
    if process['status']!='completed':return row
    folder=Path(job['worker']).parent/'learned';report=json.loads((folder/'report.json').read_text())
    audit=json.loads((folder/'access_audit.json').read_text())
    if audit['blocked_reads']:raise ValueError('worker tried forbidden data reads')
    allowed={str(Path(job['graph']).resolve()),str(Path(job['train']).resolve()),str(Path(job['worker']).resolve())}
    foreign=[p for p in audit['data_reads'] if p not in allowed and not Path(p).is_relative_to(folder)]
    if foreign:raise ValueError('worker data read outside allowed inputs and own exports')
    catalogue=load_catalogue(job['graph']);row_e=RowEvaluator(catalogue)
    rules=[rule_from_json(r) for r in json.loads((folder/'policy.json').read_text())['rules']]
    train,_=scoped_observations(read_log(job['train']),catalogue,policy_epoch='0',as_of=0)
    test,_=scoped_observations(read_log(job['test']),catalogue,policy_epoch='0',as_of=0)
    labels=defaultdict(set)
    for o in train:
        s,r,a=o.permission
        labels[(catalogue.users[s]['__type__'],catalogue.resources[r]['__type__'],a)].add(o.confirmed_label)
    mixed=[o for o in test if len(labels[(catalogue.users[o.permission[0]]['__type__'],
                                        catalogue.resources[o.permission[1]]['__type__'],o.permission[2])])==2]
    unseen_partitions=[o for o in test if not labels[(catalogue.users[o.permission[0]]['__type__'],
                                                    catalogue.resources[o.permission[1]]['__type__'],o.permission[2])]]
    row.update(learning=report,test_metrics=classification_metrics(row_e,rules,test),
               mixed_partition_test=classification_metrics(row_e,rules,mixed),
               unseen_partition_test_requests=len(unseen_partitions),test_requests=len(test),
               audit=dict(blocked_reads=0,allowed_input_reads=[p for p in audit['data_reads'] if p in allowed],
                          reference_policy_reads=0,test_log_reads_by_worker=0),
               evaluation_scope='held-out labelled log requests only; not full-universe hidden truth')
    strata=defaultdict(list)
    for o in test:
        s,r,a=o.permission
        strata[(catalogue.users[s]['__type__'],catalogue.resources[r]['__type__'],a)].append(o)
    row['partition_metrics']=[dict(partition=key,train_classes=len(labels[key]),
        **classification_metrics(row_e,rules,items)) for key,items in sorted(strata.items())]
    class FixedPrediction:
        def __init__(self,allowed=None,constant=False):self.allowed=allowed;self.constant=constant
        def policy(self,permission,_):return permission in self.allowed if self.allowed is not None else self.constant
    known={o.permission for o in train if o.confirmed_label==Label.PERMIT}
    row['diagnostic_baselines']={name:classification_metrics(e,(),test) for name,e in
        [('permit_all',FixedPrediction(constant=True)),('deny_all',FixedPrediction()),
         ('observed_permit_only',FixedPrediction(allowed=known))]}
    errors=[]
    for o in test:
        predicted=row_e.policy(o.permission,rules)
        if predicted!=(o.confirmed_label==Label.PERMIT):
            errors.append(dict(permission=o.permission,label=o.confirmed_label.value,
                predicted='PERMIT' if predicted else 'DENY',
                matched_rules=[r.rule_id for r in rules if row_e.rule(o.permission,r)]))
    write_json(Path(job['worker']).parent/'errors.json',errors)
    write_json(Path(job['worker']).parent/'evaluation.json',row)
    return row


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input-data',type=Path,default=ROOT/'outputs/research/log_to_rebac_2026-10-08_eval_v3/data')
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--families',nargs='+',default=FAMILIES,choices=FAMILIES)
    ap.add_argument('--seeds',nargs='+',type=int,default=[1103,2207,3301,4409,5501])
    ap.add_argument('--splits',nargs='+',choices=['request','entity','subject','resource'],default=['request','entity'])
    ap.add_argument('--arms',nargs='+',choices=list(ARMS),default=list(ARMS))
    ap.add_argument('--workers',type=int,default=8)
    ap.add_argument('--timeout',type=int,default=120)
    ap.add_argument('--memory-gib',type=float,default=2)
    ap.add_argument('--beam-width',type=int,default=24)
    ap.add_argument('--max-atoms',type=int,default=8)
    ap.add_argument('--max-expansions',type=int,default=200000)
    args=ap.parse_args();args.input_data=args.input_data.resolve();args.output=args.output.resolve()
    if args.workers<1:ap.error('workers must be positive')
    if (args.output/'manifest.json').exists():raise ValueError('use a new output folder')
    inputs={}
    for family in args.families:
        folder=args.input_data/family
        # Fix the input collection independently of learner performance.
        logs=sorted(folder.glob('partial_uniform_c0.9_n20_s*.jsonl'))
        if len(logs)!=5 or not (folder/'graph.json').exists():raise ValueError(f'expected five saved partial logs and graph: {family}')
        inputs[family]=(folder/'graph.json',logs)
    args.output.mkdir(parents=True,exist_ok=True)
    # Freeze actual working sources, including uncommitted files, before audit.
    import shutil
    for tree in ['src/research','experiments']:
        for source in (ROOT/tree).glob('*.py'):
            target=args.output/'frozen_source'/source.relative_to(ROOT)
            target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
    parent_guard=ReadGuard(inputs=[p for graph,logs in inputs.values() for p in [graph,*logs]],output=args.output)
    sys.addaudithook(parent_guard.hook)
    started=perf_counter();manifest=prepare(args,inputs);rows=[]
    def execute(job):
        folder=Path(job['worker']).parent
        return job,run_process([sys.executable,'-m','src.research.relational_log_worker','--config',job['worker']],
            folder,cwd=ROOT,timeout=args.timeout,memory_gib=args.memory_gib)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(execute,j) for j in manifest['jobs']]
        for future in as_completed(futures):
            job,process=future.result()
            try:row=evaluate_job(job,process)
            except Exception as exc:row=dict(job,status='evaluation_failed',error=str(exc),process=process)
            rows.append(row)
            if len(rows)%10==0 or len(rows)==len(futures):write_json(args.output/'results.json',rows)
            if len(rows)%10==0 or len(rows)==len(futures) or row['status']!='completed':
                print(f'{len(rows)}/{len(futures)} {job["key"]}: {row["status"]} '
                      f'test FP={row.get("test_metrics",{}).get("fp")} FN={row.get("test_metrics",{}).get("fn")}',flush=True)
    # Paired core arms must have identical dictionaries/matrices, regardless of labels in test.
    pairs=defaultdict(dict)
    for row in rows:
        if row['status']=='completed':pairs[(row['family'],row['split'],row['seed'])][row['arm']]=row
    matrix_checks=[]
    for key,pair in sorted(pairs.items()):
        for aa,bb in [('A_all','B_all'),('A_relational','B_relational')]:
            if aa not in pair or bb not in pair:continue
            signature=lambda r:[(p['partition'],p['dictionary_sha256'],p['matrix_sha256']) for p in r['learning']['partitions']]
            matched=signature(pair[aa])==signature(pair[bb])
            matrix_checks.append(dict(fold=key,arms=[aa,bb],matched=matched))
            if not matched:raise ValueError('A/B matrix mismatch')
    write_json(args.output/'campaign.json',dict(jobs=len(rows),completed=sum(r['status']=='completed' for r in rows),
        workers=args.workers,wall_seconds=perf_counter()-started,matrix_checks=matrix_checks,
        reference_policy_reads=0,unlogged_labels_created=0,
        parent_audit=dict(allowed_saved_inputs=sorted(parent_guard.inputs),blocked_reads=parent_guard.blocked,
                         saved_inputs_read=[p for p in sorted(parent_guard.reads) if p in parent_guard.inputs])))
    return int(any(r['status']!='completed' for r in rows))


if __name__=='__main__':raise SystemExit(main())
