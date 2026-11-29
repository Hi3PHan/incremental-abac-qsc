"""Predeclared small ablations on development validation; no new test claim."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.research.baselines import run_process
from src.research.log_adapter import file_hash,load_catalogue,read_log,scoped_observations
from src.research.relational_log_ablation import RelationalLogAblation
from src.research.relational_log_worker import ReadGuard,implementation_hash
from experiments.run_relational_log_ab import split_rows,write_log,write_json,evaluate_job

SEEDS=[1601,2609,3607,4603,5609]
VARIANTS=['baseline','no_id_conditions','alias_guard']
TASKS=[('eWorkforce','request'),('e-doc','subject'),('e-doc','entity')]


def code_hash():
    return hashlib.sha256(implementation_hash().encode()+Path(__file__).read_bytes()+
        (ROOT/'src/research/relational_log_ablation.py').read_bytes()).hexdigest()


def worker(config):
    spec=json.loads(config.read_text())
    expected={'graph','train_log','output','method','variant','config','implementation_sha256','graph_sha256','train_log_sha256'}
    if set(spec)!=expected:raise ValueError('worker only accepts graph/train/config and variant')
    if spec['implementation_sha256']!=code_hash():raise ValueError('code changed after freeze')
    output=Path(spec['output']);output.mkdir(parents=True,exist_ok=True)
    guard=ReadGuard(inputs=[config,spec['graph'],spec['train_log']],output=output)
    sys.addaudithook(guard.hook)
    try:
        if file_hash(spec['graph'])!=spec['graph_sha256'] or file_hash(spec['train_log'])!=spec['train_log_sha256']:
            raise ValueError('input changed')
        learner=RelationalLogAblation(method=spec['method'],variant=spec['variant'],**spec['config'])
        learner.fit(load_catalogue(spec['graph']),read_log(spec['train_log']));learner.export(output)
    finally:
        write_json(output/'access_audit.json',dict(allowed_inputs=sorted(guard.inputs),data_reads=sorted(guard.reads),
            blocked_reads=guard.blocked,test_log_available_to_worker=False,reference_policy_available_to_worker=False))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--worker',type=Path)
    ap.add_argument('--baseline',type=Path,default=ROOT/'outputs/research/relational_baseline_2026-10-08_v1')
    ap.add_argument('--output',type=Path)
    ap.add_argument('--workers',type=int,default=4)
    args=ap.parse_args()
    if args.worker:worker(args.worker.resolve());return
    if args.output is None:ap.error('--output is required')
    out=args.output.resolve()
    if out.exists():raise ValueError('use a new output folder')
    out.mkdir(parents=True)
    code=code_hash();jobs=[]
    for family,mode in TASKS:
        source=args.baseline/'data'/family
        graph=source/'graph.json';corpus=source/'observed_log.jsonl'
        catalogue=load_catalogue(graph)
        observations,_=scoped_observations(read_log(corpus),catalogue,as_of=0,policy_epoch='0')
        for seed in SEEDS:
            train,validation,meta=split_rows(observations,catalogue,seed,mode)
            fold=out/'data'/family/mode/f'seed_{seed}';train_path=fold/'train.jsonl';val_path=fold/'validation.jsonl'
            write_log(train_path,train);write_log(val_path,validation)
            for method in ['A','B']:
                for variant in VARIANTS:
                    arm=method+'_'+variant;key=f'{family}/{mode}/seed_{seed}/{arm}'
                    folder=out/'jobs'/key;config=folder/'worker.json'
                    write_json(config,dict(graph=str(graph.resolve()),train_log=str(train_path),output=str(folder/'learned'),
                        method=method,variant=variant,config=dict(path_limit=3,constraint_limit=6,
                            max_features=20000,beam_width=24,max_atoms=8,max_expansions=200000),
                        implementation_sha256=code,graph_sha256=file_hash(graph),train_log_sha256=file_hash(train_path)))
                    jobs.append(dict(key=key,family=family,split=mode,seed=seed,arm=arm,method=method,variant=variant,
                        worker=str(config),graph=str(graph.resolve()),train=str(train_path),test=str(val_path),
                        split_metadata=meta,evaluation_role='development_validation'))
    # Selection rule and intervention choices saved before launching any fit/evaluation.
    write_json(out/'manifest.json',dict(kind='development_validation_local_ablation',jobs=jobs,
        implementation_sha256=code,base_implementation_sha256=implementation_hash(),
        seeds=SEEDS,variants=VARIANTS,tasks=TASKS,
        independent_test=False,source_policy_reads=0,
        rationale=dict(no_id_conditions='test unary ID overfitting',alias_guard='test a single extra non-ID train-equivalent literal'),
        selection_rule='Per method/task: require pooled validation recovery and precision >= baseline, FPR <= baseline; strict improvement in at least one. Undefined denominators => no promotion. WSC/time only break quality ties.',
        role='repartitioned previously viewed corpus: development validation only, no independent confirmation',
        guard='worker sees graph/train only; parent evaluates validation; Python audit not OS sandbox'))
    import shutil
    for file in [Path(__file__),ROOT/'src/research/relational_log_ablation.py']:
        target=out/'frozen_source'/file.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(file,target)
    def run(job):
        process=run_process([sys.executable,str(Path(__file__)),'--worker',job['worker']],
            Path(job['worker']).parent,cwd=ROOT,timeout=120,memory_gib=2)
        row=evaluate_job(job,process)
        row['evaluation_scope']='development validation on reused corpus; test_metrics key retained for artifact compatibility'
        return row
    rows=[]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(run,j) for j in jobs]
        for future in as_completed(futures):
            rows.append(future.result())
            if len(rows)%10==0:
                write_json(out/'results.json',rows);print(f'{len(rows)}/{len(jobs)} development validation jobs',flush=True)
    write_json(out/'results.json',rows)
    print(json.dumps(dict(jobs=len(rows),completed=sum(r['status']=='completed' for r in rows))))
    return int(any(r['status']!='completed' for r in rows))


if __name__=='__main__':raise SystemExit(main())
