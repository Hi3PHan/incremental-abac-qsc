"""Frozen 150-job train-log-only recovery/complexity development ablation."""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor,as_completed
import json
from pathlib import Path
import shutil
import statistics
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.research.baselines import run_process
from src.research.io import rule_from_json
from src.research.log_adapter import file_hash,load_catalogue,read_log,scoped_observations
from src.research.relational_log_worker import implementation_hash
from src.research.relational_refinement import coverage_report
from experiments.run_relational_log_ab import split_rows,write_log,write_json,evaluate_job

SEEDS=[1601,2609,3607,4603,5609]
TASKS=[('eWorkforce','request'),('e-doc','subject'),('e-doc','entity')]
VARIANTS={'baseline':('off',False),'alias_current':('alias_current',False),
          'supplemental':('supplemental',False),'baseline_simplified':('off',True),
          'supplemental_simplified':('supplemental',True)}
CONFIG=dict(path_limit=3,constraint_limit=6,max_features=20000,beam_width=24,max_atoms=8,max_expansions=200000)


def metrics_from_counts(counts):
    tp,fp,tn,fn=[counts[k] for k in ['tp','fp','tn','fn']]
    return dict(recovery=tp/(tp+fn) if tp+fn else None,precision=tp/(tp+fp) if tp+fp else None,
        fpr=fp/(fp+tn) if fp+tn else None,jaccard=tp/(tp+fp+fn) if tp+fp+fn else None)


def summarize(rows,expected_seeds=SEEDS):
    groups=defaultdict(list);cells=[];lookup={}
    for row in rows:groups[(row['family'],row['split'],row['method'],row['variant'])].append(row)
    for key,group in sorted(groups.items()):
        good=[r for r in group if r['status']=='completed']
        counts={m:sum(r['test_metrics'][m] for r in good) for m in ['tp','fp','tn','fn']}
        cell=dict(family=key[0],split=key[1],method=key[2],variant=key[3],attempted=len(group),completed=len(good),
            complete=len(good)==len(expected_seeds),**counts,**metrics_from_counts(counts),
            wsc_mean=statistics.mean(r['learning']['wsc'] for r in good) if good else None,
            fit_seconds_mean=statistics.mean(r['learning']['total_seconds'] for r in good) if good else None,
            complexity={k:statistics.mean(r['learning'][k] for r in good) if good else None
                for k in ['wsc_guard','rules','literals','identity_constants','identity_guard_constants','negated_literals']},
            coverage_fn={k:sum(r['coverage_report'][k] for r in good)
                for k in ['fn_unseen_partition','fn_seen_partition','fn_absent_subject_class']})
        cells.append(cell);lookup[key]=cell
    choices=[]
    for key in sorted({k[:3] for k in groups}):
        base=lookup[(*key,'baseline')];eligible=[]
        for variant in VARIANTS:
            cell=lookup[(*key,variant)]
            defined=all(cell[k] is not None and base[k] is not None for k in ['recovery','precision','fpr','jaccard'])
            cell['quality_noninferior']=bool(cell['complete'] and base['complete'] and defined
                and cell['recovery']>=base['recovery'] and cell['precision']>=base['precision']
                and cell['fpr']<=base['fpr'] and cell['jaccard']>=base['jaccard'])
            cell['quality_strictly_improved']=bool(cell['quality_noninferior'] and any(
                cell[k]>base[k] for k in ['recovery','precision','jaccard']) or
                cell['quality_noninferior'] and cell['fpr']<base['fpr'])
            cell['joint_goal']=bool(cell['quality_strictly_improved'] and cell['wsc_mean']<base['wsc_mean'])
            if cell['quality_noninferior']:eligible.append(cell)
        # WSC may only resolve the safe set. Retain baseline unless the dual goal is demonstrated.
        dual=[c for c in eligible if c['joint_goal']]
        selected=min(dual,key=lambda c:(c['wsc_mean'],c['fit_seconds_mean'],c['variant'])) if dual else base
        choices.append(dict(family=key[0],split=key[1],method=key[2],locked_variant=selected['variant'],
            dual_goal_demonstrated=bool(dual),quality_shortlist=[c['variant'] for c in eligible if c['quality_strictly_improved']],
            reason='quality gate plus lower WSC' if dual else 'no joint quality/WSC improvement; baseline retained'))
    return dict(cells=cells,locked_choices=choices,independent_confirmation=False,
        scope='pooled confusion counts across overlapping development folds; not independent populations',
        failures=[dict(key=r['key'],status=r['status']) for r in rows if r['status']!='completed'])


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--baseline',type=Path,default=ROOT/'outputs/research/relational_baseline_2026-10-08_v1')
    ap.add_argument('--output',type=Path,required=True);ap.add_argument('--workers',type=int,default=4)
    ap.add_argument('--regression',action='store_true');args=ap.parse_args();out=args.output.resolve()
    if out.exists():raise ValueError('use a new campaign folder')
    if args.workers<1:raise ValueError('workers must be positive')
    out.mkdir(parents=True);code=implementation_hash();jobs=[]
    tasks=[(f,'request') for f in ['healthcare','project-management','university']] if args.regression else TASKS
    for family,mode in tasks:
        source=args.baseline/'data'/family;graph=source/'graph.json';catalogue=load_catalogue(graph)
        observations,_=scoped_observations(read_log(source/'observed_log.jsonl'),catalogue,as_of=0,policy_epoch='0')
        for seed in SEEDS:
            train,validation,meta=split_rows(observations,catalogue,seed,mode)
            fold=out/'data'/family/mode/f'seed_{seed}';train_path=fold/'train.jsonl';val_path=fold/'validation.jsonl'
            write_log(train_path,train);write_log(val_path,validation)
            for method in ['A','B']:
                for variant,(guard,simplify) in VARIANTS.items():
                    arm=method+'_'+variant;key=f'{family}/{mode}/seed_{seed}/{arm}';folder=out/'jobs'/key;config=folder/'worker.json'
                    write_json(config,dict(graph=str(graph.resolve()),train_log=str(train_path),output=str(folder/'learned'),
                        method=method,feature_mode='all',config=dict(CONFIG,guard_selection=guard,simplify_policy=simplify),
                        implementation_sha256=code,graph_sha256=file_hash(graph),train_log_sha256=file_hash(train_path)))
                    jobs.append(dict(key=key,family=family,split=mode,seed=seed,arm=arm,method=method,variant=variant,
                        worker=str(config),graph=str(graph.resolve()),train=str(train_path),test=str(val_path),
                        split_metadata=meta,evaluation_role='development_validation'))
    write_json(out/'manifest.json',dict(kind='fixed_log_recovery_complexity_A',jobs=jobs,seeds=SEEDS,tasks=tasks,
        variants=VARIANTS,config=CONFIG,implementation_sha256=code,runner_sha256=file_hash(Path(__file__)),
        independent_test=False,new_labels=0,reference_policy_reads=0,
        selection_rule='Per learner/task: recovery, precision, Jaccard nondecreasing, FPR nonincreasing; only safe candidates may lower WSC. Strict quality improvement and lower WSC required for the dual goal; otherwise retain baseline. Time breaks WSC ties.',
        timing='parallel throughput; fit times cannot substantiate speed claims',
        verification='A1 preserves each rule on all train rows including UNKNOWN; A2 exact equality on train universe, at most 10000 checks',
        role='previously viewed development corpus; validation is never available to learner'))
    for file in [*(ROOT/'src/research').glob('*.py'),Path(__file__)]:
        target=out/'frozen_source'/file.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(file,target)
    def run(job):
        process=run_process([sys.executable,'-m','src.research.relational_log_worker','--config',job['worker']],
            Path(job['worker']).parent,cwd=ROOT,timeout=180,memory_gib=2)
        row=evaluate_job(job,process)
        if row['status']=='completed':
            catalogue=load_catalogue(job['graph']);learned=Path(job['worker']).parent/'learned'
            rules=[rule_from_json(r) for r in json.loads((learned/'policy.json').read_text())['rules']]
            train,_=scoped_observations(read_log(job['train']),catalogue,as_of=0,policy_epoch='0')
            val,_=scoped_observations(read_log(job['test']),catalogue,as_of=0,policy_epoch='0')
            row['coverage_report']=coverage_report(catalogue,train,val,rules)
            row['evaluation_scope']='development validation only; legacy test_metrics field is not independent test'
            write_json(Path(job['worker']).parent/'coverage_report.json',row['coverage_report'])
        return row
    rows=[]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(run,job) for job in jobs]
        for future in as_completed(futures):
            rows.append(future.result())
            if len(rows)%10==0:
                write_json(out/'results.json',rows);print(f'{len(rows)}/{len(jobs)} fixed-log development jobs',flush=True)
    write_json(out/'results.json',rows);summary=summarize(rows);write_json(out/'summary.json',summary)
    # Confirm every arm and both learners received identical dictionaries and row matrices.
    matrices=defaultdict(set)
    for r in rows:
        if r['status']=='completed':
            matrices[(r['family'],r['split'],r['seed'])].add(tuple((p['dictionary_sha256'],p['matrix_sha256']) for p in r['learning']['partitions']))
    write_json(out/'matrix_checks.json',[dict(task=k,matched=len(v)==1) for k,v in sorted(matrices.items())])
    if any(len(v)!=1 for v in matrices.values()):raise ValueError('dictionary or matrix differs across arms')
    print(json.dumps(dict(jobs=len(rows),completed=sum(r['status']=='completed' for r in rows),choices=summary['locked_choices'])))
    return int(bool(summary['failures']))


if __name__=='__main__':raise SystemExit(main())
