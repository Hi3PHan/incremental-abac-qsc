"""Serial cold-process timing of frozen log learners; no test labels or truth."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import platform
import random
import statistics
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.research.baselines import limited_environment,run_process
from src.research.log_adapter import file_hash
from src.research.relational_log_worker import implementation_hash
from experiments.run_relational_log_ab import write_json


def distribution(values):
    if not values:return dict(n=0,median=None,q1=None,q3=None,iqr=None)
    q=statistics.quantiles(values,n=4,method='inclusive') if len(values)>1 else [values[0]]*3
    return dict(n=len(values),median=statistics.median(values),q1=q[0],q3=q[2],
                iqr=q[2]-q[0],min=min(values),max=max(values))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('campaign',type=Path)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--seed',type=int,default=1103)
    ap.add_argument('--splits',nargs='+',default=['request','entity'])
    ap.add_argument('--repetitions',type=int,default=10)
    ap.add_argument('--order-seed',type=int,default=80417)
    ap.add_argument('--timeout',type=int,default=120)
    ap.add_argument('--memory-gib',type=float,default=2)
    args=ap.parse_args();campaign=args.campaign.resolve();output=args.output.resolve()
    if args.repetitions<2:ap.error('at least two measured repetitions are required')
    if output.exists():raise ValueError('use a new runtime output folder')
    manifest=json.loads((campaign/'manifest.json').read_text())
    if manifest['implementation_sha256']!=implementation_hash():raise ValueError('learner changed after freeze')
    jobs=[j for j in manifest['jobs'] if j['seed']==args.seed and j['arm'] in {'A_all','B_all'} and j['split'] in args.splits]
    if not jobs:raise ValueError('no selected baseline jobs')
    configs={j['key']:json.loads(Path(j['worker']).read_text()) for j in jobs}
    output.mkdir(parents=True)
    # No benchmark subprocess learns from or evaluates test labels.
    cpu=next((line.split(':',1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines()
              if line.startswith('model name')),'unknown')
    write_json(output/'manifest.json',dict(kind='serial_log_baseline_runtime_v1',
        campaign=str(campaign),campaign_manifest_sha256=file_hash(campaign/'manifest.json'),
        implementation_sha256=implementation_hash(),repetitions=args.repetitions,warmup_rounds=1,
        seed=args.seed,splits=args.splits,order_seed=args.order_seed,jobs=[j['key'] for j in jobs],
        cache_policy='fresh Python subprocess per run; OS filesystem cache uncontrolled; warmup round excluded',
        end_to_end='parent subprocess wall time including startup, artifacts and own-export verification; 50 ms monitor polling',
        hardware=dict(cpu=cpu,platform=platform.platform(),python=sys.version),
        thread_limits={k:v for k,v in limited_environment().items() if k.endswith('NUM_THREADS')},
        test_labels_read_by_runtime=0,reference_policy_reads=0))
    rng=random.Random(args.order_seed);rows=[]
    for repetition in range(args.repetitions+1):
        order=list(jobs);rng.shuffle(order)
        for job in order:
            folder=output/('warmup' if repetition==0 else f'repeat_{repetition:02d}')/job['key']
            spec=dict(configs[job['key']],output=str(folder/'learned'))
            config=folder/'worker.json';write_json(config,spec)
            process=run_process([sys.executable,'-m','src.research.relational_log_worker','--config',config],
                folder,cwd=ROOT,timeout=args.timeout,memory_gib=args.memory_gib)
            row=dict(key=job['key'],family=job['family'],split=job['split'],arm=job['arm'],
                repetition=repetition,warmup=repetition==0,status=process['status'],
                end_to_end_seconds=process['wall_seconds'],peak_rss_bytes=process['peak_rss_bytes'])
            if process['status']=='completed':
                learned=folder/'learned';report=json.loads((learned/'report.json').read_text())
                audit=json.loads((learned/'access_audit.json').read_text())
                baseline=Path(job['worker']).parent/'learned'/'policy.json'
                row.update(timings={k:report[k] for k in ['load_prepare_seconds','feature_seconds',
                    'learning_seconds','postprocess_train_check_seconds','total_seconds','export_seconds',
                    'export_verify_seconds','worker_seconds']},wsc=report['wsc'],
                    learner_status=report['status'],policy_matches_baseline=file_hash(baseline)==file_hash(learned/'policy.json'),
                    blocked_reads=audit['blocked_reads'])
                if row['blocked_reads'] or not row['policy_matches_baseline']:row['status']='verification_failed'
            rows.append(row);write_json(output/'measurements.json',rows)
        print(f'runtime round {repetition}/{args.repetitions}: {len(rows)} jobs',flush=True)
    groups=defaultdict(list)
    for row in rows:
        if not row['warmup']:groups[(row['family'],row['split'],row['arm'])].append(row)
    cells=[]
    for key,group in sorted(groups.items()):
        valid=[r for r in group if r['status']=='completed']
        cell=dict(family=key[0],split=key[1],arm=key[2],attempted=len(group),completed=len(valid))
        for metric in ['end_to_end_seconds','peak_rss_bytes']:
            cell[metric]=distribution([r[metric] for r in valid])
        for metric in ['load_prepare_seconds','feature_seconds','learning_seconds',
                       'postprocess_train_check_seconds','total_seconds','export_seconds','export_verify_seconds','worker_seconds']:
            cell[metric]=distribution([r['timings'][metric] for r in valid])
        cells.append(cell)
    write_json(output/'summary.json',dict(cells=cells,attempted=len(rows),
        measured=sum(not r['warmup'] for r in rows),warmup=sum(r['warmup'] for r in rows),
        completed=sum(r['status']=='completed' for r in rows),
        failures=[r for r in rows if r['status']!='completed'],
        scope='one frozen split seed; repetitions quantify timing variation, not independent quality samples'))
    return int(any(r['status']!='completed' for r in rows))


if __name__=='__main__':raise SystemExit(main())
