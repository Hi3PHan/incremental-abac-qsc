"""Isolated log-only workers, paired synthetic logs, fresh full-ACL controls.

Parallel runs measure quality/throughput, not isolated comparative latency.
Ground truth is held by the preparing/evaluating parent, not log learner workers.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import sys
from time import perf_counter
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from src.research.baselines import run_process
from src.research.dtrm import DTRMMiner
from src.research.dtrm_rules import canonical_rule
from src.research.evaluate import Evaluator,metrics,positions
from src.research.io import rule_json,rule_from_json
from src.research.log_adapter import catalogue_document,load_catalogue,read_log,scoped_observations,file_hash
from src.research.log_to_rebac import LogToReBAC
from src.research.model import Atom,Label
from src.research.parser import parse
from src.research.reporting import oral_catalogue_text,oral_rules_text


FAMILIES=['healthcare','project-management','university','eWorkforce','e-doc']


def write_json(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(data,indent=2)+'\n');temp.replace(path)


def code_hash():
    paths=sorted((ROOT/'src/research').glob('*.py'))+[Path(__file__)]
    return hashlib.sha256(b''.join(str(p.relative_to(ROOT)).encode()+p.read_bytes() for p in paths)).hexdigest()


def worker(config_path):
    spec=json.loads(Path(config_path).read_text());out=Path(config_path).parent/'learned'
    if spec['code_sha256']!=code_hash():raise ValueError('worker code changed after manifest freeze')
    c=load_catalogue(spec['graph']);events=read_log(spec['log']);e=Evaluator(c)
    start=perf_counter()
    if spec['method'] in {'vt','hybrid','dtrm'}:
        flow=LogToReBAC(backend=spec['method'],**spec['config'])
        flow.fit(c,events);flow.export(out)
    else:
        obs,scope=scoped_observations(events,c,policy_epoch='0',as_of=0)
        if spec['method']=='full_acl_dtrm':
            miner=DTRMMiner(c,complete_acl=True);miner.fit(obs);rules=miner.rules
            report=dict(miner.stats,complete_acl_used=True,scope=scope)
        elif spec['method']=='observed_only':
            helper=DTRMMiner(c);rules=[]
            for o in obs:
                if o.confirmed_label!=Label.PERMIT:continue
                s,r,a=o.permission
                rules.append(canonical_rule([*helper._type_atoms(c.users[s]['__type__'],c.resources[r]['__type__']),
                    Atom('subject','id','in',(s,)),Atom('resource','id','in',(r,))],{a},'ORAL2'))
            report=dict(status='completed',complete_acl_used=False,scope=scope)
        else:raise ValueError('unknown benchmark method')
        out.mkdir(parents=True,exist_ok=True)
        write_json(out/'policy.json',dict(rules=[rule_json(r) for r in rules]))
        (out/'policy.oral').write_text(oral_rules_text(rules))
        (out/'objects.oral').write_text(oral_catalogue_text(c))
        report.update(total_seconds=perf_counter()-start,rules=len(rules),wsc=sum(r.wsc for r in rules),
                      identity_rules=sum(r.uses_identity for r in rules),
                      relational_rules=sum(any(a.side=='constraint' for a in r.atoms) for r in rules))
        write_json(out/'report.json',report)


def prepare(args):
    registry=json.loads((ROOT/'datasets/benchmark_sources/research_registry.json').read_text())['datasets']
    entries=[min((e for e in registry if e['group']=='rebac_oral_full' and e['family']==family),
                 key=lambda e:(e['size_parameter'],e['source_replica'])) for family in args.families]
    code=code_hash();jobs=[]
    for entry in entries:
        source=ROOT/entry['path']
        if file_hash(source)!=entry['sha256']:raise ValueError('source hash mismatch')
        ds=parse(source,allow_source_repairs=True);e=Evaluator(ds.catalogue);truth=e.policy(ds.reference_rules)
        data=args.output/'data'/entry['family'];data.mkdir(parents=True,exist_ok=True)
        graph=data/'graph.json';write_json(graph,catalogue_document(ds.catalogue))
        positive=list(positions(truth));negative=list(positions(e.all_bits&~truth))
        tracks=[('full_acl',0,1.,0,'uniform')]
        for seed in args.seeds:
            for fraction in args.completeness:
                for sampling in args.sampling:
                    for n in [0,args.negatives]:tracks.append(('partial',seed,fraction,n,sampling))
        for track,seed,fraction,n,sampling in tracks:
            rng=random.Random(seed)
            count=max(1,round(len(positive)*fraction))
            if track=='full_acl':ps=positive
            elif sampling=='uniform':ps=sorted(rng.sample(positive,count))
            else:
                # Usage bias: 20% of subjects have 20x request weight. No label
                # or target rule is used to choose the hot subjects.
                hot=set(random.Random(seed+17).sample(e.users,max(1,round(len(e.users)*.2))))
                weighted=[(-math.log(max(rng.random(),1e-300))/(20 if e.permission(i)[0] in hot else 1),i)
                          for i in positive]
                ps=sorted(i for _,i in sorted(weighted)[:count])
            ns=sorted(random.Random(seed+1000003).sample(negative,min(n,len(negative))))
            rows=[]
            for indices,label in [(ps,'PERMIT'),(ns,'DENY')]:
                for index in indices:
                    s,r,a=e.permission(index)
                    rows.append(dict(subject=s,resource=r,action=a,timestamp=0,graph_version='0',policy_epoch='0',
                                     decision=label,confirmed_label=label,provenance='synthetic_reference_evaluator'))
            tag=f'{track}_{sampling}_c{fraction:g}_n{n}_s{seed}';log=data/(tag+'.jsonl')
            log.write_text(''.join(json.dumps(row)+'\n' for row in rows))
            methods=['full_acl_dtrm'] if track=='full_acl' else args.methods
            for method in methods:
                key=f'{entry["family"]}/{tag}/{method}';folder=args.output/'jobs'/key
                spec=dict(graph=str(graph.resolve()),log=str(log.resolve()),method=method,
                          code_sha256=code,config=dict(max_unknown_fraction=args.alpha,
                            max_expansions=args.max_expansions,beam_width=args.beam_width,max_atoms=4))
                config=folder/'worker.json';write_json(config,spec)
                jobs.append(dict(key=key,family=entry['family'],track=track,seed=seed,completeness=fraction,
                                 sampling=sampling,
                                 initial_negatives=len(ns),positive_labels=len(ps),method=method,
                                 config=str(config.resolve()),log_sha256=file_hash(log),graph_sha256=file_hash(graph)))
    manifest=dict(kind=args.kind,truth_access='parent_only_for_log_workers',
                  datasets=entries,jobs=jobs,code_sha256=code,config=vars(args)|{'output':str(args.output)},
                  hardware=dict(platform=platform.platform(),cpus=os.cpu_count(),python=sys.version),
                  timing='concurrent throughput measurements; not isolated speedup claims')
    # argparse worker field is None, all remaining values JSON-serializable.
    write_json(args.output/'manifest.json',manifest)
    return manifest


def evaluate_job(job,process,cache):
    row=dict(job,process=process,status=process['status'])
    if process['status']!='completed':return row
    folder=Path(job['config']).parent/'learned'
    report=json.loads((folder/'report.json').read_text())
    rules=tuple(rule_from_json(r) for r in json.loads((folder/'policy.json').read_text())['rules'])
    e,truth=cache[job['family']];pred=e.policy(rules)
    spec=json.loads(Path(job['config']).read_text());obs,_=scoped_observations(read_log(spec['log']),e.catalogue,policy_epoch='0',as_of=0)
    seen=e.permission_bits(o.permission for o in obs)
    p=e.permission_bits(o.permission for o in obs if o.confirmed_label==Label.PERMIT)
    n=e.permission_bits(o.permission for o in obs if o.confirmed_label==Label.DENY)
    row.update(quality=metrics(pred,truth),heldout=metrics(pred,truth,domain=e.all_bits&~seen),
               hidden_positive_recovery=(pred&truth&~p).bit_count()/max(1,(truth&~p).bit_count()),
               confirmed_deny_violations=(pred&n).bit_count(),unrecovered_confirmed_permits=(p&~pred).bit_count(),
               learning=report,heldout_requests=(e.all_bits&~seen).bit_count())
    write_json(Path(job['config']).parent/'evaluation.json',row)
    return row


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--worker',type=Path)
    ap.add_argument('--output',type=Path,default=ROOT/'outputs/research/log_to_rebac_2026-10-08')
    ap.add_argument('--families',nargs='+',default=FAMILIES)
    ap.add_argument('--methods',nargs='+',default=['observed_only','dtrm','vt','hybrid'])
    ap.add_argument('--seeds',nargs='+',type=int,default=[101,307,809])
    ap.add_argument('--sampling',nargs='+',choices=['uniform','subject_skew'],default=['uniform'])
    ap.add_argument('--kind',choices=['development_pilot','frozen_evaluation'],default='development_pilot')
    ap.add_argument('--completeness',nargs='+',type=float,default=[.2,.6])
    ap.add_argument('--negatives',type=int,default=20)
    ap.add_argument('--alpha',type=float,default=.8)
    ap.add_argument('--beam-width',type=int,default=12)
    ap.add_argument('--max-expansions',type=int,default=100000)
    ap.add_argument('--workers',type=int,default=4)
    ap.add_argument('--timeout',type=int,default=120)
    ap.add_argument('--memory-gib',type=float,default=3)
    ap.add_argument('--resume',action='store_true')
    args=ap.parse_args()
    if args.worker:
        try:worker(args.worker)
        except Exception:
            traceback.print_exc();return 1
        return 0
    args.output=args.output.resolve()
    if args.workers<1 or not args.families or args.negatives<1 or any(not 0<f<=1 for f in args.completeness):
        ap.error('invalid campaign bounds')
    manifest_path=args.output/'manifest.json'
    if args.resume:
        manifest=json.loads(manifest_path.read_text())
        if manifest['code_sha256']!=code_hash():raise ValueError('code changed; use a new output folder')
    else:
        if manifest_path.exists():raise ValueError('output already contains a campaign; use --resume or a new folder')
        manifest=prepare(args)
    cache={}
    for entry in manifest['datasets']:
        ds=parse(ROOT/entry['path'],allow_source_repairs=True);e=Evaluator(ds.catalogue)
        cache[entry['family']]=(e,e.policy(ds.reference_rules))
    def execute(job):
        folder=Path(job['config']).parent
        process=folder/'process.json'
        if args.resume and process.exists() and (folder/'learned/report.json').exists():
            record=json.loads(process.read_text())
            if record['status']=='completed':return job,record
        return job,run_process([sys.executable,Path(__file__),'--worker',job['config']],folder,
                               cwd=ROOT,timeout=args.timeout,memory_gib=args.memory_gib)
    rows=[];started=perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(execute,j) for j in manifest['jobs']]
        for future in as_completed(futures):
            job,process=future.result()
            try:row=evaluate_job(job,process,cache)
            except Exception as exc:row=dict(job,status='evaluation_failed',error=str(exc),process=process)
            rows.append(row)
            # Per-job evaluation is durable above; avoid rewriting the entire
            # growing report on every completion in larger parallel campaigns.
            if len(rows)%20==0 or len(rows)==len(futures):write_json(args.output/'results.json',rows)
            q=row.get('quality',{})
            if len(rows)%20==0 or len(rows)==len(futures) or row['status']!='completed':
                print(f'{len(rows)}/{len(futures)} {job["key"]}: {row["status"]} FP={q.get("fp")} FN={q.get("fn")}',flush=True)
    write_json(args.output/'campaign.json',dict(jobs=len(rows),wall_seconds=perf_counter()-started,
        completed=sum(r['status']=='completed' for r in rows),workers=args.workers,
        memory_limit_gib_per_worker=args.memory_gib,timeout_seconds=args.timeout))
    return int(any(r['status']!='completed' for r in rows))


if __name__=='__main__':raise SystemExit(main())
