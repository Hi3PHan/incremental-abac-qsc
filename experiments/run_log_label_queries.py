"""Budgeted simulated labels with a fixed, disjoint query/test partition.

Reference policy is available to this benchmark's explicit label callback and
post-fit evaluator only; it is never passed to LogToReBAC. This is not a live
authorization service, human review, or the authors' active-learning algorithm.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib
import json
from pathlib import Path
import random
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.research.baselines import run_process
from src.research.evaluate import Evaluator,metrics,positions
from src.research.log_adapter import load_catalogue,read_log
from src.research.log_to_rebac import LogToReBAC
from src.research.model import Label
from src.research.parser import parse
from experiments.run_log_to_rebac import code_hash,write_json


def worker(config):
    spec=json.loads(config.read_text())
    if spec['code_sha256']!=code_hash():raise ValueError('benchmark code changed')
    ds=parse(ROOT/spec['source'],allow_source_repairs=True)
    graph=load_catalogue(spec['graph']);e=Evaluator(graph);truth=e.policy(ds.reference_rules)
    events=read_log(spec['log']);seen=e.permission_bits(event.permission for event in events)
    pool=e.permission_bits(e.permission(i) for i in random.Random(spec['seed']+71).sample(range(e.n),e.n//10))&~seen
    test=e.all_bits&~(seen|pool);trace=[]
    def labeler(permission,version,epoch):
        bit=e.permission_bits([permission])
        if not bit&pool or bit&test:raise ValueError('query outside reserved pool')
        if version!=graph.graph_version or epoch!='0':raise ValueError('stale label query')
        trace.append(permission)
        return Label.PERMIT if truth&bit else Label.DENY
    flow=LogToReBAC(backend='hybrid',max_unknown_fraction=.8)
    flow.fit(graph,events,labeler=labeler,query_budget=spec['budget'],query_strategy=spec['strategy'],
             query_pool=(e.permission(i) for i in positions(pool)),seed=spec['seed'])
    out=config.parent/'learned';flow.export(out);pred=e.policy(flow.rules)
    assert len(trace)==flow.report['label_queries']<=spec['budget']
    digest=lambda bits:hashlib.sha256(bits.to_bytes((e.n+7)//8,'little')).hexdigest()
    report=dict(spec,status='completed',quality=metrics(pred,truth),fixed_test=metrics(pred,truth,domain=test),
                test_sha256=digest(test),query_pool_sha256=digest(pool),test_requests=test.bit_count(),
                queries=flow.report['label_queries'],labels_received=flow.report['labels_received'],
                queried_positive=sum(q['label']=='PERMIT' for q in flow.report['query_trace']),
                queried_negative=sum(q['label']=='DENY' for q in flow.report['query_trace']),
                confirmed_deny_violations=flow.report['confirmed_deny_violations'],
                seconds=flow.report['total_seconds'],wsc=flow.report['wsc'])
    write_json(config.parent/'result.json',report)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--campaign',type=Path)
    ap.add_argument('--output',type=Path)
    ap.add_argument('--worker',type=Path)
    ap.add_argument('--workers',type=int,default=4)
    args=ap.parse_args()
    if args.worker:worker(args.worker);return 0
    if args.campaign is None or args.output is None:ap.error('campaign and output required')
    args.output=args.output.resolve()
    if (args.output/'manifest.json').exists():raise ValueError('use a new output folder')
    base=json.loads((args.campaign/'manifest.json').read_text());code=code_hash();jobs=[]
    sources={d['family']:d['path'] for d in base['datasets']}
    for job in base['jobs']:
        if not (job['method']=='hybrid' and job['sampling']=='uniform' and job['completeness']==.6
                and job['initial_negatives']==0 and job['seed'] in {307,809,2027}
                and job['family'] in {'healthcare','project-management','university'}):continue
        original=json.loads(Path(job['config']).read_text())
        for strategy,budget in [('random',0),('random',20),('expansion',20),('expansion',50)]:
            spec=dict(family=job['family'],seed=job['seed'],strategy=strategy,budget=budget,
                      graph=original['graph'],log=original['log'],source=sources[job['family']],code_sha256=code)
            config=args.output/job['family']/str(job['seed'])/f'{strategy}_{budget}'/'worker.json'
            write_json(config,spec);jobs.append(str(config))
    write_json(args.output/'manifest.json',dict(kind='simulated_budgeted_oracle',jobs=jobs,code_sha256=code,
               test_split='90% of unseen universe, fixed per family/seed; no test queries',
               heldout_entity_test=False,alpha=.8,backend='hybrid'))
    def execute(config):
        folder=Path(config).parent
        process=run_process([sys.executable,Path(__file__),'--worker',config],folder,cwd=ROOT,
                            timeout=180,memory_gib=3)
        if process['status']=='completed':return json.loads((folder/'result.json').read_text())
        return dict(config=config,status=process['status'],process=process)
    rows=[]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(execute,j) for j in jobs]
        for future in as_completed(futures):
            row=future.result();rows.append(row);write_json(args.output/'results.json',rows)
            print(f'{len(rows)}/{len(jobs)} {row.get("family",row.get("config"))}: {row["status"]}',flush=True)
    return int(any(r['status']!='completed' for r in rows))


if __name__=='__main__':raise SystemExit(main())
