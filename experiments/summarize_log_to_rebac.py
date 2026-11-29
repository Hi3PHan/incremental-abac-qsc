"""Compact, reproducible descriptive evidence for the log-to-ReBAC campaign."""
from __future__ import annotations

import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
import statistics


def describe(values):
    return dict(n=len(values),mean=statistics.mean(values),
                sd=statistics.stdev(values) if len(values)>1 else 0,min=min(values),max=max(values))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--campaign',type=Path,required=True)
    ap.add_argument('--queries',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args()
    read=lambda p:json.loads(p.read_text())
    rows=read(args.campaign/'results.json');queries=read(args.queries/'results.json')
    manifest=read(args.campaign/'manifest.json')
    methods={}
    for method in sorted({r['method'] for r in rows}):
        subset=[r for r in rows if r['method']==method];good=[r for r in subset if r['status']=='completed']
        methods[method]=dict(runs=len(subset),process_status=dict(Counter(r['status'] for r in subset)),
            policy_status=dict(Counter(r['learning'].get('status','unspecified') for r in good)),
            deny_violations=sum(r['confirmed_deny_violations'] for r in good),
            runs_with_unrecovered_permits=sum(r['unrecovered_confirmed_permits']>0 for r in good),
            runs_with_failed_components=sum(bool(r['learning'].get('failed_components')) for r in good),
            search_budget_exhausted=sum(any(c.get('status')=='search_budget_exhausted' for c in r['learning'].get('components',[])) for r in good),
            global_f1=describe([r['quality']['f1'] for r in good]))
    groups=defaultdict(list)
    for r in rows:
        if r['track']=='partial' and r['status']=='completed':
            groups[(r['family'],r['method'],r['completeness'],r['initial_negatives'],r['sampling'])].append(r)
    cells=[]
    for (family,method,completeness,negative,sampling),group in sorted(groups.items()):
        cell=dict(family=family,method=method,completeness=completeness,initial_negatives=negative,sampling=sampling)
        cell.update({key:describe([r['quality'][key] for r in group]) for key in ['fp','fn','precision','recall','f1']})
        cell['heldout_f1']=describe([r['heldout']['f1'] for r in group])
        cell['hidden_positive_recovery']=describe([r['hidden_positive_recovery'] for r in group])
        cell['identity_rules']=describe([r['learning']['identity_rules'] for r in group])
        cells.append(cell)
    paired=defaultdict(dict)
    for r in rows:
        if r['method'] in {'vt','hybrid'} and r['status']=='completed':
            paired[(r['family'],r['seed'],r['completeness'],r['initial_negatives'],r['sampling'])][r['method']]=r
    pairs=[p for p in paired.values() if set(p)=={'vt','hybrid'}]
    query_groups=defaultdict(list)
    for r in queries:
        if r['status']=='completed':query_groups[(r['family'],r['strategy'],r['budget'])].append(r)
    # Test/query domains must be identical across strategies and budgets.
    domains=defaultdict(set)
    for r in queries:
        if r['status']=='completed':domains[(r['family'],r['seed'])].add((r['test_sha256'],r['query_pool_sha256']))
    assert all(len(v)==1 for v in domains.values())
    query_cells=[]
    for (family,strategy,budget),group in sorted(query_groups.items()):
        cell=dict(family=family,strategy=strategy,budget=budget,
                  actual_queries=describe([r['queries'] for r in group]),
                  confirmed_deny_violations=sum(r['confirmed_deny_violations'] for r in group))
        cell.update({key:describe([r['fixed_test'][key] for r in group]) for key in ['fp','fn','f1']})
        query_cells.append(cell)
    full=[dict(family=r['family'],quality=r['quality'],wsc=r['learning']['wsc'],
               identity_rules=r['learning']['identity_rules'],relational_rules=r['learning']['relational_rules'])
          for r in rows if r['method']=='full_acl_dtrm' and r['status']=='completed']
    report=dict(campaign=str(args.campaign),queries=str(args.queries),code_sha256=manifest['code_sha256'],
        campaign_run=read(args.campaign/'campaign.json'),datasets=manifest['datasets'],methods=methods,
        full_acl=full,paired_hybrid_vt=dict(pairs=len(pairs),
            identical_permissions=sum(p['vt']['learning']['permission_sha256']==p['hybrid']['learning']['permission_sha256'] for p in pairs),
            mean_f1_delta=statistics.mean(p['hybrid']['quality']['f1']-p['vt']['quality']['f1'] for p in pairs)),
        cells=cells,query_cells=query_cells,query_process_status=dict(Counter(r['status'] for r in queries)),
        native_validation=read(args.campaign/'native_validation.json'),
        inference='Descriptive means and sample SD, not independence or significance claims across seeds/domains.')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(jobs=len(rows),query_jobs=len(queries),native_matched=report['native_validation']['matched'])))


if __name__=='__main__':main()
