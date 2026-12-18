"""Descriptive A/B evidence on held-out log labels, never target policies."""
from __future__ import annotations
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
import statistics as stats


def describe(values):
    values=[v for v in values if v is not None]
    return dict(n=len(values),mean=stats.mean(values) if values else None,
                sd=stats.stdev(values) if len(values)>1 else (0 if values else None),
                median=stats.median(values) if values else None,
                min=min(values) if values else None,max=max(values) if values else None)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('campaign',type=Path);ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args();campaign=args.campaign.resolve()
    read=lambda path:json.loads(path.read_text())
    manifest=read(campaign/'manifest.json');rows=read(campaign/'results.json');run=read(campaign/'campaign.json')
    groups=defaultdict(list);arms=defaultdict(list);attempted=defaultdict(list)
    for row in rows:
        attempted[(row['family'],row['split'],row['arm'])].append(row)
        if row['status']=='completed':
            groups[(row['family'],row['split'],row['arm'])].append(row);arms[row['arm']].append(row)
    cells=[]
    for (family,split,arm),all_rows in sorted(attempted.items()):
        group=groups[(family,split,arm)]
        cell=dict(family=family,split=split,arm=arm,runs=len(group),attempted=len(all_rows),
                  process_statuses=dict(Counter(r['status'] for r in all_rows)))
        for metric in ['tp','fp','tn','fn','f1','precision','recall','recovery_log','fpr','permits','denies','specificity','balanced_accuracy','labelled_requests']:
            cell[metric]=describe([r['test_metrics'].get(metric) for r in group])
        cell['mixed_test']={key:describe([r['mixed_partition_test'][key] for r in group])
                            for key in ['fp','fn','f1','specificity','balanced_accuracy','labelled_requests']}
        for key in ['rules','wsc','wsc_guard','wsc_without_guard','literals','relational_rules','identity_rules','learned_root_identity_rules','total_seconds','feature_seconds','learning_seconds','export_seconds','export_verify_seconds']:
            cell[key]=describe([r['learning'].get(key) for r in group])
        cell['macro_partition']={metric:describe([stats.mean(values) if values else None for values in
            [[p[metric] for p in r.get('partition_metrics',[]) if p.get(metric) is not None] for r in group]])
            for metric in ['recall','precision','fpr','f1','balanced_accuracy']}
        cell['diagnostic_baselines']={name:{metric:describe([r.get('diagnostic_baselines',{}).get(name,{}).get(metric) for r in group])
            for metric in ['recall','precision','fpr','f1']} for name in ['permit_all','deny_all','observed_permit_only']}
        cell['training_status']=dict(Counter(r['learning']['status'] for r in group))
        cell['single_class_partitions']=describe([sum(p['single_class'] for p in r['learning']['partitions']) for r in group])
        cell['unseen_partition_test_requests']=describe([r['unseen_partition_test_requests'] for r in group])
        cells.append(cell)
    by_arm={}
    for arm,group in sorted(arms.items()):
        by_arm[arm]=dict(runs=len(group),training_status=dict(Counter(r['learning']['status'] for r in group)),
            training_errors=sum(r['learning']['training']['fp']+r['learning']['training']['fn'] for r in group),
            worker_forbidden_reads=sum(r['audit']['blocked_reads'] for r in group),
            budget_exhaustions=sum(any(p['status']=='search_budget_exhausted' for p in r['learning']['partitions']) for r in group))
    paired=defaultdict(dict)
    for r in rows:
        if r['status']=='completed':paired[(r['family'],r['split'],r['seed'])][r['arm']]=r
    deltas=[]
    for (family,split,seed),pair in sorted(paired.items()):
        if 'A_all' not in pair or 'B_all' not in pair:continue
        a,b=pair['A_all'],pair['B_all']
        delta=dict(family=family,split=split,seed=seed,
            f1_B_minus_A=(b['test_metrics']['f1']-a['test_metrics']['f1']
                          if b['test_metrics']['f1'] is not None and a['test_metrics']['f1'] is not None else None),
            fp_B_minus_A=b['test_metrics']['fp']-a['test_metrics']['fp'],
            fn_B_minus_A=b['test_metrics']['fn']-a['test_metrics']['fn'],
            wsc_B_minus_A=b['learning']['wsc']-a['learning']['wsc'])
        for metric in ['recall','precision','fpr']:
            av=a['test_metrics'].get(metric);bv=b['test_metrics'].get(metric)
            delta[metric+'_B_minus_A']=bv-av if av is not None and bv is not None else None
        deltas.append(delta)
    native_path=campaign/'native_checks.json'
    report=dict(campaign=str(campaign),implementation_sha256=manifest['implementation_sha256'],
        datasets=manifest['datasets'],run=run,arms=by_arm,cells=cells,paired_deltas=deltas,
        failures=[dict(key=r['key'],status=r['status'],error=r.get('error'),process=r.get('process')) for r in rows if r['status']!='completed'],
        native_checks=read(native_path) if native_path.exists() else dict(total=0,matched=0,status='not_run'),
        truth_usage='No source/reference policy or complete ACL; labels from saved train/test logs only.',
        scope='Request-heldout and label-heldout endpoints in a graph visible during training; not production logs.',
        inferential_limit='Means and sample SD are descriptive. Split seeds of one population per family are not independent populations.',
        metric_definition='Recovery = recall of labelled test PERMIT; undefined denominators = null; WSC of exported signed ORAL2 policy including guards.')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(jobs=len(rows),cells=len(cells),native_matched=report['native_checks']['matched'])))


if __name__=='__main__':main()
