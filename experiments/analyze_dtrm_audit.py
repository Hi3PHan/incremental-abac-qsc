"""Report every planned native DTRM audit job, including pending/error runs."""
from __future__ import annotations
import argparse
from collections import defaultdict,Counter
import csv
import json
from pathlib import Path
import os
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.research-runtime/matplotlib-cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def describe(values):
    a=np.asarray(values,dtype=float)
    if not len(a):return None
    q=np.quantile(a,[.25,.5,.75])
    return dict(count=len(a),mean=float(a.mean()),std=float(a.std(ddof=1)) if len(a)>1 else None,
                median=float(q[1]),q1=float(q[0]),q3=float(q[2]),iqr=float(q[2]-q[0]))


def summarize(folder):
    manifest=json.loads((folder/'manifest.json').read_text());rows=[];groups=defaultdict(list)
    matrix_groups=defaultdict(set)
    for spec in manifest['jobs']:
        if spec['stage']!='tree':continue
        job=Path(spec['folder']);path=job/'result.json'
        r=json.loads(path.read_text()) if path.exists() else dict(status='pending')
        row={k:spec[k] for k in ['dataset','criterion','tie_breaker','seed','code_sha256']}
        row.update({k:r.get(k) for k in ['status','error','f1','precision','recall','jaccard','fp','fn',
            'wsc','rule_count','root_identity_rule_count','path_id_constant_rule_count','node_count','max_depth',
            'tree_fit_seconds','wall_seconds','feature_preparation_seconds','mining_seconds']})
        row['artifact_folder']=str(job)
        if r.get('worker_process'):row['peak_rss_gib']=r['worker_process']['peak_rss_bytes']/1024**3
        if r['status']=='completed':
            matrix_groups[spec['dataset']].add(tuple(r['matrix_fingerprints']))
            # A sum of separately measured serial stages is reconstructed cost,
            # not a fresh independent measurement of a complete cold pipeline.
            row['reconstructed_cold_seconds']=r['feature_preparation_seconds']+r['wall_seconds']
        rows.append(row);groups[(spec['dataset'],spec['criterion'],spec['tie_breaker'])].append(row)
    summaries=[]
    for key,items in groups.items():
        completed=[r for r in items if r['status']=='completed']
        summary=dict(dataset=key[0],criterion=key[1],tie_breaker=key[2],planned=len(items),
            status_counts=dict(Counter(r['status'] for r in items)),source_populations=1,
            repeats_are_algorithm_seeds_not_independent_populations=True,
            metrics={name:describe([r[name] for r in completed if r.get(name) is not None])
                for name in ['wsc','rule_count','root_identity_rule_count','tree_fit_seconds','wall_seconds',
                             'reconstructed_cold_seconds','peak_rss_gib']})
        summaries.append(summary)
    by={(r['dataset'],r['criterion'],r['tie_breaker'],r['seed']):r for r in rows};effects=[]
    contrasts=[(('entropy','stock_sklearn'),('gini','stock_sklearn')),
               (('entropy','stock_sklearn'),('entropy','feature_wsc_then_canonical_key')),
               (('gini','stock_sklearn'),('gini','feature_wsc_then_canonical_key'))]
    for dataset,_,_,seed in by:
        for a,b in contrasts:
            left=by.get((dataset,*a,seed));right=by.get((dataset,*b,seed))
            if not left or not right:continue
            contrast=str(a)+' -> '+str(b)
            if any(e['dataset']==dataset and e['seed']==seed and e['contrast']==contrast for e in effects):continue
            effect=dict(dataset=dataset,seed=seed,contrast=contrast,statuses=[left['status'],right['status']])
            if left['status']==right['status']=='completed':
                for name in ['wsc','rule_count','root_identity_rule_count','tree_fit_seconds','wall_seconds']:
                    effect[name+'_difference']=right[name]-left[name]
            effects.append(effect)
    return dict(planned=manifest['tree_jobs'],counts=dict(Counter(r['status'] for r in rows)),jobs=rows,
                grouped=summaries,paired=effects,feature_matrices_equal=all(len(s)==1 for s in matrix_groups.values()),
                quality_claim='fixed development datasets; no independent confirmation claim',
                timing_claim='development audit timings; confirmation timings must run after configuration freeze')


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--input',type=Path,default=ROOT/'outputs/research/dtrm_audit')
    ap.add_argument('--output',type=Path);args=ap.parse_args();output=args.output or args.input/'analysis'
    output.mkdir(parents=True,exist_ok=True);report=summarize(args.input)
    (output/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    rows=report['jobs'];keys=sorted(set().union(*(r.keys() for r in rows)))
    with (output/'jobs.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,keys);writer.writeheader();writer.writerows(rows)
    datasets=sorted({r['dataset'] for r in rows});variants=sorted({(r['criterion'],r['tie_breaker']) for r in rows})
    fig,axes=plt.subplots(2,1,figsize=(12,8),constrained_layout=True)
    x=np.arange(len(datasets));width=.8/len(variants)
    for j,variant in enumerate(variants):
        vals=[];times=[]
        for dataset in datasets:
            selected=[r for r in rows if r['dataset']==dataset and (r['criterion'],r['tie_breaker'])==variant and r['status']=='completed']
            vals.append(np.median([r['wsc'] for r in selected]) if selected else np.nan)
            times.append(np.median([r['wall_seconds'] for r in selected]) if selected else np.nan)
        label=variant[0]+' / '+('stock' if variant[1]=='stock_sklearn' else 'WSC')
        offset=(j-(len(variants)-1)/2)*width
        axes[0].bar(x+offset,vals,width,label=label);axes[1].bar(x+offset,times,width,label=label)
    axes[0].set_ylabel('Policy WSC (exact recovery only)');axes[0].legend()
    axes[1].set_ylabel('Development audit seconds\n(excludes fixed feature generation)')
    for ax in axes:ax.set_xticks(x,[d.replace('rebac_oral_full_','').replace('rebac_iyer_comparison_','Iyer: ') for d in datasets],rotation=15)
    fig.savefig(output/'configuration_comparison.png',dpi=160);fig.savefig(output/'configuration_comparison.svg');plt.close(fig)
    print(json.dumps({k:report[k] for k in ['planned','counts','feature_matrices_equal']}))


if __name__=='__main__':main()
