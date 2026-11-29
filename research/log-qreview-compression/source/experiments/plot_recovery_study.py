"""Publication-oriented static figures from completed, audited study artifacts."""
import argparse
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

DS=['university','workforce','edocument']
R='efficient_simplified_generalize';RC='efficient_simplified_generalize_compact'
METHODS=['selected',R,RC];LABELS=['Selected','R','R + compaction']
COLORS=['#627d98','#087e8b','#e29a28']


def read_csv(p):
    with p.open() as f:return list(csv.DictReader(f))


def render(output):
    frozen=json.loads((output/'frozen_protocol.json').read_text())
    a=output/'confirmation_analysis';summary=read_csv(a/'summary.csv')
    rows=[json.loads(p.read_text()) for p in (output/'runs/confirmation'/frozen['source_sha256'][:12]).glob('*/summary.json')]
    assert len(rows)==450
    dest=output/'figures';dest.mkdir(exist_ok=True);saved=[]
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False})
    def save(fig,name):
        fig.tight_layout()
        for suffix in ('png','pdf'):
            p=dest/f'{name}.{suffix}';fig.savefig(p,dpi=180,bbox_inches='tight');saved.append(p)
        plt.close(fig)
    def stat(ds,method,metric):
        return next(r for r in summary if r['dataset']==ds and r['method']==method and r['metric']==metric and r['strategy']=='equal_strategy_average')
    fig,axes=plt.subplots(3,3,figsize=(11,8.2))
    for col,ds in enumerate(DS):
        for row,(metric,label) in enumerate([('heldout_recovery_rate','Full-target recovery'),('target_coverage_macro','Partial target coverage'),('final_policy_wsc','WSC')]):
            ax=axes[row,col]
            for i,method in enumerate(METHODS):
                s=stat(ds,method,metric)
                if not s['mean']:continue
                mean,lo,hi=map(float,(s['mean'],s['ci_low'],s['ci_high']))
                ax.bar(i,mean,color=COLORS[i],width=.65,yerr=[[max(0,mean-lo)],[max(0,hi-mean)]],capsize=3)
            ax.set_xticks(range(3),LABELS,rotation=14,ha='right');ax.set_ylabel(label)
            if row<2:ax.set_ylim(0,1.07)
            if row==0:ax.set_title(ds)
    fig.suptitle('Confirmation: equal strategy averages; seed-cluster 95% intervals',y=1.02)
    save(fig,'confirmation_quality')
    fig,axes=plt.subplots(1,3,figsize=(11,3.3))
    for ax,ds in zip(axes,DS):
        for method,label,color in zip(METHODS,LABELS,COLORS):
            points=[t for r in rows if r['dataset']==ds and r['method']==method for t in read_csv(output/r['folder']/'targets.csv')]
            ax.scatter([float(t['log_coverage']) for t in points],[float(t['partial_recovery']) for t in points],s=20,alpha=.5,label=label,color=color)
        ax.set(title=ds,xlabel='Unique post-activation log coverage',ylabel='Recovered target permissions',xlim=(-.02,1.03),ylim=(-.02,1.03))
    axes[-1].legend(fontsize=8);save(fig,'exposure_vs_recovery')
    fig,axes=plt.subplots(1,3,figsize=(11,3.2))
    for ax,ds in zip(axes,DS):
        totals=[]
        for method in METHODS:
            cost=[read_csv(output/r['folder']/'wsc_breakdown.csv') for r in rows if r['dataset']==ds and r['method']==method]
            totals.append({source:statistics.mean(sum(int(c['wsc']) for c in run if c['source']==source) for run in cost) for source in ['existing','accepted','other']})
        bottom=np.zeros(3)
        for source,color,label in [('existing','#627d98','Protected P0'),('accepted','#e29a28','Learned rules'),('other','#be4771','Other')]:
            values=[t[source] for t in totals]
            ax.bar(range(3),values,bottom=bottom,color=color,label=label);bottom+=values
        ax.set_xticks(range(3),LABELS,rotation=15,ha='right');ax.set(title=ds,ylabel='Mean WSC')
    axes[-1].legend(fontsize=8);save(fig,'wsc_sources')
    curves=read_csv(a/'survival.csv');fig,axes=plt.subplots(3,3,figsize=(10,8))
    for col,ds in enumerate(DS):
        for row,strategy in enumerate(['tail','diverse','random']):
            ax=axes[row,col]
            for method,label,color in zip(METHODS,LABELS,COLORS):
                c=[r for r in curves if r['dataset']==ds and r['strategy']==strategy and r['method']==method]
                if c:ax.step([int(r['time']) for r in c],[float(r['survival']) for r in c],where='post',label=label,color=color)
            ax.set(title=f'{ds}: {strategy}',xlabel='Batches since activation',ylabel='Not fully recovered S(t)',ylim=(-.03,1.03))
    axes[-1,-1].legend(fontsize=8);save(fig,'recovery_survival')
    fig,axes=plt.subplots(1,3,figsize=(11,3.2))
    for ax,ds in zip(axes,DS):
        for method,label,color in zip(METHODS,LABELS,COLORS):
            w=stat(ds,method,'final_policy_wsc');r=stat(ds,method,'heldout_recovery_rate')
            if not r['mean']:continue
            x,y=float(w['mean']),float(r['mean'])
            ax.errorbar(x,y,xerr=[[max(0,x-float(w['ci_low']))],[max(0,float(w['ci_high'])-x)]],
                yerr=[[max(0,y-float(r['ci_low']))],[max(0,float(r['ci_high'])-y)]],fmt='o',color=color,label=label,capsize=3)
        ax.set(title=ds,xlabel='Mean WSC',ylabel='Full-target recovery',ylim=(-.03,1.05))
    axes[-1].legend(fontsize=8);save(fig,'recovery_wsc_tradeoff')
    timing_audit=json.loads((output/'performance/timing_audit.json').read_text());assert timing_audit['status']=='passed'
    times=[json.loads(p.read_text()) for p in (output/'runs/timing'/timing_audit['source_sha256'][:12]).glob('*/summary.json')]
    variants=[('selected','local'),('simplified_generalize_compact','local'),(RC,'local'),(RC,'global_recompute')]
    labels=['Selected','R+C slow','R+C fast','R+C global']
    fields=['init_seconds','preparation_seconds','triage_seconds','mining_seconds','scoring_seconds','review_seconds','compaction_seconds','evaluation_seconds','wrapup_seconds']
    fig,axes=plt.subplots(1,3,figsize=(12,4.2))
    for ax,ds in zip(axes,DS):
        bottom=np.zeros(4)
        for field in fields:
            v=[statistics.mean(r[field] for r in times if r['dataset']==ds and r['method']==method and r['maintenance']==maintenance) for method,maintenance in variants]
            ax.barh(range(4),v,left=bottom,label=field.removesuffix('_seconds'));bottom+=v
        ax.set_yticks(range(4),labels);ax.invert_yaxis();ax.set(title=ds,xlabel='Mean seconds (exclusive stages)')
    axes[-1].legend(fontsize=7,bbox_to_anchor=(1.02,1));save(fig,'runtime_stages')
    (dest/'manifest.json').write_text(json.dumps(dict(source_sha256=frozen['source_sha256'],
        timing_source_sha256=timing_audit['source_sha256'],script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        packages={p:importlib.metadata.version(p) for p in ('numpy','matplotlib')},
        files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in saved}),indent=2)+'\n')
    print(dest)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    render(p.parse_args().output.resolve())
