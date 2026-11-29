"""Population-level paired uncertainty and preregistered pilot decisions."""
import csv
from collections import defaultdict
import json
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.research.population_generator_v1 import write_json
from src.research.log_adapter import file_hash
from experiments.run_recovery_wsc import OUT,OLD,DIAG,PILOT,read,source_hash


def average(values):
    values=[v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def interval(values,seed=20261010):
    values=np.array([v for v in values if v is not None],dtype=float)
    if not len(values):return dict(mean=None,low=None,high=None,populations=0)
    draws=np.random.default_rng(seed).choice(values,size=(10000,len(values)),replace=True).mean(axis=1)
    return dict(mean=float(values.mean()),low=float(np.quantile(draws,.025)),high=float(np.quantile(draws,.975)),populations=len(values))


def per_population(rows,metric):
    groups=defaultdict(list)
    for r in rows:groups[r['population']].append(r[metric])
    return {p:average(v) for p,v in groups.items()}


def paired(left,right,metric):
    a=per_population(left,metric);b=per_population(right,metric)
    names=sorted(a.keys()&b.keys())
    return interval([a[p]-b[p] for p in names if a[p] is not None and b[p] is not None])


def main():
    protocol=read(OUT/'protocol.lock.json');models=read(OUT/'models.lock.json')
    rows=[*read(OUT/'source_scores.json'),*read(OUT/'validation_scores.json'),*read(OUT/'test_scores.json')]
    fields=['family','representation','supervision','method','body','budget','role','population','shift','scope','precision','recall','tp','fp','fn','tn','universe','wsc','rules','conditions','max_path_length','max_rule_wsc','fit_seconds','status','search_incomplete','exact_recovery']
    with (OUT/'results.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fields,extrasaction='ignore');writer.writeheader();writer.writerows(rows)
    grouped=defaultdict(list)
    for r in rows:
        supervision='full' if r['supervision']=='full' else 'sparse_05'
        grouped[r['family'],r['representation'],supervision,r['method'],r['body'],r['budget'],r['role'],r['scope']].append(r)
    summary=[]
    for key,items in grouped.items():
        summary.append(dict(zip(['family','representation','supervision','method','body','budget','role','scope'],key),
            **{metric:interval(list(per_population(items,metric).values())) for metric in ['precision','recall','wsc']},
            undefined_precision=sum(r['precision'] is None for r in items),rows=len(items),
            exact_recovery_count=sum(r['exact_recovery'] for r in items)))
    write_json(OUT/'summary.json',summary)
    selections=read(OUT/'selection.lock.json')['choices'];selected=[]
    for choice in selections:
        test=[r for r in rows if r['role']=='test' and r['policy'] in choice['policies']]
        selected.append(dict(choice,test_precision=interval(list(per_population(test,'precision').values())),
            test_recall=interval(list(per_population(test,'recall').values())),
            test_all_p90=bool(test) and all(r['precision'] is not None and r['precision']>=.9 for r in test),
            test_all_p90r90=bool(test) and all(r['precision'] is not None and r['precision']>=.9 and r['recall'] is not None and r['recall']>=.9 for r in test)))
    write_json(OUT/'selected_results.json',selected)
    contrasts=[]
    for family in protocol['families']:
        def subset(rep,method,budget,role='test',supervision='sparse'):
            return [r for r in rows if r['family']==family and r['representation']==rep and r['method']==method and r['budget']==budget and r['body']==3 and r['role']==role and (r['supervision']=='full')==(supervision=='full') and r['scope']=='universe']
        contrasts.append(dict(family=family,contrast='search at WSC256, R1 sparse',recall_delta=paired(subset('R1','Witness_opt',256),subset('R1','Patterns_P',256),'recall'),
            precision_delta=paired(subset('R1','Witness_opt',256),subset('R1','Patterns_P',256),'precision'),
            all_p90=all(r['precision'] is not None and r['precision']>=.9 for r in subset('R1','Witness_opt',256))))
        contrasts.append(dict(family=family,contrast='representation, same Patterns_P unbounded',recall_delta=paired(subset('R1','Patterns_P',None),subset('R0','Patterns_P',None),'recall')))
        contrasts.append(dict(family=family,contrast='cover at WSC256, same candidates R1',recall_delta=paired(subset('R1','Patterns_opt',256),subset('R1','Patterns_P',256),'recall')))
    write_json(OUT/'paired_contrasts.json',contrasts)
    signals=[c for c in contrasts if c['contrast']=='search at WSC256, R1 sparse']
    recall_signal=any(c['all_p90'] and c['recall_delta']['mean'] is not None and c['recall_delta']['mean']>=.05 and c['recall_delta']['low']>0 for c in signals)
    other_safe=all(c['all_p90'] and c['recall_delta']['mean'] is not None and c['recall_delta']['mean']>=-.02 for c in signals)
    compact=[]
    for family in protocol['families']:
        a=next(c for c in selected if c['family']==family and c['representation']=='R1' and c['method']=='Patterns_P' and c['body']==3)
        b=next(c for c in selected if c['family']==family and c['representation']=='R1' and c['method']=='Witness_opt' and c['body']==3)
        ra=a['test_recall']['mean'];rb=b['test_recall']['mean']
        reduction=1-b.get('wsc',0)/a['wsc'] if a.get('wsc') else None
        passed=a['test_all_p90'] and b['test_all_p90'] and ra is not None and rb is not None and abs(rb-ra)<=.01 and reduction is not None and reduction>=.2
        compact.append(dict(family=family,wsc_reduction=reduction,same_quality=passed))
    wsc_signal=any(c['same_quality'] for c in compact)
    # No automatic launch: final route still requires fidelity/novelty and more templates.
    decision=dict(recall_signal=recall_signal,other_family_safe=other_safe,compactness=compact,
        numerical_signal_for_expansion=(recall_signal and other_safe) or (wsc_signal and other_safe),
        status='candidate_for_broader_validation' if ((recall_signal or wsc_signal) and other_safe) else 'no_confirmed_algorithm_signal',
        algorithm_novelty_established=False,journal_ready=False)
    write_json(OUT/'decision.json',decision)
    audits=[]
    for process in read(OUT/'fit_processes.json'):
        path=Path(read(process['config'])['output'])/'access_audit.json'
        if path.exists():audits.append(read(path))
    matched=[]
    for family in protocol['families']:
        for rep in protocol['representations']:
            for supervision in ['full',*[f'sparse_{s}' for s in protocol['log_seeds']]]:
                paths=[OUT/'fits'/f'{family}_{rep}_{supervision}_{method}_b3'/'candidate_receipt.json' for method in ['Patterns_P','Patterns_opt']]
                if all(p.exists() for p in paths):
                    same=read(paths[0])['candidate_hashes']==read(paths[1])['candidate_hashes']
                    if not same:raise ValueError('P/optimal candidate inputs differ')
                    matched.append(dict(family=family,representation=rep,supervision=supervision,matched=True))
    prior=read(OUT/'previous_artifacts.lock.json')
    unchanged=(prior['diagnostics_models']==file_hash(DIAG/'models.lock.json') and prior['diagnostics_scores']==file_hash(DIAG/'scores.json') and prior['negative_models']==file_hash(PILOT/'models.lock.json'))
    if not unchanged or any(a['blocked_reads'] for a in audits):raise ValueError('artifact or isolation audit failed')
    complete=dict(models=len(models),fit_jobs=len(read(OUT/'fit_processes.json')),score_rows=len(rows),
        validation_populations=len(read(OUT/'validation_manifest.lock.json')),test_populations=len(read(OUT/'test_manifest.lock.json')),
        matched_candidate_contrasts=len(matched),blocked_reads=sum(len(a['blocked_reads']) for a in audits),
        previous_artifacts_unchanged=unchanged,source_sha256=source_hash(),decision=decision,
        resource_failures=[p['id'] for p in read(OUT/'fit_processes.json') if p['status']!='completed'])
    write_json(OUT/'integrity_audit.json',dict(complete,matched_inputs=matched));write_json(OUT/'complete.json',complete)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(11,7),sharey=True)
    for ax,(family,rep) in zip(axes.ravel(),[(f,r) for f in protocol['families'] for r in protocol['representations']]):
        for method in ['Patterns_P','Patterns_opt','Witness_opt']:
            points=[s for s in summary if s['family']==family and s['representation']==rep and s['supervision']=='sparse_05' and s['method']==method and s['body']==3 and s['role']=='test' and s['scope']=='universe']
            points=sorted(points,key=lambda p:p['wsc']['mean'])
            ax.plot([p['wsc']['mean'] for p in points],[100*p['recall']['mean'] for p in points],'o-',label=method)
            for p in points:
                if p['precision']['mean'] is None or p['precision']['mean']<.9:ax.scatter(p['wsc']['mean'],100*p['recall']['mean'],marker='x',color='black')
        ax.set_title(f'{family} / {rep}');ax.set_xlabel('ORAL2 WSC');ax.set_ylabel('Recall (%)');ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=8);fig.suptitle('Frozen test frontiers; x marks mean precision <90%');fig.tight_layout()
    fig.savefig(OUT/'recovery_wsc.png',dpi=180);fig.savefig(OUT/'recovery_wsc.pdf');plt.close(fig)
    lines=['# ReBAC recovery–WSC pilot — 10/10/2026','',
        f'{len(models)} policy outputs; {complete["fit_jobs"]} sequential fit jobs; 12 validation and 18 test populations.',
        '','Semantic codes come from public constructor metadata. Full labels are a separate diagnostic. Test populations were generated after validation selection was locked.',
        '','## Selected sparse policies','',
        '| Family | Rep | Method/body | Budget | WSC | Test P | Test R | All P90/R90 |',
        '|---|---|---|---:|---:|---:|---:|---|']
    def pct(x):return 'NA' if x is None else f'{100*x:.2f}'
    for c in selected:
        lines.append(f'| {c["family"]} | {c["representation"]} | {c["method"]}/{c["body"]} | {c.get("budget","none")} | {c.get("wsc","NA")} | {pct(c["test_precision"]["mean"])} | {pct(c["test_recall"]["mean"])} | {c["test_all_p90r90"]} |')
    lines+=['','## Paired population contrasts','']
    for c in contrasts:
        d=c['recall_delta'];lines.append(f'- {c["family"]}, {c["contrast"]}: ΔR {pct(d["mean"])} pp; population bootstrap 95% CI [{pct(d["low"])}, {pct(d["high"])}].')
    lines+=['','## Representation ceilings','',
        '| Development dataset | Representation | R ceiling P90 | P95 | P99 | Zero-FP |',
        '|---|---|---:|---:|---:|---:|']
    for c in read(OUT/'capacity_summary.json'):
        zero=(c['permits']-c['collision_permits'])/c['permits'] if c['permits'] else None
        lines.append(f'| {c["dataset"]} | {c.get("representation","R0")} | '+ ' | '.join(pct(x['recall_max']) for x in c['ceilings'])+f' | {pct(zero)} |')
    lines+=['','## Full-label versus sparse source diagnostics','',
        '| Family | Rep | Method/body, unbounded | Sparse P/R | Full P/R | Full candidate union |',
        '|---|---|---|---:|---:|---:|']
    for family in protocol['families']:
        for rep in protocol['representations']:
            for method,body in [('Patterns_P',3),('Patterns_opt',3),('Failure_old',3),('Witness_opt',3),('Witness_opt',6)]:
                subset=[r for r in rows if r['family']==family and r['representation']==rep and r['method']==method and r['body']==body and r['role']=='development_train' and r['scope']=='universe' and r['budget'] is None]
                sparse=[r for r in subset if r['supervision']!='full'];full=[r for r in subset if r['supervision']=='full']
                receipt=OUT/'fits'/f'{family}_{rep}_full_{method}_b{body}'/'candidate_receipt.json'
                candidate_union=read(receipt)['union_positive'] if receipt.exists() else None
                lines.append(f'| {family} | {rep} | {method}/{body} | {pct(average([r["precision"] for r in sparse]))}/{pct(average([r["recall"] for r in sparse]))} | {pct(average([r["precision"] for r in full]))}/{pct(average([r["recall"] for r in full]))} | {candidate_union} |')
    lines+=['','## Decision','',json.dumps(decision,ensure_ascii=False,indent=2),
        '','## Limits','',
        'Two author-generated policy families, not independent organizations. Bootstrap resamples populations after averaging log seeds. Native checks cover all unique source policies and validation-selected policies on every test population. Candidate optimality is not grammar completeness. Timed-out jobs remain in the process inventory; missing policies cannot pass validation selection.',
        '','The novelty of solver-based cover and witness-guided search is not established by this pilot. Broader template and published-baseline validation is a separate evidence gate.']
    text='\n'.join(lines)+'\n';(OUT/'report.md').write_text(text)
    (ROOT/'docs/REBAC_RECOVERY_WSC_RESULTS_2026-10-10.md').write_text(text)
    write_json(ROOT/'docs/evidence/recovery_wsc_summary_2026-10-10_v5.json',complete)


if __name__=='__main__':main()
