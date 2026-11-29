"""Frozen development / Pareto selection / fresh confirmation for JSON mining."""
from __future__ import annotations
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import shutil
import sys
from time import perf_counter

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.incremental.evolution import EvolutionConfig
from src.incremental.json_balanced import VARIANTS
from src.incremental.json_improvements import pipeline_for_profile
from src.incremental.json_mining import (FrozenJsonPolicy, JsonEvolutionScenario, JsonIncrementalExperiment,
    materialize, split_policy, survival_rows, serialize_rule, write_json, read_document)
from src.incremental.json_semantics import audit_source, digest
from src.incremental.json_survival import kaplan_meier

DEV=[42,7,11,23,47,101]
CONFIRM=[19,53,89,137,233,307,401,503,601,709]
STUDY=ROOT/'outputs/json_balanced_20261024'


def code_hashes():
    files=[*sorted((ROOT/'src/incremental').glob('*.py')),Path(__file__)]
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def inputs(root):
    started=perf_counter();data=ROOT/'docs/examples/json_mining'
    rules,constraints,audit,manifest=audit_source(data/'source.json',data/'repairs.json')
    catalogue=read_document(data/'catalogue.json');catalogue['actions']=sorted({a for r in rules for a in r['actions']})
    coverage,contexts,verification=materialize(rules,constraints,catalogue)
    if verification['issues']:raise RuntimeError('unresolved JSON semantics')
    write_json(root/'audit.json',audit);write_json(root/'verification.json',verification)
    write_json(root/'catalogue.json',catalogue)
    write_json(root/'reference_policy.json',dict(rules=rules,constraints=constraints))
    return dict(rules=rules,constraints=constraints,catalogue=catalogue,coverage=coverage,contexts=contexts,
                preprocessing_seconds=perf_counter()-started,source_sha256=digest(read_document(data/'source.json')),
                repairs_sha256=digest(manifest),catalogue_sha256=digest(catalogue))


def run_seed(args):
    data,seed,profiles,batches,requests,folder=args
    folder=Path(folder)/f'seed_{seed}';folder.mkdir(parents=True,exist_ok=True)
    base,targets=split_policy(data['coverage'],seed)
    base_cover=set().union(*(g['coverage'] for g in base)) if base else set()
    write_json(folder/'split.json',dict(base=[dict(id=g['id'],source_ids=g['source_ids']) for g in base],
        targets=[dict(id=g['id'],source_ids=g['source_ids'],activation_batch=2,delta=sorted(g['delta'])) for g in targets]))
    missing=set().union(*(g['delta'] for g in targets)) if targets else set()
    snapshots={p:{m:{} for m in ['local','global_recompute']} for p in profiles}
    totals={p:Counter() for p in profiles};timing={p:Counter() for p in profiles}
    configs={};equivalence=[];generation=0.
    for cid,context in data['contexts'].items():
        started=perf_counter()
        scenario=JsonEvolutionScenario(data['catalogue'],cid,base_cover,targets,context,
            EvolutionConfig(seed=seed,total_batches=batches,requests_per_batch=requests))
        generation+=perf_counter()-started
        tape_hash=digest(scenario.tape)
        write_json(folder/cid/'tape.json',scenario.tape)
        write_json(folder/cid/'initial_policy.json',[serialize_rule(r) for r in scenario.initial_policy()])
        for profile in profiles:
            if profile=='p0':
                for mode in snapshots[profile]:snapshots[profile][mode][cid]=[set(scenario.base_permissions) for _ in range(batches)]
                totals[profile]['final_wsc']+=sum(r.complexity for r in scenario.initial_policy())
                totals[profile]['final_rules']+=len(scenario.initial_policy())
                continue
            for mode in ['local','global_recompute']:
                config=replace(pipeline_for_profile(profile,scenario.users,scenario.objects),maintenance_mode=mode)
                configs[f'{profile}/{mode}']=asdict(config)
                experiment=JsonIncrementalExperiment(scenario,config,profile=profile,trace_details=mode=='local')
                started=perf_counter();result=experiment.run();elapsed=perf_counter()-started
                if digest(scenario.tape)!=tape_hash or any(b.records!=requests for b in result.batches):
                    raise RuntimeError('raw tape or request budget changed')
                if any(b.reviewed>10 or b.biclique_recall!=1 or b.candidate_recall!=1 for b in result.batches):
                    raise RuntimeError('budget or graph/candidate equivalence failed')
                snapshots[profile][mode][cid]=experiment.snapshots
                leaf=folder/cid/profile/mode
                write_json(leaf/'batches.json',[b.to_dict() for b in result.batches])
                write_json(leaf/'permissions.json',sorted(experiment.snapshots[-1]))
                document=dict(context_id=cid,environment=context['environment'],catalogue_sha256=digest(data['catalogue']),
                    domain='frozen catalogue only',categorical_encoding='canonical JSON scalar tokens',profile=profile,
                    reference_aliases=bool(experiment.balanced and experiment.balanced.options.grammar),
                    rules=[serialize_rule(r) for r in result.current_rules],
                    deny_rules=[r for r in data['rules'] if r['effect']=='Deny'],constraints=data['constraints'])
                started=perf_counter()
                if FrozenJsonPolicy(document,data['catalogue']).permissions!=experiment.snapshots[-1]:
                    raise RuntimeError('export changed decisions')
                export_verification=perf_counter()-started
                write_json(leaf/'policy.json',document)
                if mode=='local':
                    t=totals[profile];t['reviewed']+=sum(b.reviewed for b in result.batches)
                    t['approved']+=sum(b.approved for b in result.batches)
                    t['skipped']+=sum(b.review_skipped for b in result.batches)
                    t['seconds']+=elapsed;t['export_verification_seconds']+=export_verification
                    t['final_wsc']+=sum(r.complexity for r in result.current_rules);t['final_rules']+=len(result.current_rules)
                    t['known_deny_screened']+=len(experiment.guard_screen)
                    t['feedback_filtered']+=sum(b.feedback_filtered for b in result.batches)
                    for phase in experiment.phase_timings:timing[profile][phase['phase']]+=phase['seconds']
                    for name,value in [('candidates',result.candidate_events),('holdout_trace',result.holdout_trace),
                        ('candidate_stages',experiment.candidate_stages),('permission_trace',experiment.permission_trace),
                        ('record_trace',experiment.record_trace),('guard_screen',experiment.guard_screen),
                        ('evidence_gate',experiment.evidence_gate.trace if experiment.evidence_gate else []),
                        ('phase_timings',experiment.phase_timings)]:write_json(leaf/(name+'.json'),value)
                    if experiment.balanced:
                        write_json(leaf/'reductions.json',experiment.balanced.reductions)
                        write_json(leaf/'extra_search.json',experiment.balanced.extra_trace)
                        write_json(leaf/'provenance.json',{k:sorted(v) for k,v in experiment.balanced.provenance.items()})
            for batch in range(batches):
                equal=snapshots[profile]['local'][cid][batch]==snapshots[profile]['global_recompute'][cid][batch]
                equivalence.append(dict(profile=profile,context=cid,batch=batch,equal=equal))
                if not equal:raise RuntimeError('local/global decisions differ')
            print(f'{seed} {cid} {profile} verified',flush=True)
    rows=[]
    for profile in profiles:
        survival=survival_rows(targets,snapshots[profile]['local'],batches)
        for mode in snapshots[profile]:
            write_json(folder/profile/mode/'survival.json',survival_rows(targets,snapshots[profile][mode],batches))
        km=kaplan_meier(survival,batches-3)
        write_json(folder/profile/'kaplan_meier.json',km)
        recovered=sum(tuple(q[1:]) in snapshots[profile]['local'][q[0]][-1] for q in missing)
        t=totals[profile];reviews=t['reviewed'];approved=t['approved']
        rows.append(dict(seed=seed,profile=profile,targets=len(targets),recovered=sum(r['event'] for r in survival),
            censored=sum(not r['event'] for r in survival),recovery_rate=sum(r['event'] for r in survival)/len(targets),
            target_permissions=len(missing),recovered_permissions=recovered,permission_recovery_rate=recovered/len(missing),
            review_precision=approved/reviews if reviews else None,rmst=km['rmst'],horizon=batches-3,
            reviewed=reviews,approved=approved,phase_seconds=dict(timing[profile]),**{k:v for k,v in t.items() if k not in ['reviewed','approved']}))
    write_json(folder/'equivalence.json',equivalence);write_json(folder/'config.json',configs)
    write_json(folder/'generation.json',dict(seconds=generation))
    write_json(folder/'results.json',rows)
    print('COMPLETE',seed,[(r['profile'],round(r['review_precision'] or 0,3),r['recovered']) for r in rows],flush=True)
    return rows


def macro(rows):
    groups={p:[r for r in rows if r['profile']==p] for p in sorted({r['profile'] for r in rows})}
    return {p:{k:sum(r[k] or 0 for r in rs)/len(rs) for k in ['review_precision','recovery_rate','permission_recovery_rate','rmst','final_wsc']}
            for p,rs in groups.items()}


def select(root):
    rows=read_document(root/'development/results.json')+read_document(root/'development_extension/results.json');stats=macro(rows)
    base=stats['evidence-v2'];eligible=[p for p in VARIANTS if stats[p]['permission_recovery_rate']>=base['permission_recovery_rate']]
    def dominates(a,b):
        return all(stats[a][k]>=stats[b][k] for k in ['review_precision','recovery_rate']) and any(stats[a][k]>stats[b][k] for k in ['review_precision','recovery_rate'])
    pareto=[p for p in eligible if not any(dominates(q,p) for q in eligible if q!=p)]
    if not pareto:raise RuntimeError('no eligible Pareto configuration')
    tie=lambda p:(stats[p]['rmst'],stats[p]['final_wsc'],p)
    precision=min(pareto,key=lambda p:(-stats[p]['review_precision'],*tie(p)))
    recovery=min(pareto,key=lambda p:(-stats[p]['recovery_rate'],*tie(p)))
    balanced=min(pareto,key=lambda p:((1-stats[p]['review_precision'])**2+(1-stats[p]['recovery_rate'])**2,*tie(p)))
    chosen=list(dict.fromkeys([precision,recovery,balanced]))
    frozen=dict(development_seeds=DEV,confirmation_seeds=CONFIRM,selected=chosen,pareto=pareto,
        representatives=dict(precision=precision,recovery=recovery,balanced=balanced),macro=stats,
        options={p:asdict(VARIANTS[p]) for p in chosen},implementation_sha256=code_hashes(),
        selection='Macro precision/full target recovery Pareto, permission recovery floor at v2; equal distance to (1,1).')
    path=root/'selection.json'
    if path.exists():raise RuntimeError('selection already frozen')
    write_json(path,frozen)
    for name in frozen['implementation_sha256']:
        target=root/'evaluated_source'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,target)
    print(json.dumps(frozen,indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=STUDY)
    parser.add_argument('--phase',choices=['development','extension','select','confirmation','sensitivity','smoke'],required=True)
    parser.add_argument('--jobs',type=int,default=1)
    args=parser.parse_args();root=args.root;root.mkdir(parents=True,exist_ok=True)
    if args.phase=='select':select(root);return
    profiles=['p0','baseline','evidence-v2',*(p for p in VARIANTS if p!='evidence-v3-rg')];seeds=DEV;settings=[(8,120,args.phase)]
    if args.phase=='extension':profiles=['evidence-v3-rg'];settings=[(8,120,'development_extension')]
    if args.phase=='smoke':profiles=['evidence-v3-r','evidence-v3-rq3g'];seeds=[42]
    if args.phase in ['confirmation','sensitivity']:
        frozen=read_document(root/'selection.json')
        if frozen['implementation_sha256']!=code_hashes():raise RuntimeError('evaluated code changed since freeze')
        profiles=['p0','baseline','evidence-v2',*frozen['selected']]
        seeds=CONFIRM
        if args.phase=='sensitivity':settings=[(16,120,'sensitivity_batches'),(8,240,'sensitivity_requests')]
    data=inputs(root)
    for batches,requests,name in settings:
        folder=root/name
        if folder.exists() and any(folder.iterdir()):raise RuntimeError('phase output must be empty')
        protocol=dict(phase=name,seeds=seeds,profiles=profiles,batches=batches,requests=requests,review_top_k=10,jobs=args.jobs,
            development_seeds=DEV,confirmation_seeds=CONFIRM,implementation_sha256=code_hashes(),
            **{k:data[k] for k in ['source_sha256','repairs_sha256','catalogue_sha256','preprocessing_seconds']})
        write_json(folder/'protocol.json',protocol)
        tasks=[(data,s,profiles,batches,requests,str(folder)) for s in seeds]
        if args.jobs==1:results=[run_seed(t) for t in tasks]
        else:
            with ProcessPoolExecutor(max_workers=args.jobs) as executor:results=list(executor.map(run_seed,tasks))
        write_json(folder/'results.json',[r for rows in results for r in rows])


if __name__=='__main__':main()
