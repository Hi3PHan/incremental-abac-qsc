"""Paired, frozen-tape comparison of baseline and the optional evidence-v2 flow.

Seed 42 is development; [7,11,23,47,101] are predeclared confirmation seeds.
All variants share targets, catalogue, horizon, request and Top-K budgets.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.incremental.evolution import EvolutionConfig
from src.incremental.json_improvements import pipeline_for_profile
from src.incremental.json_mining import (JsonEvolutionScenario,JsonIncrementalExperiment,compile_permissions,
    serialize_rule,materialize,split_policy,survival_rows,write_json,read_document)
from src.incremental.json_semantics import audit_source,digest
from src.incremental.json_survival import kaplan_meier
from src.incremental.policy import policy_semantics


def evaluate(output,seeds):
    output=Path(output)
    if output.exists() and any(output.iterdir()): raise ValueError('output must be empty')
    output.mkdir(parents=True,exist_ok=True)
    data=ROOT/'docs/examples/json_mining'
    rules,constraints,audit,manifest=audit_source(data/'source.json',data/'repairs.json')
    catalogue=read_document(data/'catalogue.json')
    catalogue['actions']=sorted({a for r in rules for a in r['actions']})
    coverage,contexts,verification=materialize(rules,constraints,catalogue)
    if verification['issues']: raise RuntimeError('source semantics unresolved')
    write_json(output/'verification.json',verification)
    write_json(output/'catalogue.json',catalogue)
    code_files=[*sorted((ROOT/'src/incremental').glob('*.py')),Path(__file__)]
    provenance={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in code_files}
    write_json(output/'protocol.json',dict(seeds=seeds,development_seed=42,confirmation_seeds=[7,11,23,47,101],
        profiles=['baseline','evidence-v2'],batches=8,requests_per_context_batch=120,review_top_k=10,
        source_sha256=digest(read_document(data/'source.json')),repairs_sha256=digest(manifest),
        catalogue_sha256=digest(catalogue),implementation_sha256=provenance))
    rows=[]
    for seed in seeds:
        print(f'SEED {seed}',flush=True)
        base,targets=split_policy(coverage,seed)
        base_cover=set().union(*(g['coverage'] for g in base)) if base else set()
        folder=output/f'seed_{seed}'
        write_json(folder/'split.json',dict(base=[dict(id=g['id'],source_ids=g['source_ids']) for g in base],
            targets=[dict(id=g['id'],source_ids=g['source_ids'],activation_batch=2,delta=sorted(g['delta'])) for g in targets]))
        snapshots={profile:{mode:{} for mode in ['local','global_recompute']} for profile in ['baseline','evidence-v2']}
        totals={profile:dict(reviewed=0,approved=0,known_deny_screened=0,known_deny_records=0,
                            filtered_by_feedback=0,seconds=0.,final_wsc=0,final_rules=0)
                for profile in snapshots}
        equivalence=[];configs={}
        for cid,context in contexts.items():
            scenario=JsonEvolutionScenario(catalogue,cid,base_cover,targets,context,
                                          EvolutionConfig(seed=seed,total_batches=8,requests_per_batch=120))
            expected_tape=digest(scenario.tape)
            if policy_semantics(compile_permissions(context['allowed']),scenario.users,scenario.objects)!=context['allowed']:
                raise RuntimeError('reference adapter mismatch')
            write_json(folder/cid/'tape.json',scenario.tape)
            for profile in snapshots:
                for mode in ['local','global_recompute']:
                    from dataclasses import replace
                    config=replace(pipeline_for_profile(profile,scenario.users,scenario.objects),maintenance_mode=mode)
                    configs[f'{profile}/{mode}']=asdict(config)
                    experiment=JsonIncrementalExperiment(scenario,config,profile=profile)
                    started=perf_counter();result=experiment.run();elapsed=perf_counter()-started
                    if digest(scenario.tape)!=expected_tape: raise RuntimeError('request tape changed')
                    if any(b.records!=120 for b in result.batches): raise RuntimeError('raw request budget changed')
                    snapshots[profile][mode][cid]=experiment.snapshots
                    leaf=folder/cid/profile/mode
                    write_json(leaf/'batches.json',[b.to_dict() for b in result.batches])
                    write_json(leaf/'candidates.json',result.candidate_events)
                    write_json(leaf/'holdout_trace.json',result.holdout_trace)
                    write_json(leaf/'evidence_gate.json',experiment.evidence_gate.trace if experiment.evidence_gate else [])
                    write_json(leaf/'guard_screen.json',experiment.guard_screen)
                    write_json(leaf/'policy.json',dict(context_id=cid,environment=context['environment'],
                        catalogue_sha256=digest(catalogue),domain='frozen catalogue only',
                        categorical_encoding='canonical JSON scalar tokens',profile=profile,
                        rules=[serialize_rule(r) for r in result.current_rules],
                        deny_rules=[r for r in rules if r['effect']=='Deny'],constraints=constraints))
                    if mode=='local':
                        t=totals[profile]
                        t['seconds']+=elapsed;t['reviewed']+=sum(b.reviewed for b in result.batches)
                        t['approved']+=sum(b.approved for b in result.batches)
                        t['known_deny_screened']+=len(experiment.guard_screen)
                        t['known_deny_records']+=sum(s['explicitly_denied'] for s in experiment.evidence_gate.trace) if experiment.evidence_gate else 0
                        t['filtered_by_feedback']+=sum(b.feedback_filtered for b in result.batches)
                        t['final_wsc']+=sum(r.complexity for r in result.current_rules)
                        t['final_rules']+=len(result.current_rules)
                for batch in range(8):
                    equal=snapshots[profile]['local'][cid][batch]==snapshots[profile]['global_recompute'][cid][batch]
                    equivalence.append(dict(profile=profile,context=cid,batch=batch,equal=equal))
                    if not equal: raise RuntimeError('local/global decisions differ')
                print(f'  {cid} {profile}: verified local/global; calls={totals[profile]["reviewed"]}',flush=True)
        missing=set().union(*(g['delta'] for g in targets)) if targets else set()
        for profile in snapshots:
            traces={}
            for mode in ['local','global_recompute']:
                survival=survival_rows(targets,snapshots[profile][mode],8)
                traces[mode]=survival
                write_json(folder/profile/mode/'survival.json',survival)
                write_json(folder/profile/mode/'kaplan_meier.json',kaplan_meier(survival,5))
            survival=traces['local'];t=totals[profile]
            covered=sum(tuple(q[1:]) in snapshots[profile]['local'][q[0]][-1] for q in missing)
            row=dict(seed=seed,profile=profile,targets=len(targets),recovered=sum(r['event'] for r in survival),
                censored=sum(not r['event'] for r in survival),recovery_rate=sum(r['event'] for r in survival)/len(targets) if targets else None,
                target_permissions=len(missing),recovered_permissions=covered,
                permission_recovery_rate=covered/len(missing) if missing else None,
                review_precision=t['approved']/t['reviewed'] if t['reviewed'] else None,
                rmst=kaplan_meier(survival,5)['rmst'],**t)
            rows.append(row)
            print(json.dumps(row),flush=True)
        write_json(folder/'equivalence.json',equivalence)
        write_json(folder/'config.json',configs)
        write_json(output/'results.json',rows)
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--seeds',type=int,nargs='+',default=[42,7,11,23,47,101])
    args=parser.parse_args()
    evaluate(args.output,args.seeds)


if __name__=='__main__':main()
