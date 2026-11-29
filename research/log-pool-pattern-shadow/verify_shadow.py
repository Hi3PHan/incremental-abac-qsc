"""Readback audit of public proposals, eligibility, exact witnesses and funnel."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
from time import perf_counter

import run_shadow as runner
from run_shadow import read,write,sha,digest,base,PRIOR,DIAG,PARAMETERS,CATEGORIES
from solver import union
from src.incremental.policy import SemanticCache


def keys(value):
    if isinstance(value,dict):
        for key,v in value.items():
            yield key;yield from keys(v)
    elif isinstance(value,list):
        for v in value:yield from keys(v)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    out=parser.parse_args().output.resolve();protocol=runner.unchanged(out);started=perf_counter();base.forbid_execution()
    index=read(out/'index.json');assert len(index['groups'])==54
    group_map={(g['dataset'],g['seed'],g['strategy']):g for g in base.groups()}
    calls=proposals=retained=checked=0;unresolved=0;categories=Counter();mip_optimal=0
    allrows=[];allfunnel=[]
    for g in index['groups']:
        original=group_map[g['dataset'],g['seed'],g['strategy']];folder=PRIOR/original['folder']
        assert sha(out/g['public_pool'])==g['public_pool_sha256'] and sha(out/g['evaluated'])==g['evaluated_sha256']
        public=read(out/g['public_pool']);evaluated=read(out/g['evaluated']);inputs=read(folder/'snapshot_input.json.gz')
        old=read(DIAG/'groups'/f"{g['dataset']}_{g['seed']}_{g['strategy']}.json.gz")
        ref=read(folder/'evaluation_reference.json.gz');native=read(folder/'snapshot_pools.json.gz')
        users,objects=base.catalogue(ref);cache=SemanticCache();sem=lambda rs:cache.policy([base.parse_rule(r) for r in rs],users,objects)
        forbidden={'ground_truth','ground_truth_label','truth_permit','target_id','activation','valid','invalid_new_permissions','R'}
        assert not forbidden&set(keys(public))
        records={};observed=set();denied=set()
        cfg=read(PRIOR/'snapshot_protocol.json')['configurations'][g['dataset']]['M0']
        assert len(public['frames'])==len(evaluated['frames'])==8
        for b,(pub,evaluation) in enumerate(zip(public['frames'],evaluated['frames'])):
            calls+=1;assert pub['batch']==evaluation['batch']==b
            result=pub['result'];assert result['parameters']==PARAMETERS and not result['labels_used']
            assert len(result['proposal_trace'])==result['counters'].get('proposals',0)<=128
            assert result['counters'].get('intersections',0)<=65536
            before=sem(inputs['frames'][b]['current_policy']);truth=sem(ref['ground_truth'][b]);R=set(map(tuple,old['snapshots'][b]['R']))
            for r in inputs['frames'][b]['batch_records']:
                records[r['request']['request_id']]=r;observed.add(runner.permission(r))
                if r['decision']=='Deny':denied.add(runner.permission(r))
            promoted={runner.permission(records[i]) for i in inputs['frames'][b]['profiles']['M0']['promoted_record_ids']}
            outstanding={runner.permission(r) for r in inputs['frames'][b]['profiles']['M0']['outstanding_records']}
            seen=set();accepted={};counts=Counter()
            for ordinal,trial in enumerate(result['proposal_trace'],1):
                assert trial['ordinal']==ordinal
                rule=base.parse_rule(trial['rule']);assert rule.subject_conditions and rule.object_conditions and not rule.constraints
                conditions=list(rule.subject_conditions)+list(rule.object_conditions)
                assert len(conditions)<=4 and all(k.lower() not in {'uid','rid','id'} for k,v in conditions)
                scope=cache.rule(rule,users,objects);new=frozenset(scope-before)
                assert trial['new_allow_count']==len(new)
                if not new or not new&outstanding:status='no_new_allow_or_demand'
                else:
                    risk=len(new-outstanding)/len(new)
                    assert abs(risk-trial['expansion_risk'])<1e-12
                    if risk>cfg['max_expansion_risk']:status='risk_gate_rejected'
                    elif new in seen:status='semantic_duplicate'
                    else:status='retained';seen.add(new);accepted[trial['candidate_id']]=(trial,new)
                assert trial['status']==status;counts[status]+=1;proposals+=1
            for name,status in [('no_new_allow_or_demand','no_new_allow_or_demand'),('risk_gate_rejected','risk_gate_rejected'),('semantic_duplicates','semantic_duplicate')]:
                assert counts[status]==result['counters'].get(name,0)
            assert set(accepted)=={c['candidate_id'] for c in result['candidates']}
            valid_direct=[];eval_map={c['candidate_id']:c for c in evaluation['direct_evaluation']}
            for c in result['candidates']:
                trial,new=accepted[c['candidate_id']];rule=base.parse_rule(c['rule']);scope=cache.rule(rule,users,objects)
                support=promoted&scope
                assert support==set(map(tuple,c['evidence_permissions']))
                assert len({u for u,_,_ in support})==c['distinct_subjects']>=2
                expected_valid=bool(new and not new-truth);e=eval_map[c['candidate_id']]
                assert e['valid']==expected_valid and e['invalid_new_permissions']==len(new-truth)
                assert e['new_allow_sha256']==digest(sorted(new)) and set(map(tuple,e['residual_rights']))==new&R
                if expected_valid:valid_direct.append((c['candidate_id'],new))
                retained+=1
            m0=old['snapshots'][b]['profiles']['M0'];native_map={c['candidate_id']:c for c in native[b]['profiles']['M0']['candidates']}
            oldpool=[]
            for c in m0['distinct_valid_candidates']:
                rule=base.parse_rule(native_map[c['representative_id']]['rule']);new=frozenset(cache.rule(rule,users,objects)-before)
                oldpool.append((c['representative_id'],new))
            U0=union([new&R for _,new in oldpool]);assert U0==set(map(tuple,evaluation['M0_U']))
            A=union([cache.rule(base.parse_rule(c['rule']),users,objects)-before for c in native_map.values()])&R
            V=union([new&R for c in native_map.values() if (new:=cache.rule(base.parse_rule(c['rule']),users,objects)-before) and new<=truth])
            buckets={k:set(map(tuple,v)) for k,v in evaluation['missing_buckets'].items()}
            assert sum(map(len,buckets.values()))==len(R-U0) and union(list(buckets.values()))==R-U0
            assert buckets['correct_but_gate_filtered']==(R-U0)&V
            assert buckets['covered_only_by_invalid_rules']==(R-U0)&A-V
            assert all(not(v&A) for k,v in buckets.items() if k not in ['correct_but_gate_filtered','covered_only_by_invalid_rules'])
            assert not buckets['unobserved_no_raw_scope']&observed
            f=evaluation['funnel']
            for k,v in buckets.items():
                assert f[k+'_count']==len(v) and f[k]==(len(v)/len(R) if R else None);categories[k]+=len(v)
            merged=list(oldpool);seen={n for _,n in oldpool}
            for identity,new in valid_direct:
                if new not in seen:merged.append((identity,new));seen.add(new)
            for profile,pool in [('D',valid_direct),('M0+D',merged)]:
                saved=evaluation['comparisons'][profile];row=saved['row'];answer=saved['solver']
                assert saved['valid_candidate_ids']==[i for i,_ in pool]
                covers=[new&R for _,new in pool];U=union(covers);chosen=answer['selected_indices'];witness=union([covers[i] for i in chosen])
                assert saved['valid_candidate_residual_rights']==[list(map(list,sorted(c))) for c in covers]
                assert len(chosen)==len(set(chosen))<=10 and set(map(tuple,saved['witness_rights']))==witness
                assert len(witness)==answer['lower']<=answer['upper']<=len(U)
                assert row['U_count']==len(U) and row['T_lower']==answer['lower'] and row['T_upper']==answer['upper']
                assert set(map(tuple,saved['exclusive_rights']))==U-U0 and set(map(tuple,saved['lost_rights']))==U0-U
                if answer['exact']:
                    assert answer['lower']==answer['upper']
                    if answer['lower']<len(U):
                        assert answer['method']=='milp_optimal' and answer['attempts'][-1]['status']==0;mip_optimal+=1
                else:unresolved+=1
                if profile=='M0+D':assert U0<=U and answer['lower']>=m0['row']['T_lower']
            checked+=1
        allrows+=evaluated['rows'];allfunnel+=evaluated['funnel_rows']
        assert evaluated['rows']==g['rows'] and evaluated['funnel_rows']==g['funnel_rows']
        print('VERIFY',g['dataset'],g['seed'],g['strategy'],'passed',flush=True)
    assert calls==checked==432 and len(allrows)==1296 and base.CALLS==dict(generator=0,reviewer=0,pipeline=0)
    summary=runner.summarize(allrows,['U','T_lower_coverage','T_upper_coverage','U_gain','T_gain_lower','T_gain_upper'],['M0','D','M0+D'])[1]
    published=list(__import__('csv').DictReader((out/'summary.csv').open()))
    for a,b in zip(summary,published):
        for k,v in a.items():assert b[k]=='' if v is None else (abs(float(b[k])-v)<1e-12 if isinstance(v,float) else b[k]==str(v))
    assert sha(out/'BAO_CAO_SHADOW.md')==read(out/'completion.json')['report_sha256']
    runner.unchanged(out)
    audit=dict(status='passed',source_sha256=protocol['source_sha256'],snapshots=432,new_public_generator_calls=432,
        proposals_verified=proposals,retained_candidates_verified=retained,comparison_cells=1296,unresolved=unresolved,
        exact_MILP_below_union_certificates_checked=mip_optimal,funnel_partition_verified=True,
        candidate_full_NewAllow_validity_verified=True,public_exports_no_oracle_fields=True,
        no_new_reviewer=True,no_new_logs=True,no_new_seeds=True,frozen_inputs_unchanged=True,
        elapsed_seconds=perf_counter()-started,verifier_sha256=sha(Path(__file__)))
    write(out/'independent_audit.json',audit);print(json.dumps(audit,indent=2),flush=True)
    write(out/'artifact_inventory.json',dict(files={str(p.relative_to(out)):sha(p) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='artifact_inventory.json'}))


if __name__=='__main__':main()
