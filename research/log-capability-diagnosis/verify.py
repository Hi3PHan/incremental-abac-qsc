"""Independent readback of semantics, coverage witnesses and aggregation.

Uses uncompressed MILP only when an exact claimed optimum is below the union
upper bound; union-matching witnesses already certify optimality directly.
"""
import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import re
import statistics
from time import perf_counter

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

from diagnose import (ROOT, PRIOR, DOMAINS, SEEDS, PROFILES, STRATEGIES, BUDGET,
                      read, write, sha, digest, parse_rule, catalogue, groups,
                      assert_unchanged, forbid_execution, CALLS, union, now)
from src.incremental.policy import SemanticCache


def uncompressed_optimum(covers, expected):
    rights = sorted(union(covers))
    n, m = len(covers), len(rights)
    c = np.zeros(n+m); c[n:] = -1
    ints = np.zeros(n+m, dtype=np.uint8); ints[:n] = 1
    matrix = lil_matrix((m+1,n+m)); matrix[0,:n]=1
    for j, permission in enumerate(rights):
        for i, cover in enumerate(covers):
            if permission in cover:
                matrix[j+1,i]=-1
        matrix[j+1,n+j]=1
    result=milp(c,integrality=ints,bounds=Bounds(np.zeros(n+m),np.ones(n+m)),
                constraints=LinearConstraint(matrix.tocsc(),np.full(m+1,-np.inf),np.array([10.]+[0.]*m)),
                options={'time_limit':180.,'mip_rel_gap':0.})
    assert result.status==0, 'Independent uncompressed check did not prove optimality'
    chosen=[i for i in range(n) if result.x[i]>.5]
    assert len(chosen)<=10 and len(union([covers[i] for i in chosen]))==expected
    assert abs(-result.fun-expected)<1e-6


def check_csv(out, name, rows):
    saved=list(csv.DictReader((out/name).open()))
    assert len(saved)==len(rows)
    for a,b in zip(saved,rows):
        for k,v in b.items():
            assert a[k]==('' if v is None else str(v)),(name,k,a[k],v)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    out=parser.parse_args().output.resolve()
    started=perf_counter();forbid_execution();protocol=assert_unchanged(out)
    index=read(out/'diagnosis_index.json')
    checks=0;feedback_count=0;uncompressed=0;allrows=[]
    for g in groups():
        exported=next(x for x in index['groups'] if (x['dataset'],x['seed'],x['strategy'])==(g['dataset'],g['seed'],g['strategy']))
        assert sha(out/exported['file'])==exported['sha256']
        native=read(out/exported['file']);folder=PRIOR/g['folder']
        inputs=read(folder/'snapshot_input.json.gz');pools=read(folder/'snapshot_pools.json.gz')
        ref=read(folder/'evaluation_reference.json.gz');policies=read(folder/'replay_batch_policies.json')
        trace=read(folder/'replay_operational_trace.json.gz');cfg=read(PRIOR/'snapshot_protocol.json')['configurations'][g['dataset']]
        users,objects=catalogue(ref);cache=SemanticCache()
        sem=lambda rs:cache.policy([parse_rule(r) for r in rs],users,objects)
        assert len(native['snapshots'])==8 and len(native['rows'])==16
        for b,frame in enumerate(native['snapshots']):
            before=sem(inputs['frames'][b]['current_policy']);truth=sem(ref['ground_truth'][b]);after=sem(policies[b])
            residual=union([set(map(tuple,t['delta'])) for t in ref['targets'] if t['activation']<=b])-before
            assert set(map(tuple,frame['R']))==residual
            actual=set(before);approved=[]
            for identity in trace[b]['review_order']:
                candidate=next(c for c in trace[b]['candidates'] if c['candidate_id']==identity)
                new=cache.rule(parse_rule(candidate['rule']),users,objects)-actual
                outcome='approved' if new and new<=truth else 'over_granting' if new else 'redundant_rejected'
                assert trace[b]['outcomes'][identity]==outcome
                if outcome=='approved':actual|=new;approved.append(identity)
                feedback_count+=1
            assert len(trace[b]['review_order'])<=10 and actual==after
            actual_rights=(after-before)&residual
            assert set(map(tuple,frame['actual_M0_rights']))==actual_rights
            assert frame['actual_M0_approved']==approved
            for p in PROFILES:
                item=frame['profiles'][p];row=item['row']
                raw=pools[b]['profiles'][p]['candidates']
                candidates={c['candidate_id']:c for c in raw}
                requested={tuple(r['request'][k] for k in ['subject_id','object_id','action'])
                           for r in inputs['frames'][b]['profiles'][p]['outstanding_records']}
                actual_groups=defaultdict(list)
                assert len(item['candidates'])==len(raw)
                for result in item['candidates']:
                    c=candidates[result['candidate_id']]
                    assert c['rule']==result['rule']
                    new=frozenset(cache.rule(parse_rule(c['rule']),users,objects)-before)
                    risk=len(new-requested)/len(new) if new else 1.
                    gate=bool(new and new&requested and risk<=cfg[p]['max_expansion_risk'])
                    valid=bool(new and not(new-truth))
                    assert result['gate_passed']==gate and result['valid']==valid
                    assert result['new_allow_count']==len(new) and result['new_allow_sha256']==digest(sorted(new))
                    assert result['invalid_new_allow_count']==len(new-truth) and abs(result['expansion_risk']-risk)<1e-12
                    if gate and valid:actual_groups[new].append(result['candidate_id'])
                distinct=item['distinct_valid_candidates']
                assert len(distinct)==len(actual_groups)
                covers=[]
                for d in distinct:
                    representative=candidates[d['representative_id']]
                    new=frozenset(cache.rule(parse_rule(representative['rule']),users,objects)-before)
                    assert sorted(d['candidate_ids'])==sorted(actual_groups.pop(new))
                    cover=set(new)&residual
                    assert set(map(tuple,d['residual_rights']))==cover
                    covers.append(cover)
                assert not actual_groups
                u=union(covers);answer=item['solver'];chosen=answer['selected_indices']
                assert len(chosen)==len(set(chosen))<=10 and all(0<=i<len(covers) for i in chosen)
                coverage=union([covers[i] for i in chosen])
                assert item['witness']==[distinct[i] for i in chosen]
                assert set(map(tuple,item['witness_residual_rights']))==coverage
                assert len(coverage)==answer['lower']<=answer['upper']<=len(u)<=len(residual)
                assert row['residual_count']==len(residual) and row['U_count']==len(u)
                assert row['T_lower']==answer['lower'] and row['T_upper']==answer['upper']
                assert row['T_exact']==(answer['lower'] if answer['exact'] else None)
                if answer['exact']:
                    assert answer['lower']==answer['upper']
                    if len(coverage)<len(u):
                        uncompressed_optimum(covers,len(coverage));uncompressed+=1
                else:
                    assert len(answer['attempts'])==2 and all(a['status']==1 for a in answer['attempts'])
                if p=='M0':
                    assert row['C_count']==len(actual_rights) and actual_rights<=u
                    assert row['C_count']<=row['T_lower']
                    assert row['pool_gap_count']==len(residual)-len(u)
                    assert row['budget_gap_lower_count']==len(u)-row['T_upper']
                    assert row['budget_gap_upper_count']==len(u)-row['T_lower']
                    assert row['review_gap_lower_count']==row['T_lower']-row['C_count']
                    assert row['review_gap_upper_count']==row['T_upper']-row['C_count']
                else:
                    assert not any(k.startswith(('C_','review_gap','budget_gap')) for k in row)
                for field,count in [('U_coverage',row['U_count']),('T_lower_coverage',row['T_lower']),('T_upper_coverage',row['T_upper'])]:
                    assert row[field]==(count/len(residual) if residual else None)
                expected=next(r for r in g['rows'] if r['batch']==b and r['profile']==p)
                assert row['U_count']==expected['correct_pool_rights']
                allrows.append(row);checks+=1
        assert native['rows']==exported['rows']
        print(f'VERIFY {g["dataset"]}/{g["seed"]}/{g["strategy"]} passed',flush=True)
    expected_keys={(ds,s,st,b,p) for ds in DOMAINS for s in SEEDS for st in STRATEGIES for b in range(8) for p in PROFILES}
    assert len(allrows)==864 and {(r['dataset'],r['seed'],r['strategy'],r['batch'],r['profile']) for r in allrows}==expected_keys
    assert allrows==index['rows'];check_csv(out,'snapshot_results.csv',allrows)
    summary=list(csv.DictReader((out/'summary.csv').open()))
    seed_table=list(csv.DictReader((out/'seed_metrics.csv').open()))
    for ds in DOMAINS:
        for p in PROFILES:
            selected=[r for r in allrows if r['dataset']==ds and r['profile']==p]
            published=next(r for r in summary if r['dataset']==ds and r['profile']==p)
            metrics=['U_coverage','T_lower_coverage','T_upper_coverage','pool_gap']
            if p=='M0':metrics+=['C_coverage','budget_gap_lower','budget_gap_upper','review_gap_lower','review_gap_upper']
            for key in metrics:
                means=[]
                for seed in SEEDS:
                    strategies=[]
                    for strategy in STRATEGIES:
                        values=[r[key] for r in selected if r['seed']==seed and r['strategy']==strategy and r[key] is not None]
                        if values:strategies.append(statistics.mean(values))
                    m=statistics.mean(strategies) if strategies else None
                    seed_row=next(r for r in seed_table if r['dataset']==ds and r['profile']==p and int(r['seed'])==seed)
                    assert seed_row[key]=='' if m is None else abs(float(seed_row[key])-m)<1e-12
                    if m is not None:means.append(m)
                value=statistics.mean(means) if means else None
                assert published[key]=='' if value is None else abs(float(published[key])-value)<1e-12
            for key in ['residual_count','U_count','T_lower','T_upper']+(['C_count'] if p=='M0' else []):
                assert int(published['pooled_'+key])==sum(r[key] for r in selected)
    complete=read(out/'completion.json');assert complete['report_sha256']==sha(out/'BAO_CAO_CHAN_DOAN.md')
    assert not complete['default_changed'] and not complete['workflow_adopted'] and complete['new_quality_cells']==0
    assert CALLS==dict(generator=0,reviewer=0,pipeline=0)
    links=[]
    for link in re.findall(r'\[[^\]]*\]\(([^)]+)\)',(out/'BAO_CAO_CHAN_DOAN.md').read_text()):
        if link.startswith(('http:','https:')):continue
        if link!='independent_audit.json':assert (out/link).exists(),link
        links.append(link)
    assert_unchanged(out)
    result=dict(status='passed',recorded_at_utc=now(),snapshots_verified=432,pools_verified=checks,
        M0_feedback_rechecked=feedback_count,uncompressed_MILP_crosschecks=uncompressed,
        exact=sum(r['optimal_proven'] for r in allrows),unresolved=sum(not r['optimal_proven'] for r in allrows),
        candidate_semantics_and_witnesses_verified=True,aggregation_and_pooled_counts_verified=True,
        prior_artifacts_and_frozen_source_unchanged=True,execution_calls=CALLS,
        diagnostic_source_sha256=protocol['diagnostic_source_sha256'],verifier_sha256=sha(Path(__file__)),
        elapsed_seconds=perf_counter()-started,report_links_verified=len(links))
    write(out/'independent_audit.json',result)
    print(json.dumps(result,indent=2),flush=True)
    write(out/'artifact_inventory.json',dict(files={str(p.relative_to(out)):sha(p) for p in sorted(out.rglob('*'))
        if p.is_file() and p.name!='artifact_inventory.json'}))


if __name__=='__main__':
    main()
