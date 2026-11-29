"""Independent readback of search paths, native Sem, proposals, and MILP witnesses."""
import argparse
from collections import defaultdict,Counter,deque
from fractions import Fraction
from pathlib import Path
from time import perf_counter
import json
import run_scope as r
from run_scope import base,read,write,sha,digest,union
from src.incremental.policy import SemanticCache,_value_matches
from verify import uncompressed_optimum


def field_names(value):
    if isinstance(value,dict):
        for k,v in value.items():yield k;yield from field_names(v)
    elif isinstance(value,list):
        for v in value:yield from field_names(v)


def rule_atoms(rule):
    return tuple(sorted([('subject',k,next(iter(v))) for k,v in rule.subject_conditions]+
                        [('object',k,next(iter(v))) for k,v in rule.object_conditions]))


def verify(out):
    protocol=r.unchanged(out);base.forbid_execution();started=perf_counter()
    index=read(out/'index.json');generation=read(out/'generation_index.json');replay=read(out/'d0_replay.json')
    assert len(index['groups'])==len(generation['groups'])==len(replay['groups'])==54
    assert generation['all_public_pools_exported_before_evaluation']
    counts=Counter();math_checks=[];allrows=[]
    for g,gi,ei,replayed in zip(base.groups(),generation['groups'],index['groups'],replay['groups']):
        assert sha(out/gi['path'])==gi['sha256'] and sha(out/ei['path'])==ei['sha256']
        pub=read(out/'public_inputs'/f'{r.key(g)}.json.gz');gen=read(out/gi['path']);ev=read(out/ei['path'])
        original=read(r.PRIOR/g['folder']/'snapshot_input.json.gz');assert pub==json.loads(json.dumps(r.public_input(original)))
        assert gen['public_input_sha256']==sha(out/'public_inputs'/f'{r.key(g)}.json.gz')
        forbidden={'ground_truth','ground_truth_label','truth_permit','target_id','activation','valid','invalid_new_permissions','R'}
        assert not forbidden&set(field_names(pub)) and not forbidden&set(field_names(gen))
        old=read(r.DIAG/'groups'/f'{r.key(g)}.json.gz');native=read(r.PRIOR/g['folder']/'snapshot_pools.json.gz')
        ref=read(r.PRIOR/g['folder']/'evaluation_reference.json.gz');direct=read(r.DIRECT/'evaluated'/f'{r.key(g)}.json.gz')
        users,objects=base.catalogue(pub);cache=SemanticCache(maxsize=16)
        object_ids=tuple(objects);object_positions={o:i for i,o in enumerate(object_ids)}
        risk_limit=read(r.PRIOR/'snapshot_protocol.json')['configurations'][g['dataset']]['M0']['max_expansion_risk']
        for b,(f,gf,ef,rf) in enumerate(zip(pub['frames'],gen['frames'],ev['frames'],replayed['frames'])):
            assert f['batch']==gf['batch']==ef['batch']==rf['batch']==b
            before=cache.policy([base.parse_rule(x) for x in f['current_policy']],users,objects)
            truth=cache.policy([base.parse_rule(x) for x in ref['ground_truth'][b]],users,objects)
            R=union([set(map(tuple,t['delta'])) for t in ref['targets'] if t['activation']<=b])-before
            assert R==set(map(tuple,ef['R']))==set(map(tuple,old['snapshots'][b]['R']))
            observed=set(map(tuple,f['promoted_permissions']));outstanding=set(map(tuple,f['outstanding_permissions']))
            assert outstanding<=observed and not outstanding&before
            before_rows=defaultdict(int)
            for u,o,a in before:before_rows[u,a]|=1<<object_positions[o]
            native_map={c['candidate_id']:c for c in native[b]['profiles']['M0']['candidates']}
            m0_pool=[]
            for c in old['snapshots'][b]['profiles']['M0']['distinct_valid_candidates']:
                ident=c['representative_id'];new=frozenset(cache.rule(base.parse_rule(native_map[ident]['rule']),users,objects)-before)
                assert new and new<=truth;m0_pool.append((ident,new))
            U0=union([n&R for _,n in m0_pool]);assert U0==set(map(tuple,ef['M0_U']))
            for p in r.NEW_PROFILES:
                result=gf['profiles'][p];assert result['profile']==p and result['parameters']==protocol['parameters'] and not result['labels_used']
                assert len(result['proposal_trace'])==result['counters'].get('proposals',0)<=128
                assert result['counters'].get('intersections',0)<=65536
                assert digest({a:t['atoms'] for a,t in result['search_trace'].items()})==rf['atoms_digest']
                if p=='Q-select':
                    assert digest({a:[x[:4]+[x[7]] for x in t['rows']] for a,t in result['search_trace'].items()})==rf['search_path_digest']
                expected_queues={};nodes={};intersections=0
                for action,t in result['search_trace'].items():
                    atoms=list(map(tuple,t['atoms']));trace=t['rows'];lookup={tuple(x[0]):x for x in trace}
                    assert len(lookup)==len(trace) and len(atoms)<=96
                    transactions=sorted(x for x in observed if x[2]==action)
                    # Native single-attribute matching creates independent public extents.
                    atom_s=[];atom_o=[];evidence=[]
                    for side,k,v in atoms:
                        sm={u for u,a in users.items() if side!='subject' or _value_matches(a.get(k),frozenset({v}))}
                        om={o for o,a in objects.items() if side!='object' or _value_matches(a.get(k),frozenset({v}))}
                        atom_s.append(sm);atom_o.append(om)
                        evidence.append(sum(1<<i for i,(u,o,_) in enumerate(transactions) if u in sm and o in om))
                    grouped=defaultdict(list);last_native_check=set()
                    for node in trace:
                        ids=tuple(node[0]);assert ids and list(ids)==sorted(set(ids)) and len(ids)<=4
                        assert len({atoms[i][:2] for i in ids})==len(ids)
                        mask=(1<<len(transactions))-1
                        for i in ids:mask&=evidence[i]
                        support={transactions[i] for i in range(len(transactions)) if mask&(1<<i)}
                        demand=len(support&outstanding)
                        assert len(support)==node[2] and demand==node[3]
                        if len(ids)>1:
                            intersections+=1
                            parent=lookup[ids[:-1]];assert parent[1]=='eligible'
                            if len(ids)>2:assert parent[7] is not None and parent[7]<=8
                        if node[1]=='empty_or_no_outstanding':assert not demand;continue
                        if node[1]=='single_subject':assert demand and len({u for u,_,_ in support})<2;continue
                        assert node[1]=='eligible' and demand and len({u for u,_,_ in support})>=2
                        sm=set(users);om=set(objects)
                        for i in ids:sm&=atom_s[i];om&=atom_o[i]
                        ob=sum(1<<object_positions[o] for o in om)
                        n=sum((ob&~before_rows[u,action]).bit_count() for u in sm)
                        assert n==node[4] and node[5]==demand*demand and node[6]==n*(len(ids)+2)
                        shape=sum(atoms[i][0]=='subject' for i in ids)
                        if len(ids)>1:grouped[len(ids),shape].append(node)
                        canonical=(tuple((k,(v,)) for side,k,v in (atoms[i] for i in ids) if side=='subject'),
                                   tuple((k,(v,)) for side,k,v in (atoms[i] for i in ids) if side=='object'),(action,),())
                        nodes[action,ids]=(node,canonical)
                        if (len(ids),shape) not in last_native_check:
                            from scope_search import rule_from_atoms
                            rr=rule_from_atoms(tuple(atoms[i] for i in ids),action,r.PolicyRule)
                            assert len(cache.rule(rr,users,objects)-before)==n
                            last_native_check.add((len(ids),shape));counts['native_search_scope_samples']+=1
                        if 0<shape<len(ids):expected_queues.setdefault((action,len(ids)),[]).append(node)
                        counts['eligible_search_states']+=1
                    for bucket,ns in grouped.items():
                        def priority(x):
                            canonical=nodes[action,tuple(x[0])][1]
                            return (-Fraction(x[5],x[6]),-x[3],-x[2],canonical) if p=='Q-search' else (-x[3],-x[2],tuple(atoms[i] for i in x[0]))
                        for rank,node in enumerate(sorted(ns,key=priority),1):assert node[7]==rank
                assert intersections==result['counters'].get('intersections',0)
                queues={}
                for (action,length),ns in expected_queues.items():
                    ordered=sorted(ns,key=lambda x:(-Fraction(x[5],x[6]),-x[3],-x[2],nodes[action,tuple(x[0])][1]))
                    for rank,node in enumerate(ordered,1):assert node[8]==rank
                    queues[action,length]=deque(ordered)
                pending=deque(sorted(queues,key=lambda k:(k[1],k[0])));expected=[]
                while pending and len(expected)<128:
                    bucket=pending.popleft();node=queues[bucket].popleft();expected.append((bucket[0],node))
                    if queues[bucket]:pending.append(bucket)
                assert len(expected)==len(result['proposal_trace'])
                seen=set();valid_pool=[];retained_ids=[];status_counts=Counter()
                evaluated={x['ordinal']:x for x in ef['proposal_evaluation'][p]}
                for ordinal,(trial,(action,node)) in enumerate(zip(result['proposal_trace'],expected),1):
                    assert trial['ordinal']==node[9]==ordinal and trial['search_atom_indices']==node[0] and trial['action']==action
                    rule=base.parse_rule(trial['rule']);assert rule.subject_conditions and rule.object_conditions and not rule.constraints
                    assert len(rule.subject_conditions)+len(rule.object_conditions)<=4
                    assert all(k.lower() not in {'id','uid','rid'} for k,v in rule.subject_conditions+rule.object_conditions)
                    new=cache.rule(rule,users,objects)-before;d=len(new&outstanding);n=len(new)
                    assert n==trial['new_allow_count']==node[4] and d==trial['demand_count']==node[3]
                    assert trial['q_numerator']==d*d and trial['q_denominator']==n*(1+rule.complexity)
                    assert abs(trial['Q']-d*d/(n*(1+rule.complexity)))<1e-12
                    by_user=defaultdict(int)
                    for u,o,a in new:by_user[u,a]|=1<<object_positions[o]
                    signature=tuple(sorted(by_user.items()))
                    risk=len(new-outstanding)/n if n else 1.
                    if not n or not d:status='no_new_allow_or_demand'
                    elif risk>risk_limit:status='risk_gate_rejected'
                    elif signature in seen:status='semantic_duplicate'
                    else:
                        status='retained';seen.add(signature);retained_ids.append(trial['candidate_id'])
                        if new<=truth:valid_pool.append((trial['candidate_id'],frozenset(new)))
                    assert trial['status']==status;status_counts[status]+=1
                    check=evaluated[ordinal]
                    assert check['correct']==bool(new and new<=truth) and check['invalid_count']==len(new-truth)
                    assert check['new_allow_sha256']==digest(sorted(new)) and check['residual_count']==len(new&R)
                    counts['proposals']+=1
                assert retained_ids==[c['candidate_id'] for c in result['candidates']]
                retained_eval={c['candidate_id']:c for c in ef['retained_evaluation'][p]}
                for c in result['candidates']:
                    scope=cache.rule(base.parse_rule(c['rule']),users,objects);new=scope-before;support=scope&observed
                    assert support==set(map(tuple,c['evidence_permissions']))
                    assert c['distinct_subjects']==len({u for u,_,_ in support})>=2
                    assert retained_eval[c['candidate_id']]['correct']==(new<=truth)
                    assert set(map(tuple,retained_eval[c['candidate_id']]['residual_rights']))==new&R
                    counts['retained']+=1
                for name,status in [('semantic_duplicates','semantic_duplicate'),('risk_gate_rejected','risk_gate_rejected'),('no_new_allow_or_demand','no_new_allow_or_demand')]:
                    assert result['counters'].get(name,0)==status_counts[status]
                merged=list(m0_pool);known={new for _,new in m0_pool}
                for ident,new in valid_pool:
                    if new not in known:merged.append((ident,new));known.add(new)
                for name,pool in [(p,valid_pool),('M0+'+p,merged)]:
                    saved=ef['comparisons'][name];row=saved['row'];answer=saved['solver']
                    covers=[new&R for _,new in pool];U=union(covers)
                    assert saved['valid_candidate_ids']==[i for i,_ in pool]
                    assert saved['valid_candidate_residual_rights']==[list(map(list,sorted(c))) for c in covers]
                    ids=answer['selected_indices'];witness=union([covers[i] for i in ids])
                    assert len(ids)==len(set(ids))<=10 and witness==set(map(tuple,saved['witness_rights']))
                    assert len(witness)==answer['lower']<=answer['upper']<=len(U)<=len(R)
                    assert row['U_count']==len(U) and row['T_lower']==answer['lower'] and row['T_upper']==answer['upper']
                    assert set(map(tuple,saved['exclusive_rights']))==U-U0 and set(map(tuple,saved['lost_rights']))==U0-U
                    if answer['exact']:
                        assert answer['lower']==answer['upper']
                        if answer['lower']<len(U):
                            uncompressed_optimum(covers,answer['lower']);math_checks.append(dict(group=r.key(g),batch=b,profile=name,optimum=answer['lower']))
                    else:counts['unresolved']+=1
                    if name.startswith('M0+'):
                        assert U0<=U and answer['lower']>=old['snapshots'][b]['profiles']['M0']['solver']['lower']
                    counts['new_comparisons']+=1
                counts['generator_outputs']+=1
            for name in ['D0','M0+D0']:
                prior=direct['frames'][b]['comparisons']['D' if name=='D0' else 'M0+D']
                saved=ef['comparisons'][name]
                assert saved['solver']==prior['solver'] and saved['valid_candidate_residual_rights']==prior['valid_candidate_residual_rights']
            counts['snapshots']+=1
        assert ev['rows']==ei['rows'];allrows.extend(ev['rows'])
        write(out/'verification_progress.json',dict(completed=counts['snapshots'],expected=432))
        print('VERIFY',r.key(g),'passed',flush=True)
    assert counts['snapshots']==432 and counts['generator_outputs']==864 and counts['new_comparisons']==1728 and len(allrows)==3024
    assert base.CALLS==dict(generator=0,reviewer=0,pipeline=0)
    r.unchanged(out)
    write(out/'uncompressed_crosscheck.json',dict(status='passed',cases=math_checks,count=len(math_checks)))
    audit=dict(status='passed',source_sha256=protocol['source_sha256'],**dict(counts),comparison_cells=3024,
        native_Sem_for_every_proposal=True,all_search_counts_independently_recomputed=True,
        bitset_native_samples=counts['native_search_scope_samples'],Q_ranking_and_path_verified=True,
        Q_select_D0_path_equal=True,atoms_unchanged=True,all_NewAllow_validity_verified=True,
        public_exports_no_oracle_fields=True,no_reviewer=True,no_new_logs=True,no_new_seeds=True,no_pipeline=True,
        frozen_inputs_unchanged=True,uncompressed_checks=len(math_checks),elapsed_seconds=perf_counter()-started,
        verifier_sha256=sha(Path(__file__)))
    write(out/'independent_audit.json',audit);print(json.dumps(audit,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=r.OUTPUT)
    verify(p.parse_args().output.resolve())
