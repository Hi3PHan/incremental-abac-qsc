"""Bounded direct attribute conjunction mining using observable evidence only.

This is a small adaptation of frequent-itemset ideas, not a reproduction of a
published miner. It never receives target, activation, truth or review labels.
"""
from collections import defaultdict, deque
import hashlib
from time import perf_counter

PARAMETERS = dict(min_distinct_subjects=2, max_literals=4, max_atoms_per_action=96,
                  beam_per_side_shape=8, max_intersections_per_batch=65536,
                  max_proposals_per_batch=128, excluded_attributes=['id','uid','rid'])


def permission(record):
    r=record['request']
    return r['subject_id'],r['object_id'],r['action']


def atom_values(attrs, side):
    for key,value in sorted(attrs.items()):
        if key.lower() in PARAMETERS['excluded_attributes'] or value is None:
            continue
        values=value if isinstance(value,(list,set,frozenset,tuple)) else [value]
        for item in sorted(set(map(str,values))):
            yield side,key,item


def rule_from_atoms(atoms, action, rule_type):
    subject=tuple((k,frozenset({v})) for side,k,v in atoms if side=='subject')
    obj=tuple((k,frozenset({v})) for side,k,v in atoms if side=='object')
    provisional=rule_type('direct',subject,obj,frozenset({action}),source='direct-pattern')
    ident='direct:'+hashlib.sha1(repr(provisional.canonical_key).encode()).hexdigest()[:12]
    return rule_type(ident,subject,obj,frozenset({action}),source='direct-pattern')


def generate(users, objects, current_rules, promoted_records, outstanding_records,
             semantic_cache, rule_type, risk_limit):
    started=perf_counter();counts=defaultdict(int)
    observed={permission(r) for r in promoted_records}
    outstanding={permission(r) for r in outstanding_records}
    before=semantic_cache.policy(current_rules,users,objects)
    assert not outstanding & before
    assert outstanding <= observed
    action_state={}
    for action in sorted({a for _,_,a in observed}):
        transactions=sorted((u,o,a) for u,o,a in observed if a==action)
        atom_masks=defaultdict(int);subject_masks=defaultdict(int)
        for index,(u,o,_) in enumerate(transactions):
            bit=1<<index;subject_masks[u]|=bit
            for atom in list(atom_values(users[u],'subject'))+list(atom_values(objects[o],'object')):
                atom_masks[atom]|=bit
        unmet_mask=sum(1<<i for i,p in enumerate(transactions) if p in outstanding)
        def two_subjects(mask):
            if not mask:return False
            first=(mask&-mask).bit_length()-1
            return bool(mask&~subject_masks[transactions[first][0]])
        atoms=[a for a,mask in atom_masks.items() if two_subjects(mask) and mask&unmet_mask]
        atoms.sort(key=lambda a:(-(atom_masks[a]&unmet_mask).bit_count(),-atom_masks[a].bit_count(),a))
        counts['frequent_atoms_before_cap']+=len(atoms)
        counts['atoms_truncated']+=max(0,len(atoms)-PARAMETERS['max_atoms_per_action'])
        atoms=sorted(atoms[:PARAMETERS['max_atoms_per_action']])
        masks=[atom_masks[a] for a in atoms]
        action_state[action]=dict(transactions=transactions,subjects=dict(subject_masks),atoms=atoms,masks=masks,
            unmet=unmet_mask,frontier=[((i,),m) for i,m in enumerate(masks)])
    pools=defaultdict(list)
    def score(state,node):
        ids,mask=node
        return (-(mask&state['unmet']).bit_count(),-mask.bit_count(),tuple(state['atoms'][i] for i in ids))
    def extensions(state):
        for ids,mask in state['frontier']:
            used={(state['atoms'][i][0],state['atoms'][i][1]) for i in ids}
            for i in range(ids[-1]+1,len(state['atoms'])):
                if state['atoms'][i][:2] not in used:
                    yield ids+(i,),mask&state['masks'][i]
    for length in range(2,PARAMETERS['max_literals']+1):
        iterators={a:iter(extensions(state)) for a,state in action_state.items()}
        pending=deque(sorted(iterators));found=defaultdict(list)
        while pending and counts['intersections']<PARAMETERS['max_intersections_per_batch']:
            action=pending.popleft();state=action_state[action]
            try:node=next(iterators[action])
            except StopIteration:continue
            pending.append(action);counts['intersections']+=1
            ids,mask=node
            if not mask or not mask&state['unmet']:
                counts['empty_or_no_outstanding']+=1;continue
            first=(mask&-mask).bit_length()-1
            if not mask&~state['subjects'][state['transactions'][first][0]]:
                counts['single_subject_rejected']+=1;continue
            found[action].append(node)
            sides={state['atoms'][i][0] for i in ids}
            if sides=={'subject','object'}:
                pools[action,length].append(node);counts['frequent_both_side_patterns']+=1
        if pending:counts['intersection_budget_exhausted']=1
        for action,state in action_state.items():
            buckets=defaultdict(list)
            for node in found[action]:
                ids,_=node
                shape=sum(state['atoms'][i][0]=='subject' for i in ids)
                buckets[shape].append(node)
            state['frontier']=[node for shape in sorted(buckets)
                for node in sorted(buckets[shape],key=lambda n:score(state,n))[:PARAMETERS['beam_per_side_shape']]]
            counts['beam_states_dropped']+=sum(max(0,len(v)-PARAMETERS['beam_per_side_shape']) for v in buckets.values())
        if counts['intersection_budget_exhausted']:break
    queues={key:deque(sorted(nodes,key=lambda n:score(action_state[key[0]],n))) for key,nodes in pools.items()}
    pending=deque(sorted(queues,key=lambda k:(k[1],k[0])))
    candidates=[];seen=set();proposal_trace=[]
    while pending and counts['proposals']<PARAMETERS['max_proposals_per_batch']:
        key=pending.popleft();queue=queues[key]
        if not queue:continue
        node=queue.popleft()
        if queue:pending.append(key)
        action,length=key;state=action_state[action];ids,mask=node
        atoms=tuple(sorted(state['atoms'][i] for i in ids));counts['proposals']+=1
        proposal=rule_from_atoms(atoms,action,rule_type)
        exported_rule=dict(rule_id=proposal.rule_id,subject_conditions=[(k,sorted(v)) for k,v in proposal.subject_conditions],
            object_conditions=[(k,sorted(v)) for k,v in proposal.object_conditions],actions=sorted(proposal.actions),
            constraints=[],source=proposal.source)
        scope=semantic_cache.rule(proposal,users,objects);new=frozenset(scope-before)
        trial=dict(ordinal=counts['proposals'],candidate_id=proposal.rule_id,rule=exported_rule,new_allow_count=len(new))
        proposal_trace.append(trial)
        if not new or not new&outstanding:
            trial['status']='no_new_allow_or_demand';counts['no_new_allow_or_demand']+=1;continue
        risk=len(new-outstanding)/len(new)
        trial['expansion_risk']=risk
        if risk>risk_limit:
            trial['status']='risk_gate_rejected';counts['risk_gate_rejected']+=1;continue
        if new in seen:
            trial['status']='semantic_duplicate';counts['semantic_duplicates']+=1;continue
        seen.add(new)
        trial['status']='retained'
        support=[p for i,p in enumerate(state['transactions']) if mask&(1<<i)]
        assert len({u for u,_,_ in support})>=2
        assert {p for p in support}<=scope
        candidates.append(dict(candidate_id=proposal.rule_id,rule=exported_rule,literals=atoms,
            evidence_permissions=sorted(support),distinct_subjects=len({u for u,_,_ in support}),
            outstanding_evidence=len(set(support)&outstanding),new_allow_count=len(new),expansion_risk=risk))
    if pending:counts['proposal_budget_exhausted']=1
    return dict(candidates=candidates,proposal_trace=proposal_trace,counters=dict(counts),elapsed_seconds=perf_counter()-started,
                semantic_cache=semantic_cache.info(),parameters=dict(PARAMETERS),
                evidence_scope='Unique promoted permissions; at least two subjects; current outstanding overlap',
                labels_used=False)
