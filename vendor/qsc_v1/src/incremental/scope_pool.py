"""Integrate frozen Q search with native evidence features and unchanged AHP."""
from dataclasses import asdict
from math import sqrt
from time import perf_counter

from .candidates import generate_candidates
from .models import Candidate
from .policy import PolicyRule, SemanticCache
from .scope_search import generate as generate_q

MODES={'m0','q_search','m0_plus_q_search'}


def parse_rule(x):
    return PolicyRule(x['rule_id'],tuple((k,frozenset(v)) for k,v in x['subject_conditions']),
        tuple((k,frozenset(v)) for k,v in x['object_conditions']),frozenset(x['actions']),source=x['source'])


def permission(record):
    return record.request.permission


def new_signature(new):
    """Exact immutable equality key; hashes are only dictionary lookup aids."""
    return frozenset(new)


def adapt(exported, graph_store, users, objects, policy, promoted, outstanding,
          current_batch, cache, before, *, allow_single_subject_multi_object=False):
    started=perf_counter();rule=parse_rule(exported['rule'])
    cover=cache.rule(rule,users,objects);new=cover-before;requested={permission(r) for r in outstanding}
    matching={r.request.request_id:r for r in promoted if permission(r) in cover}
    subjects=frozenset(r.request.subject_id for r in matching.values())
    resources=frozenset(r.request.object_id for r in matching.values())
    assert (len(subjects)>=2 or (allow_single_subject_multi_object and len(subjects)==1 and len(resources)>=2)) and new and new&requested
    assert set(map(tuple,exported['evidence_permissions']))=={permission(r) for r in matching.values()}
    support=0;batches=set();edge_ids=set()
    for action in sorted(rule.actions):
        graph=graph_store.graph_for(action)
        for u in sorted(subjects):
            left = graph_store.subject_node(u)
            for right, data in graph.adj.get(left, {}).items():
                if graph_store.object_id(right) in resources:
                    support+=int(data['count']);batches.update(data['batches']);edge_ids.update(data['request_ids'])
    assert support and batches
    assert edge_ids==set(matching), 'Adapter graph evidence differs from promoted event IDs'
    risk=len(new-requested)/len(new)
    assert len(new)==exported['new_allow_count'] and abs(risk-exported['expansion_risk'])<1e-12
    kind='ADD'
    for existing in policy:
        old=cache.rule(existing,users,objects)
        if old and old<cover:kind='EXPAND';break
    candidate=Candidate(rule.rule_id,rule,subjects,resources,kind=kind,support=support,batches_seen=len(batches),
        demand_coverage=len(new&requested)/max(1,len(requested)),
        stability=min(1.,len(batches)/max(1,current_batch-min(batches)+1)),
        diversity=min(1.,sqrt(len(subjects)*len(resources))/5.),expansion_risk=risk,
        complexity=min(1.,rule.complexity/10.),reliability=1.-risk,wsc=float(rule.complexity),new_allow_count=len(new))
    evidence=dict(candidate_id=rule.rule_id,origin='Q',request_ids=sorted(matching),
        evidence_permissions=sorted({permission(r) for r in matching.values()}),
        source_users=sorted(subjects),source_objects=sorted(resources),batches=sorted(batches),
        support_event_count=support,unique_permission_count=len({permission(r) for r in matching.values()}),
        raw_features=dict(coverage=candidate.demand_coverage,reliability=candidate.reliability,
            support=float(candidate.support),stability=candidate.stability,diversity=candidate.diversity),
        new_allow_count=len(new),wsc=candidate.wsc)
    return candidate,new,evidence,perf_counter()-started


def generate_pool(biclique_index,graph_store,users,objects,current_rules,active_demand_records,
                  current_batch,config,semantic_cache=None,diagnostics=None,*,
                  promoted_records=(),mode='m0',risk_limit=1.,trace=False,costs=None,allow_single_subject_multi_object=False):
    if mode not in MODES:raise ValueError(mode)
    whole_started=perf_counter()
    # This branch delegates directly, preserving native M0 features/order/counters.
    if mode=='m0':
        result=generate_candidates(biclique_index,graph_store,users,objects,current_rules,active_demand_records,
            current_batch,config,semantic_cache=semantic_cache,diagnostics=diagnostics)
        if costs is not None:costs.update(m0_generation_seconds=perf_counter()-whole_started,q_generation_seconds=0.,feature_adapter_seconds=0.,pool_merge_seconds=0.)
        return result
    cache=semantic_cache or SemanticCache();active=list(active_demand_records);promoted=list(promoted_records)
    before=cache.policy(current_rules,users,objects)
    m0=[];m0_started=perf_counter()
    if mode=='m0_plus_q_search':
        m0=generate_candidates(biclique_index,graph_store,users,objects,current_rules,active,
            current_batch,config,semantic_cache=cache,diagnostics=diagnostics)
    m0_seconds=perf_counter()-m0_started
    public_promoted=sorted({permission(r) for r in promoted});public_outstanding=sorted({permission(r) for r in active})
    q=generate_q(users,objects,current_rules,public_promoted,public_outstanding,'Q-search',risk_limit,PolicyRule,allow_single_subject_multi_object=allow_single_subject_multi_object)
    pool=list(m0);canonical={c.rule.canonical_key:c.candidate_id for c in m0};seen={}
    for c in m0:
        seen.setdefault(new_signature(cache.rule(c.rule,users,objects)-before),c.candidate_id)
    added=[];aliases=[];adapter_seconds=0.
    for exported in q['candidates']:
        rule=parse_rule(exported['rule'])
        if rule.canonical_key in canonical:
            aliases.append(dict(q_candidate_id=rule.rule_id,retained_id=canonical[rule.canonical_key],reason='canonical'))
            continue
        candidate,new,evidence,elapsed=adapt(exported,graph_store,users,objects,current_rules,promoted,active,current_batch,cache,before,allow_single_subject_multi_object=allow_single_subject_multi_object)
        adapter_seconds+=elapsed;signature=new_signature(new)
        if signature in seen:
            aliases.append(dict(q_candidate_id=rule.rule_id,retained_id=seen[signature],reason='NewAllow'))
            continue
        seen[signature]=candidate.candidate_id;canonical[candidate.rule.canonical_key]=candidate.candidate_id
        pool.append(candidate);added.append(evidence)
    accounting=dict(m0_generation_seconds=m0_seconds,
            q_generation_seconds=q['elapsed_seconds'],feature_adapter_seconds=adapter_seconds,
            pool_merge_seconds=max(0.,perf_counter()-whole_started-m0_seconds-q['elapsed_seconds']-adapter_seconds),
            q_scope_accounting=q['scope_accounting'])
    if costs is not None:costs.update(accounting)
    if diagnostics is not None:
        diagnostics.update(scope_pool_mode=mode,scope_costs=accounting,
            q_counters=q['counters'],q_aliases=aliases,
            candidate_origins={c.candidate_id:('M0' if i<len(m0) else 'Q') for i,c in enumerate(pool)})
        if trace:
            diagnostics['q_proposal_trace']=q['proposal_trace'];diagnostics['q_adapter_evidence']=added
            diagnostics['q_public_candidates']=q['candidates']
    return pool
