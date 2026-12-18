"""PERMIT-only candidate search and global recovery/WSC optimization.

All certificates are relative to a fixed candidate catalogue. A stopped search
is never evidence that the bounded grammar is infeasible.
"""
from collections import defaultdict
from itertools import combinations
import heapq
from time import perf_counter
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix, vstack
from .model import Atom
from .evaluate import encode, positions
from .dtrm_rules import canonical_rule
from .dtrm_features import feature_cost
from .relational_log import negate
from .negative_pattern_mining import merge_rules

BUDGETS = (64,128,256,512,1024,None)


def complexity(rules):
    conditions = [a for r in rules for a in r.atoms if a.op!='isa']
    lengths = [len(a.path.split('.')) for a in conditions]
    lengths += [len(a.other_path.split('.')) for a in conditions if a.side=='constraint']
    return dict(wsc=sum(r.wsc for r in rules), rules=len(rules), conditions=len(conditions),
        max_rule_wsc=max((r.wsc for r in rules),default=0),
        max_path_length=max(lengths,default=0), total_path_length=sum(lengths),
        negated_conditions=sum(a.op.startswith('not_') for a in conditions),
        semantic_conditions=sum('semanticCode' in a.path for a in conditions),
        identity_instance_conditions=sum(a.side!='constraint' and a.path.endswith('.id') and 'semanticCode' not in a.path for a in conditions))


def greedy_cover(candidates, budget=None):
    chosen=[]; covered=0;current_cost=0
    body_ids={}; action_ids={};prepared=[]
    for rule,support in candidates:
        body_ids.setdefault(rule.atoms,len(body_ids));bits=0
        for action in sorted(rule.actions):
            action_ids.setdefault(action,len(action_ids));bits|=1<<action_ids[action]
        prepared.append((rule,support,body_ids[rule.atoms],rule.wsc-len(rule.actions),bits,rule.key))
    bodies=[0]*len(body_ids)
    while True:
        best=None
        for rule,support,body,body_cost,action_bits,key in prepared:
            gain=(support&~covered).bit_count()
            if not gain: continue
            old_actions=bodies[body]
            extra=(body_cost if not old_actions else 0)+(action_bits&~old_actions).bit_count()
            cost=current_cost+extra
            if budget is not None and cost>budget: continue
            rank=(extra/gain,cost,key)
            if best is None or rank<best[0]: best=(rank,rule,support,body,body_cost,action_bits)
        if best is None: break
        _,rule,support,body,body_cost,action_bits=best;old_actions=bodies[body]
        current_cost+=(body_cost if not old_actions else 0)+(action_bits&~old_actions).bit_count()
        bodies[body]|=action_bits
        chosen.append(rule);covered|=best[2]
    return merge_rules(chosen),dict(status='feasible',covered_positive=covered.bit_count(),optimal=False,
        certificate_scope='greedy; fixed candidates',candidate_union_recall_numerator=union(candidates).bit_count())


def union(candidates):
    bits=0
    for _,support in candidates: bits|=support
    return bits


def policy_support(candidates,rules):
    chosen={r.atoms:r.actions for r in rules}
    return union([(r,m) for r,m in candidates if r.actions<=chosen.get(r.atoms,frozenset())])


def optimal_cover(candidates, budget=None, seconds=5):
    """Global WSC counts shared bodies once and selected actions once each."""
    if not candidates: return (),dict(status='optimal',optimal=True,coverage_optimal=True,wsc_optimal=True,covered_positive=0,certificate_scope='fixed candidates',solver_calls=[])
    # Group positive rows by candidate incidence; their multiplicities are weights.
    memberships=defaultdict(list)
    for j,(_,support) in enumerate(candidates):
        for i in positions(support): memberships[i].append(j)
    groups=defaultdict(int)
    for membership in memberships.values(): groups[tuple(membership)]+=1
    signatures=sorted(groups);weights=np.array([groups[s] for s in signatures],dtype=float)
    bodies={};body_of=[]
    for rule,_ in candidates:
        bodies.setdefault(rule.atoms,len(bodies));body_of.append(bodies[rule.atoms])
    n=len(candidates);nb=len(bodies);ng=len(signatures);nv=n+nb+ng
    costs=np.zeros(nv)
    for j,(rule,_) in enumerate(candidates): costs[j]=len(rule.actions);costs[n+body_of[j]]=rule.wsc-len(rule.actions)
    rr=[];cc=[];vv=[];lower=[];upper=[]
    def constraint(entries,lo=-np.inf,hi=0):
        row=len(lower);lower.append(lo);upper.append(hi)
        for col,val in entries: rr.append(row);cc.append(col);vv.append(val)
    for j in range(n): constraint([(j,1),(n+body_of[j],-1)])
    for k,signature in enumerate(signatures): constraint([(n+nb+k,1),*((j,-1) for j in signature)])
    if budget is not None: constraint([(j,float(c)) for j,c in enumerate(costs) if c],hi=budget)
    matrix=coo_matrix((vv,(rr,cc)),shape=(len(lower),nv)).tocsc()
    obj=np.zeros(nv);obj[n+nb:]=-weights
    receipts=[]
    def solve(c,extra=None):
        constraints=[LinearConstraint(matrix,lower,upper)]
        if extra is not None: constraints.append(extra)
        result=milp(c,integrality=np.ones(nv),bounds=Bounds(0,1),constraints=constraints,
            options=dict(time_limit=seconds,mip_rel_gap=0.0))
        receipts.append(dict(status=int(result.status),message=result.message,optimal=result.status==0,
            mip_gap=float(result.mip_gap) if getattr(result,'mip_gap',None) is not None else None))
        return result
    first=solve(obj)
    if first.x is None:
        fallback, _=greedy_cover(candidates,budget)
        support=policy_support(candidates,fallback)
        return fallback,dict(status='feasible',optimal=False,coverage_optimal=False,wsc_optimal=False,
            certificate_scope='fixed candidates; greedy fallback',solver_calls=receipts,covered_positive=support.bit_count())
    selected=np.flatnonzero(first.x[:n]>.5);covered=union([candidates[j] for j in selected]).bit_count()
    coverage_row=np.zeros(nv);coverage_row[n+nb:]=weights
    second=solve(costs,LinearConstraint(coverage_row.reshape(1,-1),covered,np.inf))
    if second.x is not None: selected=np.flatnonzero(second.x[:n]>.5)
    rules=merge_rules([candidates[j][0] for j in selected]);actual=union([candidates[j] for j in selected]).bit_count()
    # A timed-out second phase must not discard a cheaper known feasible cover.
    if second.status!=0:
        fallback,_=greedy_cover(candidates,budget);fallback_tp=policy_support(candidates,fallback).bit_count()
        if fallback_tp>=covered and (fallback_tp,-sum(r.wsc for r in fallback))>(actual,-sum(r.wsc for r in rules)):
            rules=fallback;actual=fallback_tp
    if actual<covered or (budget is not None and sum(r.wsc for r in rules)>budget): raise ValueError('invalid cover incumbent')
    coverage_optimal=first.status==0; wsc_optimal=second.status==0
    return rules,dict(status='optimal' if coverage_optimal and wsc_optimal else 'feasible',
        optimal=coverage_optimal and wsc_optimal,coverage_optimal=coverage_optimal,wsc_optimal=wsc_optimal,
        covered_positive=actual,certificate_scope='fixed candidates; global merged-action ORAL2 WSC',
        candidate_union_recall_numerator=union(candidates).bit_count(),solver_calls=receipts)


def witness_candidates(atoms,matrix,labels,guards,action,public_matrix,initial=(),*,max_body=3,max_expansions=100000,max_candidates=6000):
    """Complete uncovered signatures using minimum-WSC negative separators.

    Aliases are pruned only if they agree on the entire public train pair domain.
    This is a finite-graph equivalence, not a cross-population guarantee.
    """
    p=encode(labels);domain=(1<<len(labels))-1;n=domain^p
    candidates={r.key:(r,m) for r,m in initial if m&p and not m&n};covered=union(list(candidates.values()))
    vectors={}
    for j,atom in enumerate(atoms):
        observed=encode(matrix[:,j]);public=np.packbits(public_matrix[:,j],bitorder='little').tobytes()
        for a,m,sig in [(atom,observed,(False,public)),(negate(atom),domain^observed,(True,public))]:
            if not m&p: continue
            # Normalize complemented columns with exact public-domain signatures.
            if sig[0]: sig=(False,np.packbits(1-public_matrix[:,j],bitorder='little').tobytes())
            if sig not in vectors or (feature_cost(a,'ORAL2'),a.key)<(feature_cost(vectors[sig][0],'ORAL2'),vectors[sig][0].key): vectors[sig]=(a,m)
    literals=sorted(vectors.values(),key=lambda t:(feature_cost(t[0],'ORAL2'),t[0].key))
    seeds={}
    for i in positions(p): seeds.setdefault(np.packbits(matrix[i],bitorder='little').tobytes(),i)
    expansions=0;solved=0;collisions=0;depth_failures=0;seed_caps=0
    for seed in seeds.values():
        if covered&(1<<seed): continue
        eligible=[(a,m) for a,m in literals if m&(1<<seed)]
        all_support=domain
        for _,m in eligible: all_support&=m
        if all_support&n: collisions+=1;continue
        heap=[(0,(),domain)];seen={()};found=False;begin=expansions
        while heap and expansions<max_expansions and len(candidates)<max_candidates and expansions-begin<4096:
            cost,body,mask=heapq.heappop(heap)
            if not mask&n:
                rule=canonical_rule([*guards,*(eligible[j][0] for j in body)],{action},'ORAL2')
                candidates[rule.key]=(rule,mask&p);covered|=mask&p;found=True;solved+=1;break
            if len(body)>=max_body:continue
            witness=(mask&n)&-(mask&n)
            for j,(atom,support) in enumerate(eligible):
                if support&witness:continue
                following=tuple(sorted((*body,j)))
                if following in seen:continue
                seen.add(following);expansions+=1
                heapq.heappush(heap,(cost+feature_cost(atom,'ORAL2'),following,mask&support))
                if expansions>=max_expansions or expansions-begin>=4096:break
        if not found:
            if heap:seed_caps+=1
            else:depth_failures+=1
        if expansions>=max_expansions or len(candidates)>=max_candidates:break
    return sorted(candidates.values(),key=lambda t:(t[0].wsc,t[0].key)),dict(
        expansions=expansions,candidates=len(candidates),targeted_solutions=solved,collision_signatures=collisions,
        seed_caps=seed_caps,depth_failures=depth_failures,
        truncated=expansions>=max_expansions or len(candidates)>=max_candidates or bool(seed_caps),
        equivalence_scope='full public train pair domain',uncovered_positive_rows=(p&~covered).bit_count(),
        max_body=max_body,grammar_complete=False)


def exhaustive_candidates(atoms,matrix,labels,guards,action,max_body=3):
    """Certificate for small fixtures only; enumerate all bounded conjunctions."""
    if len(atoms)>12:raise ValueError('exhaustive diagnostic restricted to <=12 atoms')
    domain=(1<<len(labels))-1;p=encode(labels);n=domain^p
    literals=[(a,encode(matrix[:,j])) for j,a in enumerate(atoms)]
    literals += [(negate(a),domain^m) for a,m in list(literals)]
    result=[]
    for depth in range(max_body+1):
        for body in combinations(literals,depth):
            support=domain
            for _,mask in body:support&=mask
            if support&p and not support&n:
                result.append((canonical_rule([*guards,*(a for a,_ in body)],{action},'ORAL2'),support&p))
    return result
