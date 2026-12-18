"""Bounded typed relational synthesis and MILP cover baseline (TRS).

This is a project baseline, not an implementation of Popper/ILASP. Only explicit
confirmed rows constrain synthesis. Structurally distinct observational aliases
are retained. The finite portfolio is NOT the full logical version space.
"""
from collections import defaultdict
from itertools import combinations
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix

from .dtrm_features import generate_partition_features, feature_cost
from .dtrm_rules import canonical_rule
from .evaluate import Evaluator, encode, positions
from .io import rule_json
from .log_adapter import scoped_observations
from .model import Label
from .relational_log import RowEvaluator, negate, type_guards, classification_metrics
from .reporting import oral_rules_text

DEFAULTS = dict(max_body=3, max_expansions=200000, max_candidates=4000,
                portfolio_size=6, solver_seconds=5.0, path_limit=3, constraint_limit=6)


class TypedFeatureCache:
    def __init__(self, catalogue):
        self.catalogue=catalogue; self.features={}; self.rows={}; self.evaluator=RowEvaluator(catalogue)

    def matrix(self, key, observations, config):
        pair=key[:2]
        if pair not in self.features:
            atoms=generate_partition_features(Evaluator(self.catalogue),*pair,
                path_limit=config['path_limit'],constraint_limit=config['constraint_limit'],max_features=20000)
            # No object-ID constants, even at the end of a navigation path.
            self.features[pair]=tuple(a for a in atoms if a.side=='constraint' or a.path.split('.')[-1]!='id')
            self.rows[pair]={}
        atoms=self.features[pair]; cache=self.rows[pair]
        for o in observations:
            request=o.permission[:2]
            if request not in cache:
                cache[request]=np.fromiter((self.evaluator.atom(o.permission,a) for a in atoms),dtype=np.uint8,count=len(atoms))
        return atoms, np.vstack([cache[o.permission[:2]] for o in observations]) if atoms else np.empty((len(observations),0),dtype=np.uint8)


class TypedABCache:
    """Give CART/beam the exact same identity-free atoms as TRS controls."""
    def __init__(self, cache):self.cache=cache
    def columns(self,catalogue,key,observations,feature_mode,path_limit,constraint_limit,max_features):
        if feature_mode!='all' or path_limit!=3 or constraint_limit!=6:
            raise ValueError('control requires the locked TRS bias')
        atoms,matrix=self.cache.matrix(key,observations,DEFAULTS)
        return atoms,[matrix[:,j] for j in range(len(atoms))]


def enumerate_rules(atoms, matrix, labels, guards, action, config):
    """Enumerate bounded consistent conjunctions, without column-alias collapse.

    Do not extend an already consistent conjunction with varying literals.
    Constant-true literals are retained as singletons and can participate in
    otherwise required conjunctions. Search truncation is explicitly reported.
    """
    domain=(1<<len(labels))-1; positive=encode(labels); negative=domain^positive
    literals=[]
    for j,a in enumerate(atoms):
        mask=encode(matrix[:,j]); literals.extend([(a,mask),(negate(a),domain^mask)])
    literals=sorted(((a,m) for a,m in literals if m&positive),
                    key=lambda x:(feature_cost(x[0],'ORAL2'),x[0].key))
    candidates={}; expansions=0; truncated=False
    def add(body, mask):
        rule=canonical_rule([*guards,*body],{action},'ORAL2')
        candidates[rule.key]=(rule,mask&positive)
    if not negative:add((),domain)
    # Breadth first: discover short rules for all positive supports before
    # spending the bounded search on longer refinements of an early literal.
    frontier=[((),domain,0)]
    for depth in range(1,config['max_body']+1):
        following=[]
        for body,mask,start in frontier:
            for j in range(start,len(literals)):
                if expansions>=config['max_expansions'] or len(candidates)>=config['max_candidates']:
                    truncated=True;break
                a,m=literals[j]; expansions+=1; narrowed=mask&m
                if not narrowed&positive:continue
                new_body=body+(a,)
                if not narrowed&negative:add(new_body,narrowed)
                elif depth<config['max_body']:following.append((new_body,narrowed,j+1))
            if truncated:break
        if truncated:break
        frontier=following
        if not frontier:break
    rows=sorted(candidates.values(),key=lambda v:(v[0].wsc,v[0].key))
    covered=0
    for _,mask in rows:covered|=mask
    return rows,dict(expansions=expansions,truncated=truncated,candidates=len(rows),
                    uncovered_positive_rows=(positive&~covered).bit_count(),
                    observed_alias_literals=len(literals)-len({m for _,m in literals}),
                    constant_true_literals=sum(m==domain for _,m in literals))


def cover_portfolio(candidates, config):
    if not candidates:return [()],dict(solver_calls=0,optimal=False,status='no_candidates')
    support=0
    for _,mask in candidates:support|=mask
    positive_rows=list(positions(support))
    incidence=csc_matrix(np.array([[bool(mask&(1<<i)) for _,mask in candidates]
                                    for i in positive_rows],dtype=float))
    costs=np.array([r.wsc for r,_ in candidates],dtype=float)
    constraints=[LinearConstraint(incidence,np.ones(len(positive_rows)),np.full(len(positive_rows),np.inf))]
    portfolio=[]; receipts=[]; best=None
    for k in range(config['portfolio_size']):
        # Tiny deterministic tie break never outweighs an integer WSC unit.
        tie=np.array([int(hashlib.sha256((str(k)+repr(r.key)).encode()).hexdigest()[:8],16)/2**32
                      for r,_ in candidates])*.05/max(1,len(candidates))
        result=milp(costs+tie,integrality=np.ones(len(costs)),bounds=Bounds(0,1),
                    constraints=constraints,options=dict(time_limit=config['solver_seconds'],mip_rel_gap=0.0))
        receipts.append(dict(status=int(result.status),message=result.message,
                             mip_gap=float(result.mip_gap) if result.x is not None else None))
        if result.x is None:break
        chosen=np.flatnonzero(result.x>.5)
        if not len(chosen):break
        # Always validate feasible incumbents, including solver timeouts.
        if np.any(np.asarray(incidence[:,chosen].sum(axis=1)).ravel()<1):raise ValueError('invalid cover incumbent')
        portfolio.append(tuple(candidates[j][0] for j in chosen))
        if best is None:
            best=float(costs[chosen].sum())
            constraints.append(LinearConstraint(costs.reshape(1,-1),-np.inf,best+max(4.,.5*best)))
        cut=np.zeros(len(costs));cut[chosen]=1
        constraints.append(LinearConstraint(cut.reshape(1,-1),-np.inf,len(chosen)-1))
    if not portfolio:
        # Report an incomplete result, never invent labels or an identity fallback.
        portfolio=[()]
    return portfolio,dict(solver_calls=len(receipts),optimal=bool(receipts and receipts[0]['status']==0),
                         status='feasible' if portfolio[0] else 'no_incumbent',receipts=receipts)


class TypedRuleSynthesizer:
    def __init__(self, *, cache=None, **config):
        self.config=dict(DEFAULTS,**config);self.cache=cache;self.rules=();self.hypotheses=();self.report={}
        if set(self.config)!=set(DEFAULTS):raise ValueError('unknown synthesis bound')
        if any(v<=0 for v in self.config.values()):raise ValueError('positive bounds required')

    def fit(self,catalogue,events):
        started=perf_counter();self.catalogue=catalogue
        observations,scope=scoped_observations(events,catalogue,as_of=0,valid_from=0,policy_epoch='0')
        labelled=[o for o in observations if o.confirmed_label!=Label.UNKNOWN]
        groups=defaultdict(list)
        for o in labelled:
            s,r,a=o.permission;groups[(catalogue.users[s]['__type__'],catalogue.resources[r]['__type__'],a)].append(o)
        cache=self.cache or TypedFeatureCache(catalogue);partfolios=[];reports=[]
        for key,rows in sorted(groups.items()):
            if not any(o.confirmed_label==Label.PERMIT for o in rows):continue
            atoms,matrix=cache.matrix(key,rows,self.config)
            labels=np.array([o.confirmed_label==Label.PERMIT for o in rows],dtype=np.uint8)
            candidates,enumeration=enumerate_rules(atoms,matrix,labels,type_guards(catalogue,*key[:2]),key[2],self.config)
            portfolio,solver=cover_portfolio(candidates,self.config);partfolios.append(portfolio)
            reports.append(dict(partition=key,features=len(atoms),rows=len(rows),permits=int(labels.sum()),
                                enumeration=enumeration,solver=solver,hypotheses=len(portfolio)))
        policies=[]
        for k in range(self.config['portfolio_size']):
            merged={}
            for pf in partfolios:
                for r in pf[k%len(pf)]:merged.setdefault(r.atoms,set()).update(r.actions)
            policies.append(tuple(sorted((canonical_rule(atoms,actions,'ORAL2') for atoms,actions in merged.items()),key=lambda r:r.key)))
        # Distinct structural policies are retained, even if labels agree.
        self.hypotheses=tuple(dict.fromkeys(policies));self.rules=self.hypotheses[0]
        train=classification_metrics(RowEvaluator(catalogue),self.rules,labelled)
        if train['fp']:raise ValueError('synthesis contradicted confirmed DENY')
        self.report=dict(implementation='typed_relational_synthesis_milp_v1',config=self.config,
            status='incomplete' if train['fn'] else 'completed',training=train,scope=scope,
            partitions=reports,hypotheses=len(self.hypotheses),rules=len(self.rules),wsc=sum(r.wsc for r in self.rules),
            relational_rules=sum(any(a.side=='constraint' for a in r.atoms) for r in self.rules),
            negated_literals=sum(a.op.startswith('not_') for r in self.rules for a in r.atoms),
            training_requests=len(labelled),unlogged_labels_created=0,identity_constants_allowed=False,
            reference_policy_used=False,complete_acl_used=False,portfolio_is_complete_version_space=False,
            total_seconds=perf_counter()-started,
            search_truncated_partitions=sum(p['enumeration']['truncated'] for p in reports),
            solver_nonoptimal_partitions=sum(bool(p['solver']['solver_calls']) and not p['solver']['optimal'] for p in reports))
        return self.rules

    def export(self,folder):
        folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
        (folder/'policy.json').write_text(json.dumps(dict(rules=[rule_json(r) for r in self.rules]),indent=2)+'\n')
        (folder/'policy.oral').write_text(oral_rules_text(self.rules))
        (folder/'hypotheses.json').write_text(json.dumps([[rule_json(r) for r in h] for h in self.hypotheses],indent=2)+'\n')
        (folder/'report.json').write_text(json.dumps(self.report,indent=2)+'\n')


def select_disagreement(catalogue,hypotheses,pool,used,*,seed,size=50,screen_size=8192,exploration_fraction=.2,evaluator=None):
    """Pool membership only; no label/truth parameter. No graph mutation."""
    import random
    rng=random.Random(seed);remaining=[tuple(r) for r in pool if tuple(r) not in used]
    if len(remaining)<=size:return remaining,dict(remaining=len(remaining),screened=len(remaining),disagreement_selected=0,exploration_selected=len(remaining),fallback_selected=0)
    exploration=rng.sample(remaining,min(size,max(1,round(size*exploration_fraction))))
    reserved=set(exploration);screen=rng.sample(remaining,min(screen_size,len(remaining)))
    e=evaluator or Evaluator(catalogue)
    predictions=[e.policy(h).to_bytes((e.n+7)//8,'little') for h in hypotheses]
    ranked=[]; disagreements=0
    for request in screen:
        if request in reserved:continue
        i=e.index(request);votes=sum(bool(p[i//8]&(1<<(i%8))) for p in predictions)
        uncertainty=min(votes,len(predictions)-votes)
        if uncertainty:
            disagreements+=1;ranked.append((-uncertainty,rng.random(),request))
    ranked.sort();directed=[r for _,_,r in ranked[:size-len(exploration)]]
    selected=exploration+directed;chosen=set(selected)
    fallback=rng.sample([r for r in remaining if r not in chosen],size-len(selected))
    selected.extend(fallback)
    return selected,dict(remaining=len(remaining),screened=len(screen),screen_disagreements=disagreements,
        disagreement_selected=len(directed),exploration_selected=len(exploration),fallback_selected=len(fallback),
        unresolved_in_screen=not disagreements,hypotheses=len(hypotheses))
