"""Failure-guided typed synthesis: bounded negative-separating rule search.

A small breadth-first catalogue is completed by minimal negative separators for
uncovered positive signatures. Structural aliases remain alternative literals.
This is a project baseline, not Popper or a complete ILP/version-space engine.
"""
from collections import defaultdict
import heapq
from itertools import product
from time import perf_counter
import numpy as np
from .typed_rule_synthesis import (TypedRuleSynthesizer,TypedFeatureCache,DEFAULTS as BASE_DEFAULTS,
                                   enumerate_rules,cover_portfolio)
from .dtrm_rules import canonical_rule
from .dtrm_features import feature_cost
from .evaluate import encode,positions
from .model import Label
from .log_adapter import scoped_observations
from .relational_log import type_guards,negate,RowEvaluator,classification_metrics

DEFAULTS=dict(BASE_DEFAULTS,max_body=6)


def enumerate_failure_rules(atoms,matrix,labels,guards,action,config):
    initial_config=dict(config,max_body=min(3,config['max_body']),max_expansions=min(50000,config['max_expansions']),
                        max_candidates=min(2000,config['max_candidates']))
    initial,base_report=enumerate_rules(atoms,matrix,labels,guards,action,initial_config)
    candidates={r.key:(r,mask) for r,mask in initial};covered=0
    for _,mask in initial:covered|=mask
    p=encode(labels);domain=(1<<len(labels))-1;n=domain^p
    # Group literal truth vectors only for separator search. Expand every found
    # separator back to distinct structural aliases, subject to the explicit cap.
    groups=defaultdict(list)
    for j,atom in enumerate(atoms):
        mask=encode(matrix[:,j])
        for a,m in [(atom,mask),(negate(atom),domain^mask)]:
            if m&p and m!=domain:groups[m].append(a)
    literal_groups=sorted(((mask,sorted(variants,key=lambda a:(feature_cost(a,'ORAL2'),a.key)))
                          for mask,variants in groups.items()),key=lambda x:(feature_cost(x[1][0],'ORAL2'),x[1][0].key))
    expansions=base_report['expansions'];targeted=0;unavoidable=0;variant_truncated=False;seed_exhaustions=0;depth_failures=0
    signatures={}
    for seed in positions(p):
        signature=np.packbits(matrix[seed],bitorder='little').tobytes()
        signatures.setdefault(signature,seed)
    for seed in signatures.values():
        if covered&(1<<seed):continue
        eligible=[(m,v) for m,v in literal_groups if m&(1<<seed)]
        full=domain
        for m,_ in eligible:full&=m
        if full&n:
            unavoidable+=(full&p).bit_count();continue
        negative_rows=np.flatnonzero(labels==0)
        distances=np.count_nonzero(matrix[negative_rows]!=matrix[seed],axis=1)
        witness_order=[1<<int(i) for i in negative_rows[np.argsort(distances,kind='stable')]]
        heap=[(0,0,(),domain)];seen={()};solutions=0;seed_solved=False;seed_start=expansions
        while heap and expansions<config['max_expansions'] and expansions-seed_start<4096 and len(candidates)<config['max_candidates']:
            cost,depth,body,mask=heapq.heappop(heap)
            if not mask&n:
                # Cap only alias expansion; never silently identify aliases.
                variants=[eligible[j][1] for j in body];count=0
                for concrete in product(*variants):
                    if count>=64 or len(candidates)>=config['max_candidates']:
                        variant_truncated=True;break
                    rule=canonical_rule([*guards,*concrete],{action},'ORAL2')
                    candidates[rule.key]=(rule,mask&p);count+=1
                covered|=mask&p;solutions+=1;seed_solved=True
                if solutions>=1:break
                continue
            if depth>=config['max_body']:continue
            witness_bit=next(bit for bit in witness_order if mask&bit)
            for j,(literal,variants) in enumerate(eligible):
                if literal&witness_bit:continue
                expansions+=1;targeted+=1
                following=tuple(sorted((*body,j)))
                if following in seen:continue
                seen.add(following)
                if expansions>config['max_expansions'] or expansions-seed_start>=4096:break
                new_mask=mask&literal;new_cost=cost+feature_cost(variants[0],'ORAL2')
                heapq.heappush(heap,(new_cost,depth+1,following,new_mask))
        if not seed_solved:
            if heap and expansions-seed_start>=4096:seed_exhaustions+=1
            elif not heap:depth_failures+=1
        if expansions>=config['max_expansions'] or len(candidates)>=config['max_candidates']:break
    rows=sorted(candidates.values(),key=lambda v:(v[0].wsc,v[0].key))
    return rows,dict(expansions=expansions,candidates=len(rows),
        truncated=expansions>=config['max_expansions'] or len(candidates)>=config['max_candidates'] or variant_truncated or bool(seed_exhaustions),
        initial_breadth_truncated=base_report['truncated'],targeted_expansions=targeted,
        alias_variant_truncated=variant_truncated,uncovered_positive_rows=(p&~covered).bit_count(),
        observed_alias_literals=base_report['observed_alias_literals'],constant_true_literals=base_report['constant_true_literals'],
        separator_search='uniform WSC cost over sets of literal-vector groups; negative witness branching ordered by feature distance to positive seed',
        positive_signature_seeds=len(signatures),per_seed_expansion_limit=4096,
        per_seed_budget_exhaustions=seed_exhaustions,depth_failures=depth_failures,
        grammar_collision_positive_rows=unavoidable)


class TypedFailureSynthesizer(TypedRuleSynthesizer):
    def __init__(self,*,cache=None,**config):super().__init__(cache=cache,**dict(DEFAULTS,**config))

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
            candidates,enumeration=enumerate_failure_rules(atoms,matrix,labels,type_guards(catalogue,*key[:2]),key[2],self.config)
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
        self.report=dict(implementation='typed_failure_guided_synthesis_milp_v2',config=self.config,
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

