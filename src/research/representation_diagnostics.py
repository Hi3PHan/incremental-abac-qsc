"""Optimistic deterministic feature-group ceilings and an equivalent fast cache.

This module is diagnostic only. Group counts include evaluator labels; neither
the grouping optimizer nor reference metadata is a deployable policy learner.
"""
from collections import Counter
from dataclasses import replace
import math
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint

from .negative_pattern_mining import graph_patterns, DEFAULTS
from .relational_log import RowEvaluator
from .evaluate import Evaluator


class FastPatternCache:
    """Same public atoms/row values as GraphPatternCache, evaluated by bitsets.

    The local catalogue only restricts the subject/resource roots. Navigated
    nodes, field typing, constants, and missing-value semantics are unchanged.
    """
    def __init__(self, catalogue, dictionary_graph=None):
        self.catalogue=catalogue;self.dictionary_graph=dictionary_graph or catalogue
        self.row=RowEvaluator(catalogue);self.features={};self.parts={}

    def part(self,key):
        pair=key[:2]
        if pair not in self.parts:
            st,rt=pair
            atoms=graph_patterns(self.dictionary_graph,st,rt,DEFAULTS)
            local=replace(self.catalogue,
                users={i:n for i,n in self.catalogue.users.items() if n['__type__']==st},
                resources={i:n for i,n in self.catalogue.resources.items() if n['__type__']==rt})
            e=Evaluator(local);matrix=np.empty((e.pair_n,len(atoms)),dtype=np.uint8)
            for j,a in enumerate(atoms):
                bits=e.atom_pairs(a)
                matrix[:,j]=np.unpackbits(np.frombuffer(bits.to_bytes((e.pair_n+7)//8,'little'),dtype=np.uint8),bitorder='little')[:e.pair_n]
            self.features[pair]=atoms;self.parts[pair]=(e,matrix)
        return self.features[pair],*self.parts[pair]

    def matrix(self,key,observations):
        atoms,e,matrix=self.part(key)
        indexes=np.fromiter((e.ui[o.permission[0]]*len(e.resources)+e.ri[o.permission[1]] for o in observations),dtype=np.int64,count=len(observations))
        return atoms,matrix[indexes]

    def columns(self,catalogue,key,observations,feature_mode,path_limit,constraint_limit,max_features):
        atoms,matrix=self.matrix(key,observations)
        return atoms,[matrix[:,j] for j in range(len(atoms))]


def ideal_group_ceiling(groups,threshold,*,seconds=60):
    """Exact whole-group knapsack at 90/95/99%; aggregate identical (p,n).

    Select groups with k*n-p<=0 unconditionally: they add TP and precision
    credit. The remaining bounded integer choices maximize TP within that
    credit. Whole groups cannot be split. Negative-only groups never help.
    """
    k={.9:9,.95:19,.99:99}[threshold]
    total_positive=sum(p for p,n in groups)
    fixed_tp=fixed_fp=credit=0;items=Counter()
    for p,n in groups:
        if not p:continue
        cost=k*n-p
        if cost<=0:
            fixed_tp+=p;fixed_fp+=n;credit-=cost
        else:items[p,n]+=1
    keys=sorted(items);selected=np.zeros(len(keys),dtype=int)
    if keys and credit:
        costs=np.array([k*n-p for p,n in keys],dtype=float)
        values=np.array([p for p,n in keys],dtype=float)
        result=milp(-values,integrality=np.ones(len(keys)),bounds=Bounds(np.zeros(len(keys)),[items[x] for x in keys]),
            constraints=LinearConstraint(costs.reshape(1,-1),-np.inf,credit),options=dict(time_limit=seconds,mip_rel_gap=0.0))
        if result.x is not None:selected=np.rint(result.x).astype(int)
        if np.any(selected<0) or any(selected[i]>items[x] for i,x in enumerate(keys)):raise ValueError('invalid integer incumbent')
        if sum((k*n-p)*selected[i] for i,(p,n) in enumerate(keys))>credit:raise ValueError('precision credit exceeded')
        optimal=result.status==0
        # A minimizing dual bound on -TP is an upper bound on attainable TP.
        dual=getattr(result,'mip_dual_bound',None)
        extra_upper=min(sum(p*items[p,n] for p,n in keys),math.floor(-dual+1e-5)) if dual is not None and math.isfinite(dual) else sum(p*items[p,n] for p,n in keys)
        solver=dict(status=int(result.status),message=result.message,mip_gap=getattr(result,'mip_gap',None),optimal=optimal)
    else:
        optimal=True;extra_upper=0;solver=dict(status=0,message='no positive-cost choice affordable',optimal=True)
    tp=int(fixed_tp+sum(p*selected[i] for i,(p,n) in enumerate(keys)));fp=int(fixed_fp+sum(n*selected[i] for i,(p,n) in enumerate(keys)))
    if k*fp>tp:raise ValueError('selected groups violate threshold')
    upper=int(tp if optimal else fixed_tp+extra_upper)
    return dict(precision_threshold=threshold,recall_max=tp/total_positive if total_positive and optimal else None,
        recall_feasible=tp/total_positive if total_positive else None,recall_upper=upper/total_positive if total_positive else None,
        selected_tp=tp,selected_fp=fp,total_permits=total_positive,
        selected_precision=tp/(tp+fp) if tp+fp else None,exact=optimal,
        impossible_recall_90=bool(total_positive and upper/total_positive<.9),
        group_choices=[dict(permits=p,denies=n,available=items[p,n],selected=int(selected[i])) for i,(p,n) in enumerate(keys)],solver=solver)
