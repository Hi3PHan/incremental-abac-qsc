"""Label-blind shared A/B request scheduling; queries are labelled elsewhere."""
from __future__ import annotations

from collections import Counter,defaultdict
import random
import numpy as np

from .evaluate import Evaluator,positions
from .model import Label
from .relational_log import RowEvaluator


class QueryScheduler:
    def __init__(self,catalogue,*,strategy,seed,excluded=(),held_subjects=(),held_resources=(),budget=200,pool_requests=None):
        if strategy not in {'random','directed'}:raise ValueError('invalid strategy')
        if type(budget) is not int or budget<0:raise ValueError('invalid budget')
        self.catalogue=catalogue;self.evaluator=Evaluator(catalogue);self.strategy=strategy
        self.rng=random.Random(seed);self.budget=budget;self.queried=[];self.trace=[]
        self.excluded=set(excluded);self.held_subjects=set(held_subjects);self.held_resources=set(held_resources)
        if pool_requests is None:
            self.pool=[i for i in range(self.evaluator.n) if self.allowed(self.evaluator.permission(i))]
        else:
            requests=[tuple(r) for r in pool_requests]
            if len(set(requests))!=len(requests):raise ValueError('duplicate query-pool request')
            indices=[]
            for request in requests:
                try:index=self.evaluator.index(request)
                except (KeyError,ValueError):raise ValueError('invalid pool request') from None
                if not self.allowed(request):raise ValueError('excluded pool request')
                indices.append(index)
            self.pool=sorted(indices)
        self.remaining=set(self.pool);self.groups=defaultdict(set)
        for i in self.pool:self.groups[self.partition(self.evaluator.permission(i))].add(i)

    def allowed(self,request):
        s,r,_=request
        return request not in self.excluded and s not in self.held_subjects and r not in self.held_resources

    def partition(self,request):
        s,r,a=request
        return self.catalogue.users[s]['__type__'],self.catalogue.resources[r]['__type__'],a

    def select_batch(self,learners,train,size=25):
        if size<1:raise ValueError('batch must be positive')
        if len(learners)!=2:raise ValueError('both learners must contribute')
        counts=Counter(self.partition(o.permission) for o in train if o.confirmed_label!=Label.UNKNOWN)
        predicted=self.evaluator.policy(learners[0].rules)|self.evaluator.policy(learners[1].rules)
        novelty=set();row=RowEvaluator(self.catalogue);parts={p.key:p for p in learners[0].partitions}
        if self.strategy=='directed':
            positive_matrices={key:p.raw_matrix[p.labels.astype(bool)] for key,p in parts.items()}
            for i in positions(predicted):
                if i not in self.remaining:continue
                request=self.evaluator.permission(i);key=self.partition(request);part=parts.get(key)
                if part is None:continue
                matrix=positive_matrices[key];matching=np.ones(len(matrix),dtype=bool)
                for j,atom in enumerate(part.raw_features):
                    matching &= matrix[:,j]==row.atom(request,atom)
                    if not matching.any():break
                if not matching.any():novelty.add(i)
        selected=[]
        for _ in range(min(size,self.budget-len(self.queried),len(self.remaining))):
            reason='random';candidate=None
            if self.strategy=='directed':
                phase=len(self.queried)%2
                if phase==0:
                    keys=[key for key,pool in self.groups.items() if pool]
                    if keys:
                        key=min(keys,key=lambda k:(counts[k],k))
                        candidate=self.rng.choice(sorted(self.groups[key]));reason='least_evidence_partition'
                else:
                    pool=sorted(novelty&self.remaining)
                    if pool:candidate=self.rng.choice(pool);reason='novel_predicted_permit_union_AB'
                if candidate is None:reason='random_fallback'
            if candidate is None:candidate=self.rng.choice(sorted(self.remaining))
            request=self.evaluator.permission(candidate);key=self.partition(request)
            assert self.allowed(request) and request not in self.queried
            self.remaining.remove(candidate);self.groups[key].remove(candidate);counts[key]+=1
            self.queried.append(request);selected.append(request)
            self.trace.append(dict(request=request,strategy=self.strategy,selection_reason=reason,
                query_number=len(self.queried),partition=key,selected_before_label=True,
                evidence_count_before_batch_and_reservations=counts[key]-1))
        return selected
