"""Versioned log generation, quality gates and sealed population access."""
from __future__ import annotations

from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import random
import statistics
import os

from .evaluate import Evaluator, positions
from .model import Label, Observation
from .log_adapter import load_catalogue, file_hash
from .io import rule_from_json
from .population_generator_v1 import digest, write_json

VERSION='population_generalization_v1'


class DevelopmentReadGate:
    """Audit direct reads as well as PopulationStore role checks."""
    def __init__(self,folder):
        self.folder=Path(folder).resolve()/'sealed_test';self.active=True;self.blocked=[]

    def hook(self,event,args):
        if not self.active or event!='open':return
        path,mode,flags=args
        if isinstance(path,int):return
        path=Path(os.fsdecode(path)).resolve()
        writing=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or bool(flags&(os.O_WRONLY|os.O_RDWR))
        if not writing and path.is_relative_to(self.folder):
            self.blocked.append(str(path));raise PermissionError('development runner cannot read sealed test')


def stats(values):
    defined=[v for v in values if v is not None]
    return dict(mean=statistics.mean(defined) if defined else None,
        sd=statistics.stdev(defined) if len(defined)>1 else None,
        defined=len(defined),total=len(values))


def metrics(predicted, truth, domain):
    predicted &= domain; truth &= domain
    tp=(predicted&truth).bit_count(); fp=(predicted&~truth).bit_count()
    fn=(truth&~predicted).bit_count(); tn=domain.bit_count()-tp-fp-fn
    return dict(tp=tp,fp=fp,tn=tn,fn=fn,universe=domain.bit_count(),
        precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn) if tp+fn else None,
        fpr=fp/(fp+tn) if fp+tn else None,jaccard=tp/(tp+fp+fn) if tp+fp+fn else None)


def weighted_sample(indices, graph, evaluator, rng, count, side=None, exponent=1.2):
    """Exponential-race PPS sampling without replacement, Zipf ranks shuffled by seed."""
    if count==0:return []
    if side is None:return rng.sample(indices,count)
    endpoints=sorted(graph.users if side=='subject' else graph.resources);rng.shuffle(endpoints)
    weights={identity:(rank+1)**(-exponent) for rank,identity in enumerate(endpoints)}
    column=0 if side=='subject' else 1
    # Positive keys: -log(U)/w. Smallest keys win.
    ranked=[(-math.log(max(rng.random(),1e-300))/weights[evaluator.permission(i)[column]],i) for i in indices]
    import heapq
    return [i for _,i in heapq.nsmallest(count,ranked)]


def make_scenario(graph, universe, truth, scenario, seed, protocol):
    """Evaluator-only construction. Labels never leave in the public query pool."""
    rng=random.Random(seed); evaluator=Evaluator(graph)
    requests=list(universe)
    if len(set(requests))!=len(requests):raise ValueError('duplicate train request')
    held_subjects=[];held_resources=[]
    side=scenario.get('held_endpoint')
    if side:
        groups=defaultdict(list); entities=graph.users if side=='subject' else graph.resources
        for identity,node in sorted(entities.items()):groups[node['__type__']].append(identity)
        held=[]
        for _,identities in sorted(groups.items()):
            held.extend(rng.sample(identities,round(protocol['held_fraction']*len(identities))))
        if side=='subject':held_subjects=sorted(held)
        else:held_resources=sorted(held)
    hs=set(held_subjects);hr=set(held_resources)
    excluded=[r for r in requests if r[0] in hs or r[1] in hr]
    excluded_set=set(excluded)
    allowed=[r for r in requests if r not in excluded_set] if excluded else requests
    # Stratification uses only the evaluator's train truth. Both labels receive
    # the same target fraction; integer rounding and actual fractions are reported.
    classes=defaultdict(list)
    for request in allowed:classes[truth[request]].append(request)
    pool=[]
    for label,items in sorted(classes.items()):pool.extend(rng.sample(items,round(protocol['pool_fraction']*len(items))))
    pool=set(pool);remaining=[r for r in allowed if r not in pool]
    indices=[evaluator.index(r) for r in remaining]
    requested=min(round(scenario['coverage']*len(requests)),len(remaining))
    chosen=weighted_sample(indices,graph,evaluator,rng,requested,scenario.get('activity_endpoint'),protocol['zipf_exponent'])
    sampled=[evaluator.permission(i) for i in chosen];hidden=[]
    if scenario.get('hide_permit_fraction'):
        positives=[r for r in sampled if truth[r]=='PERMIT']
        hidden=rng.sample(positives,round(scenario['hide_permit_fraction']*len(positives)))
        removed=set(hidden);sampled=[r for r in sampled if r not in removed]
    observations=[Observation(r,Label(truth[r]),Label(truth[r]),0,'0','isolated_train_reference') for r in sampled]
    pool_counts=Counter(truth[r] for r in pool);log_counts=Counter(truth[r] for r in sampled)
    assert not set(sampled)&pool and not set(hidden)&pool
    assert not (set(sampled)|pool)&set(excluded)
    audit=dict(seed=seed,scenario=scenario,universe=len(requests),eligible=len(allowed),excluded=len(excluded),
        pool=len(pool),pool_labels=dict(pool_counts),initial_labels=dict(log_counts),
        requested_log=len(chosen),actual_coverage=len(sampled)/len(requests) if requests else None,
        observed_permit_fraction=log_counts['PERMIT']/len(sampled) if sampled else None,
        pool_class_fractions={label:pool_counts[label]/len(items) for label,items in classes.items()},
        hidden_permits=len(hidden),held_subjects=held_subjects,held_resources=held_resources,
        forbidden_intersections=0,unlogged_labels_created=0,train_domain='union of original within-population universes')
    return observations,sorted(pool),hidden,audit


def evaluation_logs(graph, seed, fraction, exponent):
    e=Evaluator(graph);count=round(fraction*e.n);indices=list(range(e.n))
    result={}
    for name,side in [('random',None),('activity','subject')]:
        chosen=weighted_sample(indices,graph,e,random.Random(seed),count,side,exponent)
        result[name]=e.permission_bits(e.permission(i) for i in chosen)
    return result


class PopulationStore:
    """Role gate applied before any graph/reference file is opened."""
    def __init__(self,folder, *, confirmation=False):
        self.folder=Path(folder);self.manifest=json.loads((self.folder/'population_manifest.lock.json').read_text())
        self.confirmation=confirmation;self.reads=[]
        if confirmation and not (self.folder/'confirmation_open.json').exists():raise PermissionError('test remains sealed')

    def load(self,entry):
        if entry not in self.manifest['populations']:raise ValueError('population is not in locked manifest')
        if entry['role']=='test' and not self.confirmation:raise PermissionError('test remains sealed')
        path=self.folder/('sealed_test' if entry['role']=='test' else 'populations')/entry['id']
        for name in ['graph.json','reference.json']:
            if file_hash(path/name)!=entry['artifacts'][name]:raise ValueError('population artifact changed')
            self.reads.append(str(path/name))
        graph=load_catalogue(path/'graph.json')
        rules=tuple(rule_from_json(r) for r in json.loads((path/'reference.json').read_text())['rules'])
        return graph,rules


def select(rows, populations, protocol):
    """Every seed must clear each population gate; no pooling and no seed selection."""
    expected_seeds=set(protocol['seeds']);groups=defaultdict(list)
    for row in rows:
        if row['role']!='validation':raise ValueError('selection accepts validation only')
        if row['scope']!='universe':continue
        groups[(row['family'],row['scenario'],row['method'],row['configuration'])].append(row)
    choices=[];cells=[]
    for key,group in sorted(groups.items()):
        expected={e['id'] for e in populations if e['family']==key[0] and e['role']=='validation'}
        pairs=[(r['population'],r['seed']) for r in group]
        complete=len(pairs)==len(set(pairs)) and set(pairs)=={(p,s) for p in expected for s in expected_seeds}
        # Complexity is measured on train once per seed, even though repeated
        # scores on populations have the same value.
        byseed={}
        for r in group:
            value=(r['train_wsc'],r['fit_seconds'])
            if r['seed'] in byseed and byseed[r['seed']]!=value:raise ValueError('inconsistent train complexity')
            byseed[r['seed']]=value
        cell=dict(family=key[0],scenario=key[1],method=key[2],configuration=key[3],complete=complete,
            train_wsc=stats([v[0] for v in byseed.values()]),fit_seconds=stats([v[1] for v in byseed.values()]),
            populations={p:{metric:stats([r[metric] for r in group if r['population']==p])
                for metric in ['precision','recall','fpr','jaccard','tp','fp','tn','fn','wsc']} for p in sorted(expected)},
            eligible={str(threshold):complete and all(r['precision'] is not None and r['recall'] is not None
                and r['precision']>=threshold and r['recall']>=protocol['recall_min'] for r in group)
                for threshold in protocol['precision_thresholds']})
        cells.append(cell)
    for key in sorted({(c['family'],c['scenario'],c['method']) for c in cells}):
        for threshold in protocol['precision_thresholds']:
            candidates=[c for c in cells if (c['family'],c['scenario'],c['method'])==key and c['eligible'][str(threshold)]]
            chosen=min(candidates,key=lambda c:(c['train_wsc']['mean'],c['fit_seconds']['mean'],
                protocol['configuration_order'].index(c['configuration']))) if candidates else None
            choices.append(dict(family=key[0],scenario=key[1],method=key[2],precision_min=threshold,
                recall_min=protocol['recall_min'],configuration=chosen['configuration'] if chosen else None,
                status='đạt ngưỡng' if chosen else 'không đạt ngưỡng',seeds=protocol['seeds'],
                train_wsc_mean=chosen['train_wsc']['mean'] if chosen else None))
    return dict(version=VERSION,choices=choices,cells=cells,
        gate='each of five seeds on every validation population; universe only',
        no_seed_selection=True,no_threshold_relaxation=True)
