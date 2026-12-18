"""Read-only mechanism analyses; hidden targets are never fed to the miner."""
from dataclasses import replace
import csv
import hashlib
from itertools import product
import json
import math
from pathlib import Path
import argparse
from collections import defaultdict

from run_recovery_study import ROOT,DATASETS,write_csv,write_json
from audit_recovery_study import decode
from src.abac_parser import parse_abac_file
from src.incremental.policy import PolicyRule,SemanticCache
from src.incremental.compaction import compact_extended,compact_semantically_subsumed,simplify_candidate


def read_csv(p):
    with p.open() as f:return list(csv.DictReader(f))


def subset_probability(size,covered,sample):
    if sample>size:return None
    if sample>covered:return 0.0
    return math.prod((covered-i)/(size-i) for i in range(sample))


def transform(policy,users,objects,variant):
    cache=SemanticCache();before=cache.policy(policy,users,objects)
    protected=[r for r in policy if r.source!='accepted'];rules=list(policy)
    stats=dict(merged=0,removed_conjuncts=0,removed_subsumed=0)
    if variant=='combined':
        stats=compact_extended(rules,users,objects,semantic_cache=cache)
    if variant=='merge':
        new=[];groups={}
        for rule in rules:
            key=(rule.subject_conditions,rule.object_conditions,tuple((c.u_attr,c.op,c.r_attr) for c in rule.constraints))
            if rule.source=='accepted' and key in groups:
                i=groups[key];new[i]=replace(new[i],actions=new[i].actions|rule.actions);stats['merged']+=1
            else:
                if rule.source=='accepted':groups[key]=len(new)
                new.append(rule)
        rules=new
    if variant=='simplify':
        for i,rule in enumerate(rules):
            if rule.source!='accepted':continue
            original=cache.rule(rule,users,objects)
            for side in ('subject_conditions','object_conditions'):
                j=0
                while j<len(getattr(rule,side)):
                    conditions=getattr(rule,side);candidate=replace(rule,**{side:conditions[:j]+conditions[j+1:]})
                    if not (candidate.subject_conditions or candidate.object_conditions or candidate.constraints):j+=1;continue
                    if cache.rule(candidate,users,objects)==original:
                        rule=candidate;stats['removed_conjuncts']+=1
                    else:j+=1
            rules[i]=rule
    if variant=='union':
        result=compact_semantically_subsumed(rules,users,objects,semantic_cache=cache,union_subsumption=True)
        stats['removed_subsumed']=result.removed_count
    assert cache.policy(rules,users,objects)==before
    assert all(r in rules for r in protected)
    result=dict(wsc_before=sum(r.complexity for r in policy),wsc_after=sum(r.complexity for r in rules),
                rules_before=len(policy),rules_after=len(rules),semantics_equal=True,P0_protected=True)
    result.update(stats)
    if 'merged' in result:result['merged_rules']=result.pop('merged')
    return result


def analyze(output):
    target=output/'mechanism_analysis';target.mkdir(exist_ok=True)
    grammar=[];catalogs={}
    for ds in DATASETS:
        users,objects,raw=parse_abac_file(ROOT/'datasets/abac-datasets'/f'{ds}.abac')
        rules=[PolicyRule.from_abac_rule(r) for r in raw];catalogs[ds]=(users,objects,rules)
        cache=SemanticCache()
        for rule in rules:
            if rule.constraints or not rule.subject_conditions or not rule.object_conditions:continue
            permitted=not any(n.lower() in {'uid','rid','id'} for n,v in [*rule.subject_conditions,*rule.object_conditions])
            full=cache.rule(rule,users,objects);union=set();variants=0
            if permitted:
                conditions=[*rule.subject_conditions,*rule.object_conditions];split=len(rule.subject_conditions)
                for values in product(*(sorted(v) for n,v in conditions)):
                    subj=tuple((n,frozenset({v})) for (n,_),v in zip(conditions[:split],values[:split]))
                    obj=tuple((n,frozenset({v})) for (n,_),v in zip(conditions[split:],values[split:]))
                    for action in sorted(rule.actions):
                        union.update(cache.rule(replace(rule,subject_conditions=subj,object_conditions=obj,actions=frozenset({action})),users,objects));variants+=1
                assert union==full
            grammar.append(dict(dataset=ds,rule_id=rule.rule_id,conjuncts=len(rule.subject_conditions)+len(rule.object_conditions),
                full_rule_permissions=len(full),actions=len(rule.actions),representable_as_static_DNF=permitted,
                DNF_variants=variants,meaning='grammar witness only, not a learned policy or recovered target'))
    write_csv(target/'grammar_witnesses.csv',grammar)
    dev_source='55ad00056fd7ac9fa624a8f064a9d69a88211b4fce12b5330305e6003094bd56'
    rows=[json.loads(p.read_text()) for p in (output/'runs/dev'/dev_source[:12]).glob('*/summary.json')]
    review=[];sensitivity=[];compaction=[];gains=[]
    for r in rows:
        folder=output/r['folder'];targets=read_csv(folder/'targets.csv')
        complete=False;before_r=before_a=after_r=after_a=0
        for b in read_csv(folder/'batch_metrics.csv'):
            if complete:after_r+=int(b['reviewed']);after_a+=int(b['approved'])
            else:before_r+=int(b['reviewed']);before_a+=int(b['approved'])
            if targets and int(b['active_heldout_count'])==len(targets) and int(b['recovered_heldout_count'])==len(targets):complete=True
        key={k:r[k] for k in ('dataset','strategy','seed','method')}
        review.append(dict(**key,before_full_reviews=before_r,before_full_approved=before_a,
                           after_full_reviews=after_r,after_full_approved=after_a))
        for t in targets:
            size=int(t['delta_size']);covered=size-int(t['residual_permissions'])
            for sample in sorted({20,48,100,size}):
                sensitivity.append(dict(**key,target_id=t['target_id'],target_size=size,covered_permissions=covered,
                    diagnostic_subset_size=sample,random_subset_full_probability=subset_probability(size,covered,sample),
                    scope='evaluation-sensitivity diagnostic; random permission subsets are not new policy rules'))
        if r['method'] not in ('selected','simplified_generalize'):continue
        policy=[decode(x) for x in json.loads((folder/'final_policy.json').read_text())]
        users,objects,_=catalogs[r['dataset']]
        cache=SemanticCache();initial=cache.policy([x for x in policy if x.source=='existing'],users,objects)
        learned=cache.policy(policy,users,objects);novel=len(learned-initial)
        gains.append(dict(**key,novel_permissions=novel,total_reviewed=r['total_reviewed'],total_approved=r['total_approved'],
            rights_per_review=novel/r['total_reviewed'] if r['total_reviewed'] else None,
            rights_per_approval=novel/r['total_approved'] if r['total_approved'] else None,
            retained_learned_rules=sum(x.source=='accepted' for x in policy)))
        for variant in ('merge','simplify','union','combined'):
            compaction.append(dict(**key,variant=variant,**transform(policy,users,objects,variant)))
    write_csv(target/'review_before_after_full.csv',review)
    write_csv(target/'metric_size_sensitivity.csv',sensitivity)
    write_csv(target/'compaction_isolation.csv',compaction)
    write_csv(target/'permission_gain_per_review.csv',gains)
    risk=[]
    diag_source='12a260be6152aa05e5285799b1833e1ef54e231ae0d6f68430048f582461c73d'
    for p in (output/'runs/diagnostics'/diag_source[:12]).glob('*/summary.json'):
        r=json.loads(p.read_text());buckets=defaultdict(list)
        for c in read_csv(output/r['folder']/'candidate_metrics.csv'):
            buckets[c['oracle_valid']=='True'].append(float(c['initial_observed_expansion_ratio']))
        for valid,values in buckets.items():
            risk.append(dict(dataset=r['dataset'],strategy=r['strategy'],seed=r['seed'],method=r['method'],
                initially_oracle_valid=valid,candidate_batch_observations=len(values),
                mean_observed_expansion_ratio=sum(values)/len(values),initial_ratio_above_095=sum(v>.95 for v in values),
                scope='initial candidate labels; not post-review risk and not independent observations'))
    write_csv(target/'observed_risk_vs_validity.csv',risk)
    counterfactual=[];cohorts=defaultdict(dict)
    frozen_path=output/'frozen_protocol.json'
    frozen_source=json.loads(frozen_path.read_text())['source_sha256'] if frozen_path.exists() else None
    for p in (output/'runs/interventions').glob('*/*/summary.json'):
        r=json.loads(p.read_text())
        if frozen_source and r['source_sha256']!=frozen_source:continue
        cohorts[r['source_sha256'],r['dataset'],r['strategy'],r['seed']][r['method']]=r
    for (source,ds,strategy,seed),methods in cohorts.items():
        for name,r in methods.items():
            comparator='generalize' if name in {'reversed_sources','reversed_predicates'} else 'selected'
            if name not in {'reversed_sources','reversed_predicates','no_triage','onesided','all_review','no_risk','compact'} or comparator not in methods:continue
            base=methods[comparator];assert base['request_sha256']==r['request_sha256']
            counterfactual.append(dict(source_sha256=source,dataset=ds,strategy=strategy,seed=seed,method=name,comparator=comparator,
                delta_full_recovery=r['heldout_recovery_rate']-base['heldout_recovery_rate'] if r['heldout_recovery_rate'] is not None else None,
                delta_partial_recovery=r['target_coverage_macro']-base['target_coverage_macro'] if r['target_coverage_macro'] is not None else None,
                delta_wsc=r['final_policy_wsc']-base['final_policy_wsc'],
                delta_reviews=r['total_reviewed']-base['total_reviewed']))
    write_csv(target/'paired_counterfactuals.csv',counterfactual)
    # A controlled counterexample separates permission equivalence from useful
    # generalization structure. It is not claimed to be an actual dataset run.
    users={'a':{'dept':'A','office':'X'},'b':{'dept':'A','office':'Y'},'c':{'dept':'B','office':'Z'}}
    objects={'o':{'type':'doc'},'p':{'type':'doc'}};cache=SemanticCache()
    original=PolicyRule('seed',(('dept',frozenset({'A'})),('office',frozenset({'X'}))),
                        (('type',frozenset({'doc'})),),frozenset({'read'}))
    simple=simplify_candidate(original,users,objects,cache)
    broader=replace(original,subject_conditions=(('dept',frozenset({'A'})),))
    assert cache.rule(original,users,objects)==cache.rule(simple,users,objects)
    assert len(simple.subject_conditions)+len(simple.object_conditions)==1
    assert len(cache.rule(broader,users,objects))>len(cache.rule(original,users,objects))
    write_json(target/'representation_counterexample.json',dict(
        original_permissions=len(cache.rule(original,users,objects)),simplified_permissions=len(cache.rule(simple,users,objects)),
        original_one_drop_broader_permissions=len(cache.rule(broader,users,objects)),
        simplified_conjuncts=1,empty_rule_generation_forbidden=True,
        meaning='controlled example: semantic simplification can remove a useful generalization bridge; does not prove this is the cause of every eDocument regression'))
    write_json(target/'manifest.json',dict(script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        dev_source_sha256=dev_source,diagnostic_source_sha256=diag_source,grammar_rules=len(grammar),
        catalog_sha256={ds:hashlib.sha256((ROOT/'datasets/abac-datasets'/f'{ds}.abac').read_bytes()).hexdigest() for ds in DATASETS},
        transform_implementation_sha256=hashlib.sha256((ROOT/'src/incremental/compaction.py').read_bytes()).hexdigest(),
        dev_runs=len(rows),compaction_comparisons=len(compaction),all_transform_semantics_equal=True,
        paired_counterfactuals=len(counterfactual),
        meaning='post-hoc mechanism analyses; no hidden target or validity feature is supplied to the miner'))
    print(target)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    analyze(p.parse_args().output.resolve())
