"""Compile the approved full corpus and OFAT programme, without choosing on truth.

Previewing this schedule is not a frozen manifest or evidence of execution.
Every provided population is retained; confirmation labels distinguish source
population zero/development from the remaining supplied populations.
"""
from __future__ import annotations
from collections import Counter

STAGES=('full_quality','full_logs','full_dynamic','static_robustness','dynamic_robustness')
ORAL_GROUPS={'rebac_oral_full','rebac_iyer_comparison'}


def dataset_language(entry):
    return entry.get('language','ORAL2' if entry['group'] in ORAL_GROUPS else 'ABAC')


def local_specs(entry,stage,plan):
    language=dataset_language(entry);dynamic=plan['dynamic_pilot']
    seeds=plan['seeds']['sampling'];backends=dynamic['backends']
    scenarios=dynamic['abac_scenarios'] if language=='ABAC' else dynamic['oral_scenarios']
    common=dict(dataset=entry['id'],language=language,path_length=3,constraint_limit=6,
                constraint_extra_distance=0,negative_fraction=0.,label_noise=0.,sensitivity=False)
    def spec(method,backend,track,seed,**extra):
        return dict(common,method=method,backend=backend,track=track,seed=seed,**extra)
    if stage=='full_quality':
        for backend in backends:yield spec(backend,backend,'full_acl',seeds[0])
        if language=='ABAC':
            yield spec('legacy2_quality','bottomup','full_acl',seeds[0],ablation='legacy_2_plus_2')
            yield spec('author_xu','author_xu','full_acl',seeds[0])
        else:
            for method in ['author_dtrm','author_greedy','author_fssea']:
                repeats=seeds[:3] if method in {'author_dtrm','author_fssea'} else seeds[:1]
                for seed in repeats:yield spec(method,method,'full_acl',seed)
            if entry['group']=='rebac_iyer_comparison':
                yield dict(spec('iyer','iyer','full_acl',seeds[0]),language='PATH',path_length=4)
    elif stage=='full_logs':
        methods=[(b,b) for b in backends]
        if language=='ABAC':methods += [('legacy2_quality','bottomup'),('author_xu_logs','author_xu_logs')]
        elif entry['group']=='rebac_iyer_comparison':methods += [('iyer','iyer')]
        for method,backend in methods:
            for seed in seeds:
                for fraction in plan['full_corpus']['log_completeness']:
                    row=spec(method,backend,'incomplete_logs',seed,completeness=fraction)
                    if method=='legacy2_quality':row['ablation']='legacy_2_plus_2'
                    if backend=='iyer':row.update(language='PATH',path_length=4)
                    yield row
    elif stage in {'full_dynamic','dynamic_robustness'}:
        for backend in backends:
            for track,arms in [('dynamic_supervised',dynamic['supervised_arms']),
                               ('dynamic_review',dynamic['review_arms'])]:
                if stage=='dynamic_robustness' and track!='dynamic_review':continue
                arms=list(arms)
                if stage=='dynamic_robustness':
                    # Prespecified contrasts: coverage, EWM-only and complete
                    # feedback/reuse/compaction. Full dynamic keeps every arm.
                    arms=[a for a in arms if a in {'incremental','incremental_ewm','incremental_compact'}]
                if language=='ABAC' and backend=='bottomup' and stage=='full_dynamic':arms += ['legacy2']
                for scenario in scenarios:
                    changes=[{}]
                    if stage=='dynamic_robustness':
                        changes=[dict(top_k=k) for k in [5,20]]+[dict(ttl=t) for t in [1,4]]
                        if scenario in {'edge_add','edge_remove','mixed'}:
                            changes += [dict(edge_fraction=f) for f in [.01,.10]]
                    for arm in arms:
                        for seed in seeds:
                            for change in changes:
                                row=spec(arm,backend,track,seed,scenario=scenario,
                                    update_strategy='recompute' if arm=='recompute' else 'incremental',
                                    review_arm=arm if track=='dynamic_review' else None,
                                    requests=dynamic['requests_per_batch'],top_k=dynamic['top_k'],
                                    ttl=dynamic['ttl_batches'],edge_fraction=dynamic['edge_fraction'])
                                row.update(change,sensitivity=stage=='dynamic_robustness')
                                if arm=='legacy2':row['ablation']='legacy_2_plus_2'
                                yield row
    elif stage=='static_robustness':
        # Five label regimes differ from the baseline in only one factor.
        # Explicitly confirmed synthetic negatives/noise remain benchmark inputs.
        label_changes=[{},dict(negative_fraction=.01),dict(negative_fraction=.05),
                       dict(label_noise=.01),dict(label_noise=.05)]
        for backend in backends:
            for seed in seeds:
                for change in label_changes:
                    row=spec(backend,backend,'robustness',seed,completeness=.8)
                    row.update(change,sensitivity=True);yield row
            if language=='ORAL2':
                # Path sensitivity receives a full ACL so one-class sparse
                # supervision does not hide representation failures.
                for change in [dict(path_length=2),dict(path_length=4),
                               dict(constraint_limit=4),dict(constraint_limit=8)]:
                    row=spec(backend,backend,'full_acl',seeds[0])
                    row.update(change,sensitivity=True);yield row
    else:raise ValueError(f'unknown full-programme stage: {stage}')


def cohort(entry):
    population=entry.get('source_replica',entry.get('source_population'))
    return 'confirmation_supplied_population' if population is not None and population>0 else 'development_or_single_source'


def preview(corpus,plan):
    counts={stage:0 for stage in STAGES};by_group={stage:Counter() for stage in STAGES}
    for entry in corpus:
        for stage in STAGES:
            n=sum(1 for _ in local_specs(entry,stage,plan));counts[stage]+=n;by_group[stage][entry['group']]+=n
    return dict(status='schedule_preview_not_frozen',datasets=len(corpus),stage_jobs=counts,
                by_source_group={k:dict(v) for k,v in by_group.items()},total_jobs=sum(counts.values()),
                confirmation_definition='provided source populations > 0; single sources are not independent confirmations',
                ofat='one changed parameter per robustness row; no multi-factor interaction is silently added',
                iyer_scope='25 author-designated Iyer-comparison models; derived PATH grammar')
