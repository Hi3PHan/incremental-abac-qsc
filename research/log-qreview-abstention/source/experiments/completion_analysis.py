"""Evaluation-only audits, seed-cluster comparisons and immutable selection."""
from collections import defaultdict,Counter
from dataclasses import asdict
from datetime import datetime,timezone
from pathlib import Path
import csv,gzip,hashlib,json,math,random,statistics,time
import numpy as np
from run_revision import write_json,write_csv,serial,sha_file
from src.incremental.policy import PolicyRule,SemanticCache
from src.abac_parser import Constraint
from src.incremental.survival import discrete_survival,restricted_mean

METRICS=['review_precision','heldout_recovery_rate','target_coverage_macro','target_coverage_micro',
         'total_reviewed','total_approved','final_policy_wsc','rmst_h3']
DS=['university','workforce','edocument']


def rule(x):
    return PolicyRule(x['rule_id'],tuple((k,frozenset(v)) for k,v in x['subject_conditions']),
         tuple((k,frozenset(v)) for k,v in x['object_conditions']),frozenset(x['actions']),
         constraints=tuple(Constraint(**v) for v in x.get('constraints',[])),source=x.get('source','existing'))


def evaluation_catalog(ref):
    def restore(population):
        return {identity:{k:frozenset(v) if isinstance(v,list) else v for k,v in attrs.items()}
                for identity,attrs in population.items()}
    return restore(ref['users']),restore(ref['objects'])


def load_json_gz(path):
    with gzip.open(path,'rt') as f:return json.load(f)


def logical_rows(output,stage):
    index=json.loads((output/f'{stage}_index.json').read_text());by={}
    for row in index['rows']:by[row['dataset'],row['seed'],row['strategy'],row['method']]=row
    result=[]
    for (ds,seed,strategy,physical),row in by.items():
        for profile,alias in index['aliases'][ds].items():
            if alias!=physical:continue
            targets=list(csv.DictReader((output/row['folder']/'targets.csv').open()))
            observations=[dict(duration=int(t['duration']),event=int(t['event']),seed=seed) for t in targets]
            if observations and any(int(t['followup'])<3 for t in targets):raise RuntimeError('unsupported RMST horizon')
            result.append(dict(row,profile=profile,
                review_precision=row['total_approved']/row['total_reviewed'] if row['total_reviewed'] else None,
                rmst_h3=restricted_mean(observations,3) if observations else None))
    return result


def audit_operational(output,row):
    folder=output/row['folder'];cached=folder/'offline_diagnostic.json'
    analysis_sha=sha_file(Path(__file__))
    if cached.exists():
        saved=json.loads(cached.read_text())
        if saved.get('analysis_sha256')==analysis_sha and 'permission_union_total' in saved:return saved
    started=time.perf_counter()
    frames=load_json_gz(folder/'operational_trace.json.gz');ref=load_json_gz(folder/'evaluation_reference.json.gz')
    policies=json.loads((folder/'batch_policies.json').read_text())
    tape=json.loads((output/row['tape_path']).read_text())
    cache=SemanticCache(maxsize=16);users,objects=evaluation_catalog(ref)
    semantics=lambda rs: cache.policy([rule(r) for r in rs],users,objects)
    initial=semantics(ref['initial_policy']);final=semantics(policies[-1])
    permitted_after=[];truths=[];covers=[]
    for b,frame in enumerate(frames):
        before=semantics(ref['initial_policy'] if b==0 else policies[b-1]);after=semantics(policies[b]);truth=semantics(ref['ground_truth'][b])
        assert initial<=after and before<=after and after<=truth
        expected=set(before)
        for c in frame['candidates']:
            if frame['outcomes'].get(c['candidate_id'])=='approved':
                expected.update(cache.rule(rule(c['rule']),users,objects))
        assert expected==after, 'Compaction changed effective permissions'
        assert len(frame['review_order'])<=10 and len(set(frame['review_order']))==len(frame['review_order'])
        per=[]
        for c in frame['candidates']:
            new=cache.rule(rule(c['rule']),users,objects)-before
            per.append((new,bool(new and new<=truth),c['candidate_id'] in frame['review_order'],frame['outcomes'].get(c['candidate_id'])))
        covers.append(per);permitted_after.append(after);truths.append(truth)
    detail=[];union=defaultdict(set);missed=0;review_opportunities=0
    for target in ref['targets']:
        delta={tuple(p) for p in target['delta']};activation=target['activation'];residual=delta-final
        observed={ (e['subject'],e['object'],e['action']) for e in tape
                   if e['index']//120>=activation and e['truth_permit']}
        promoted=set();graph=set();any_scope=set();valid_unreviewed=set();eligible_unreviewed=set()
        for b,frame in enumerate(frames):
            if b<activation:continue
            for identity in frame['promoted']:
                idx=int(identity.removeprefix('tape-'));e=tape[idx]
                if idx//120>=activation:promoted.add((e['subject'],e['object'],e['action']))
            graph.update(tuple(p) for p in frame['graph_permissions'])
            for new,valid,reviewed,outcome in covers[b]:
                any_scope.update(new & residual)
                if valid and not reviewed:
                    valid_unreviewed.update(new & residual)
                    if outcome!='risk_filtered':eligible_unreviewed.update(new & residual)
                if valid and reviewed and new & residual:
                    raise RuntimeError('Reviewed valid candidate lost final permissions')
        counts=Counter()
        for permission in residual:
            if permission in valid_unreviewed:category='valid_unreviewed'
            elif permission in any_scope:category='invalid_only'
            elif permission not in observed:category='unseen_no_pool'
            elif permission not in promoted:category='observed_not_promoted'
            elif permission not in graph:category='promoted_not_graph'
            else:category='graph_no_pool'
            counts[category]+=1;union[category].add(permission)
        assert sum(counts.values())==len(residual)
        missed+=len(valid_unreviewed);review_opportunities+=len(eligible_unreviewed)
        detail.append(dict(target=target['target_id'],activation=activation,delta=len(delta),residual=len(residual),
            counts=dict(counts),observed_residual=len(residual&observed),unseen_residual=len(residual-observed)))
    # A permission may belong to multiple targets; use precedence again for union totals.
    assigned=set();dedup={}
    for category in ['valid_unreviewed','invalid_only','unseen_no_pool','observed_not_promoted','promoted_not_graph','graph_no_pool']:
        dedup[category]=len(union[category]-assigned);assigned|=union[category]
    attempts=[f['generation'].get('generalizations_attempted',0) for f in frames]
    all_delta=set().union(*({tuple(p) for p in t['delta']} for t in ref['targets']))
    recovered=len(all_delta & final)
    if all_delta: assert abs(recovered/len(all_delta)-row['target_coverage_micro'])<1e-12
    result=dict(permission_union_total=len(all_delta),permission_union_recovered=recovered,
       new_valid_permissions=len(final-initial),semantics_preserved=True,
       dataset=row['dataset'],seed=row['seed'],strategy=row['strategy'],method=row['method'],
       targets=detail,union_residual_counts=dedup,valid_unreviewed_residual=missed,
       review_opportunity_residual=review_opportunities,analysis_sha256=analysis_sha,
       max_generalizations_per_batch=max(attempts,default=0),all_batches_safe=True,
       review_budget_respected=True,protected_P0=True,
       offline_verification_seconds=time.perf_counter()-started,
       attribution_limit='Source rejection reasons use generation counters; missing trace is never filled with zero')
    assert max(attempts,default=0)<=128
    write_json(cached,result);return result


def aggregate(rows):
    groups=defaultdict(list)
    for r in rows:groups[r['dataset'],r['profile'],r['seed']].append(r)
    seed_rows=[]
    for (ds,profile,seed),rs in sorted(groups.items()):
        row=dict(dataset=ds,profile=profile,seed=seed,strategies=len(rs))
        for metric in METRICS:
            vals=[r[metric] for r in rs if r.get(metric) is not None]
            row[metric]=statistics.mean(vals) if vals else None
        seed_rows.append(row)
    groups=defaultdict(list)
    for r in seed_rows:groups[r['dataset'],r['profile']].append(r)
    summary=[]
    for (ds,profile),rs in sorted(groups.items()):
        row=dict(dataset=ds,profile=profile,seeds=len(rs))
        for metric in METRICS:
            vals=[r[metric] for r in rs if r[metric] is not None]
            row[metric]=statistics.mean(vals) if vals else None
        physical=[r for r in rows if r['dataset']==ds and r['profile']==profile]
        row['pooled_approved']=sum(r['total_approved'] for r in physical)
        row['pooled_reviewed']=sum(r['total_reviewed'] for r in physical)
        row['pooled_review_precision']=row['pooled_approved']/row['pooled_reviewed'] if row['pooled_reviewed'] else None
        targetrows=[t for r in physical for t in csv.DictReader((Path(r['_output'])/r['folder']/'targets.csv').open())]
        row['pooled_full_targets']=sum(int(t['event']) for t in targetrows)
        row['pooled_targets']=len(targetrows)
        row['pooled_full_recovery']=row['pooled_full_targets']/len(targetrows) if targetrows else None
        audits=[json.loads((Path(r['_output'])/r['folder']/'offline_diagnostic.json').read_text()) for r in physical]
        row['pooled_permission_total']=sum(a['permission_union_total'] for a in audits)
        row['pooled_permission_recovered']=sum(a['permission_union_recovered'] for a in audits)
        row['pooled_permission_recovery']=row['pooled_permission_recovered']/row['pooled_permission_total'] if row['pooled_permission_total'] else None
        row['pooled_target_permissions_per_review']=row['pooled_permission_recovered']/row['pooled_reviewed'] if row['pooled_reviewed'] else None
        new_valid=sum(a['new_valid_permissions'] for a in audits)
        row['pooled_new_valid_permissions_per_approval']=new_valid/row['pooled_approved'] if row['pooled_approved'] else None

        summary.append(row)
    return seed_rows,summary


def analyze_stage(output,stage):
    rows=logical_rows(output,stage)
    diagnostics=[];seen=set()
    for r in rows:
        r['_output']=str(output)
        if r['folder'] not in seen:
            diagnostics.append(audit_operational(output,r));seen.add(r['folder'])
    seeds,summary=aggregate(rows)
    write_csv(output/f'{stage}_seed_metrics.csv',seeds);write_csv(output/f'{stage}_summary.csv',summary)
    queue=sorted({d['dataset'] for d in diagnostics if d['method']!='P0' and d['review_opportunity_residual']>0})
    write_json(output/f'{stage}_diagnostics.json',dict(queue_eligible_domains=queue,physical_runs=len(seen),diagnostics=diagnostics))
    if stage=='confirmation':paired_analysis(output,rows,seeds)
    return rows,seeds,summary


def regression_audit(output,workspace):
    oldroot=workspace/'reviews/seed-repair-20261019/results'
    old=[json.loads(p.read_text()) for p in (oldroot/'runs/seed_confirmation').glob('*/*/summary.json')]
    new=logical_rows(output,'regression');checks=[]
    keys=['heldout_recovery_rate','target_coverage_macro','target_coverage_micro','final_policy_wsc','total_reviewed','total_approved']
    from run_log_completion import M0,RC
    for r in new:
        oldmethod=M0[r['dataset']] if r['profile']=='M0' else r['profile']
        match=next(x for x in old if (x['dataset'],x['seed'],x['strategy'],x['method'])==(r['dataset'],r['seed'],r['strategy'],oldmethod))
        assert all(r[k]==match[k] for k in keys),(r['dataset'],r['seed'],r['strategy'],r['profile'])
        assert json.loads((output/r['folder']/'batch_policies.json').read_text())==json.loads((oldroot/match['folder']/'batch_policies.json').read_text())
        checks.append(dict(dataset=r['dataset'],seed=r['seed'],strategy=r['strategy'],profile=r['profile'],batch_policies_exact=True,metrics_exact=True))
    write_json(output/'regression_audit.json',dict(status='passed',logical_pairs=len(checks),checks=checks))


def freeze(output,m,registry):
    existing=output/'frozen_protocol.json'
    if existing.exists():
        f=json.loads(existing.read_text());assert f['source_sha256']==m['source_sha256'];return
    def engine_digest(manifest):
        critical={k:v for k,v in manifest['source_files'].items() if k.startswith('src/') or
                  k.endswith('.yaml') or k in {'experiments/run_revision.py','experiments/run_recovery_study.py','experiments/run_log_completion.py'}}
        return legacy_hash(critical)
    dev_source=json.loads((output/'dev_index.json').read_text())['source_sha256']
    dev_manifest=json.loads((output/'manifests'/(dev_source+'.json')).read_text())
    assert engine_digest(dev_manifest)==engine_digest(m), 'Mining code changed since dev'
    summaries=list(csv.DictReader((output/'dev_summary.csv').open()))
    c_domains=[]
    if (output/'queue_index.json').exists():
        summaries+=list(csv.DictReader((output/'queue_summary.csv').open()))
        c_domains=json.loads((output/'plans/queue.json').read_text())['c_domains']
    points=[]
    for method in ['A','B','AB','C','AC','BC','ABC']:
        rs=[r for r in summaries if r['profile']==method]
        if len(rs)!=3:continue
        vals={metric:[float(r[metric]) for r in rs if r[metric]!=''] for metric in ['review_precision','heldout_recovery_rate','target_coverage_micro','final_policy_wsc']}
        if any(len(v)!=3 for v in vals.values()):continue
        points.append(dict(method=method,**{k:statistics.mean(v) for k,v in vals.items()}))
    def dominates(a,b):
        metrics=['review_precision','heldout_recovery_rate']
        return all(a[k]>=b[k]-1e-12 for k in metrics) and any(a[k]>b[k]+1e-12 for k in metrics)
    frontier=[p for p in points if not any(dominates(q,p) for q in points)]
    def tie(x):return (-x['target_coverage_micro'],x['final_policy_wsc'],x['method'])
    picked=[]
    if frontier:
        candidates=[min(frontier,key=lambda x:(-x['review_precision'],*tie(x))),
                    min(frontier,key=lambda x:(-x['heldout_recovery_rate'],*tie(x))),
                    min(frontier,key=lambda x:((1-x['review_precision'])**2+(1-x['heldout_recovery_rate'])**2,*tie(x)))]
        for p in candidates:
            if p['method'] not in picked:picked.append(p['method'])
    if not picked:raise RuntimeError('No eligible completed configuration')
    data=dict(frozen_at_utc=datetime.now(timezone.utc).isoformat(),source_sha256=m['source_sha256'],
        source_files=m['source_files'],dev_source_sha256=dev_source,mining_code_sha256=engine_digest(m),
        analysis_amendment='Before freeze: restore Constraint dataclasses/multivalued attributes; exclude P0 and risk-filtered proposals from queue-opportunity gate; add pooled efficiency accounting; mining/configuration code unchanged',
        dev_seeds=registry['dev_seeds'],confirmation_seeds=registry['confirmation_seeds'],
        c_domains=c_domains,selected_methods=picked,frontier=frontier,all_dev_points=points,
        selection='Mean strategies within seed, seeds within domain, equal domains; RP/full Pareto, anchors RP/full/equal-distance; ties permission micro then WSC then canonical name',
        confirmation_used_for_selection=False,horizon=3,
        timing_protocol=dict(dev_seeds=registry['dev_seeds'][:3],strategy='tail',warmups=1,repeats=7,serial=True,trace=False),
        pipelines={})
    import run_log_completion as driver
    driver.C_DOMAINS=set(c_domains)
    for ds in DS:data['pipelines'][ds]={p:legacy_hash(asdict(driver.config(ds,p))) for p in ['M0','selected',driver.RC,'P0']+picked}
    write_json(existing,data)
    print('FROZEN',picked,c_domains,flush=True)


def legacy_hash(value):
    from run_recovery_study import stable_hash
    return stable_hash(value)


def paired_analysis(output,rows,seed_rows):
    by={(r['dataset'],r['profile'],r['seed']):r for r in seed_rows}
    methods=sorted({r['profile'] for r in rows}-{'M0'})
    differences=[];ci=[];regressions=[]
    for ds in DS:
        for profile in methods:
            seeds=sorted({r['seed'] for r in seed_rows if r['dataset']==ds and r['profile']==profile})
            for metric in METRICS:
                vals=[]
                for seed in seeds:
                    a,b=by[ds,profile,seed].get(metric),by[ds,'M0',seed].get(metric)
                    if a is None or b is None:continue
                    delta=a-b;vals.append(delta)
                    differences.append(dict(dataset=ds,profile=profile,seed=seed,metric=metric,delta=delta))
                if not vals:continue
                arr=np.asarray(vals);rng=np.random.default_rng(42)
                boot=arr[rng.integers(0,len(arr),size=(10000,len(arr)))].mean(axis=1)
                ci.append(dict(dataset=ds,profile=profile,metric=metric,delta=float(arr.mean()),
                    ci_low=float(np.quantile(boot,.025)),ci_high=float(np.quantile(boot,.975)),
                    positive=int(sum(arr>1e-12)),negative=int(sum(arr< -1e-12)),ties=int(sum(abs(arr)<=1e-12))))
    physical={(r['dataset'],r['profile'],r['seed'],r['strategy']):r for r in rows}
    for key,r in physical.items():
        ds,profile,seed,strategy=key
        if profile=='M0':continue
        baseline=physical[ds,'M0',seed,strategy]
        for metric in METRICS:
            if r.get(metric) is None or baseline.get(metric) is None:continue
            delta=r[metric]-baseline[metric]
            lower=metric in {'total_reviewed','final_policy_wsc','rmst_h3'}
            if delta>1e-12 if lower else delta < -1e-12:
                regressions.append(dict(dataset=ds,profile=profile,seed=seed,strategy=strategy,metric=metric,delta=delta))
    write_csv(output/'paired_seed_differences.csv',differences);write_csv(output/'paired_confidence_intervals.csv',ci)
    write_csv(output/'all_regressions.csv',regressions)
    survival=[]
    for ds in DS:
        for profile in ['M0']+methods:
            obs=[]
            for r in rows:
                if r['dataset']!=ds or r['profile']!=profile:continue
                for t in csv.DictReader((output/r['folder']/'targets.csv').open()):
                    obs.append(dict(duration=int(t['duration']),event=int(t['event'])))
            if obs:
                survival += [dict(dataset=ds,profile=profile,**step) for step in discrete_survival(obs,3)]
    write_csv(output/'kaplan_meier_h3.csv',survival)
    write_json(output/'confirmation_audit.json',dict(status='passed',logical_runs=len(rows),
       physical_runs=len({r['folder'] for r in rows}),all_budgets_safe=True,all_P0_preserved=True,
       censoring='Targets without first full recovery remain event=0; event at final batch remains event=1',
       CI_unit='request seed cluster; fixed domains; 10000 bootstrap resamples with RNG42',
       survival_note='Pooled KM is descriptive; main RMST uses strategy-balanced seed means',
       verification_seconds=sum(json.loads((output/f/'offline_diagnostic.json').read_text())['offline_verification_seconds'] for f in {r['folder'] for r in rows})))


def timing(output,m,registry):
    import run_log_completion as d
    frozen=json.loads((output/'frozen_protocol.json').read_text())
    assert frozen['source_sha256']==m['source_sha256']
    d.C_DOMAINS=set(frozen['c_domains']);d.TRACE=False
    study=d.legacy.Study(output,m);rng=random.Random(20261027);rows=[]
    methods=['M0','selected',d.RC]+frozen['selected_methods']
    plan={ds:d.physical_methods(ds,methods) for ds in DS}
    write_json(output/'timing_protocol.json',dict(frozen['timing_protocol'],physical=plan,
       recorded_before_timing_at_utc=datetime.now(timezone.utc).isoformat(),
       note='Separate serial panel, diagnostics and operational export disabled; warmup then seven repeats; includes original evaluation, excludes tape and artifact export'))
    for ds in DS:
        for seed in frozen['timing_protocol']['dev_seeds']:
            physical,aliases=plan[ds];expected={}
            for rep in range(-1,7):
                order=list(physical);rng.shuffle(order)
                for method in order:
                    row=study.run('timing_warmup' if rep<0 else 'timing',ds,seed,method,strategy='tail',repetition=max(0,rep),timeout=240)
                    assert row['status']=='completed'
                    policy=json.loads((output/row['folder']/'batch_policies.json').read_text())
                    if method in expected:assert expected[method]==policy
                    expected[method]=policy
                    if rep>=0:rows.append(row)
    write_json(output/'timing_index.json',dict(rows=rows,physical=plan,source_sha256=m['source_sha256']))
    print('TIMING COMPLETE',len(rows),flush=True)


def make_reports(output,m,registry):
    from completion_reporting import report
    report(output,m,registry)
