"""Inventory historical results; do not launch miners or overwrite source results."""
import csv
import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

ROOTS = [Path('/home/hi3phan/Data/NCKH/policy-mining-ewm-ahp'),
         Path('/home/hi3phan/Data/NCKH/dtrm-integration/policy-mining-ewm-ahp')]
OUT = ROOTS[1] / 'outputs/experiment_history_20261005'
OUT.mkdir(exist_ok=True)

def read(p):
    return json.loads(p.read_text())

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def scalar(v):
    if isinstance(v, str):
        try:
            return float(v) if '.' in v or 'e' in v.lower() else int(v)
        except ValueError:
            pass
    return v

def flat(x, prefix=''):
    out = {}
    if isinstance(x, dict):
        for k, v in x.items():
            key = prefix + k
            if isinstance(v, dict):
                out.update(flat(v, key + '.'))
            elif not isinstance(v, list):
                out[key] = scalar(v)
    return out

def choose(x, *keys):
    for k in keys:
        if x.get(k) is not None:
            return x[k]
    return None

# Same relative file with identical SHA in two checkouts is one artifact.
files = defaultdict(list)
for root in ROOTS:
    for p in (root / 'outputs').rglob('*'):
        names={'result.json','results.json','summary.json','summary.csv','runs.csv','offline_acl.csv','manifest.json','config.json','experiment_config.json','run_config.json','comparison_config.json','batch_profile.json','semantic_profile.json','progress.json','validation.json','REPORT.md'}
        if p.is_file() and p.name in names and 'experiment_history_' not in str(p):
            files[str(p.relative_to(root))].append(p)
inventory, selected = [], []
for rel, paths in sorted(files.items()):
    hashes = defaultdict(list)
    for p in paths:
        hashes[sha(p)].append(p)
    for digest, copies in hashes.items():
        p = copies[-1]
        selected.append((p, rel, digest, len(hashes) > 1))
        inventory.append({'relative_path': rel, 'sha256': digest,
                          'canonical_path': str(p), 'copies': [str(c) for c in copies]})

records, configs, seen_jobs, manifests = [], {}, set(), []

def cohort_of(rel):
    parts = Path(rel).parts
    if parts[1] in ('research', 'oral_paths', 'relational'):
        parts = parts[1:3] if parts[1] != 'research' else parts[1:3]
        if parts[0] == 'research' and len(Path(rel).parts) > 3 and Path(rel).parts[3].startswith('pilot_'):
            parts += (Path(rel).parts[3],)
        return '/'.join(parts)
    return parts[1]

def flow_of(cohort):
    if 'shared_pilot' in cohort: return 'DTRM + shared-witness'
    if 'rebac_graph_pilot' in cohort: return 'Graph path / shared3'
    if 'dtrm_audit' in cohort: return 'Native DTRM audit'
    if 'dtrm_' in cohort: return 'DTRM integration'
    if cohort.startswith('oral_paths'): return 'ORAL path synthetic'
    if cohort.startswith('relational'): return 'ABAC relational'
    if cohort.startswith('research'): return 'Research ABAC/ReBAC baselines'
    return 'Static incremental / EWM-AHP'

def role_of(cohort):
    if 'audit' in cohort: return 'audit'
    if 'no_change' in cohort: return 'control'
    if any(s in cohort for s in ['smoke','config','test_','determinism','isolation','reuse_check']): return 'smoke/control'
    if any(s in cohort for s in ['main_','final','rq4_','sensitivity','holdout_sweep','offline_baseline','verified_campaign','campaign_v2']): return 'benchmark historical'
    return 'development/pilot'

ALIASES = {
    'precision': ['precision','final_policy_precision'], 'recall':['recall','final_policy_recall'],
    'f1':['f1','final_policy_f1'], 'jaccard':['jaccard'], 'tp':['tp'], 'fp':['fp'], 'fn':['fn'],
    'wsc':['wsc','final_policy_wsc'], 'reference_wsc':['reference_wsc','ground_truth_wsc'],
    'wsc_ratio':['wsc_ratio'], 'rules':['rule_count','final_policy_rules','rules'],
    'features':['feature_count'], 'candidates':['candidate_count','examined','structural_candidate_count'],
    'review_calls':['total_review_calls','total_reviewed','review_workload','review_calls'],
    'review_repeats':['total_review_repeated','total_review_repeats','review_repeated'],
    'review_reused':['total_review_reused','review_reused'], 'review_precision':['review_precision'],
    'approved':['total_approved'], 'target_recovery':['permission_recovery_rate'],
    'holdout_recovery':['heldout_recovery_rate'], 'added_recovery':['full_added_recovery'],
    'revocation_rate':['revocation_rate'], 'evidenced_recovery':['evidenced_delta_recovery'],
    'adaptation_batches':['adaptation_batches'], 'candidate_fp_rate':['candidate_false_positive_rate'],
    'candidate_duplicate_rate':['candidate_duplicate_rate'], 'triage_precision':['triage_precision'],
    'local_seconds':['local_seconds'], 'global_seconds':['global_seconds'], 'speedup':['speedup'],
    'mining_seconds':['total_mining_seconds','mining_seconds','relational_seconds'],
    'index_seconds':['total_index_update_seconds','index_update_seconds','index_build_seconds'],
    'rank_seconds':['total_ranking_seconds','ranking_seconds','selection_seconds'],
    'review_seconds':['total_review_seconds','review_seconds'],
    'batch_seconds':['batch_total_seconds'], 'fit_seconds':['fit_seconds'],
    'feature_seconds':['feature_seconds','end_to_end_feature_seconds'],
    'update_seconds':['total_update_seconds'],
    'id_rules':['id_dependent_rules','identity_rule_count','id_fallback_rules'],
    'shared_rules':['shared_rule_count'],
    'inc_recovery':['inc_recovery_rate'], 'offline_recovery':['offline_recovery_rate'],
    'inc_wall_seconds':['inc_wall_seconds'], 'offline_wall_seconds':['offline_wall_seconds']}

def add(raw, p, rel, digest, idx, config=None, suffix=''):
    cohort = cohort_of(rel) + suffix
    job = raw.get('job_id', str(idx))
    key = (cohort, job)
    if key in seen_jobs: return
    seen_jobs.add(key)
    spec = raw.get('spec', {})
    adjacent = p.parent / 'spec.json'
    if adjacent.exists(): spec = read(adjacent)
    config = config or spec
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    configs[config_hash] = config
    f = flat(raw)
    parts = Path(rel).parts
    dataset = choose(raw,'dataset','domain') or choose(spec,'dataset')
    method = choose(raw,'backend','method') or choose(spec,'stage','method')
    seed = choose(raw,'seed') or choose(spec,'seed')
    if not dataset and p.name == 'summary.json':
        sub = list(p.relative_to(p.parents[len(parts)-2]).parts) if False else list(parts)
        offset = 3 if parts[1] in ('relational','oral_paths') else 2
        tail = list(parts[offset:-1])
        dataset = tail[0] if tail else 'unspecified'
        if seed is None:
            for t in tail:
                if t.startswith('seed_') or t.isdigit():
                    try: seed = int(t.replace('seed_', ''))
                    except ValueError: pass
        if not method:
            method = tail[-1] if len(tail)>2 and not tail[-1].startswith('seed_') else (tail[1] if len(tail)>2 else cohort.split('/')[-1])
    cfg = flat(config)
    if isinstance(config.get('plan'),dict): cfg.update(flat(config['plan']))
    if seed is None: seed=choose(cfg,'seed','evolution.seed')
    if dataset == 'unspecified': dataset = None
    dataset = dataset or Path(str(config.get('dataset','unspecified'))).stem
    if cohort == 'isolation_d6':
        dataset = 'not_recorded (D6 isolation)'
        method = raw.get('run',Path(rel).parent.name)
    if cohort.startswith(('holdout_sweep','batch_sensitivity')):
        method=cfg.get('weighting_mode',method)
    if method == cohort.split('/')[-1]:
        method = choose(cfg,'weighting_mode','candidate.scoring_mode','pipeline.candidate.scoring_mode') or method
    if str(dataset).startswith('/') or str(dataset).endswith('.abac'): dataset = Path(str(dataset)).stem
    method = method or choose(cfg,'weighting_mode','candidate.scoring_mode','pipeline.candidate.scoring_mode') or 'unspecified'
    snapshots = raw.get('snapshots', [])
    if snapshots:
        f.update(flat(snapshots[-1]))
    status = raw.get('status','ok')
    if status in ('ok','success'): status='completed'
    error = str(raw.get('error',''))[:600]
    row = {'record_id':hashlib.sha256((cohort+'|'+str(job)).encode()).hexdigest()[:16],
           'flow':flow_of(cohort),'cohort':cohort,'role':role_of(cohort),'dataset':str(dataset),
           'family':raw.get('family',spec.get('entry',{}).get('family','')),
           'method':method,'track':raw.get('track',spec.get('stage','historical_online')),
           'scenario':raw.get('scenario',''),'arm':raw.get('arm',raw.get('update_strategy','')),
           'review_arm':raw.get('review_arm',''),'seed':seed,
           'population':raw.get('source_replica',spec.get('entry',{}).get('source_replica',cfg.get('dataset.source_replica'))),
           'size':raw.get('size_parameter',spec.get('entry',{}).get('size_parameter',cfg.get('dataset.size_parameter'))),
           'completeness':raw.get('completeness'),'language':raw.get('wsc_language',raw.get('language',cfg.get('dataset.language',spec.get('entry',{}).get('language','')))),
           'status':status,'job_id':str(job),'config_hash':config_hash,
           'code_hash':raw.get('code_sha256',''),'data_hash':raw.get('source_sha256',raw.get('graph_sha256','')),
           'source':str(p),'source_sha256':digest,'row_index':idx,'error':error,
           'metric_scope':'last_snapshot' if snapshots else 'source_final_or_summary',
           'snapshot_count':len(snapshots)}
    for k, keys in ALIASES.items(): row[k]=choose(f,*keys)
    if not row['language'] and not cohort.startswith('research'):
        row['language']='ORAL path restricted' if cohort.startswith('oral_paths') else 'ABAC'
    row['edge_delta_f1']=f.get('edge_delta.f1')
    row['candidate_kind']='graph candidate_count' if f.get('candidate_count') is not None else ('examined greedy' if f.get('examined') is not None else 'structural only' if f.get('structural_candidate_count') is not None else '')
    if raw.get('target_permissions') == 0:
        row['target_recovery']=None
        row['holdout_recovery']=None
    row['wall_seconds']=choose(f,'process.wall_seconds','worker_process.wall_seconds','wall_seconds','worker_wall_seconds','worker_seconds')
    row['time_kind']='process wall' if f.get('process.wall_seconds') is not None else ('worker wall' if row['wall_seconds'] is not None else 'phase only')
    row['rss_mib']=None
    rss=choose(f,'process.peak_rss_bytes','worker_process.peak_rss_bytes')
    if isinstance(rss,(float,int)):row['rss_mib']=rss/1048576
    row['tracemalloc_mib']=None
    mem=choose(f,'relational_peak_bytes','local_peak_bytes','process_peak_bytes')
    if isinstance(mem,(float,int)):row['tracemalloc_mib']=mem/1048576
    for k,ks in {
        'batches':['batches','evolution.total_batches','total_batches'],
        'requests':['requests','evolution.requests_per_batch'],
        'top_k':['top_k','review_top_k','pipeline.review_top_k'],
        'ttl':['ttl','feedback_ttl_batches','pipeline.feedback_ttl_batches'],
        'path_length':['path_length','max_path_length'],
        'constraint_limit':['constraint_limit','constraint_total_length','relational.max_constraints','pipeline.relational.max_constraints'],
        'static_limit':['static_cap','relational.max_static_conditions','pipeline.relational.max_static_conditions'],
        'max_candidates':['max_candidates','max_patterns'],
        'timeout':['timeout_seconds','resources.timeout_seconds_per_job'],
        'memory_gib':['memory_limit_gib','resources.memory_gib'],
        'edge_fraction':['edge_fraction'],'criterion':['criterion'],
        'threads':['threads','resources.threads'], 'entity_fraction':['entity_fraction'],
        'witness_threshold':['witness_threshold'],'variant':['variant'], 'tie_breaker':['tie_breaker'],
        'holdout_count':['holdout_count'], 'weighting_mode':['weighting_mode','candidate.scoring_mode','pipeline.candidate.scoring_mode'],
        'weight_lambda':['weight_lambda','candidate.weight_lambda','pipeline.candidate.weight_lambda'],
        'semantic_subsumption':['semantic_subsumption','pipeline.semantic_subsumption'],
        'min_support':['triage.min_support','pipeline.triage.min_support'],
        'holdout_strategy':['holdout_strategy'], 'd6':['d6'],
        'holdout_scope':['holdout_scope'], 'ranking':['ranking.lambda']}.items():
        row[k]=choose(f,*ks) if choose(f,*ks) is not None else choose(cfg,*ks)
    if cohort.startswith('research') and row['track'] != 'features':
        if row['language']=='':row['language']='see source config'
    records.append(row)

# Leaf job results are canonical; aggregate results only supply missing jobs.
for basename in ['result.json', 'results.json', 'summary.json']:
    for p,rel,digest,conflict in selected:
        if p.name != basename: continue
        if basename=='summary.json' and Path(rel).parts[1]=='research':continue
        if basename=='result.json' and ('/jobs/' not in rel or '/dtrm_audit/' in rel):continue
        if basename=='summary.json' and not any(k in read(p) for k in ['batches','final_policy_f1','inc_recovery_rate','domain','heldout_recovery_rate']):continue
        x=read(p)
        rows=x if isinstance(x,list) else (x.get('results',[]) if basename=='results.json' else [x])
        if not isinstance(rows,list):continue
        config={}
        for name in ['experiment_config.json','config.json','run_config.json']:
            q=p.parent/name
            if q.exists():config=read(q);break
        suffix=('@'+('integration' if ROOTS[1] in p.parents else 'original')) if conflict else ''
        for i,row in enumerate(rows):
            if not isinstance(row,dict):continue
            idx=str(Path(rel).parent) if basename=='summary.json' else i
            if basename=='result.json':idx=p.parent.name
            add(row,p,rel,digest,idx,config,suffix)

# CSV-only experiments; summary CSVs duplicating leaf JSON are excluded.
for p,rel,digest,conflict in selected:
    if p.suffix!='.csv':continue
    allowed=('/relational/pilot/summary.csv' in rel or '/relational/pareto_comparison/summary.csv' in rel or p.name=='offline_acl.csv' or rel in ['outputs/weighting_ablation_seed42/runs.csv','outputs/verification/runs.csv'])
    if not allowed:continue
    with p.open() as f:rows=list(csv.DictReader(f))
    config={}
    for cname in ['run_config.json','comparison_config.json','manifest.json']:
        if (p.parent/cname).exists():config=read(p.parent/cname);break
    for i,x in enumerate(rows):
        x={k:scalar(v) for k,v in x.items()}
        if p.name=='offline_acl.csv':x['track']='full_acl_greedy'
        if 'weighting_mode' in x:x['method']=x['weighting_mode']
        if 'dataset' not in x and 'weighting_ablation' in rel:x['dataset']='university'
        if 'experiment' in x:x['track']=x['experiment']
        if 'stream_seed' in x:x['seed']=x['stream_seed']
        add(x,p,rel,digest,'csv_'+str(i),config)

for p,rel,digest,conflict in selected:
    if p.name!='manifest.json':continue
    x=read(p)
    jobs=x.get('jobs',[])
    manifests.append({'cohort':cohort_of(rel),'source':str(p),'sha256':digest,
                      'planned_jobs':len(jobs) if isinstance(jobs,list) and 'jobs' in x else None,
                      'config':x.get('plan',x.get('protocol',{}))})

records.sort(key=lambda r:(r['flow'],r['cohort'],r['dataset'],str(r['method']),str(r['track']),str(r['seed']),r['record_id']))
groups=defaultdict(list)
dimensions=['flow','cohort','dataset','method','track','scenario','arm','review_arm','completeness','path_length','top_k','ttl','witness_threshold','criterion','variant','tie_breaker','batches','requests','constraint_limit','static_limit','max_candidates','entity_fraction','edge_fraction','timeout','language','size','population','code_hash','candidate_kind','time_kind','holdout_count','holdout_strategy','holdout_scope','weighting_mode','weight_lambda','semantic_subsumption','min_support','d6','ranking']
for r in records:groups[tuple(r.get(k) for k in dimensions)].append(r)
summaries=[]
metrics=list(ALIASES)+['wall_seconds','rss_mib','tracemalloc_mib','edge_delta_f1']
for key,rows in sorted(groups.items(),key=lambda x:str(x[0])):
    out=dict(zip(dimensions,key));out['runs']=len(rows)
    out['completed']=sum(r['status']=='completed' for r in rows)
    out['statuses']=dict(Counter(r['status'] for r in rows))
    out['seeds']=sorted({str(r['seed']) for r in rows if r['seed'] is not None})
    for k in metrics:
        vals=[r[k] for r in rows if r['status']=='completed' and isinstance(r.get(k),(int,float)) and not isinstance(r[k],bool) and math.isfinite(r[k])]
        if vals:
            q=statistics.quantiles(vals,n=4,method='inclusive') if len(vals)>1 else [vals[0]]*3
            out[k]={'n':len(vals),'mean':statistics.mean(vals),'std':statistics.stdev(vals) if len(vals)>1 else None,
                    'median':statistics.median(vals),'iqr':q[2]-q[0],'min':min(vals),'max':max(vals)}
    summaries.append(out)
cohorts=[]
for c in sorted({r['cohort'] for r in records}|{m['cohort'] for m in manifests}):
    rows=[r for r in records if r['cohort']==c]; ms=[m for m in manifests if m['cohort']==c]
    cohorts.append({'cohort':c,'flow':flow_of(c),'role':role_of(c),'records':len(rows),
                    'statuses':dict(Counter(r['status'] for r in rows)),
                    'datasets':sorted({r['dataset'] for r in rows}),
                    'methods':sorted({str(r['method']) for r in rows}),
                    'tracks':sorted({str(r['track']) for r in rows}),
                    'planned_jobs':max([m['planned_jobs'] for m in ms if m['planned_jobs'] is not None],default=None),
                    'manifests':[m['source'] for m in ms]})

payload={'created':'2026-10-05','scope':'saved artifacts in both checkouts; independent replicates are not implied',
         'records':records,'groups':summaries,'cohorts':cohorts,'configs':configs,'manifests':manifests,
         'inventory':inventory,'unrepresented_csv_aggregates':[i for i in inventory if 'weighting_ablation_seed42/summary.csv' in i['relative_path']]}
(OUT/'history.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2))
for name, rows in [('runs',records),('cohorts',cohorts)]:
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with (OUT/(name+'.csv')).open('w') as f:
        w=csv.DictWriter(f,keys);w.writeheader()
        w.writerows({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in row.items()} for row in rows)
assert len({r['record_id'] for r in records})==len(records)
assert sum(c['records'] for c in cohorts)==len(records)
assert sum(g['runs'] for g in summaries)==len(records)
(OUT/'validation.json').write_text(json.dumps({'record_count':len(records),'cohort_count':len(cohorts),
    'group_count':len(summaries),'artifact_count':len(inventory),
    'mirrored_copies_removed':sum(len(i['copies'])-1 for i in inventory),
    'statuses':dict(Counter(r['status'] for r in records)),
    'counts_consistent':True,'new_mining_jobs_launched':0},indent=2))
print((OUT/'validation.json').read_text())
