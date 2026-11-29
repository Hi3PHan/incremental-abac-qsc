"""Gated M0/U/V dynamic Q-review pilot; no adoption or confirmation."""
from collections import defaultdict
from copy import deepcopy
from dataclasses import asdict,replace
from datetime import datetime,timezone
from pathlib import Path
import argparse,csv,gzip,hashlib,json,os,random,re,resource,shutil,subprocess,sys,time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'experiments')]
import run_evidence_core_pilot as core
import run_recovery_study as legacy
from run_revision import write_json,write_csv,sha_file,serial
from src.incremental.pipeline import IncrementalExperiment
from src.incremental.scope_pool import generate_pool
from src.incremental.policy import SemanticCache
from src.incremental.replay import tape_hash
from recovery_observation import observe
from qreview_analysis import (PROFILES,DOMAINS,STRATEGIES,normalize_row,reference,write_gz,
                                analyze,mechanism_case,report,timing_analysis)

WORKSPACE=ROOT.parents[3]
OUTPUT=WORKSPACE/'reviews/log-scope-review-pilot-20261101'
PRIOR=WORKSPACE/'reviews/log-scope-search-pilot-20261030'
SHADOW=WORKSPACE/'reviews/log-scope-search-shadow-20261030'
DEV_SEEDS=list(range(31001,31007))
MODES={'M0':'m0','U':'m0_plus_q_search','V':'m0_plus_q_search'}
TRACE=True;CAPTURE=False;LAST=None
stable=legacy.stable_hash


def now():return datetime.now(timezone.utc).isoformat()


def config(ds,p,diagnostics=False):
    original=core.ORIGINAL_CONFIG(ds,core.M0[ds] if p in PROFILES else p,diagnostics)
    return replace(original,candidate_pool_mode=MODES.get(p,'m0'),mining_evidence_mode='current_deny',
        completion_trace=TRACE,review_queue=False,
        review_selection_mode='q_global' if p=='V' else 'ahp_global')


class ObservedExperiment(IncrementalExperiment):
    def __init__(self,*a,**kw):
        super().__init__(*a,**kw)
        global LAST
        LAST=self;self.ranking_observations=[];self.common_snapshots=[];self.observation_seconds=0.;self.rss_samples=[]
    def process_batch(self,b):
        result=super().process_batch(b)
        if TRACE:
            rss=int(Path('/proc/self/statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
            self.rss_samples.append(dict(batch=b,rss_bytes=rss))
        return result
    def run(self):
        with observe(self,capture=CAPTURE):result=super().run()
        self.run_end_caches=dict(algorithm=self.semantic_cache.info(),evaluation=self.evaluation_semantic_cache.info(),
            reviewer=self.reviewer_semantic_cache.info())
        phase_names=['preparation_seconds','triage_seconds','mining_seconds','scoring_seconds','review_seconds','compaction_seconds','evaluation_seconds','diagnostic_seconds']
        self.phase_totals={name:sum(getattr(b,name) for b in result.batches) for name in phase_names}
        for name in ['m0_generation_seconds','q_generation_seconds','feature_adapter_seconds','pool_merge_seconds']:
            self.phase_totals[name]=sum(x.get(name,0.) for x in self.scope_cost_history)
        self.phase_totals['final_AHP_and_wrapper_seconds']=max(0.,self.phase_totals['scoring_seconds']-sum(self.phase_totals[n] for n in ['m0_generation_seconds','q_generation_seconds','feature_adapter_seconds','pool_merge_seconds']))
        self.phase_totals['review_selection_seconds']=sum(x['selection_seconds'] for x in self.review_selection_history)
        self.phase_totals['wrapup_seconds']=result.wrapup_seconds
        self.phase_totals['algorithm_seconds']=sum(self.phase_totals[n] for n in ['preparation_seconds','triage_seconds','mining_seconds','scoring_seconds','review_seconds','compaction_seconds','wrapup_seconds'])
        return result


def activate():
    legacy.study_config=config;legacy.IncrementalExperiment=ObservedExperiment


def common_check(snapshots,folder,ds,st):
    from src.incremental.candidates import rank_candidates
    checks=[]
    for snap in snapshots:
        def gen():
            d={};pool=generate_pool(snap['index'],snap['graph'],snap['users'],snap['objects'],snap['policy'],snap['records'],
                current_batch=snap['batch'],config=snap['config'],semantic_cache=SemanticCache(),diagnostics=d,
                promoted_records=snap['promoted_records'],mode='m0_plus_q_search',risk_limit=config(ds,'U').max_expansion_risk,trace=True)
            raw=stable([asdict(c) for c in pool]);cal=deepcopy(snap['calibrator_before_initial'])
            ranked=rank_candidates(pool,snap['config'],calibrator=cal,current_batch=snap['batch'])
            return raw,stable([asdict(c) for c in ranked]),stable(d['candidate_origins']),stable(cal.history)
        U=gen();B=gen();assert U==B
        assert U[0]==stable([asdict(c) for c in snap['pool']])
        assert U[1]==stable([asdict(c) for c in snap['initial_ranked_pool']])
        checks.append(dict(batch=snap['batch'],pool_features_origins_bounds_initial_ranking_equal=True))
    assert len(checks)==8
    result=dict(status='passed',snapshots=8,trajectory='U',checks=checks)
    write_json(folder/'common_input_verification.json',result);return result


def run_one(study,stage,ds,seed,p,st,maintenance='local',repetition=0,capture=False):
    global CAPTURE,LAST
    CAPTURE=capture;LAST=None
    folder=core.expected_folder(study.output,study.m,stage,ds,seed,p,st,maintenance,repetition)
    required=['scope_accounting.json','review_sequence.json']+(['ranking_trace.json.gz','evaluation_reference.json.gz','evidence_trace.json.gz','evidence_stats.json'] if TRACE else [])
    if capture:required.append('common_input_verification.json')
    if (folder/'summary.json').exists() and any(not (folder/n).exists() for n in required):
        archive=study.output/'incomplete_attempts'/stage/(folder.name+'_'+str(time.time_ns()))
        archive.parent.mkdir(parents=True,exist_ok=True);shutil.move(str(folder),archive)
        write_json(archive/'resume_reason.json',dict(reason='Missing sidecar; repeat same frozen cell/input, not a new sample',at_utc=now()))
    write_json(study.output/'attempts'/stage/f'{folder.name}_{time.time_ns()}.json',dict(stage=stage,dataset=ds,seed=seed,profile=p,strategy=st,
        cached_summary_present=(folder/'summary.json').exists(),source_sha256=study.m['source_sha256']))
    row=study.run(stage,ds,seed,p,strategy=st,maintenance=maintenance,repetition=repetition,timeout=900)
    assert row['status']=='completed',row
    folder=study.output/row['folder']
    if LAST is not None:
        account=dict(phase_totals=LAST.phase_totals,scope_batches=LAST.scope_cost_history,
            cache_batches=LAST.cache_accounting_history,run_end_caches=LAST.run_end_caches,
            rss_boundary_samples=LAST.rss_samples,worker_cumulative_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            memory_interpretation='Boundary samples, not per-cell peak; worker highwater is cumulative across tasks',
            intrinsic_Q_trace_built=p in {'U','V'},diagnostic_trace_exported=TRACE,evaluation_cache_isolated=True,
            cache_lanes_distinct=len({id(LAST.semantic_cache),id(LAST.evaluation_semantic_cache),id(LAST.reviewer_semantic_cache)})==3)
        write_json(folder/'scope_accounting.json',account)
        write_json(folder/'review_sequence.json',LAST.review_sequence_history)
        row['algorithm_seconds']=LAST.phase_totals['algorithm_seconds']
        row['catalogue_sha256']=stable(dict(users=LAST.scenario.users,objects=LAST.scenario.objects))
        row['P0_sha256']=stable([asdict(r) for r in LAST.scenario.initial_policy()])
        if TRACE:
            write_gz(folder/'ranking_trace.json.gz',LAST.ranking_observations)
            write_gz(folder/'evaluation_reference.json.gz',reference(LAST))
            write_gz(folder/'evidence_trace.json.gz',LAST.evidence_history)
            write_json(folder/'evidence_stats.json',LAST.evidence_stats)
            row['observation_seconds']=LAST.observation_seconds
        if capture:common_check(LAST.common_snapshots,folder,ds,st)
    assert all((folder/n).exists() for n in required),(folder,required)
    if stage in {'dev','pilot'}:row=normalize_row(study.output,row)
    row['artifact_hashes']={q.name:sha_file(q) for q in folder.iterdir() if q.is_file() and q.name not in {'summary.json','failure.json'}}
    write_json(folder/'summary.json',row);return row


def historical_check(output,row):
    if 'rmst_h3' not in row:
        from src.incremental.survival import restricted_mean
        targets=list(csv.DictReader((output/row['folder']/'targets.csv').open()))
        row=dict(row,rmst_h3=restricted_mean([dict(duration=int(t['duration']),event=int(t['event'])) for t in targets],3) if targets else None)
    oldrows=json.loads((PRIOR/'dev_index.json').read_text())['rows']
    previous_profile={'M0':'M0','U':'M0+Q'}[row['method']]
    old=next(r for r in oldrows if (r['dataset'],r['seed'],r['strategy'],r['method'])==(row['dataset'],row['seed'],row['strategy'],previous_profile))
    for key in ['request_sha256','dataset_sha256','changes','catalogue_sha256','P0_sha256']:
        assert stable(row[key])==stable(old[key]),key
    folder=output/row['folder'];oldfolder=PRIOR/old['folder']
    current=json.loads((folder/'config.json').read_text());current.pop('review_selection_mode')
    assert stable(current)==stable(json.loads((oldfolder/'config.json').read_text()))
    assert stable(json.loads((folder/'batch_policies.json').read_text()))==stable(json.loads((oldfolder/'batch_policies.json').read_text()))
    with gzip.open(folder/'operational_trace.json.gz','rt') as f:actual=json.load(f)
    with gzip.open(oldfolder/'operational_trace.json.gz','rt') as f:expected=json.load(f)
    assert len(actual)==len(expected)==8
    for a,b in zip(actual,expected):
        for k in ['review_order','outcomes','promoted','active','candidates','graph_permissions']:
            assert stable(a[k])==stable(b[k]),('Historical native mismatch',row['dataset'],row['seed'],row['strategy'],a['batch_id'],k)
    for k in ['total_reviewed','total_approved','heldout_recovery_rate','target_coverage_micro','final_policy_wsc','rmst_h3']:
        assert abs(row[k]-old[k])<1e-12,(k,row[k],old[k])
    return dict(dataset=row['dataset'],seed=row['seed'],strategy=row['strategy'],profile=row['method'],status='passed',historical_folder=str(oldfolder),
        policy_review_order_outcomes_features_metrics_exact=True)


def baseline_group(task):
    output,m,cases=task;study=legacy.Study(Path(output),m);checks=[]
    for case in cases:
        old=case['summary'];row=run_one(study,'baseline_regression',old['dataset'],old['seed'],old['method'],old['strategy'])
        for k in ['heldout_recovery_rate','target_coverage_macro','target_coverage_micro','final_policy_wsc','total_reviewed','total_approved']:assert row[k]==old[k]
        assert stable(json.loads((Path(output)/row['folder']/'batch_policies.json').read_text()))==stable(case['batch_policies'])
        checks.append(dict(dataset=old['dataset'],seed=old['seed'],strategy=old['strategy'],method=old['method'],folder=row['folder']))
    return checks


def global_group(task):
    output,m,ds,st=task;out=Path(output);study=legacy.Study(out,m);checks=[];common=None
    for p in PROFILES:
        a=run_one(study,'local_verification',ds,31001,p,st,capture=p=='U')
        b=run_one(study,'global_verification',ds,31001,p,st,maintenance='global_recompute')
        def load(row,name):
            q=out/row['folder']/name
            if q.suffix=='.gz':
                with gzip.open(q,'rt') as f:return json.load(f)
            return json.loads(q.read_text())
        assert stable(load(a,'batch_policies.json'))==stable(load(b,'batch_policies.json'))
        x,y=load(a,'operational_trace.json.gz'),load(b,'operational_trace.json.gz')
        for af,bf in zip(x,y):
            for k in ['candidates','review_order','outcomes','promoted','active','graph_permissions','review_selection']:assert stable(af[k])==stable(bf[k]),(ds,st,p,k)
        def rankings(row):
            return [{k:v for k,v in event.items() if k!='elapsed_seconds'} for event in load(row,'ranking_trace.json.gz')]
        assert stable(rankings(a))==stable(rankings(b)),(ds,st,p,'ranking')
        checks.append(dict(dataset=ds,strategy=st,profile=p,local_folder=a['folder'],global_folder=b['folder'],status='passed'))
        if p=='U':common=load(a,'common_input_verification.json')
        if p in {'M0','U'}:historical_check(out,a)
    return dict(checks=checks,common=common)


def source_unchanged(m):
    assert all(sha_file(ROOT/n)==h for n,h in m['source_files'].items()),'Source changed after phase start/freeze'


def shadow_replay(out):
    from src.incremental.qreview import PublicCandidate,trace
    prior=WORKSPACE/'reviews/log-scope-review-shadow-20261031'
    public_manifest=json.loads((prior/'public_inputs_manifest.json').read_text())
    ranking_manifest=json.loads((prior/'public_rankings_manifest.json').read_text())
    checks=[]
    for name,h in public_manifest['files'].items():
        assert sha_file(prior/name)==h
        with gzip.open(prior/name,'rt') as f:public=json.load(f)
        ranking_name=name.replace('public_inputs/','public_rankings/')
        assert sha_file(prior/ranking_name)==ranking_manifest['files'][ranking_name]
        with gzip.open(prior/ranking_name,'rt') as f:expected=json.load(f)
        for frame,old in zip(public['frames'],expected['frames']):
            fields=('candidate_id','canonical_key','new_allow_count','demand_count','wsc','ahp_score')
            result=trace([PublicCandidate(**{k:c[k] for k in fields}) for c in frame['candidates']])
            assert result==old['Q-review']
            checks.append(dict(trajectory=expected['trajectory'],dataset=expected['dataset'],seed=expected['seed'],strategy=expected['strategy'],batch=frame['batch']))
    assert len(checks)==864
    write_json(out/'shadow_ranker_replay.json',dict(status='passed',snapshots=864,checks=checks,
        frozen_ranker_sha256=sha_file(ROOT/'src/incremental/qreview.py')))


def preflight(out,m,workers):
    with (out/'unit_tests.log').open('w') as f:
        t=subprocess.run([sys.executable,'-B','-m','unittest','discover','-s','tests','-v'],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
    assert t.returncode==0,'Unit tests failed'
    shadow_replay(out)
    with gzip.open(ROOT.parent/'fixtures/regression.json.gz','rt') as f:fixture=json.load(f)
    groups=defaultdict(list)
    for c in fixture['cases']:
        x=c['summary'];groups[x['dataset'],x['seed'],x['strategy']].append(c)
    checked=core.parallel(baseline_group,[(str(out),m,v) for v in groups.values()],workers)
    checks=[r for g in checked for r in g];keys={(r['dataset'],r['seed'],r['strategy'],r['method']) for r in checks}
    for ds in DOMAINS:
        for s in [601,602]:
            for st in STRATEGIES:
                for p in ['M0','selected',core.RC]:assert (ds,s,st,core.M0[ds] if p=='M0' else p) in keys
    write_json(out/'regression_audit.json',dict(status='passed',logical_cells=54,physical_runs=len(checks),checks=checks))
    paired=core.parallel(global_group,[(str(out),m,ds,st) for ds in DOMAINS for st in STRATEGIES],workers)
    pairs=[x for g in paired for x in g['checks']];assert len(pairs)==27
    write_json(out/'local_global_verification.json',dict(status='passed',pairs=27,checks=pairs))
    common=[g['common'] for g in paired];assert sum(c['snapshots'] for c in common)==72
    write_json(out/'common_input_verification.json',dict(status='passed',snapshots=72,checks=common))
    source_unchanged(m)
    write_json(out/'preflight_audit.json',dict(status='passed',source_sha256=m['source_sha256'],baseline_logical_cells=54,
        baseline_physical_runs=len(checks),local_global_pairs=27,common_input_snapshots=72,shadow_ranker_snapshots=864,unit_tests_passed=True))
    print('PREFLIGHT PASSED:54 baseline,27 local/global,72 common-input',flush=True)


def quality_group(task):
    output,m,stage,ds,s,st=task;out=Path(output);study=legacy.Study(out,m);rows=[];history=[]
    for p in PROFILES:
        row=run_one(study,stage,ds,s,p,st);rows.append(row)
        if stage=='dev' and p in {'M0','U'}:
            history.append(historical_check(out,row))
    assert len({(r['request_sha256'],r['catalogue_sha256'],r['P0_sha256'],stable(r['changes'])) for r in rows})==1
    return dict(rows=rows,history=history)


def verify_task(task):
    from qreview_verify import check_qreview_run
    return check_qreview_run(task)


def quality(out,m,stage,seeds,workers):
    protocol=json.loads((out/('dev_protocol.json' if stage=='dev' else 'pilot_protocol.json')).read_text())
    assert protocol['source_sha256']==m['source_sha256'];source_unchanged(m)
    tasks=[(str(out),m,stage,ds,s,st) for ds in DOMAINS for s in seeds for st in STRATEGIES]
    write_json(out/'plans'/f'{stage}.json',dict(source_sha256=m['source_sha256'],logical_cells=162,seeds=seeds,profiles=PROFILES))
    groups=core.parallel(quality_group,tasks,workers);rows=[r for g in groups for r in g['rows']];assert len(rows)==162
    write_json(out/f'raw_{stage}_index.json',dict(rows=rows,groups=groups,source_sha256=m['source_sha256']))
    audits=core.parallel(verify_task,[(str(out),r) for r in rows],workers)
    write_json(out/f'{stage}_independent_audit.json',dict(status='passed',source_sha256=m['source_sha256'],cells=162,
        reviewed=sum(a['reviewed'] for a in audits),approved=sum(a['approved'] for a in audits),
        score_records=sum(a['score_records'] for a in audits),checks=audits))
    if stage=='dev':write_json(out/'historical_m0_audit.json',dict(status='passed',pairs=108,checks=[h for g in groups for h in g['history']]))
    mechanisms=core.parallel(mechanism_case,[(str(out),g,stage) for g in groups],workers)
    result=analyze(out,rows,stage,mechanisms);source_unchanged(m)
    print(stage.upper(),'COMPLETE',json.dumps(result),flush=True)


def protect(out):
    path=out/'protected_inputs.json'
    if path.exists():return
    files=dict(json.loads((PRIOR/'protected_inputs.json').read_text())['files'])
    for name,h in json.loads((PRIOR/'artifact_inventory.json').read_text())['files'].items():files[str(PRIOR/name)]=h
    files[str(PRIOR/'artifact_inventory.json')]=sha_file(PRIOR/'artifact_inventory.json')
    for extra in [WORKSPACE/'reviews/log-source-balanced-review-pilot-20261031',WORKSPACE/'reviews/log-scope-review-shadow-20261031']:
        inventory=extra/'artifact_inventory.json'
        for name,h in json.loads(inventory.read_text())['files'].items():files[str(extra/name)]=h
        files[str(inventory)]=sha_file(inventory)
    origin=json.loads((ROOT.parent/'ORIGIN.json').read_text())
    for name,h in origin['files'].items():files[str(Path(origin['origin'])/name)]=h
    for p,h in files.items():assert sha_file(Path(p))==h,p
    write_json(path,dict(files=files,recorded_at_utc=now()))


def manifest(out):
    m=legacy.manifest(out)
    m.update(protocol='scope-review-pilot-v1',dev_seeds=DEV_SEEDS,confirmation_seeds=[],test_seeds=[],
        main_profile='V',profiles=PROFILES,no_adoption=True,frozen_Q_sha256=sha_file(ROOT/'src/incremental/scope_search.py'))
    assert m['frozen_Q_sha256']==json.loads((SHADOW/'protocol.json').read_text())['source_files']['scope_search.py']
    m['frozen_Q_review_sha256']=sha_file(ROOT/'src/incremental/qreview.py')
    assert m['frozen_Q_review_sha256']==sha_file(ROOT.parents[1]/'log-scope-review-shadow/qreview.py')
    write_json(out/'manifest.json',m);write_json(out/'manifests'/(m['source_sha256']+'.json'),m);return m


def design(out):
    x=dict(profiles=PROFILES,main_profile='V',primary_against='U',reference='M0',dev_seeds=DEV_SEEDS,
        domains=DOMAINS,strategies=STRATEGIES,events=960,batch=120,K=10,holdouts_requested=2,
        configurations={ds:{p:asdict(config(ds,p)) for p in PROFILES} for ds in DOMAINS},
        mechanism='At every feedback select exact Q descending, native post-gate AHP descending, repr canonical, ID; recompute native NewAllow/demand/features after approval; d=0 retained',
        source_alias='Incoming Q duplicate canonical/NewAllow retains existing M0 representative and origin',
        native_unchanged=['Q search','feature adapter','AHP','global pool calibrator','normalization schedule','triage','compaction'],
        dev_gate=dict(permission_edocument_gain='positive_vs_M0_and_U',positive_edocument_seeds=2,workforce_permission_min_delta=-.01,university_full_permission=1.,correctness=True),
        pilot_gate=dict(permission_edocument_gain=.01,permission_edocument_gain_vs_U='positive',positive_edocument_seeds=4,workforce_permission_min_delta=-.01,university_full_permission=1.,correctness=True),
        quality_cells_per_stage=162,max_quality_cells=324,
        fresh_seed_allocation='First six unused/unreserved from31029, scan only after dev passes',
        normalization='Native shared pool warm-up3/freeze; one calibrator per stream, no source-specific bounds',
        timing='Conditional V pilot gate; 3profiles x first3 new seeds x3domains tail x(1warm+7measure)=216 serial; exact review order/outcomes and policies match quality',
        cache_lanes=['algorithm','evaluation','reviewer_truth'],aggregation='Mean strategies within seed then mean six seeds; pooled separate',
        confidence='Exploratory paired seed bootstrap10000,RNG42',confirmation=False,default_changed=False,workflow_adopted=False)
    p=out/'study_design.json'
    if p.exists():assert stable(json.loads(p.read_text()))==stable(x)
    else:write_json(p,x)
    write_json(out/'input_hashes.json',dict(datasets={ds:sha_file(ROOT/'datasets/abac-datasets'/f'{ds}.abac') for ds in DOMAINS},
        fixture_sha256=sha_file(ROOT.parent/'fixtures/regression.json.gz'),prior_manifest_sha256=sha_file(PRIOR/'manifest.json')))


def freeze_dev(out,m):
    assert json.loads((out/'preflight_audit.json').read_text())['source_sha256']==m['source_sha256']
    payload=dict(source_sha256=m['source_sha256'],source_files=m['source_files'],design_sha256=sha_file(out/'study_design.json'),
        dev_seeds=DEV_SEEDS,locked_before_dev=True)
    p=out/'dev_protocol.json'
    if p.exists():assert json.loads(p.read_text())==payload
    else:write_json(p,payload)


def reserve(output,workspace):
    path=output/'seed_registry.json'
    if path.exists():return json.loads(path.read_text())
    assert json.loads((output/'dev_decision.json').read_text())['proceed']
    occupied=set();observed=set();scanned=[];errors=[]
    def extract(value,key=''):
        if isinstance(value,dict):
            for k,v in value.items():extract(v,str(k))
        elif isinstance(value,list):
            for v in value:extract(v,key)
        elif 'seed' in key.lower() and isinstance(value,int) and not isinstance(value,bool):occupied.add(value)
    for root in [workspace/'reviews',workspace/'policy-mining-ewm-ahp/outputs',workspace/'policy-mining-ewm-ahp/docs']:
        for here,dirs,files in os.walk(root):
            dirs[:]=[d for d in dirs if d not in {'.git','node_modules','__pycache__','source_snapshots','source','datasets','.research-venv','.venv'}]
            if Path(here)==output or output in Path(here).parents:dirs[:]=[];continue
            for name in files:
                q=Path(here)/name;numbers=set(map(int,re.findall(r'(?:_s|seed[_-])(\d+)',name)));occupied|=numbers;observed|=numbers
                try:
                    if name=='run_inventory.csv':
                        vals={int(r['seed']) for r in csv.DictReader(q.open()) if r.get('seed')};occupied|=vals;observed|=vals;scanned.append(str(q.relative_to(workspace)))
                    elif name.endswith('.json') and (name=='summary.json' or any(w in name.lower() for w in ['manifest','protocol','registry','selection','split','plan','completion'])) and q.stat().st_size<=8_000_000:
                        data=json.loads(q.read_text());extract(data)
                        if name=='summary.json' and isinstance(data,dict) and isinstance(data.get('seed'),int):observed.add(data['seed'])
                        scanned.append(str(q.relative_to(workspace)))
                except (OSError,ValueError,csv.Error) as error:errors.append((str(q),str(error)))
    assert not errors,errors[:5]
    chosen=[];seed=31029
    while len(chosen)<6:
        if seed not in occupied:chosen.append(seed)
        seed+=1
    result=dict(recorded_at_utc=now(),pilot_seeds=chosen,used_or_reserved_seeds=sorted(occupied),observed_seed_ids=sorted(observed),
        scanned_files=scanned,scan_sha256=stable(dict(occupied=sorted(occupied),files=sorted(scanned))),fresh_logs_generated=False)
    write_json(path,result);return result


def freeze(out,m):
    assert json.loads((out/'dev_decision.json').read_text())['proceed']
    registry=reserve(out,WORKSPACE)
    assert not set(registry['pilot_seeds'])&set(range(31001,31029))
    payload=dict(source_sha256=m['source_sha256'],source_files=m['source_files'],pilot_seeds=registry['pilot_seeds'],
        design_sha256=sha_file(out/'study_design.json'),registry_sha256=sha_file(out/'seed_registry.json'),
        dev_decision_sha256=sha_file(out/'dev_decision.json'),locked_before_new_log_generation=True)
    p=out/'pilot_protocol.json'
    if p.exists():assert json.loads(p.read_text())==payload
    else:write_json(p,payload)
    print('PILOT FROZEN',registry['pilot_seeds'],m['source_sha256'],flush=True)


def timing(out,m):
    global TRACE
    path=out/'pilot_decision.json'
    if not path.exists() or not json.loads(path.read_text())['eligible']:
        write_json(out/'timing_skipped.json',dict(reason='Main comparison did not pass pilot gate',runs=0));return
    TRACE=False;study=legacy.Study(out,m);rng=random.Random(42);rows=[];warm=[]
    seeds=json.loads((out/'seed_registry.json').read_text())['pilot_seeds'][:3]
    quality_rows=json.loads((out/'raw_pilot_index.json').read_text())['rows']
    def checked(stage,ds,s,p,rep=0):
        row=run_one(study,stage,ds,s,p,'tail',repetition=rep)
        ref=next(r for r in quality_rows if (r['dataset'],r['seed'],r['strategy'],r['method'])==(ds,s,'tail',p))
        for artifact in ['batch_policies.json','review_sequence.json']:
            assert json.loads((out/row['folder']/artifact).read_text())==json.loads((out/ref['folder']/artifact).read_text())
        row['exact_review_sequence_matches_quality']=True
        return row
    for ds in DOMAINS:
        for s in seeds:
            ps=list(PROFILES);rng.shuffle(ps)
            for p in ps:warm.append(checked('timing_warmup',ds,s,p))
            for rep in range(7):
                ps=list(PROFILES);rng.shuffle(ps)
                for p in ps:rows.append(checked('timing',ds,s,p,rep))
    TRACE=True;assert len(warm)==27 and len(rows)==189
    write_json(out/'timing_index.json',dict(rows=rows,warmups=warm,serial=True,repeats=7,random_order_RNG42=True,
        diagnostic_trace_exports=False,intrinsic_frozen_Q_trace_still_built=True))
    timing_analysis(out,rows)


def finish(out,m):
    report(out);source_unchanged(m)
    for p,h in json.loads((out/'protected_inputs.json').read_text())['files'].items():assert sha_file(Path(p))==h,p
    write_json(out/'delivery_audit.json',dict(status='passed',source_sha256=m['source_sha256'],source_and_protected_inputs_unchanged=True,
        default_changed=False,workflow_adopted=False,no_confirmation=True))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--phase',choices=['all','preflight','dev','freeze','pilot','timing','report'],default='all')
    p.add_argument('--output',type=Path,default=OUTPUT);p.add_argument('--workers',type=int,default=4)
    args=p.parse_args();assert os.environ.get('PYTHONHASHSEED')=='0';out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    protect(out)
    for name in ['dev_protocol.json','pilot_protocol.json']:
        if (out/name).exists():source_unchanged(json.loads((out/name).read_text()))
    m=manifest(out);design(out);activate()
    phases=['preflight','dev','freeze','pilot','timing','report'] if args.phase=='all' else [args.phase]
    for phase in phases:
        if phase=='preflight':
            if (out/'preflight_audit.json').exists():assert json.loads((out/'preflight_audit.json').read_text())['source_sha256']==m['source_sha256']
            else:preflight(out,m,args.workers)
        elif phase=='dev':freeze_dev(out,m);quality(out,m,'dev',DEV_SEEDS,args.workers)
        elif phase in ['freeze','pilot']:
            d=out/'dev_decision.json'
            if not d.exists() or not json.loads(d.read_text())['proceed']:
                write_json(out/'pilot_skipped.json',dict(reason='Main dev gate failed',quality_cells=0,new_seeds_reserved=False));continue
            if phase=='freeze':freeze(out,m)
            else:quality(out,m,'pilot',json.loads((out/'pilot_protocol.json').read_text())['pilot_seeds'],args.workers)
        elif phase=='timing':timing(out,m)
        elif phase=='report':finish(out,m)


if __name__=='__main__':main()
