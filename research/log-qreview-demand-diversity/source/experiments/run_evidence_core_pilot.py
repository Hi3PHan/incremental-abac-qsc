"""Frozen evidence-admission core pilot on the original log workflow; no confirmation or default change."""
from __future__ import annotations
import argparse
from collections import defaultdict
from copy import deepcopy
from dataclasses import asdict,replace
from datetime import datetime,timezone
import concurrent.futures
import csv,gzip,hashlib,json,multiprocessing,os,random,re,shutil,statistics,subprocess,sys,time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'experiments')]
import run_recovery_study as legacy
from run_revision import write_json,write_csv,sha_file,serial
from src.incremental.pipeline import IncrementalExperiment
from src.incremental.candidates import generate_candidates,rank_candidates
from src.incremental.policy import SemanticCache
from src.incremental.replay import tape_hash
from recovery_observation import observe
from evidence_core_analysis import write_gz,reference,normalize_row,analyze,report,timing_analysis

PROFILES=['M0','E']
DEV_SEEDS=list(range(31001,31007))
DOMAINS=['university','workforce','edocument']
STRATEGIES=['tail','diverse','random']
RC='efficient_simplified_generalize_compact'
M0={'university':'seed_partition','workforce':RC,'edocument':RC}
ORIGINAL_CONFIG=legacy.study_config
TRACE=True
CAPTURE_COMMON=False
LAST=None


def stable(x):return legacy.stable_hash(x)
def now():return datetime.now(timezone.utc).isoformat()


def config(dataset,profile,diagnostics=False):
    base=ORIGINAL_CONFIG(dataset,M0[dataset] if profile in PROFILES else profile,diagnostics)
    return replace(base,mining_evidence_mode='initial_gap' if profile=='E' else 'current_deny',completion_trace=TRACE)



class ObservedExperiment(IncrementalExperiment):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        global LAST
        LAST=self
        self.ranking_observations=[];self.common_snapshots=[];self.observation_seconds=0.
    def run(self):
        with observe(self,capture=CAPTURE_COMMON):return super().run()


def activate():
    legacy.study_config=config
    legacy.IncrementalExperiment=ObservedExperiment


def canonical_scope(pool,users,objects,cache):
    return sorted({stable(sorted(cache.rule(c.rule,users,objects))) for c in pool})


def common_check(snapshots,folder,dataset):
    # Evidence mode changes admission, never the generator or scoring formulas.
    checks=[]
    def features(pool):
        return [dict(candidate_id=c.candidate_id,key=c.rule.canonical_key,raw=(c.demand_coverage,c.reliability,c.support,c.stability,c.diversity),score=c.score,weights=c.scoring_weights,normalized=c.scoring_values) for c in pool]
    for snap in snapshots:
        pools={}
        for profile in PROFILES:
            pool=generate_candidates(snap['index'],snap['graph'],snap['users'],snap['objects'],snap['policy'],snap['records'],
                current_batch=snap['batch'],config=config(dataset,profile).candidate,semantic_cache=SemanticCache())
            pools[profile]=rank_candidates(pool,config(dataset,profile).candidate,calibrator=deepcopy(snap['calibrator_before_initial']),current_batch=snap['batch'])
        assert stable(features(pools['M0']))==stable(features(pools['E']))==stable(features(snap['initial_ranked_pool']))
        checks.append(dict(batch=snap['batch'],generator_and_AHP_equal_on_same_evidence=True,ranking_sha256=stable(features(pools['M0']))))
    result=dict(status='passed',snapshots=len(checks),pair_checks=len(checks),checks=checks)
    write_json(folder/'common_input_verification.json',result);return result


def expected_folder(output,m,stage,ds,seed,profile,strategy,maintenance,repetition):
    spec=dict(stage=stage,dataset=ds,seed=seed,method=profile,strategy=strategy,diagnostics=False,
        maintenance=maintenance,repetition=repetition,total=960,holdouts=2,batch_size=120,exposure=None)
    return output/'runs'/stage/m['source_sha256'][:12]/stable(spec)[:16]


def run_one(study,stage,ds,seed,profile,strategy,maintenance='local',repetition=0,capture=False):
    global CAPTURE_COMMON,LAST
    CAPTURE_COMMON=capture;LAST=None
    folder=expected_folder(study.output,study.m,stage,ds,seed,profile,strategy,maintenance,repetition)
    required=['ranking_trace.json.gz','evaluation_reference.json.gz','evidence_trace.json.gz','evidence_stats.json'] if TRACE else ['evidence_stats.json']
    if capture:required.append('common_input_verification.json')
    if (folder/'summary.json').exists() and any(not (folder/name).exists() for name in required):
        archive=study.output/'incomplete_attempts'/stage/(folder.name+'_'+str(time.time_ns()))
        archive.parent.mkdir(parents=True,exist_ok=True);shutil.move(str(folder),archive)
        write_json(archive/'resume_reason.json',dict(reason='Incomplete sidecar export; rerun same frozen input, never counted as an independent replica',at_utc=now()))
    row=study.run(stage,ds,seed,profile,strategy=strategy,maintenance=maintenance,repetition=repetition,timeout=420)
    assert row['status']=='completed',row
    folder=study.output/row['folder']
    if LAST is not None and TRACE:
        write_gz(folder/'ranking_trace.json.gz',LAST.ranking_observations)
        write_gz(folder/'evaluation_reference.json.gz',reference(LAST))
        write_gz(folder/'evidence_trace.json.gz',LAST.evidence_history)
        row['observation_seconds']=LAST.observation_seconds
        if capture:common_check(LAST.common_snapshots,folder,ds)
    if LAST is not None:
        write_json(folder/'evidence_stats.json',LAST.evidence_stats)
        row['evidence_stats']=LAST.evidence_stats
    assert all((folder/name).exists() for name in required),('Missing sidecars',folder)
    if stage in {'dev','pilot'}:normalize_row(study.output,row)
    row['artifact_hashes']={p.name:sha_file(p) for p in folder.iterdir() if p.is_file() and p.name not in {'summary.json','failure.json'}}
    write_json(folder/'summary.json',row)
    return row


def parallel(fn,tasks,workers):
    result=[]
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('fork')) as pool:
        remaining=iter(tasks);jobs=set()
        for _ in range(workers):
            task=next(remaining,None)
            if task is not None:jobs.add(pool.submit(fn,task))
        while jobs:
            done,_=concurrent.futures.wait(jobs,return_when=concurrent.futures.FIRST_COMPLETED)
            for future in done:
                jobs.remove(future);result.append(future.result())
                task=next(remaining,None)
                if task is not None:jobs.add(pool.submit(fn,task))
    return result


def baseline_case(task):
    output,m,case=task;study=legacy.Study(Path(output),m);old=case['summary']
    row=run_one(study,'baseline_regression',old['dataset'],old['seed'],old['method'],old['strategy'])
    for key in ['heldout_recovery_rate','target_coverage_macro','target_coverage_micro','final_policy_wsc','total_reviewed','total_approved']:
        assert row[key]==old[key],('baseline mismatch',key,row)
    assert stable(json.loads((Path(output)/row['folder']/'batch_policies.json').read_text()))==stable(case['batch_policies'])
    return dict(dataset=old['dataset'],seed=old['seed'],strategy=old['strategy'],method=old['method'],folder=row['folder'],status='passed')


def global_case(task):
    output,m,ds,st=task;study=legacy.Study(Path(output),m);checks=[];common=None
    for p in PROFILES:
        a=run_one(study,'local_verification',ds,31001,p,st,capture=p=='M0')
        b=run_one(study,'global_verification',ds,31001,p,st,maintenance='global_recompute')
        load=lambda r:json.loads((Path(output)/r['folder']/'batch_policies.json').read_text())
        assert stable(load(a))==stable(load(b)),('local/global mismatch',ds,st,p)
        for key in ['heldout_recovery_rate','target_coverage_micro','total_reviewed','total_approved']:assert a[key]==b[key]
        checks.append(dict(dataset=ds,seed=31001,strategy=st,profile=p,local_folder=a['folder'],global_folder=b['folder'],all_batch_policies_exact=True))
        if p=='M0':common=json.loads((Path(output)/a['folder']/'common_input_verification.json').read_text())
    return dict(checks=checks,common=common)


def preflight(output,m,workers):
    with (output/'unit_tests.log').open('w') as f:
        result=subprocess.run([sys.executable,'-m','unittest','discover','-s','tests','-v'],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
    assert result.returncode==0,'Unit tests failed'
    with gzip.open(ROOT.parent/'fixtures/regression.json.gz','rt') as f:fixture=json.load(f)
    cases=parallel(baseline_case,[(str(output),m,c) for c in fixture['cases']],workers)
    keys={(c['dataset'],c['seed'],c['strategy'],c['method']) for c in cases}
    logical=[(ds,s,st,p) for ds in DOMAINS for s in [601,602] for st in STRATEGIES for p in ['M0','selected',RC]]
    for ds,s,st,p in logical:assert (ds,s,st,M0[ds] if p=='M0' else p) in keys
    write_json(output/'regression_audit.json',dict(status='passed',source_sha256=m['source_sha256'],logical_pairs=54,physical_runs=len(cases),checks=cases))
    groups=parallel(global_case,[(str(output),m,ds,st) for ds in DOMAINS for st in STRATEGIES],workers)
    checks=[c for g in groups for c in g['checks']];assert len(checks)==18
    write_json(output/'local_global_verification.json',dict(status='passed',source_sha256=m['source_sha256'],pairs=18,checks=checks))
    common=[g['common'] for g in groups]
    assert sum(c['snapshots'] for c in common)==72
    write_json(output/'common_input_verification.json',dict(status='passed',source_sha256=m['source_sha256'],snapshots=72,pair_checks=72,generator_cells=144,cases=common))
    print('PREFLIGHT PASSED:54 baseline,18 local/global,72 common-input pair checks',flush=True)


def protect(output,workspace):
    path=output/'protected_inputs.json'
    if path.exists():return
    project=workspace/'policy-mining-ewm-ahp'
    files=[p for part in ['src','tests','experiments'] for p in (project/part).rglob('*')
        if p.is_file() and '__pycache__' not in p.parts and '.pytest_cache' not in p.parts and p.name!='run_log_evidence_core_pilot.py']
    for root in [workspace/'reviews/log-completion-20261027',workspace/'reviews/log-specialization-pilot-20261028',workspace/'reviews/log-workflow-recovery-pilot-20261028',workspace/'reviews/log-review-memory-pilot-20261028']:
        files.extend(p for p in root.iterdir() if p.is_file())
    files.extend([Path('/home/hi3phan/Downloads/Incremental Attribute-Based Access Control Policy.docx'),
        project/'docs/figures/log-workflow-publication-20261026/ABAC_Log_Workflow_Publication.drawio'])
    assert all(p.exists() for p in files)
    baseline=json.loads((ROOT.parent/'BASELINE.json').read_text())
    files.extend(workspace/baseline['origin']/name for name in baseline['files'])
    write_json(path,dict(recorded_at_utc=now(),files={str(p):sha_file(p) for p in sorted(set(files))}))


def manifest(output):
    m=legacy.manifest(output)
    m.update(protocol='log-evidence-core-pilot-v1',dev_seeds=DEV_SEEDS,confirmation_seeds=[],test_seeds=[],
        scope='M0 vs P0 anchored structural evidence; current policy retains outstanding-demand/NewAllow roles',
        historical_verification_seeds=[601,602,31001],workflow_changed=False,default_changed=False)
    write_json(output/'manifest.json',m);write_json(output/'manifests'/(m['source_sha256']+'.json'),m)
    return m


def design(output):
    payload=dict(protocol='log-evidence-core-pilot-v1',profiles=PROFILES,dev_seeds=DEV_SEEDS,
        domains=DOMAINS,strategies=STRATEGIES,events=960,batch=120,K=10,holdouts_requested=2,weighting='ahp',
        configurations={ds:{p:asdict(config(ds,p)) for p in PROFILES} for ds in DOMAINS},
        evidence_mode=dict(M0='Actual current-policy Deny admission',E='Frozen public P0 Deny admission; operational decisions unchanged',
            structural='Promoted baseline-gap requests, including currently covered evidence',
            outstanding='Promoted records still denied by current policy',
            truth='P0 denial is unknown authorization evidence; never a confirmed positive/negative label',
            context='Fixed catalogue/P0 and additive policy only; fail explicitly on drift'),
        snapshot_gate='E correct eligible candidates cover residual outside M0 in >=2 eDocument seeds AND mean correct-pool coverage E>M0',
        snapshot_aggregation='Mean nonempty-residual batches per stream, mean strategies per seed, mean six seeds; empty-only streams NA',
        dev_gate=dict(edocument_permission_gain='strictly positive',min_positive_seeds=2,correctness_required=True,quality_guards=False),
        pilot_gate=dict(min_edocument_permission_gain=.01,min_positive_seeds=4,correctness_required=True,quality_guards=False),
        aggregation='Mean strategy within seed then mean six seeds; pooled ratios separate',
        uncertainty='Exploratory paired seed percentile bootstrap10000,RNG42; not confirmation',
        historical_snapshot_count=432,historical_generator_cells=864,max_dev_cells=108,max_pilot_cells=108,
        new_seed_allocation='First six unused/unreserved IDs from31023 after dev passes',
        timing='Conditional on pilot gate; M0/E,three first fresh seeds,tail,three domains;18warmups+126measurements serial',
        confirmation=False,validation=False,default_changed=False,M0_is_historical_comparator_not_qualified_main_workflow=True)
    path=output/'study_design.json'
    if path.exists():assert stable(json.loads(path.read_text()))==stable(payload),'Study design changed'
    else:write_json(path,payload)
    return payload


def freeze_dev(output,m):
    gate=json.loads((output/'historical_snapshot_audit.json').read_text())
    assert gate['gate_passed'],'Snapshot capability gate failed'
    for name in ['regression_audit.json','local_global_verification.json','common_input_verification.json']:
        audit=json.loads((output/name).read_text());assert audit['status']=='passed' and audit['source_sha256']==m['source_sha256']
    payload=dict(recorded_at_utc=now(),source_sha256=m['source_sha256'],source_files=m['source_files'],
        design_sha256=sha_file(output/'study_design.json'),dev_seeds=DEV_SEEDS,
        configurations=design(output)['configurations'],parameters_locked_before_dev=True)
    path=output/'dev_protocol.json'
    if path.exists():
        prior=json.loads(path.read_text());assert all(stable(prior[k])==stable(payload[k]) for k in payload if k!='recorded_at_utc')
    else:write_json(path,payload)


def freeze_snapshot(output,m):
    for name in ['regression_audit.json','local_global_verification.json','common_input_verification.json','evidence_invariance.json']:
        audit=json.loads((output/name).read_text());assert audit['status']=='passed' and audit['source_sha256']==m['source_sha256']
    payload=dict(recorded_at_utc=now(),source_sha256=m['source_sha256'],source_files=m['source_files'],
        design_sha256=sha_file(output/'study_design.json'),input_hashes_sha256=sha_file(output/'input_hashes.json'),
        historical_seeds=DEV_SEEDS,configurations=design(output)['configurations'],parameters_locked_before_snapshot=True)
    path=output/'snapshot_protocol.json'
    if path.exists():
        prior=json.loads(path.read_text());assert all(stable(prior[k])==stable(payload[k]) for k in payload if k!='recorded_at_utc')
    else:write_json(path,payload)


def snapshots(output,m,workers):
    from evidence_snapshot import historical_group,snapshot_summary
    freeze_snapshot(output,m)
    oldroot=ROOT.parents[3]/'reviews/log-completion-20261027'
    oldrows=json.loads((oldroot/'dev_index.json').read_text())['rows']
    selected=[r for r in oldrows if r['method']=='M0' and r['seed'] in DEV_SEEDS and r['dataset'] in DOMAINS]
    assert len(selected)==54
    tasks=[(str(output),m,str(oldroot),r) for r in selected]
    groups=parallel(historical_group,tasks,workers)
    write_json(output/'historical_snapshot_index.json',dict(source_sha256=m['source_sha256'],groups=groups))
    gate=snapshot_summary(groups);assert gate['snapshots']==432 and gate['generator_cells']==864
    write_json(output/'historical_snapshot_audit.json',dict(gate,source_sha256=m['source_sha256']))
    write_csv(output/'historical_snapshot_comparison.csv',[r for g in groups for r in g['rows']])
    print('SNAPSHOT COMPLETE',json.dumps({k:v for k,v in gate.items() if k!='datasets'}),flush=True)


def historical_check(output,row):
    workspace=ROOT.parents[3]
    prior=workspace/'reviews/log-completion-20261027'
    rows=json.loads((prior/'dev_index.json').read_text())['rows']
    old=next(r for r in rows if (r['dataset'],r['seed'],r['strategy'],r['method'])==(row['dataset'],row['seed'],row['strategy'],'M0'))
    assert (row['request_sha256'],row['dataset_sha256'],stable(row['changes']))==(old['request_sha256'],old['dataset_sha256'],stable(old['changes']))
    folder=output/row['folder'];oldfolder=prior/old['folder']
    current=json.loads((folder/'config.json').read_text());current.pop('mining_evidence_mode')
    assert stable(current)==stable(json.loads((oldfolder/'config.json').read_text()))
    assert stable(json.loads((folder/'batch_policies.json').read_text()))==stable(json.loads((oldfolder/'batch_policies.json').read_text()))
    with gzip.open(folder/'operational_trace.json.gz','rt') as f:actual=json.load(f)
    with gzip.open(oldfolder/'operational_trace.json.gz','rt') as f:expected=json.load(f)
    for a,b in zip(actual,expected):
        for k in ['review_order','outcomes','promoted','active','candidates','graph_permissions']:
            assert stable(a[k])==stable(b[k]),('Historical M0 replay mismatch',row['dataset'],row['seed'],row['strategy'],a['batch_id'],k)
    for k in ['total_reviewed','total_approved','heldout_recovery_rate','target_coverage_micro','final_policy_wsc']:assert row[k]==old[k]
    return dict(dataset=row['dataset'],seed=row['seed'],strategy=row['strategy'],status='passed',
        current_folder=row['folder'],historical_folder=str(oldfolder),historical_trace_sha256=sha_file(oldfolder/'operational_trace.json.gz'),
        policy_review_order_outcomes_features_exact=True)


def quality_case(task):
    output,m,stage,ds,seed,st=task;study=legacy.Study(Path(output),m);rows=[];history=None
    for p in PROFILES:
        row=run_one(study,stage,ds,seed,p,st);rows.append(row)
        if stage=='dev' and p=='M0':history=historical_check(Path(output),row)
    assert len({(r['request_sha256'],r['dataset_sha256'],stable(r['changes'])) for r in rows})==1
    return dict(rows=rows,history=history)


def quality(output,m,stage,seeds,workers):
    protocol=json.loads((output/('dev_protocol.json' if stage=='dev' else 'pilot_protocol.json')).read_text())
    assert protocol['source_sha256']==m['source_sha256']
    tasks=[(str(output),m,stage,ds,s,st) for ds in DOMAINS for s in seeds for st in STRATEGIES]
    write_json(output/'plans'/f'{stage}.json',dict(recorded_at_utc=now(),source_sha256=m['source_sha256'],logical_cells=108,
        groups=[dict(dataset=ds,seed=s,strategy=st,profiles=PROFILES) for _,_,_,ds,s,st in tasks]))
    groups=parallel(quality_case,tasks,workers);rows=[r for g in groups for r in g['rows']];assert len(rows)==108
    write_json(output/f'raw_{stage}_index.json',dict(source_sha256=m['source_sha256'],rows=rows))
    if stage=='dev':
        checks=[g['history'] for g in groups];assert len(checks)==54
        write_json(output/'historical_m0_audit.json',dict(status='passed',source_sha256=m['source_sha256'],pairs=54,checks=checks))
    result=analyze(output,rows,stage)
    print(stage.upper(),'COMPLETE:108 cells; decision',json.dumps(result),flush=True)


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
    chosen=[];seed=31023
    while len(chosen)<6:
        if seed not in occupied:chosen.append(seed)
        seed+=1
    result=dict(recorded_at_utc=now(),pilot_seeds=chosen,used_or_reserved_seeds=sorted(occupied),observed_seed_ids=sorted(observed),
        scanned_files=scanned,scan_sha256=stable(dict(occupied=sorted(occupied),files=sorted(scanned))),fresh_logs_generated=False)
    write_json(path,result);return result


def freeze(output,m,workspace):
    dev=json.loads((output/'dev_decision.json').read_text())
    if not dev['proceed']:
        write_json(output/'pilot_skipped.json',dict(reason='Locked dev gate failed',quality_cells=0,new_seeds_reserved=False));return
    registry=reserve(output,workspace)
    payload=dict(recorded_at_utc=now(),source_sha256=m['source_sha256'],source_files=m['source_files'],
        design_sha256=sha_file(output/'study_design.json'),seed_registry_sha256=sha_file(output/'seed_registry.json'),
        pilot_seeds=registry['pilot_seeds'],configurations=design(output)['configurations'],
        dev_decision_sha256=sha_file(output/'dev_decision.json'),fresh_inputs_generated_before_freeze=False)
    path=output/'pilot_protocol.json'
    if path.exists():
        old=json.loads(path.read_text());assert all(stable(old[k])==stable(payload[k]) for k in payload if k!='recorded_at_utc')
    else:write_json(path,payload)
    print('FROZEN before fresh log generation',m['source_sha256'],registry['pilot_seeds'],flush=True)


def timing(output,m):
    decision_path=output/'pilot_decision.json'
    if not decision_path.exists() or not json.loads(decision_path.read_text())['eligible']:
        write_json(output/'timing_skipped.json',dict(reason='Dev or pilot quality gate failed',warmups=0,measurements=0));return
    global TRACE
    TRACE=False;study=legacy.Study(output,m);rows=[];warm=[];rng=random.Random(42)
    registry=json.loads((output/'seed_registry.json').read_text());quality_rows=json.loads((output/'raw_pilot_index.json').read_text())['rows']
    for ds in DOMAINS:
        for seed in registry['pilot_seeds'][:3]:
            profiles=list(PROFILES);rng.shuffle(profiles)
            for profile in profiles:warm.append(run_one(study,'timing_warmup',ds,seed,profile,'tail'))
            for repeat in range(7):
                profiles=list(PROFILES);rng.shuffle(profiles)
                for profile in profiles:
                    row=run_one(study,'timing',ds,seed,profile,'tail',repetition=repeat)
                    ref=next(r for r in quality_rows if (r['dataset'],r['seed'],r['strategy'],r['method'])==(ds,seed,'tail',profile))
                    assert stable(json.loads((output/row['folder']/'batch_policies.json').read_text()))==stable(json.loads((output/ref['folder']/'batch_policies.json').read_text()))
                    rows.append(row)
    TRACE=True;assert len(rows)==126 and len(warm)==18
    write_json(output/'timing_index.json',dict(rows=rows,warmups=warm,serial=True,repeats=7,trace=False))
    timing_analysis(output,rows)


def finish(output,m,workspace):
    report(output)
    protected=json.loads((output/'protected_inputs.json').read_text())
    assert all(sha_file(Path(name))==digest for name,digest in protected['files'].items()),'Protected inputs changed'
    baseline=json.loads((ROOT.parent/'BASELINE.json').read_text());allowed={'source/src/incremental/triage.py','source/src/incremental/pipeline.py'}
    assert all(sha_file(ROOT/name.removeprefix('source/'))==digest for name,digest in baseline['files'].items() if name.startswith('source/src/') and name not in allowed),'Unexpected engine change'
    gate=json.loads((output/'historical_snapshot_audit.json').read_text())
    dev_path=output/'dev_decision.json';dev=json.loads(dev_path.read_text()) if dev_path.exists() else None;pilot_path=output/'pilot_decision.json'
    decision=json.loads(pilot_path.read_text()) if pilot_path.exists() else None
    write_json(output/'completion.json',dict(status='pilot_complete' if decision else 'dev_stop' if dev else 'snapshot_stop',completed_at_utc=now(),
        source_sha256=m['source_sha256'],snapshot_gate_passed=gate['gate_passed'],historical_snapshots=432,generator_cells=864,
        dev_cells=108 if dev else 0,quality_cells=108 if decision else 0,new_quality_cells=108 if decision else 0,
        selected_for_independent_confirmation='E' if decision and decision['eligible'] else None,
        default_changed=False,workflow_changed=False,confirmation_run=False,validation_run=False,
        protected_inputs_unchanged=True,original_default_preserved=True,report_sha256=sha_file(output/'BAO_CAO_PILOT.md')))
    print('EVIDENCE STUDY COMPLETE; snapshot gate=',gate['gate_passed'],'; dev proceed=',dev['proceed'] if dev else None,'; no main workflow adopted',flush=True)


def input_hashes(output):
    payload=dict(dataset_sha256={ds:sha_file(ROOT/'datasets/abac-datasets'/f'{ds}.abac') for ds in DOMAINS},
        baseline_fixture_sha256=sha_file(ROOT.parent/'fixtures/regression.json.gz'))
    path=output/'input_hashes.json'
    if path.exists():
        prior=json.loads(path.read_text());assert all(prior[k]==v for k,v in payload.items())
    else:write_json(path,dict(recorded_at_utc=now(),**payload))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=['all','preflight','snapshot','dev','freeze','pilot','timing','report'],default='all')
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--workspace',type=Path,required=True);parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args();output=args.output.resolve();workspace=args.workspace.resolve();assert os.environ.get('PYTHONHASHSEED')=='0'
    output.mkdir(parents=True,exist_ok=True);protect(output,workspace)
    for name in ['snapshot_protocol.json','dev_protocol.json','pilot_protocol.json']:
        path=output/name
        if path.exists():
            frozen=json.loads(path.read_text());assert all(sha_file(ROOT/n)==h for n,h in frozen['source_files'].items()),'Frozen source changed'
    m=manifest(output);design(output);input_hashes(output);activate()
    phases=['preflight','snapshot','dev','freeze','pilot','timing','report'] if args.phase=='all' else [args.phase]
    if args.phase=='all' and (output/'snapshot_protocol.json').exists():phases.remove('preflight')
    for phase in phases:
        if phase=='preflight':
            preflight(output,m,args.workers)
            from evidence_snapshot import verify_evidence_invariance
            verify_evidence_invariance(output,m)
        elif phase=='snapshot':snapshots(output,m,args.workers)
        elif phase=='dev':
            if not json.loads((output/'historical_snapshot_audit.json').read_text())['gate_passed']:
                write_json(output/'dev_skipped.json',dict(reason='Locked useful-pool gate failed',quality_cells=0));continue
            freeze_dev(output,m);quality(output,m,'dev',DEV_SEEDS,args.workers)
        elif phase in {'freeze','pilot'}:
            path=output/'dev_decision.json'
            if not path.exists() or not json.loads(path.read_text())['proceed']:
                write_json(output/'pilot_skipped.json',dict(reason='Snapshot or dev gate failed',quality_cells=0,new_seeds_reserved=False));continue
            if phase=='freeze':freeze(output,m,workspace)
            else:
                protocol=json.loads((output/'pilot_protocol.json').read_text());quality(output,m,'pilot',protocol['pilot_seeds'],args.workers)
        elif phase=='timing':timing(output,m)
        elif phase=='report':finish(output,m,workspace)


if __name__=='__main__':main()


