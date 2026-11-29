"""Frozen 2x2 pilot on the existing log workflow; no confirmation or default change."""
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
from src.incremental.candidates import generate_candidates
from src.incremental.policy import SemanticCache
from src.incremental.replay import tape_hash
from recovery_observation import observe
from workflow_pilot_analysis import write_gz,reference,normalize_row,analyze,report,timing_analysis

PROFILES=['M0','N','P-all','N+P-all']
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
    candidate=base.candidate
    if profile in {'N','N+P-all'}:candidate=replace(candidate,recalibration_interval=1)
    if profile in {'P-all','N+P-all'}:candidate=replace(candidate,partition_seed_mode='all')
    return replace(base,candidate=candidate,completion_trace=TRACE)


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
    checks=[]
    for s in snapshots:
        cache=SemanticCache();pools={'M0':s['pool']}
        for p in PROFILES[1:]:
            pools[p]=generate_candidates(s['index'],s['graph'],s['users'],s['objects'],s['policy'],s['records'],
                current_batch=s['batch'],config=config(dataset,p).candidate,semantic_cache=cache)
        scopes={p:canonical_scope(pool,s['users'],s['objects'],cache) for p,pool in pools.items()}
        assert scopes['M0']==scopes['N'],('N changed generator Sem',dataset,s['batch'])
        assert scopes['P-all']==scopes['N+P-all'],('N changed partition Sem',dataset,s['batch'])
        checks.append(dict(batch=s['batch'],M0_N_exact=True,Pall_NPall_exact=True,
            scope_fingerprints={p:stable(v) for p,v in scopes.items()},
            unique_semantics={p:len(v) for p,v in scopes.items()},
            observed_input_sha256=stable(dict(index={a:[(sorted(b.users),sorted(b.resources)) for b in sorted(bs,key=lambda b:(tuple(sorted(b.users)),tuple(sorted(b.resources))))] for a,bs in sorted(s['index'].items())},
                policy=[asdict(r) for r in s['policy']],records=[{k:v for k,v in asdict(r).items() if k!='ground_truth_label'} for r in s['records']]))))
    result=dict(status='passed',snapshots=len(checks),pair_checks=2*len(checks),generator_cells=4*len(checks),checks=checks,
        scope='Observable-only common M0 inputs; no reference labels or extra reviewer calls in the generator comparison')
    write_json(folder/'common_input_verification.json',result);return result


def expected_folder(output,m,stage,ds,seed,profile,strategy,maintenance,repetition):
    spec=dict(stage=stage,dataset=ds,seed=seed,method=profile,strategy=strategy,diagnostics=False,
        maintenance=maintenance,repetition=repetition,total=960,holdouts=2,batch_size=120,exposure=None)
    return output/'runs'/stage/m['source_sha256'][:12]/stable(spec)[:16]


def run_one(study,stage,ds,seed,profile,strategy,maintenance='local',repetition=0,capture=False):
    global CAPTURE_COMMON,LAST
    CAPTURE_COMMON=capture;LAST=None
    folder=expected_folder(study.output,study.m,stage,ds,seed,profile,strategy,maintenance,repetition)
    required=['ranking_trace.json.gz','evaluation_reference.json.gz'] if TRACE else []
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
        row['observation_seconds']=LAST.observation_seconds
        if capture:common_check(LAST.common_snapshots,folder,ds)
    assert all((folder/name).exists() for name in required),('Missing sidecars',folder)
    if stage=='pilot':normalize_row(study.output,row)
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
    checks=[c for g in groups for c in g['checks']];assert len(checks)==36
    write_json(output/'local_global_verification.json',dict(status='passed',source_sha256=m['source_sha256'],pairs=36,checks=checks))
    common=[g['common'] for g in groups]
    assert sum(c['snapshots'] for c in common)==72
    write_json(output/'common_input_verification.json',dict(status='passed',source_sha256=m['source_sha256'],snapshots=72,pair_checks=144,generator_cells=288,cases=common))
    print('PREFLIGHT PASSED:54 baseline,36 local/global,144 common-input pair checks',flush=True)


def reserve(output,workspace):
    path=output/'seed_registry.json'
    if path.exists():return json.loads(path.read_text())
    source=workspace/'reviews/log-specialization-pilot-20261028'
    prior=json.loads((source/'seed_registry.json').read_text())
    old_completed=json.loads((source/'completion.json').read_text())
    candidates=prior['pilot_seeds'];assert len(candidates)==6
    all_used=set();outside_family=set();observed=set();scanned=[];errors=[]
    def family(p):return str(p.relative_to(workspace)).startswith('reviews/log-specialization-pilot-20261028')
    def extract(x,found,key=''):
        if isinstance(x,dict):
            for k,v in x.items():extract(v,found,str(k))
        elif isinstance(x,list):
            for value in x:extract(value,found,key)
        elif 'seed' in key.lower() and isinstance(x,int) and not isinstance(x,bool):found.add(x)
    for root in [workspace/'reviews',workspace/'policy-mining-ewm-ahp/outputs',workspace/'policy-mining-ewm-ahp/docs']:
        for here,dirs,files in os.walk(root):
            dirs[:]=[d for d in dirs if d not in {'.git','node_modules','__pycache__','source_snapshots','source','datasets','.research-venv','.venv'}]
            if Path(here)==output or output in Path(here).parents:dirs[:]=[];continue
            for name in files:
                p=Path(here)/name
                numbers=set(map(int,re.findall(r'(?:_s|seed[_-])(\d+)',name)))
                all_used|=numbers;observed|=numbers
                if not family(p):outside_family|=numbers
                try:
                    if name=='run_inventory.csv':
                        vals={int(r['seed']) for r in csv.DictReader(p.open()) if r.get('seed')}
                        observed|=vals;all_used|=vals
                        if not family(p):outside_family|=vals
                        scanned.append(str(p.relative_to(workspace)))
                    elif name.endswith('.json') and (name=='summary.json' or any(w in name.lower() for w in ['manifest','protocol','registry','selection','split','plan','completion'])) and p.stat().st_size<=8_000_000:
                        data=json.loads(p.read_text());found=set();extract(data,found);all_used|=found
                        if not family(p):outside_family|=found
                        if name=='summary.json' and isinstance(data,dict) and isinstance(data.get('seed'),int):observed.add(data['seed'])
                        scanned.append(str(p.relative_to(workspace)))
                except (ValueError,OSError,csv.Error) as error:errors.append((str(p),str(error)))
    assert not errors,errors[:5]
    transferable=old_completed['new_quality_cells']==0 and not (set(candidates)&(outside_family|observed))
    if transferable:chosen=candidates
    else:
        chosen=[];i=31023
        while len(chosen)<6:
            if i not in all_used:chosen.append(i)
            i+=1
    registry=dict(recorded_at_utc=now(),pilot_seeds=chosen,used_or_reserved_seeds=sorted(all_used),
        observed_seed_ids=sorted(observed),scanned_files=scanned,
        registry_hash=stable(dict(used=sorted(all_used),observed=sorted(observed),files=sorted(scanned))),
        transfer_used=transferable,source_registry_sha256=sha_file(source/'seed_registry.json'),new_logs_generated_at_reservation=False)
    write_json(path,registry)
    write_json(output/'seed_transfer.json',dict(recorded_at_utc=now(),transferred=transferable,
        source_study=str(source),source_registry_sha256=sha_file(source/'seed_registry.json'),
        source_completion_sha256=sha_file(source/'completion.json'),source_quality_cells=old_completed['new_quality_cells'],
        requested=candidates,allocated=chosen,foreign_reservations_or_observations=sorted(set(candidates)&(outside_family|observed)),
        old_registry_modified=False,reason='Transfer unused reservations from stopped S pilot' if transferable else 'Fallback to first six unobserved/unreserved IDs from31023'))
    return registry


def protect(output,workspace):
    path=output/'protected_inputs.json'
    if path.exists():return
    project=workspace/'policy-mining-ewm-ahp'
    files=[p for part in ['src','tests','experiments'] for p in (project/part).rglob('*') if p.is_file() and '__pycache__' not in p.parts and '.pytest_cache' not in p.parts and p.name!='run_log_workflow_recovery_pilot.py']
    for root in [workspace/'reviews/log-completion-20261027',workspace/'reviews/log-specialization-pilot-20261028']:
        files.extend(p for p in root.iterdir() if p.is_file())
    files.extend([Path('/home/hi3phan/Downloads/Incremental Attribute-Based Access Control Policy.docx'),project/'docs/figures/log-workflow-publication-20261026/ABAC_Log_Workflow_Publication.drawio'])
    assert all(p.exists() for p in files)
    write_json(path,dict(recorded_at_utc=now(),files={str(p):sha_file(p) for p in files}))


def manifest(output,registry):
    m=legacy.manifest(output)
    m.update(protocol='log-workflow-recovery-pilot-v1',dev_seeds=registry['pilot_seeds'],confirmation_seeds=[],test_seeds=[],
        historical_verification_seeds=[601,602,31001],scope='Existing M0 workflow; configuration-only normalization/partition2x2',
        normalization_warmup='Inherited per-call normalization before warmup; persistent per-batch bounds after warmup')
    write_json(output/'manifest.json',m);write_json(output/'manifests'/(m['source_sha256']+'.json'),m);return m


def design(output,registry):
    payload=dict(protocol='log-workflow-recovery-pilot-v1',pilot_seeds=registry['pilot_seeds'],profiles=PROFILES,
        domains=DOMAINS,strategies=STRATEGIES,events=960,batch=120,K=10,holdouts_requested=2,weighting='ahp',
        configurations={ds:{p:asdict(config(ds,p)) for p in PROFILES} for ds in DOMAINS},
        N_definition=dict(candidate_recalibration_interval=1,warmup_batches=3,
            within_batch_bounds='Held after warmup; before warmup unchanged inherited per-call behavior',AHP_matrix_changed=False),
        primary='edocument target_coverage_micro: mean strategy within seed then mean6seeds',
        eligibility=dict(min_gain=.01,min_positive_seeds=4,guard_metrics=['full','permission','RP'],
            guards='Means nondecreasing vs M0 in every domain; mean RMST nonincreasing in every domain'),
        selection='Highest eDocument permission, then full, then equally weighted domain RP, then N/P-all/N+P-all',
        CI='Paired seed percentile bootstrap10000,RNG42; exploratory, not simultaneous or confirmatory',
        quality_cells=216,timing='Conditional; one selected vs M0,3first seeds,tail,3domains,1warmup+7repeat=144runs',
        default_changed=False,workflow_changed=False,validation=False,confirmation=False)
    path=output/'study_design.json'
    if path.exists():assert stable(json.loads(path.read_text()))==stable(payload),'Design changed'
    else:write_json(path,payload)
    return payload


def freeze(output,m,registry):
    for name in ['regression_audit.json','local_global_verification.json','common_input_verification.json']:
        d=json.loads((output/name).read_text());assert d['status']=='passed' and d['source_sha256']==m['source_sha256']
    payload=dict(recorded_at_utc=now(),source_sha256=m['source_sha256'],source_files=m['source_files'],
        design_sha256=sha_file(output/'study_design.json'),seed_registry_sha256=sha_file(output/'seed_registry.json'),
        pilot_seeds=registry['pilot_seeds'],configurations=design(output,registry)['configurations'],
        fresh_inputs_generated_before_freeze=False)
    path=output/'pilot_protocol.json'
    if path.exists():
        old=json.loads(path.read_text())
        assert all(stable(old[k])==stable(payload[k]) for k in payload if k!='recorded_at_utc')
    else:write_json(path,payload)
    print('FROZEN before fresh log generation',m['source_sha256'],registry['pilot_seeds'],flush=True)


def quality_case(task):
    output,m,ds,seed,st=task;study=legacy.Study(Path(output),m);rows=[]
    for p in PROFILES:rows.append(run_one(study,'pilot',ds,seed,p,st))
    fingerprints={(r['request_sha256'],r['dataset_sha256'],stable(r['changes'])) for r in rows}
    assert len(fingerprints)==1,('Unpaired inputs',ds,seed,st)
    return rows


def pilot(output,m,registry,workers):
    f=json.loads((output/'pilot_protocol.json').read_text());assert f['source_sha256']==m['source_sha256']
    tasks=[(str(output),m,ds,s,st) for ds in DOMAINS for s in registry['pilot_seeds'] for st in STRATEGIES]
    write_json(output/'plans/pilot.json',dict(recorded_at_utc=now(),source_sha256=m['source_sha256'],
        logical_cells=216,groups=[dict(dataset=ds,seed=s,strategy=st,profiles=PROFILES) for _,_,ds,s,st in tasks]))
    groups=parallel(quality_case,tasks,workers);rows=[r for g in groups for r in g];assert len(rows)==216
    write_json(output/'raw_pilot_index.json',dict(source_sha256=m['source_sha256'],rows=rows))
    print('QUALITY MATRIX COMPLETE:216 cells',flush=True)


def timing(output,m,registry):
    decision=json.loads((output/'default_decision.json').read_text());chosen=decision['selected_for_timing']
    if chosen is None:
        write_json(output/'timing_skipped.json',dict(reason='No profile passed all locked quality gates',warmups=0,measurements=0));return
    global TRACE
    TRACE=False;study=legacy.Study(output,m);rows=[];warm=[];rng=random.Random(42)
    quality=json.loads((output/'raw_pilot_index.json').read_text())['rows']
    for ds in DOMAINS:
        for s in registry['pilot_seeds'][:3]:
            profiles=['M0',chosen];rng.shuffle(profiles)
            for p in profiles:warm.append(run_one(study,'timing_warmup',ds,s,p,'tail'))
            for repeat in range(7):
                profiles=['M0',chosen];rng.shuffle(profiles)
                for p in profiles:
                    row=run_one(study,'timing',ds,s,p,'tail',repetition=repeat)
                    reference_row=next(r for r in quality if (r['dataset'],r['seed'],r['strategy'],r['method'])==(ds,s,'tail',p))
                    a=json.loads((output/row['folder']/'batch_policies.json').read_text());b=json.loads((output/reference_row['folder']/'batch_policies.json').read_text())
                    assert stable(a)==stable(b),'Timing output changed'
                    rows.append(row)
    TRACE=True;assert len(rows)==126 and len(warm)==18
    write_json(output/'timing_index.json',dict(rows=rows,warmups=warm,serial=True,trace=False,repeats=7,
        scope='Three first pilot seeds/tail only; separate from all-strategy quality cohort'))
    timing_analysis(output,rows)


def finish(output,m,workspace):
    report(output)
    protected=json.loads((output/'protected_inputs.json').read_text())
    assert all(sha_file(Path(p))==digest for p,digest in protected['files'].items()),'Protected input changed'
    baseline=json.loads((ROOT.parent/'BASELINE.json').read_text())
    origin=workspace/baseline['origin']
    assert all(sha_file(origin/name)==digest for name,digest in baseline['files'].items()),'Original log implementation changed'
    # The complete engine is byte-identical; only drivers/tests/observation are new.
    assert all(sha_file(ROOT/name.removeprefix('source/'))==digest for name,digest in baseline['files'].items() if name.startswith('source/src/'))
    decision=json.loads((output/'default_decision.json').read_text())
    write_json(output/'completion.json',dict(status='pilot_complete',completed_at_utc=now(),source_sha256=m['source_sha256'],
        quality_cells=216,selected_for_independent_confirmation=decision['selected_for_timing'],
        default_changed=False,workflow_changed=False,validation_run=False,confirmation_run=False,
        original_engine_byte_identical=True,protected_inputs_unchanged=True,report_sha256=sha_file(output/'BAO_CAO_PILOT.md')))
    print('PILOT COMPLETE; selected:',decision['selected_for_timing'],'; M0 unchanged',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase',choices=['all','preflight','freeze','pilot','analyze','timing','report'],default='all')
    p.add_argument('--output',type=Path,required=True);p.add_argument('--workspace',type=Path,required=True);p.add_argument('--workers',type=int,default=4)
    a=p.parse_args();output=a.output.resolve();workspace=a.workspace.resolve();assert os.environ.get('PYTHONHASHSEED')=='0'
    output.mkdir(parents=True,exist_ok=True);protect(output,workspace)
    frozen=output/'pilot_protocol.json'
    if frozen.exists():
        f=json.loads(frozen.read_text());assert all(sha_file(ROOT/name)==digest for name,digest in f['source_files'].items()),'Frozen source changed'
    registry=reserve(output,workspace);m=manifest(output,registry);design(output,registry);activate()
    phases=['preflight','freeze','pilot','analyze','timing','report'] if a.phase=='all' else [a.phase]
    if a.phase=='all' and frozen.exists():phases=[x for x in phases if x not in {'preflight','freeze'}]
    for phase in phases:
        if phase=='preflight':preflight(output,m,a.workers)
        elif phase=='freeze':freeze(output,m,registry)
        elif phase=='pilot':pilot(output,m,registry,a.workers)
        elif phase=='analyze':
            rows=json.loads((output/'raw_pilot_index.json').read_text())['rows'];assert len(rows)==216
            analyze(output,rows)
        elif phase=='timing':timing(output,m,registry)
        elif phase=='report':finish(output,m,workspace)


if __name__=='__main__':main()
