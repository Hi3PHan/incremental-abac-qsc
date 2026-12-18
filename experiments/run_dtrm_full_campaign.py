"""Freeze and execute the full programme after pilot gates, one timed job at a time.

The scope index includes every stage even when execution stops at a checkpoint.
The job journal is append-only; failures are retained and are not retried silently.
"""
from __future__ import annotations
import argparse
from collections import Counter
import fcntl
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import sys
from time import perf_counter,sleep
import importlib.metadata
import platform
import psutil
import yaml

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.dtrm_full_schedule import STAGES,local_specs,preview,cohort
from experiments.run_research import fingerprint,algorithm_fingerprint,atomic_json,summary_record
from experiments.run_dtrm_campaign import exact_pilot_gate,incremental_gate
from experiments.validate_research_sources import entries,semantic_fingerprint
from src.research.baselines import run_process


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def controller_hash():
    paths=[Path(__file__),ROOT/'experiments/dtrm_full_schedule.py',
           ROOT/'experiments/validate_dtrm_policy_exports.py',
           ROOT/'experiments/nativecheck/ResearchOutputCheck.java',
           ROOT/'experiments/run_dtrm_campaign.py']
    digest=hashlib.sha256()
    for path in paths:digest.update(path.name.encode());digest.update(path.read_bytes())
    return digest.hexdigest()


def native_software_hash():
    digest=hashlib.sha256()
    extensions={'.java','.py','.pyx','.pxd','.c','.cpp','.h','.patch','.diff','.conf','.jar'}
    for path in sorted((ROOT/'vendor/research').rglob('*')):
        if path.is_file() and path.suffix in extensions:
            digest.update(str(path.relative_to(ROOT)).encode());digest.update(path.read_bytes())
    return digest.hexdigest()


def pilot_gate(pilot):
    """Recompute gates from actual jobs; a stale status file is not sufficient."""
    counts={};code=fingerprint();audit=ROOT/'outputs/research/dtrm_audit'
    audits=json.loads((audit/'results.json').read_text())
    trees=[r for r in audits if r['spec']['stage']=='tree']
    matrices={}
    for row in trees:
        if row['status']!='completed' or row.get('fp')!=0 or row.get('fn')!=0:
            raise ValueError('native split audit has an incomplete or inexact tree')
        matrices.setdefault(row['spec']['dataset'],set()).add(tuple(row['matrix_fingerprints']))
    if len(trees)!=60 or len(matrices)!=5 or any(len(v)!=1 for v in matrices.values()):
        raise ValueError('native audit count or fixed-matrix gate failed')
    features=json.loads((pilot/'feature_gate.json').read_text())
    if len(features)!=5 or any(r['status']!='matched' for r in features):
        raise ValueError('five native feature equivalence gates are required')
    for stage,expected in [('pilot_quality',22),('pilot_dynamic',384)]:
        folder=pilot/stage;m=json.loads((folder/'manifest.json').read_text())
        if m['code_sha256']!=code or m['total_jobs']!=expected or len(m['jobs'])!=expected:
            raise ValueError(f'{stage}: stale code or unexpected scope')
        rows=[]
        for spec in m['jobs']:
            path=folder/'jobs'/spec['job_id']/'result.json'
            row=json.loads(path.read_text())
            if row.get('code_sha256')!=code or row.get('job_id')!=spec['job_id']:
                raise ValueError(f'{stage}: result provenance disagrees')
            if row['status']!='completed':raise ValueError(f'{stage}: incomplete job {spec["job_id"]}')
            if stage=='pilot_dynamic':
                batches=json.loads((path.parent/'batches.json').read_text())
                if len(batches)!=8 or [r['batch'] for r in batches]!=list(range(1,9)):
                    raise ValueError('pilot dynamic must contain all eight batches')
            rows.append(row)
        gate=exact_pilot_gate(rows) if stage=='pilot_quality' else incremental_gate(rows,folder)
        if gate['status']!='passed':raise ValueError(f'{stage}: correctness gate failed {gate}')
        counts[stage]=len(rows)
    return dict(status='passed',code_sha256=code,counts=counts,native_tree_jobs=60,
                feature_datasets=5,supervised_paired_sequences=48)


def source_gates(corpus,source_validation):
    validated={};semantic=semantic_fingerprint()
    if len(corpus)!=190 or len({e['id'] for e in corpus})!=190:
        raise ValueError('full corpus must contain all 190 distinct source versions')
    for entry in corpus:
        folder=source_validation/entry['id'];path=folder/'validation.json'
        row=json.loads(path.read_text())
        if (row['status']!='validated' or row.get('semantic_sha256')!=semantic
            or row['sha256']!=entry['sha256'] or sha(ROOT/entry['path'])!=entry['sha256']):
            raise ValueError(f'stale or changed source: {entry["id"]}')
        target=ROOT/'outputs/research/source_validation'/entry['id']
        if target.exists():
            if sha(target/'validation.json')!=sha(path):raise ValueError(f'conflicting copied source gate: {entry["id"]}')
        else:shutil.copytree(folder,target)
        validated[entry['id']]=dict(language=row['language'],gate_sha256=sha(path))
    return validated


def enrich(entry,row,gate,plan,code,algorithm,controller):
    limits=plan['resources'];dynamic=plan['dynamic_pilot'];backend=row['backend']
    scale=entry['group'] in {'xu_stoller_scale','rebac_oral_full','rebac_iyer_comparison'}
    row=dict(row,path=entry['path'],source_sha256=entry['sha256'],source_gate_sha256=gate['gate_sha256'],
        family=entry['family'],group=entry['group'],size_parameter=entry.get('size_parameter'),
        source_replica=entry.get('source_replica',entry.get('source_population')),cohort=cohort(entry),
        code_sha256=code,algorithm_sha256=algorithm,integration_controller_sha256=controller,
        configuration_sha256=sha(ROOT/'experiments/dtrm_integration_plan.yaml'),
        threads=1,timeout_seconds=limits['scaling_timeout_seconds'] if scale else limits['small_timeout_seconds'],
        memory_limit_gib=limits['memory_gib'],batches=dynamic['batches'],change_batches=dynamic['change_batches'],
        max_patterns=50000,ranking={'lambda':.5,'warmup_batches':3,'consistency_threshold':.1},
        tie_tolerance=1e-12)
    row['variant']=('dtrm_log_extension' if row['track']!='full_acl' and row['track']!='dynamic_supervised' else
        'dtrm_oral' if gate['language']=='ORAL2' else 'dtrm_abac_extension') if backend=='dtrm' else (
        'author_release_adapted_runtime' if backend.startswith('author_') else
        'iyer_path_reimplementation' if backend=='iyer' else 'legacy_2_plus_2' if row.get('ablation') else 'bottomup_project_extension')
    row['criterion']='gini' if backend=='dtrm' else 'entropy' if backend=='author_dtrm' else None
    row['tie_breaker']='feature_wsc_then_canonical_key' if backend=='dtrm' else 'stock_sklearn' if backend=='author_dtrm' else None
    row['job_id']=hashlib.sha256(json.dumps(row,sort_keys=True).encode()).hexdigest()[:20]
    return row


def freeze(output,corpus,plan,gates,gate_report):
    code=fingerprint();algorithm=algorithm_fingerprint();controller=controller_hash();shards=[]
    scope=dict(preview(corpus,plan),status='frozen_programme_scope')
    for stage in STAGES:
        for entry in corpus:
            specs=[enrich(entry,r,gates[entry['id']],plan,code,algorithm,controller) for r in local_specs(entry,stage,plan)]
            folder=output/'shards'/stage/entry['id'];folder.mkdir(parents=True,exist_ok=True)
            manifest=dict(schema_version=4,stage=stage,dataset=entry['id'],code_sha256=code,
                algorithm_sha256=algorithm,integration_controller_sha256=controller,total_jobs=len(specs),jobs=specs)
            path=folder/'manifest.json'
            if path.exists() and json.loads(path.read_text())!=manifest:raise ValueError('frozen shard differs; use a new campaign directory')
            if not path.exists():atomic_json(path,manifest)
            shards.append(dict(stage=stage,dataset=entry['id'],folder=str(folder.relative_to(output)),
                               total_jobs=len(specs),manifest_sha256=sha(path)))
    acceptance=dict(plan['acceptance'],review_margin_status='frozen_before_confirmation_population')
    runtime=dict(python=platform.python_version(),platform=platform.platform(),
        packages={name:importlib.metadata.version(name) for name in ['numpy','scipy','scikit-learn','torch','psutil']})
    index=dict(schema_version=4,status='frozen',code_sha256=code,algorithm_sha256=algorithm,
        integration_controller_sha256=controller,total_jobs=scope['total_jobs'],scope=scope,shards=shards,
        acceptance=acceptance,pilot_gate=gate_report,native_software_sha256=native_software_hash(),runtime=runtime,
        source_versions=len(corpus),application_domains_are_not_source_versions=True)
    path=output/'campaign.json'
    if path.exists() and json.loads(path.read_text())!=index:raise ValueError('frozen campaign differs')
    atomic_json(path,index)
    return index


def journal_rows(path):
    rows={}
    if not path.exists():return rows
    for line in path.read_text().splitlines():
        if line.strip():
            row=json.loads(line);rows[row['job_id']]=row
    return rows


def append_journal(path,row):
    # A crash before this fsync is recovered from the immutable job result.
    with path.open('a') as stream:
        stream.write(json.dumps(row,sort_keys=True)+'\n');stream.flush()
        __import__('os').fsync(stream.fileno())


def pack_trees(job):
    """Lossless storage, performed after timing; keep SHA for decompressed bytes."""
    start=perf_counter();storage=job/'storage.json'
    previous=json.loads(storage.read_text()) if storage.exists() else {'files':[],'storage_seconds':0.}
    records={row['path']:row for row in previous['files']}
    for path in job.rglob('trees.json'):
        packed=path.with_suffix(path.suffix+'.gz');temp=packed.with_suffix('.gz.tmp')
        digest=hashlib.sha256();size=0
        with path.open('rb') as source,gzip.open(temp,'wb',compresslevel=1) as target:
            while chunk:=source.read(1024**2):digest.update(chunk);size+=len(chunk);target.write(chunk)
        check=hashlib.sha256()
        with gzip.open(temp,'rb') as stream:
            while chunk:=stream.read(1024**2):check.update(chunk)
        if check.hexdigest()!=digest.hexdigest():raise ValueError('lossless archive check failed')
        temp.replace(packed)
        records[str(path.relative_to(job))]=dict(path=str(path.relative_to(job)),archive=str(packed.relative_to(job)),
            bytes=size,archive_bytes=packed.stat().st_size,uncompressed_sha256=digest.hexdigest())
        # Persist the archive checksum before removing its uncompressed copy.
        atomic_json(storage,dict(files=list(records.values()),
            storage_seconds=previous.get('storage_seconds',0.)+perf_counter()-start))
        path.unlink()


def execute(index,output,stages,max_jobs=None,min_free_gib=16):
    recorded=launched=0;start=perf_counter();counts=Counter();selected=set(stages)
    for shard in index['shards']:
        if shard['stage'] not in selected:continue
        folder=output/shard['folder'];path=folder/'manifest.json'
        if sha(path)!=shard['manifest_sha256']:raise ValueError('frozen manifest checksum changed')
        manifest=json.loads(path.read_text());journal=folder/'results.jsonl';known=journal_rows(journal)
        for spec in manifest['jobs']:
            if fingerprint()!=index['code_sha256'] or controller_hash()!=index['integration_controller_sha256']:
                raise ValueError('implementation changed; retained checkpoint requires a new campaign')
            if shutil.disk_usage(output).free<min_free_gib*1024**3:
                atomic_json(output/'status.json',dict(stage='checkpoint_disk_reserve',minimum_free_gib=min_free_gib,recorded=recorded))
                return False
            job=folder/'jobs'/spec['job_id'];job.mkdir(parents=True,exist_ok=True);report=job/'result.json'
            if report.exists():
                row=json.loads(report.read_text())
                if row.get('job_id')!=spec['job_id'] or row.get('code_sha256')!=index['code_sha256']:
                    raise ValueError('job provenance differs from frozen manifest')
            else:
                if max_jobs is not None and launched>=max_jobs:
                    atomic_json(output/'status.json',dict(stage='execution_checkpoint',recorded=recorded,
                        launched_this_invocation=launched,full_scope=index['total_jobs']))
                    return False
                atomic_json(job/'spec.json',spec)
                process=run_process([sys.executable,ROOT/'experiments/research_worker.py',job/'spec.json'],job,
                    cwd=ROOT,timeout=spec['timeout_seconds'],memory_gib=spec['memory_limit_gib'])
                row=json.loads(report.read_text()) if report.exists() else dict(spec,status=process['status'],error='worker produced no result')
                if process['status']!='completed' and row['status']=='completed':row['status']=process['status']
                row['process']=process;atomic_json(report,row)
                launched+=1
            pack_trees(job)
            if spec['job_id'] not in known:
                append_journal(journal,summary_record(row,job));known[spec['job_id']]=row
            counts[row['status']]+=1;recorded+=1
            atomic_json(output/'status.json',dict(stage='running',execution_stages=stages,
                full_scope=index['total_jobs'],recorded_this_invocation=recorded,counts_this_invocation=dict(counts),
                current_shard=shard['folder'],current_job=spec['job_id'],elapsed_seconds=perf_counter()-start))
            print(shard['stage'],spec['dataset'],spec['backend'],spec['method'],row['status'],row.get('f1'),flush=True)
        if shard['stage']=='full_dynamic':
            controls=[row for row in known.values() if row['method'] in {'recompute','incremental'}]
            gate=incremental_gate(controls,folder);atomic_json(folder/'incremental_gate.json',gate)
            if any(i['error']=='permission set differs' for i in gate['issues']):
                raise ValueError('incremental permission disagreement; stop before further confirmation jobs')
        atomic_json(folder/'progress.json',dict(planned=shard['total_jobs'],recorded=len(known),
            counts=dict(Counter(r['status'] for r in known.values()))))
    all_finished=set(stages)==set(STAGES)
    atomic_json(output/'status.json',dict(stage='all_jobs_recorded_pending_statistics' if all_finished else 'selected_stages_recorded',
        execution_stages=stages,full_scope=index['total_jobs'],recorded_this_invocation=recorded,counts_this_invocation=dict(counts)))
    return all_finished


def wait_for_pilot(pid,pilot):
    try:p=psutil.Process(pid);birth=p.create_time();args=p.cmdline()
    except psutil.NoSuchProcess:return
    if not any(a.endswith('run_dtrm_campaign.py') for a in args) or Path(p.cwd()).resolve()!=ROOT.resolve():
        raise ValueError('wait PID is not the inspected pilot controller')
    while True:
        try:
            current=psutil.Process(pid)
            if current.create_time()!=birth or current.status()==psutil.STATUS_ZOMBIE:return
        except psutil.NoSuchProcess:return
        sleep(10)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',type=Path,default=ROOT/'outputs/research/dtrm_full_v2')
    ap.add_argument('--pilot',type=Path,default=ROOT/'outputs/research/dtrm_campaign_v2')
    ap.add_argument('--source-validation',type=Path,default=Path('/home/hi3phan/Data/NCKH/policy-mining-ewm-ahp/outputs/research/source_validation'))
    ap.add_argument('--preview',action='store_true');ap.add_argument('--wait-pilot-pid',type=int)
    ap.add_argument('--stages',choices=STAGES,nargs='+',default=list(STAGES))
    ap.add_argument('--max-jobs',type=int);ap.add_argument('--min-free-gib',type=float,default=16)
    args=ap.parse_args();args.output=args.output.resolve();args.pilot=args.pilot.resolve()
    args.output.mkdir(parents=True,exist_ok=True);plan=yaml.safe_load((ROOT/'experiments/dtrm_integration_plan.yaml').read_text());corpus=entries()
    if args.preview:
        scope=preview(corpus,plan);atomic_json(args.output/'schedule_preview.json',scope);print(json.dumps(scope,indent=2));return 0
    with (args.output/'.controller.lock').open('a') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.wait_pilot_pid:
            atomic_json(args.output/'status.json',dict(stage='waiting_for_inspected_pilot',pid=args.wait_pilot_pid))
            wait_for_pilot(args.wait_pilot_pid,args.pilot)
        gate=pilot_gate(args.pilot)
        tests=run_process([sys.executable,'-m','pytest','tests','-q'],args.output/'tests',cwd=ROOT,timeout=1800)
        if tests['status']!='completed':raise ValueError('regression suite failed before full-corpus freeze')
        process=run_process([sys.executable,ROOT/'experiments/validate_dtrm_policy_exports.py',
            '--input',args.pilot/'pilot_quality','--output',args.output/'pilot_policy_gate','--resume'],
            args.output/'pilot_policy_gate_process',cwd=ROOT,timeout=1800)
        if process['status']!='completed':raise ValueError('native learned-policy pilot gate failed')
        gates=source_gates(corpus,args.source_validation);index=freeze(args.output,corpus,plan,gates,gate)
        if psutil.virtual_memory().total<16*1024**3:raise ValueError('host memory is below the frozen 16 GiB job limit')
        atomic_json(args.output/'resource_gate.json',dict(status='passed_for_serial_checkpointed_execution',
            free_gib=shutil.disk_usage(args.output).free/1024**3,memory_total_gib=psutil.virtual_memory().total/1024**3,
            memory_limit_gib=16,minimum_free_disk_gib=args.min_free_gib,total_jobs=index['total_jobs'],
            warning='No reliable whole-programme ETA: pilot populations do not measure every scaling source or native baseline.'))
        finished=execute(index,args.output,args.stages,args.max_jobs,args.min_free_gib)
        if finished:
            process=run_process([sys.executable,ROOT/'experiments/prepare_dtrm_references.py','--resume'],
                args.output/'reference_process',cwd=ROOT,timeout=135*3600)
            atomic_json(args.output/'reference_stage.json',process)
            analysis=run_process([sys.executable,ROOT/'experiments/analyze_research.py','--inputs',args.output,
                '--references',ROOT/'outputs/research/dtrm_references','--output',args.output/'analysis'],
                args.output/'analysis_process',cwd=ROOT,timeout=86400)
            atomic_json(args.output/'status.json',dict(stage='programme_recorded',analysis=analysis,
                success_claim='Read completion coverage, paired recovery/review CIs and failures in the report.'))
            return int(analysis['status']!='completed')
    return 0


if __name__=='__main__':raise SystemExit(main())
