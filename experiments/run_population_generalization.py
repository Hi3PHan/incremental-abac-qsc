"""Generate, validate, lock, then confirm fresh ORAL2 population transfer.

No test graph/reference can enter the development runner or learning workers.
CLI stages are resumable through hash-checked receipts; confirmation opens once.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from time import perf_counter
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from src.research.baselines import run_process, require_success, author_permissions, compile_bridge
from src.research.evaluate import Evaluator, positions
from src.research.generalization_protocol import PopulationStore, DevelopmentReadGate, make_scenario, evaluation_logs, metrics, select, stats
from src.research.io import rule_json, rule_from_json
from src.research.log_adapter import catalogue_document, load_catalogue, read_log, scoped_observations, file_hash
from src.research.model import Observation, Label
from src.research.population_generator_v1 import generate, distribution, digest, write_json, provenance
from src.research.relational_log_worker import ReadGuard, implementation_hash
from src.research.relational_log import RelationalLogLearner, PublicFeatureCache
from src.research.relational_populations import merge_catalogues
from src.research.relational_queries import QueryScheduler
from src.research.relational_refinement import simplify_verified, policy_complexity
from src.research.reporting import oral_catalogue_text, oral_rules_text
from experiments.run_relational_log_ab import write_log
from experiments.evaluate_relational_population_transfer import rebind_guards

DEFAULT=ROOT/'experiments/generalization_v1'
DEVELOPMENT_GATE=None


def code_hash():
    files=[*sorted((ROOT/'src/research').glob('*.py')),Path(__file__),
        ROOT/'experiments/evaluate_relational_population_transfer.py',ROOT/'experiments/run_relational_log_ab.py',
        ROOT/'experiments/java/PopulationGeneratorV1.java',ROOT/'experiments/java/ResearchOralBridge.java']
    return digest({str(p.relative_to(ROOT)):file_hash(p) for p in files})


def read_json(path):return json.loads(Path(path).read_text())


def policy(path):return tuple(rule_from_json(r) for r in read_json(path)['rules'])


def guarded_worker(config, function, inputs):
    spec=read_json(config);out=Path(spec['output']);out.mkdir(parents=True,exist_ok=True)
    guard=ReadGuard(inputs=[config,*inputs(spec)],output=out);sys.addaudithook(guard.hook)
    try:return function(spec,out)
    finally:write_json(out/'access_audit.json',dict(allowed_inputs=sorted(guard.inputs),
        data_reads=sorted(guard.reads),blocked_reads=guard.blocked,
        boundary='Python open audit allowlist, not OS sandbox'))


def oracle_worker(spec,out):
    if file_hash(spec['truth'])!=spec['truth_sha256']:raise ValueError('oracle truth changed')
    truth=read_json(spec['truth']);pool={tuple(r) for r in truth['pool']}
    requests=[tuple(r) for r in spec['requests']]
    if len(set(requests))!=len(requests) or not set(requests)<=pool:raise ValueError('query outside reserved pool')
    labels=truth['labels'];result=[dict(request=r,label=labels['\t'.join(r)],provenance='request_only_train_oracle') for r in requests]
    write_json(out/'labels.json',result)


def fit(graph,train_path,folder,method,config,*,feature_cache=None,persist=True):
    worker=folder/'worker.json';learned=folder/'learned'
    write_json(worker,dict(graph=str(graph),train_log=str(train_path),output=str(learned),method=method,
        feature_mode='all',config=config,implementation_sha256=implementation_hash(),
        graph_sha256=file_hash(graph),train_log_sha256=file_hash(train_path)))
    # Nested allowlist remains active only during fitting/export. The timeline's
    # outer allowlist remains active throughout, including oracle calls.
    learned.mkdir(parents=True,exist_ok=True)
    guard=ReadGuard(inputs=[worker,graph,train_path],output=learned);active=[True]
    def hook(event,args):
        if active[0]:guard.hook(event,args)
    sys.addaudithook(hook)
    try:
        catalogue=load_catalogue(graph);events=read_log(train_path)
        learner=RelationalLogLearner(method=method,feature_mode='all',feature_cache=feature_cache,**config)
        learner.fit(catalogue,events)
        if persist:learner.export(learned,partition_artifacts=False)
    finally:
        active[0]=False
        write_json(learned/'access_audit.json',dict(allowed_inputs=sorted(guard.inputs),data_reads=sorted(guard.reads),
            blocked_reads=guard.blocked,reference_policy_available_to_worker=False,test_log_available_to_worker=False,
            guard='nested Python read allowlist; graph/train/config only'))
    audit=read_json(learned/'access_audit.json')
    if audit['blocked_reads']:raise ValueError('worker attempted forbidden data read')
    return SimpleNamespace(rules=learner.rules,partitions=learner.partitions,report=learner.report)


def simplify_worker(spec,out):
    graph=load_catalogue(spec['graph']);before=policy(spec['policy']);started=perf_counter()
    after,report,trace=simplify_verified(before,graph,budget=spec['budget'])
    seconds=perf_counter()-started;e=Evaluator(graph)
    if e.policy(before)!=e.policy(after):raise ValueError('simplification changed train decisions')
    write_json(out/'policy.json',dict(rules=[rule_json(r) for r in after]))
    write_json(out/'simplification.json',dict(report,seconds=seconds,before_wsc=sum(r.wsc for r in before),
        after_wsc=sum(r.wsc for r in after),trace=trace))


def timeline_worker(spec,out):
    """Graph/log/unlabelled pool only. Oracle access is a separate subprocess."""
    graph_path=Path(spec['graph']);graph=load_catalogue(graph_path);train_path=Path(spec['train'])
    train,_=scoped_observations(read_log(train_path),graph,as_of=0,policy_epoch='0')
    pool=read_json(spec['pool']);meta=spec['metadata'];strategy=spec['strategy']
    scheduler=QueryScheduler(graph,strategy='random' if strategy=='none' else strategy,
        seed=spec['seed'],budget=spec['max_budget'],pool_requests=pool,
        excluded=[o.permission for o in train],held_subjects=meta['held_subjects'],held_resources=meta['held_resources'])
    trace=[];models={};snapshots=[];query_seconds=0.;actual_stages=[0];feature_cache=PublicFeatureCache()
    while True:
        used=len(trace);stage=out/f'budget_{used:03d}';augmented=stage/'train.jsonl';write_log(augmented,train)
        persist=used in spec['budgets'] or not scheduler.remaining
        for method in ['A','B']:models[method]=fit(graph_path,augmented,stage/method,method,spec['learner_config'],
            feature_cache=feature_cache,persist=persist)
        left=[(p.dictionary_sha256,p.matrix_sha256) for p in models['A'].partitions]
        right=[(p.dictionary_sha256,p.matrix_sha256) for p in models['B'].partitions]
        if left!=right:raise ValueError('A/B feature dictionaries or matrices differ')
        if used in spec['budgets'] or not scheduler.remaining:
            for method,model in models.items():
                raw=stage/method/'learned/policy.json';simplified=stage/method/'simplified'
                worker=stage/method/'simplify_worker.json'
                write_json(worker,dict(graph=str(graph_path),policy=str(raw),output=str(simplified),budget=spec['simplification_budget']))
                process=run_process([sys.executable,str(Path(__file__)),'--simplify-worker',worker],stage/method/'simplification_process',
                    cwd=ROOT,timeout=3600,memory_gib=4)
                require_success(process,'simplification');simp=read_json(simplified/'simplification.json')
                for kind,path in [('raw',raw),('simplified',simplified/'policy.json')]:
                    configuration=f'{strategy}_{used}_{kind}'
                    snapshots.append(dict(family=spec['family'],scenario=spec['scenario'],seed=spec['seed'],method=method,
                        strategy=strategy,budget=used,requested_budget=used,configuration=configuration,simplification=kind,policy=str(path),
                        graph=str(graph_path),train=str(augmented),train_sha256=file_hash(augmented),
                        policy_sha256=file_hash(path),graph_sha256=file_hash(graph_path),
                        train_wsc=sum(r.wsc for r in policy(path)),train_rules=len(policy(path)),
                        fit_seconds=model.report['total_seconds'],feature_seconds=model.report['feature_seconds'],
                        learning_seconds=model.report['learning_seconds'],query_seconds=query_seconds,
                        simplification_seconds=simp['seconds'] if kind=='simplified' else 0.,
                        simplification_report={k:v for k,v in simp.items() if k!='trace'} if kind=='simplified' else None,
                        simplification_trace=str(simplified/'simplification.json') if kind=='simplified' else None,
                        code_sha256=spec.get('code_sha256'),matrix_AB_matched=True,
                        timing_mode='public feature cache shared in fixed A/B order; no speed claims',
                        labels_received=dict(Counter(t['label'] for t in trace)),
                        pool_size=len(pool),initial_log_audit=meta,training_partitions=[p['partition'] for p in model.report['partitions']],
                        learner_status=model.report['status'],read_audit=str(stage/method/'learned/access_audit.json')))
            write_json(out/'snapshots.json',snapshots)
        if used>=spec['max_budget'] or not scheduler.remaining:break
        started=perf_counter()
        requests=scheduler.select_batch([models['A'],models['B']],train,size=spec['batch_size'])
        if not requests:break
        batch=out/f'query_{used:03d}';oracle_config=batch/'oracle.json';response=batch/'response'
        write_json(oracle_config,dict(truth=spec['oracle_truth'],truth_sha256=spec['oracle_sha256'],requests=requests,output=str(response)))
        process=run_process([sys.executable,str(Path(__file__)),'--oracle-worker',oracle_config],batch,
            cwd=ROOT,timeout=120,memory_gib=2)
        require_success(process,'request-only oracle');labels=read_json(response/'labels.json')
        if [tuple(r['request']) for r in labels]!=requests:raise ValueError('oracle returned unexpected labels')
        for label,selected in zip(labels,scheduler.trace[-len(labels):]):
            decision=Label(label['label']);request=tuple(label['request'])
            train.append(Observation(request,decision,decision,0,'0',label['provenance']))
            trace.append(dict(selected,label=decision.value,shared_by=['A','B']))
        query_seconds+=perf_counter()-started
        write_json(out/'query_trace.json',trace);actual_stages.append(len(trace))
    # Pool exhaustion can fall between requested budgets: retain actual usage
    # while mapping all requested higher budgets to the same final policy.
    if not scheduler.remaining:
        expanded=[]
        for row in snapshots:
            if row['budget']!=len(trace):expanded.append(row);continue
            for requested in spec['budgets']:
                if requested>=len(trace):expanded.append(dict(row,requested_budget=requested,
                    configuration=f'{strategy}_{requested}_{row["simplification"]}'))
        snapshots=expanded
    write_json(out/'query_audit.json',dict(pool=len(pool),actual_budget=len(trace),requested_budget=spec['max_budget'],
        prefix_shared=True,shared_AB_labels=True,labels_received=dict(Counter(t['label'] for t in trace)),
        stages=actual_stages,query_seconds=query_seconds,exhausted=not scheduler.remaining))
    write_json(out/'snapshots.json',snapshots)


def assert_frozen(out):
    state=read_json(out/'state.json')
    if state['code_sha256']!=code_hash():raise ValueError('campaign source changed after freeze')
    for name,expected in state['configuration_hashes'].items():
        if file_hash(out/'configs'/name)!=expected:raise ValueError('configuration changed')
    return state


def prepare(out,configs):
    population=read_json(configs['populations.json']);logs=read_json(configs['logs.json']);selection=read_json(configs['selection.json'])
    entries=population['populations']
    if len({e['id'] for e in entries})!=20 or len({e['seed'] for e in entries})!=20:raise ValueError('twenty unique populations/seeds required')
    for family in ['eWorkforce','e-doc']:
        if Counter(e['role'] for e in entries if e['family']==family)!=dict(train=2,validation=3,test=5):
            raise ValueError('requires 2 train, 3 validation, 5 test per family')
    if len(selection['seeds'])!=5 or len(set(selection['seeds']))!=5:raise ValueError('five log seeds required')
    if selection['precision_thresholds']!=[.9,.95,.99] or selection['recall_min']!=.9:raise ValueError('research thresholds are fixed')
    if logs['budgets']!=[0,50,100,200] or logs['batch_size']!=25:raise ValueError('fixed query protocol required')
    if len(logs['scenarios'])!=8:raise ValueError('eight log scenarios required')
    out.mkdir(parents=True,exist_ok=False)
    for name,path in configs.items():
        data=read_json(path)
        if data['version']!=1:raise ValueError('unsupported configuration version')
        write_json(out/'configs'/name,data)
    compile_bridge('ORAL2')
    write_json(out/'state.json',dict(version=1,code_sha256=code_hash(),stage='prepared',
        configuration_hashes={name:file_hash(out/'configs'/name) for name in configs},generator=provenance()))
    for path in [*sorted((ROOT/'src/research').glob('*.py')),Path(__file__),
        ROOT/'experiments/evaluate_relational_population_transfer.py',ROOT/'experiments/run_relational_log_ab.py',
        ROOT/'experiments/java/PopulationGeneratorV1.java',ROOT/'experiments/java/ResearchOralBridge.java']:
        target=out/'frozen_source'/path.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,target)


def generate_all(out):
    assert_frozen(out);manifest=[];failures=[]
    for spec in read_json(out/'configs/populations.json')['populations']:
        folder=out/('sealed_test' if spec['role']=='test' else 'populations')/spec['id']
        try:
            # Generation/validity checks run as a distinct process. The parent
            # receives only a receipt; it never opens test graphs or labels.
            config=out/'generation_jobs'/spec['id']/'config.json'
            write_json(config,dict(spec=spec,folder=str(folder),receipt=str(config.parent/'receipt.json')))
            process=run_process([sys.executable,str(Path(__file__)),'--generate-worker',config],config.parent,
                cwd=ROOT,timeout=180,memory_gib=3)
            require_success(process,'fresh population generation')
            manifest.append(read_json(config.parent/'receipt.json'))
        except Exception as exc:
            failures.append(dict(spec=spec,error=str(exc)));write_json(out/'generation_failures.json',failures);raise
        write_json(out/'population_manifest.partial.json',dict(version=1,populations=manifest))
        print(f'generated {len(manifest)}/20: {spec["id"]}; validity checked in generation process',flush=True)
    # Only unsealed fingerprints are inspected here. Test distinctness is checked
    # inside generation and after the confirmation seal is opened.
    for family in ['eWorkforce','e-doc']:
        entries=[e for e in manifest if e['family']==family]
        if len({e['schema_sha256'] for e in entries})!=1 or len({e['reference_sha256'] for e in entries})!=1:
            raise ValueError('generator changed schema/reference across populations')
        development=[e for e in entries if e['role']!='test']
        signatures=[read_json(out/'populations'/e['id']/'distribution.json')['id_invariant_fingerprint'] for e in development]
        if len(signatures)!=len(set(signatures)):raise ValueError('population difference not established beyond IDs')
    write_json(out/'population_manifest.lock.json',dict(version=1,populations=manifest,code_sha256=code_hash(),
        config_sha256=file_hash(out/'configs/populations.json'),test_access='separate generation process; sealed until confirmation'))
    write_json(out/'generation_failures.json',failures)


def train_data(out,family,store):
    entries=[e for e in store.manifest['populations'] if e['family']==family and e['role']=='train']
    graphs=[];truth={}
    for entry in entries:
        graph,rules=store.load(entry);graphs.append(graph);e=Evaluator(graph);bits=e.policy(rules)
        packed=bits.to_bytes((e.n+7)//8,'little')
        for i in range(e.n):truth[e.permission(i)]='PERMIT' if packed[i//8]&(1<<(i%8)) else 'DENY'
    graph=merge_catalogues(graphs);path=out/'training_data'/family/'graph.json';write_json(path,catalogue_document(graph))
    return graph,path,truth


def score(model,entry,graph,truth,logs):
    started=perf_counter();source=load_catalogue(model['graph']);rules=rebind_guards(policy(model['policy']),source,graph)
    e=Evaluator(graph);predicted=e.policy(rules);complexity=policy_complexity(rules,graph)
    raw_path=Path(model['policy']).parent.parent/'learned/policy.json' if model['simplification']=='simplified' else Path(model['policy'])
    raw_predicted=e.policy(rebind_guards(policy(raw_path),source,graph))
    changes=(predicted^raw_predicted).bit_count();seen={tuple(p) for p in model['training_partitions']}
    errors=defaultdict(Counter)
    for category,bits in [('fp',predicted&~truth),('fn',truth&~predicted)]:
        for i in positions(bits):
            s,r,a=e.permission(i);key=(graph.users[s]['__type__'],graph.resources[r]['__type__'],a)
            errors[key][category]+=1
            if category=='fn' and key not in seen:errors[key]['fn_unseen_partition']+=1
    ledger=[dict(partition=k,**v) for k,v in sorted(errors.items())]
    elapsed=perf_counter()-started;rows=[]
    for scope,domain in [('universe',e.all_bits),*logs.items()]:
        rows.append(dict(model,population=entry['id'],role=entry['role'],shift=entry['shift'],scope=scope,
            **metrics(predicted,truth,domain),wsc=complexity['wsc'],rules=complexity['rules'],
            population_graph_sha256=entry['artifacts']['graph.json'],evaluation_seconds=elapsed,
            simplification_transfer_changed=changes,fn_unseen_partition=sum(v['fn_unseen_partition'] for v in errors.values()),
            error_partitions=ledger if scope=='universe' else None))
    return rows,rules,predicted


def validation(out,workers):
    global DEVELOPMENT_GATE
    DEVELOPMENT_GATE=DevelopmentReadGate(out);sys.addaudithook(DEVELOPMENT_GATE.hook)
    assert_frozen(out);store=PopulationStore(out);logspec=read_json(out/'configs/logs.json');selection=read_json(out/'configs/selection.json')
    all_models=[];jobs=[]
    for family in ['eWorkforce','e-doc']:
        graph,graph_path,truth=train_data(out,family,store)
        for scenario in logspec['scenarios']:
            for seed in selection['seeds']:
                folder=out/'training_data'/family/scenario['id']/f'seed_{seed}'
                observations,pool,hidden,audit=make_scenario(graph,truth.keys(),truth,scenario,seed,logspec)
                write_log(folder/'initial.jsonl',observations);write_json(folder/'pool.json',pool)
                write_json(folder/'hidden_permit.json',hidden);write_json(folder/'audit.json',audit)
                private=out/'train_oracle'/family/scenario['id']/f'{seed}.json'
                write_json(private,dict(pool=pool,labels={'\t'.join(r):truth[r] for r in pool}))
                strategies=logspec['strategies'] if scenario['id'] in logspec['query_scenarios'] else ['none']
                # Query timelines share budget zero; retain one deterministic copy.
                for strategy in strategies:
                    output=out/'timelines'/family/scenario['id']/f'seed_{seed}'/strategy
                    config=output.parent/(strategy+'_worker.json')
                    write_json(config,dict(family=family,scenario=scenario['id'],seed=seed,strategy=strategy,
                        graph=str(graph_path),train=str(folder/'initial.jsonl'),pool=str(folder/'pool.json'),metadata=audit,
                        oracle_truth=str(private),oracle_sha256=file_hash(private),output=str(output),
                        learner_config=selection['learner_config'],simplification_budget=selection['simplification_budget'],
                        budgets=logspec['budgets'] if strategy!='none' else [0],max_budget=max(logspec['budgets']) if strategy!='none' else 0,
                        batch_size=logspec['batch_size'],code_sha256=code_hash()))
                    jobs.append(config)
    write_json(out/'timeline_jobs.json',[str(p) for p in jobs])
    def run(config):
        spec=read_json(config);folder=Path(spec['output'])
        if (folder/'timeline_complete.json').exists():
            if read_json(folder/'timeline_complete.json')['config_sha256']!=file_hash(config):raise ValueError('timeline config changed')
            return read_json(folder/'snapshots.json')
        process=run_process([sys.executable,str(Path(__file__)),'--timeline-worker',config],folder/'process',
            cwd=ROOT,timeout=43200,memory_gib=5)
        require_success(process,'query timeline');audit=read_json(folder/'access_audit.json')
        if audit['blocked_reads']:raise ValueError('selector attempted forbidden data read')
        result=read_json(folder/'snapshots.json');write_json(folder/'timeline_complete.json',dict(config_sha256=file_hash(config),
            snapshots_sha256=file_hash(folder/'snapshots.json'),code_sha256=code_hash()))
        return result
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(run,p):p for p in jobs}
        for number,future in enumerate(as_completed(futures),1):
            models=future.result()
            for model in models:
                if model['requested_budget']==0:
                    if model['strategy']=='directed':continue
                    model['strategy']='none';model['configuration']='none_0_'+model['simplification']
                all_models.append(model)
            write_json(out/'models.partial.json',all_models)
            print(f'validation learning {number}/{len(jobs)} timelines; {len(all_models)} policy snapshots',flush=True)
    write_json(out/'models.lock.json',all_models);rows=[];train_rows=[];log_artifacts=[]
    for entry in store.manifest['populations']:
        if entry['role'] not in {'train','validation'}:continue
        graph,rules=store.load(entry);e=Evaluator(graph);truth=e.policy(rules)
        logs=evaluation_logs(graph,logspec['evaluation_seed'],logspec['evaluation_fraction'],logspec['zipf_exponent']) if entry['role']=='validation' else {}
        folder=out/'evaluation_logs'/entry['id']
        for name,bits in logs.items():
            path=folder/(name+'.json');write_json(path,dict(requests=[e.permission(i) for i in positions(bits)],
                labels=['PERMIT' if (truth>>i)&1 else 'DENY' for i in positions(bits)],evaluator_only=True))
            log_artifacts.append(dict(population=entry['id'],scope=name,path=str(path),sha256=file_hash(path)))
        for model in all_models:
            if model['family']!=entry['family']:continue
            scored,_,_=score(model,entry,graph,truth,logs)
            (rows if entry['role']=='validation' else train_rows).extend(scored)
        write_json(out/'validation_results.json',rows)
        print(f'validation scored {entry["id"]}: {len(rows)} rows',flush=True)
    write_json(out/'evaluation_logs/manifest.json',log_artifacts)
    write_json(out/'train_results.json',train_rows);write_tables(out,train_rows,'train')
    write_json(out/'development_access_audit.json',dict(population_reads=store.reads,
        test_population_reads=0,blocked_test_reads=DEVELOPMENT_GATE.blocked,
        learner_inputs='public train graph and supplied labels',selector_inputs='train graph, labels received, unlabelled reserved pool'))
    shortlist=select(rows,store.manifest['populations'],selection);write_json(out/'shortlist.lock.json',shortlist)
    write_tables(out,rows,'validation')
    write_json(out/'confirmation_lock.json',dict(code_sha256=code_hash(),
        hashes={name:file_hash(out/name) for name in ['state.json','population_manifest.lock.json','models.lock.json',
            'validation_results.json','shortlist.lock.json','configs/logs.json','configs/selection.json','configs/populations.json']},
        models={m['policy']:m['policy_sha256'] for m in all_models},report_format='protocol_report_v1',
        test_selection='shortlist; predeclared baseline diagnostics when no configuration qualifies'))


def confirmation(out):
    assert_frozen(out);lock=read_json(out/'confirmation_lock.json')
    if lock['code_sha256']!=code_hash():raise ValueError('code changed after shortlist lock')
    for name,expected in lock['hashes'].items():
        if file_hash(out/name)!=expected:raise ValueError('locked artifact changed')
    for name,expected in lock['models'].items():
        if file_hash(name)!=expected:raise ValueError('locked policy changed')
    # Exclusive creation happens before the first test read. A failed run stays
    # recorded and cannot silently reopen or adapt the test campaign.
    with (out/'confirmation_open.json').open('x') as f:
        json.dump(dict(lock_sha256=file_hash(out/'confirmation_lock.json'),code_sha256=code_hash(),
            reason='one frozen confirmation pass'),f,indent=2)
    if DEVELOPMENT_GATE is not None:DEVELOPMENT_GATE.active=False
    store=PopulationStore(out,confirmation=True);shortlist=read_json(out/'shortlist.lock.json');all_models=read_json(out/'models.lock.json')
    targets=set()
    for choice in shortlist['choices']:
        configs=[choice['configuration']] if choice['configuration'] else ['none_0_raw','none_0_simplified']
        for config in configs:targets.add((choice['family'],choice['scenario'],choice['method'],config))
    models=[m for m in all_models if (m['family'],m['scenario'],m['method'],m['configuration']) in targets]
    logspec=read_json(out/'configs/logs.json');rows=[];native_checks=[];distribution_rows=[]
    for entry in store.manifest['populations']:
        if entry['role']!='test':continue
        graph,reference=store.load(entry);e=Evaluator(graph);truth=e.policy(reference)
        dist=distribution(graph);distribution_rows.append(dict(population=entry['id'],family=entry['family'],shift=entry['shift'],**dist))
        logs=evaluation_logs(graph,logspec['evaluation_seed'],logspec['evaluation_fraction'],logspec['zipf_exponent'])
        for name,bits in logs.items():
            write_json(out/'evaluation_logs'/entry['id']/(name+'.json'),dict(requests=[e.permission(i) for i in positions(bits)],
                labels=['PERMIT' if (truth>>i)&1 else 'DENY' for i in positions(bits)],evaluator_only=True))
        for model in models:
            if model['family']!=entry['family']:continue
            scored,rules,predicted=score(model,entry,graph,truth,logs);rows.extend(scored)
            # Native equivalence is checked for every distinct transferred policy.
            policy_key=digest([rule_json(r) for r in rules]);folder=out/'native_confirmation'/entry['id']/policy_key
            receipt=folder/'check.json'
            if receipt.exists():check=read_json(receipt)
            else:
                folder.mkdir(parents=True,exist_ok=True);source=folder/'combined.oral'
                source.write_text(oral_catalogue_text(graph)+oral_rules_text(rules))
                permissions,process=author_permissions(source,'ORAL2',folder/'java',timeout=180)
                if e.permission_bits(permissions)!=predicted:raise ValueError('native learned policy disagreement')
                check=dict(native_matched=True,process=process)
                write_json(receipt,dict(check,graph_sha256=entry['artifacts']['graph.json'],policy_key=policy_key))
            native_checks.append(dict(population=entry['id'],configuration=model['configuration'],method=model['method'],seed=model['seed'],**check))
        write_json(out/'test_results.json',rows);write_json(out/'native_checks.json',native_checks)
        print(f'confirmation scored {entry["id"]}: {len(rows)} rows',flush=True)
    for family in ['eWorkforce','e-doc']:
        fingerprints=[r['id_invariant_fingerprint'] for r in distribution_rows if r['family']==family]
        for entry in store.manifest['populations']:
            if entry['family']==family and entry['role']!='test':
                fingerprints.append(read_json(out/'populations'/entry['id']/'distribution.json')['id_invariant_fingerprint'])
        if len(set(fingerprints))!=10:raise ValueError('population distinctness not established beyond IDs')
    write_json(out/'test_distributions.json',distribution_rows)
    write_json(out/'confirmation_access_audit.json',dict(reads=store.reads,lock_sha256=file_hash(out/'confirmation_lock.json'),
        opened_once=True,test_labels_used_for_selection=False))
    write_tables(out,rows,'test');report(out)
    write_json(out/'complete.json',dict(validation_rows=len(read_json(out/'validation_results.json')),test_rows=len(rows),
        native_checks=len(native_checks),shortlist_sha256=file_hash(out/'shortlist.lock.json'),report_sha256=file_hash(out/'report.md')))


def write_tables(out,rows,stem):
    keys=['population','family','role','shift','scenario','seed','method','configuration','strategy','budget','requested_budget','simplification','scope',
        'tp','fp','tn','fn','precision','recall','fpr','jaccard','wsc','train_wsc','rules','fit_seconds','feature_seconds','learning_seconds',
        'query_seconds','simplification_seconds','evaluation_seconds','simplification_transfer_changed','fn_unseen_partition',
        'population_graph_sha256','graph_sha256','train_sha256','policy_sha256','code_sha256']
    with (out/(stem+'.csv')).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');writer.writeheader();writer.writerows(rows)
    groups=defaultdict(list)
    for row in rows:groups[(row['population'],row['scenario'],row['method'],row['configuration'],row['scope'])].append(row)
    write_json(out/(stem+'_seed_summary.json'),[dict(population=k[0],scenario=k[1],method=k[2],configuration=k[3],scope=k[4],
        metrics={name:stats([r[name] for r in group]) for name in ['tp','fp','tn','fn','precision','recall','fpr','jaccard','wsc',
            'train_wsc','rules','fit_seconds','query_seconds','simplification_seconds','evaluation_seconds']}) for k,group in sorted(groups.items())])


def report(out):
    shortlist=read_json(out/'shortlist.lock.json');rows=read_json(out/'test_results.json')
    lines=['# Kiểm chứng chuyển policy sang population mới','',
        'Hai họ policy ORAL2; graph tĩnh, nhãn sạch. Kết quả giới hạn ở các biến thể generator trong manifest.',
        'Ngưỡng precision/recall là tiêu chí nghiên cứu; không phải bảo đảm triển khai.',
        'Mỗi cấu hình phải đạt trên từng population validation và cả năm seed. Không chọn seed tốt nhất.',
        'WSC dùng tổng train policy; type guard được biên dịch lại từ graph đích và WSC đích báo riêng.',
        'Log train/pool lấy trên hợp các universe trong từng population train; không tạo request giữa hai tổ chức.',
        'Coverage là tỷ lệ trên universe train trước loại pool/endpoint; thành phần thực tế nằm trong audit.json.',
        'Deny-all giữ precision=null; không đạt ngưỡng. Seed log không được xem như population độc lập.',
        'Thời gian fit của worker gồm dựng feature, học và kiểm tra train. Query, simplification và đánh giá báo riêng.',
        'Thời gian trong campaign có cạnh tranh tài nguyên; chỉ dùng phá hòa theo protocol, không suy speedup.',
        '', '| Miền | Tình huống | Learner | Precision yêu cầu | Validation | Cấu hình | WSC train TB | Test đạt / 5 population |',
        '|---|---|---|---:|---|---|---:|---|']
    for choice in shortlist['choices']:
        subset=[r for r in rows if r['family']==choice['family'] and r['scenario']==choice['scenario'] and r['method']==choice['method']
            and r['configuration']==choice['configuration'] and r['scope']=='universe']
        bypopulation=defaultdict(list)
        for r in subset:bypopulation[r['population']].append(r)
        passes=sum(len(group)==5 and all(r['precision'] is not None and r['recall'] is not None and
            r['precision']>=choice['precision_min'] and r['recall']>=choice['recall_min'] for r in group) for group in bypopulation.values())
        test=f'{passes}/5' if choice['configuration'] else 'chỉ đối chứng chẩn đoán'
        lines.append(f'| {choice["family"]} | {choice["scenario"]} | {choice["method"]} | {choice["precision_min"]:.0%} | '
            f'{choice["status"]} | {choice["configuration"] or "—"} | {choice["train_wsc_mean"] if choice["train_wsc_mean"] is not None else "—"} | {test} |')
    lines += ['', '## Chất lượng riêng từng population test', '',
        'Mean qua năm seed; mức thay đổi so với mean thấp nhất của ba population validation ở cùng cấu hình. Đối chứng khi không đạt ngưỡng vẫn được ghi rõ trong bảng chính.', '',
        '| Miền | Population / thay đổi | Tình huống | Learner | Cấu hình | Precision TB | Recall TB | Δ precision | Δ recall | WSC đích TB |',
        '|---|---|---|---|---|---:|---:|---:|---:|---:|']
    groups=defaultdict(list)
    for r in rows:
        if r['scope']=='universe':groups[(r['family'],r['population'],r['shift'],r['scenario'],r['method'],r['configuration'])].append(r)
    val=read_json(out/'validation_results.json')
    def format_value(value,percent=False):
        if value is None:return '—'
        return f'{value*100:.2f}%' if percent else f'{value:.2f}'
    for k,group in sorted(groups.items()):
        matching=defaultdict(list)
        for r in val:
            if r['scope']=='universe' and (r['family'],r['scenario'],r['method'],r['configuration'])==(k[0],k[3],k[4],k[5]):
                matching[r['population']].append(r)
        means={metric:stats([r[metric] for r in group])['mean'] for metric in ['precision','recall','wsc']}
        deltas={}
        for metric in ['precision','recall']:
            baselines=[stats([r[metric] for r in g])['mean'] for g in matching.values()]
            defined=[b for b in baselines if b is not None]
            deltas[metric]=means[metric]-min(defined) if defined and means[metric] is not None else None
        lines.append(f'| {k[0]} | {k[1]} / {k[2]} | {k[3]} | {k[4]} | {k[5]} | '
            f'{format_value(means["precision"],True)} | {format_value(means["recall"],True)} | '
            f'{format_value(deltas["precision"],True)} | {format_value(deltas["recall"],True)} | {format_value(means["wsc"])} |')
    lines += ['', 'Các bảng validation/test CSV chứa TP/FP/TN/FN, precision, recall, FPR, Jaccard, WSC, thời gian và hash.',
        'JSON seed_summary báo mean/SD theo từng population; error_partitions trong results.json báo FP theo kiểu subject/resource/action và FN ở partition chưa thấy.',
        'simplification_transfer_changed ghi số quyết định thay đổi khi chuyển graph; train equivalence được kiểm tra trước khi khóa.',
        'Không có ablation biểu diễn, learner mới hay baseline công bố trong mốc này.', '', '## Tái lập', '', '```sh',
        f'.research-venv/bin/python experiments/run_population_generalization.py --stage all --output outputs/research/NEW_CONFIRMATION --workers 2',
        '```', '', 'Cấu hình đầu vào được lưu trong configs/. Mã khóa trong frozen_source/.',
        'population_manifest.lock.json khóa population; shortlist.lock.json khóa cấu hình và giữ cả năm seed;',
        'confirmation_lock.json khóa mã, cấu hình, policy và cách báo cáo trước khi mở test một lần.',
        'generation_failures.json giữ lỗi sinh dữ liệu; không thay seed hoặc tái sinh vì chất lượng học kém.']
    (out/'report.md').write_text('\n'.join(lines)+'\n')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stage',choices=['all','prepare','generate','validation','confirmation'],default='all')
    ap.add_argument('--output',type=Path);ap.add_argument('--workers',type=int,default=2)
    ap.add_argument('--populations',type=Path,default=DEFAULT/'populations.json')
    ap.add_argument('--logs',type=Path,default=DEFAULT/'logs.json');ap.add_argument('--selection',type=Path,default=DEFAULT/'selection.json')
    for name in ['generate','timeline','oracle','simplify']:ap.add_argument('--'+name+'-worker',type=Path)
    args=ap.parse_args()
    if args.generate_worker:
        spec=read_json(args.generate_worker);receipt=generate(spec['spec'],spec['folder']);write_json(spec['receipt'],receipt);return
    if args.oracle_worker:return guarded_worker(args.oracle_worker,oracle_worker,lambda s:[s['truth']])
    if args.simplify_worker:return guarded_worker(args.simplify_worker,simplify_worker,lambda s:[s['graph'],s['policy']])
    if args.timeline_worker:return guarded_worker(args.timeline_worker,timeline_worker,lambda s:[s['graph'],s['train'],s['pool']])
    if args.output is None or args.workers<1:ap.error('--output and positive --workers required')
    out=args.output.resolve();stage=args.stage
    if stage in {'all','prepare'}:prepare(out,dict(zip(['populations.json','logs.json','selection.json'],[args.populations,args.logs,args.selection])))
    if stage in {'all','generate'}:generate_all(out)
    if stage in {'all','validation'}:validation(out,args.workers)
    if stage in {'all','confirmation'}:confirmation(out)


if __name__=='__main__':main()
