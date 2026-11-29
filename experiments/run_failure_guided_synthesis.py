"""Fixed failure-guided TRS experiment; guarded learners/oracle, fresh locked holdouts."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import shutil
import sys
from time import perf_counter

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.research.baselines import run_process, require_success, author_permissions
from src.research.evaluate import Evaluator, positions
from src.research.generalization_protocol import metrics, stats, evaluation_logs
from src.research.io import rule_json, rule_from_json
from src.research.log_adapter import load_catalogue, read_log, scoped_observations, file_hash
from src.research.model import Observation, Label
from src.research.population_generator_v1 import generate, write_json, distribution
from src.research.relational_log import RelationalLogLearner, PublicFeatureCache, RowEvaluator
from src.research.relational_log_worker import ReadGuard
from src.research.typed_rule_synthesis import TypedFeatureCache, TypedABCache, select_disagreement
from src.research.failure_guided_synthesis import TypedFailureSynthesizer as TypedRuleSynthesizer, DEFAULTS
from src.research.reporting import oral_catalogue_text, oral_rules_text
from experiments.evaluate_relational_population_transfer import rebind_guards
from experiments.run_relational_log_ab import write_log

OLD=ROOT/'outputs/research/population_generalization_2026-10-08_v2'
OUT=ROOT/'outputs/research/typed_rule_synthesis_2026-10-09_v2'
PYTHON=ROOT/'.research-venv/bin/python'
DEVELOPMENT=ROOT/'outputs/research/typed_rule_synthesis_2026-10-09_v1'


def source_hash():
    files=[Path(__file__),ROOT/'experiments/evaluate_relational_population_transfer.py',
           ROOT/'experiments/run_relational_log_ab.py',*sorted((ROOT/'src/research').glob('*.py'))]
    return hashlib.sha256(b''.join(str(p.relative_to(ROOT)).encode()+p.read_bytes() for p in files)).hexdigest()


def policy(path):return tuple(rule_from_json(r) for r in json.loads(Path(path).read_text())['rules'])


def guarded(config, function, inputs):
    spec=json.loads(Path(config).read_text());out=Path(spec['output']);out.mkdir(parents=True,exist_ok=True)
    guard=ReadGuard(inputs=[config,*inputs(spec)],output=out);sys.addaudithook(guard.hook)
    try:return function(spec,out)
    finally:write_json(out/'access_audit.json',dict(allowed_inputs=sorted(guard.inputs),data_reads=sorted(guard.reads),
        blocked_reads=guard.blocked,boundary='Python open audit allowlist, not OS sandbox'))


def oracle(spec,out):
    if file_hash(spec['truth'])!=spec['truth_sha256']:raise ValueError('oracle input changed')
    truth=json.loads(Path(spec['truth']).read_text());pool={tuple(r) for r in truth['pool']}
    requests=[tuple(r) for r in spec['requests']]
    if len(requests)!=len(set(requests)) or not set(requests)<=pool:raise ValueError('invalid query')
    write_json(out/'labels.json',[dict(request=r,label=truth['labels']['\t'.join(r)]) for r in requests])


def timeline(spec,out):
    # The runner freezes source before launching. Audit hooks restrict data, not
    # source-code reads, so this also detects accidental edits during execution.
    # Source hash is verified by the parent, outside the data-guarded worker.
    for k in ['graph','train','pool']:
        if file_hash(spec[k])!=spec[k+'_sha256']:raise ValueError('public input changed')
    graph=load_catalogue(spec['graph']);events=read_log(spec['train']);pool=[tuple(r) for r in json.loads(Path(spec['pool']).read_text())]
    observed,_=scoped_observations(events,graph,as_of=0,policy_epoch='0');train=list(observed)
    initial={o.permission for o in train}
    if initial&set(pool):raise ValueError('log-pool overlap')
    if len(pool)!=len(set(pool)):raise ValueError('duplicate pool')
    used=set();trace=[];models=[];trs_cache=TypedFeatureCache(graph);ab_cache=PublicFeatureCache();e=Evaluator(graph)
    previous=None;query_total=0.;learning_total=0.;eliminated_total=0
    for budget in [0,50,100,150,200]:
        stage=out/f'budget_{budget:03d}';stage.mkdir()
        if budget:
            start=perf_counter()
            if spec['strategy']=='random':
                requests=random.Random(spec['seed']+budget).sample([r for r in pool if r not in used],50)
                query_report=dict(exploration_selected=50,disagreement_selected=0,fallback_selected=0)
            else:
                requests,query_report=select_disagreement(graph,previous.hypotheses,pool,used,
                    seed=spec['seed']+budget,size=50,evaluator=e)
            if len(requests)!=50 or set(requests)&used or not set(requests)<=set(pool):raise ValueError('query budget violation')
            cfg=stage/'oracle_config.json';answer_folder=stage/'oracle'
            write_json(cfg,dict(truth=spec['truth'],truth_sha256=spec['truth_sha256'],requests=requests,output=str(answer_folder)))
            result=run_process([PYTHON,Path(__file__),'--oracle',cfg],stage/'oracle_process',timeout=60,memory_gib=2)
            require_success(result,'train oracle');answers=json.loads((answer_folder/'labels.json').read_text())
            denied=[]
            for answer in answers:
                request=tuple(answer['request']);label=Label(answer['label']);used.add(request)
                train.append(Observation(request,label,label,0,'0','requested_train_oracle'))
                trace.append(dict(request=request,label=label.value,budget=budget))
                denied.append((request,label==Label.PERMIT))
            row=RowEvaluator(graph)
            eliminated=sum(any(row.policy(r,h)!=label for r,label in denied) for h in previous.hypotheses)
            eliminated_total+=eliminated;query_report.update(eliminated_previous_hypotheses=eliminated,
                previous_hypotheses=len(previous.hypotheses),labels=dict(Counter(a['label'] for a in answers)))
            query_total+=perf_counter()-start;write_json(stage/'query.json',query_report)
        log=stage/'train.jsonl';write_log(log,train)
        learner=TypedRuleSynthesizer(cache=trs_cache,**spec['bounds']);learner.fit(graph,read_log(log));learner.export(stage/'TRS')
        learning_total+=learner.report['total_seconds'];previous=learner
        if budget in [0,200]:
            methods={'TRS':learner}
            reuse={}
            for name in ['A_IDfree','B_IDfree',*(['A','B'] if budget==200 else [])]:
                saved=next((x for x in spec['reuse_models'] if x['method']==name and x['budget']==budget
                            and file_hash(log)==x['train_log_sha256']),None)
                if saved is not None:
                    if file_hash(saved['policy'])!=saved['policy_sha256']:raise ValueError('reused baseline changed')
                    from types import SimpleNamespace
                    m=SimpleNamespace(rules=policy(saved['policy']),report=json.loads(Path(saved['report']).read_text()))
                    methods[name]=m;reuse[name]=saved
                else:
                    baseline=RelationalLogLearner(method=name[0],feature_cache=TypedABCache(trs_cache) if name.endswith('IDfree') else ab_cache)
                    baseline.fit(graph,read_log(log));baseline.export(stage/name,partition_artifacts=False);methods[name]=baseline
            for method,m in methods.items():
                models.append(dict(family=spec['family'],scenario=spec['scenario'],seed=spec['seed'],
                    method=method,strategy=spec['strategy'] if budget else 'none',budget=budget,
                    graph=spec['graph'],policy=reuse[method]['policy'] if method in reuse else str(stage/method/'policy.json'),
                    policy_sha256=reuse[method]['policy_sha256'] if method in reuse else file_hash(stage/method/'policy.json'),
                    train_log=str(log),train_log_sha256=file_hash(log),fit_seconds=m.report['total_seconds'],
                    learning_timeline_seconds=learning_total,query_seconds=query_total,
                    train_wsc=m.report['wsc'],train_rules=len(m.rules),learner_status=m.report['status'],
                    training=m.report['training'],query_labels=dict(Counter(t['label'] for t in trace)),
                    eliminated_hypotheses=eliminated_total if method=='TRS' else None,
                    report=reuse[method]['report'] if method in reuse else str(stage/method/'report.json'),
                    reused_legacy=False,reused_development=method in reuse))
        write_json(out/'progress.json',dict(budget=budget,models=len(models),trs_status=learner.report['status'],
            training=learner.report['training'],hypotheses=learner.report['hypotheses']))
    write_json(out/'queries.json',trace);write_json(out/'models.json',models)


def prepare():
    if OUT.exists():raise ValueError('output already exists')
    OUT.mkdir(parents=True)
    old_config=json.loads((OLD/'configs/selection.json').read_text());seeds=old_config['seeds']
    if (DEVELOPMENT/'fresh_test').exists():raise ValueError('development holdout was opened')
    development_models=json.loads((DEVELOPMENT/'models.lock.json').read_text())
    protocol=dict(version=2,learner='TRS project baseline; failure-guided typed separators + partition MILP cover',
        discovery=dict(initial_breadth_depth=3,initial_expansions=50000,initial_candidates=2000,
                       per_positive_signature_expansions=4096,aliases_per_separator=64,
                       completion='one separator per uncovered positive signature; closest known DENY witness'),
        development_revision='v1 train-only study and capacity proof required four Boolean guards; v1 test was never generated/read',
        development_models_sha256=file_hash(DEVELOPMENT/'models.lock.json'),
        bounds=DEFAULTS,seeds=seeds,families=['eWorkforce','e-doc'],scenarios=['random_05','hidden_permit'],
        strategies=['random','disagreement'],budget=200,batch_size=50,screen_size=8192,exploration_fraction=.2,
        selection='none; fixed method/grammar/resources before fresh holdout generation',
        quality_gate=dict(precision=.9,recall=.9,aggregation='every seed on every fresh population'),
        holdouts=[dict(family=f,N=10 if f=='eWorkforce' else 100,seed=940003+1000*j+37*i,
            density=d,odds=o,id=('trs_ewf_' if f=='eWorkforce' else 'trs_edoc_')+shift,shift=shift,role='test')
            for j,f in enumerate(['eWorkforce','e-doc']) for i,(shift,d,o) in enumerate([('standard',1,1),('sparse_low',.5,.5),('dense_high',1.5,2)])],
        per_worker_limits=dict(seconds=1200,memory_gib=4),workers=4,
        prior_data='only original train graphs, initial logs and reserved train query pools; old test never reused',
        caveats=['fixed graph queries only','finite portfolio, not complete version space','incomplete bias/capped search explicit',
                 'ID-dependent target fragments may be outside the identity-free bias',
                 'A/B replayed on each query transcript; query policy chosen by TRS only',
                 'A_IDfree/B_IDfree use the exact TRS atom dictionary to isolate grammar restrictions',
                 'A/B budget zero reuses frozen old models; unchanged transcripts also reuse development controls, validated by input hash; no speed comparisons'],
        environment=dict(python=platform.python_version(),platform=platform.platform()),source_sha256=source_hash())
    write_json(OUT/'protocol.lock.json',protocol)
    jobs=[]
    for family in protocol['families']:
        for scenario in protocol['scenarios']:
            for seed in seeds:
                data=OLD/'training_data'/family/scenario/f'seed_{seed}'
                truth=OLD/'train_oracle'/family/scenario/f'{seed}.json'
                for strategy in protocol['strategies']:
                    out=OUT/'timelines'/family/scenario/f'seed_{seed}'/strategy;cfg=out.parent/(strategy+'_config.json')
                    spec=dict(family=family,scenario=scenario,seed=seed,strategy=strategy,
                        graph=str(OLD/'training_data'/family/'graph.json'),train=str(data/'initial.jsonl'),pool=str(data/'pool.json'),
                        truth=str(truth),truth_sha256=file_hash(truth),output=str(out),bounds=protocol['bounds'])
                    spec['reuse_models']=[dict(m,report=m.get('report',str(Path(m['policy']).parent/'report.json')))
                        for m in development_models if m['family']==family and m['scenario']==scenario and m['seed']==seed
                        and m['method']!='TRS' and ((m['budget']==0 and m['method'].endswith('IDfree'))
                                                  or (m['budget']==200 and m['strategy']==strategy))]
                    for name in ['graph','train','pool']:spec[name+'_sha256']=file_hash(spec[name])
                    write_json(cfg,spec);jobs.append(str(cfg))
    write_json(OUT/'jobs.lock.json',jobs)
    # Freeze copies for independent reproduction.
    source=OUT/'frozen_source'
    for file in [Path(__file__),ROOT/'experiments/evaluate_relational_population_transfer.py',ROOT/'experiments/run_relational_log_ab.py',*sorted((ROOT/'src/research').glob('*.py'))]:
        target=source/file.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(file,target)
    return protocol


def fit_all():
    protocol=json.loads((OUT/'protocol.lock.json').read_text())
    if protocol['source_sha256']!=source_hash():raise ValueError('source changed after lock')
    jobs=json.loads((OUT/'jobs.lock.json').read_text())
    def run(config):
        spec=json.loads(Path(config).read_text());out=Path(spec['output'])
        if (out/'models.json').exists() and (out/'access_audit.json').exists():return config,'saved'
        result=run_process([PYTHON,Path(__file__),'--timeline',config],out.parent/(spec['strategy']+'_process'),timeout=1200,memory_gib=4)
        require_success(result,'guarded timeline');return config,'completed'
    with ThreadPoolExecutor(max_workers=protocol['workers']) as executor:
        futures=[executor.submit(run,cfg) for cfg in jobs]
        for n,f in enumerate(as_completed(futures),1):
            config,status=f.result();print(json.dumps(dict(timelines=n,total=len(jobs),config=config,status=status)),flush=True)
    models=[]
    for cfg in jobs:
        spec=json.loads(Path(cfg).read_text());records=json.loads((Path(spec['output'])/'models.json').read_text())
        models.extend(m for m in records if m['budget'] or spec['strategy']=='random')
    legacy=json.loads((OLD/'models.lock.json').read_text())
    for family in protocol['families']:
        for scenario in protocol['scenarios']:
            for seed in protocol['seeds']:
                for method in ['A','B']:
                    m=next(m for m in legacy if m['family']==family and m['scenario']==scenario and m['seed']==seed
                           and m['method']==method and m['configuration']=='none_0_raw')
                    if file_hash(m['policy'])!=m['policy_sha256'] or file_hash(m['train'])!=m['train_sha256']:raise ValueError('legacy model/input changed')
                    report=json.loads((Path(m['policy']).parent/'report.json').read_text())
                    models.append(dict(family=family,scenario=scenario,seed=seed,method=method,strategy='none',budget=0,
                        graph=m['graph'],policy=m['policy'],policy_sha256=m['policy_sha256'],train_log=m['train'],
                        train_log_sha256=m['train_sha256'],fit_seconds=m['fit_seconds'],train_wsc=m['train_wsc'],train_rules=m['train_rules'],
                        learner_status=m['learner_status'],training=report['training'],query_labels={},reused_legacy=True))
    write_json(OUT/'models.lock.json',models)
    write_json(OUT/'holdout_open.lock.json',dict(models_sha256=file_hash(OUT/'models.lock.json'),
        source_sha256=source_hash(),protocol_sha256=file_hash(OUT/'protocol.lock.json'),models=len(models),
        reason='all models/query transcripts fixed before any fresh test generation or scoring'))


def evaluate():
    protocol=json.loads((OUT/'protocol.lock.json').read_text());lock=json.loads((OUT/'holdout_open.lock.json').read_text())
    if lock['source_sha256']!=source_hash() or lock['models_sha256']!=file_hash(OUT/'models.lock.json'):raise ValueError('lock changed')
    models=json.loads((OUT/'models.lock.json').read_text());entries=[]
    for spec in protocol['holdouts']:
        folder=OUT/'fresh_test'/spec['id']
        if (folder/'manifest.json').exists():entry=json.loads((folder/'manifest.json').read_text())
        else:entry=generate(spec,folder);write_json(folder/'manifest.json',entry)
        entries.append(entry);print(json.dumps(dict(generated=spec['id'])),flush=True)
    write_json(OUT/'holdout_manifest.lock.json',entries)
    rows=[];native=[];errors=[];source_cache={};checks={};audits=[]
    for entry in entries:
        folder=OUT/'fresh_test'/entry['id'];g=load_catalogue(folder/'graph.json');e=Evaluator(g);truth=e.policy(policy(folder/'reference.json'))
        logs=evaluation_logs(g,950003,.05,1.2)
        for m in [m for m in models if m['family']==entry['family']]:
            source=source_cache.setdefault(m['graph'],load_catalogue(m['graph']))
            if file_hash(m['policy'])!=m['policy_sha256']:raise ValueError('policy changed')
            rules=rebind_guards(policy(m['policy']),source,g);predicted=e.policy(rules)
            sig=hashlib.sha256(repr(tuple(r.key for r in rules)).encode()).hexdigest()
            native_key=(entry['id'],sig)
            if native_key not in checks:
                checkfolder=OUT/'native'/entry['id']/sig[:16];checkfolder.mkdir(parents=True,exist_ok=True)
                text=checkfolder/'model.oral';text.write_text(oral_catalogue_text(g)+oral_rules_text(rules))
                permissions,process=author_permissions(text,'ORAL2',checkfolder/'process',timeout=120)
                match=e.permission_bits(permissions)==predicted
                if not match:raise ValueError('native learned policy mismatch')
                checks[native_key]=True;native.append(dict(population=entry['id'],policy_signature=sig,matched=match,process=process))
            identity=dict(family=m['family'],scenario=m['scenario'],seed=m['seed'],method=m['method'],strategy=m['strategy'],budget=m['budget'],population=entry['id'])
            for scope,domain in [('universe',e.all_bits),*logs.items()]:
                rows.append(dict(identity,scope=scope,**metrics(predicted,truth,domain),wsc=sum(r.wsc for r in rules),rules=len(rules),
                    fit_seconds=m['fit_seconds'],learner_status=m['learner_status'],query_labels=m['query_labels'],
                    model_policy_sha256=m['policy_sha256'],population_graph_sha256=entry['artifacts']['graph.json']))
            for category,bits in [('fp',predicted&~truth),('fn',truth&~predicted)]:
                groups=Counter((g.users[e.permission(i)[0]]['__type__'],g.resources[e.permission(i)[1]]['__type__'],e.permission(i)[2]) for i in positions(bits))
                errors.extend(dict(identity,error=category,partition=key,count=count) for key,count in groups.items())
        print(json.dumps(dict(evaluated=entry['id'],rows=len(rows),native_distinct=len(native))),flush=True)
    for cfg in json.loads((OUT/'jobs.lock.json').read_text()):
        spec=json.loads(Path(cfg).read_text());folder=Path(spec['output']);audit=json.loads((folder/'access_audit.json').read_text())
        if audit['blocked_reads']:raise ValueError('worker blocked reads')
        trace=json.loads((folder/'queries.json').read_text());requests=[tuple(t['request']) for t in trace]
        if len(requests)!=200 or len(set(requests))!=200:raise ValueError('query trace violated budget')
        a0=file_hash(folder/'budget_000/train.jsonl');a200=file_hash(folder/'budget_200/train.jsonl')
        audits.append(dict(family=spec['family'],scenario=spec['scenario'],seed=spec['seed'],strategy=spec['strategy'],
            queries=200,permits=sum(t['label']=='PERMIT' for t in trace),denies=sum(t['label']=='DENY' for t in trace),
            forbidden_reads=len(audit['blocked_reads']),initial_log_sha256=a0,final_shared_log_sha256=a200,
            learner_reads=audit['data_reads']))
    groups=defaultdict(list)
    for row in rows:groups[(row['family'],row['scenario'],row['method'],row['strategy'],row['budget'],row['population'],row['scope'])].append(row)
    summary=[]
    for key,items in sorted(groups.items()):
        summary.append(dict(zip(['family','scenario','method','strategy','budget','population','scope'],key),
            **{k:stats([r[k] for r in items]) for k in ['precision','recall','fpr','jaccard','fp','fn','wsc','rules','fit_seconds']},
            gate_all_seeds=all(r['precision'] is not None and r['precision']>=.9 and r['recall'] is not None and r['recall']>=.9 for r in items)))
    write_json(OUT/'results.json',rows);write_json(OUT/'summary.json',summary);write_json(OUT/'error_partitions.json',errors)
    write_json(OUT/'native_checks.json',native);write_json(OUT/'query_audit.json',audits)
    import csv
    fields=['family','scenario','method','strategy','budget','seed','population','scope','precision','recall','fpr','jaccard','tp','fp','tn','fn','universe','wsc','rules','fit_seconds','learner_status']
    with (OUT/'results.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fields,extrasaction='ignore');writer.writeheader();writer.writerows(rows)
    write_json(OUT/'complete.json',dict(models=len(models),rows=len(rows),fresh_populations=len(entries),native_distinct=len(native),
        native_all_matched=all(n['matched'] for n in native),query_timelines=len(audits),total_queries=sum(a['queries'] for a in audits),
        forbidden_reads=sum(a['forbidden_reads'] for a in audits),source_sha256=source_hash(),
        precision_recall_gate='.90/.90 each seed on each fresh population; no post-test selection'))


def main():
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--fit',action='store_true');p.add_argument('--evaluate',action='store_true')
    p.add_argument('--timeline',type=Path);p.add_argument('--oracle',type=Path);args=p.parse_args()
    if args.oracle:return guarded(args.oracle,oracle,lambda s:[s['truth']])
    if args.timeline:return guarded(args.timeline,timeline,lambda s:[s['graph'],s['train'],s['pool'],
        *[x[k] for x in s['reuse_models'] for k in ['policy','report']]])
    if args.prepare:prepare()
    if args.fit:fit_all()
    if args.evaluate:evaluate()

if __name__=='__main__':main()
