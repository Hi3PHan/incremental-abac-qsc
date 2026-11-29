"""Locked observed-log negative-pattern pilot with matched controls/fresh targets."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import json
from pathlib import Path
import platform
import random
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from src.research.baselines import run_process, require_success, author_permissions
from src.research.log_adapter import load_catalogue, read_log, scoped_observations, file_hash
from src.research.model import Observation, Label
from src.research.evaluate import Evaluator, positions
from src.research.negative_pattern_mining import NegativePatternMiner, GraphPatternCache, SignedPolicy, DEFAULTS, select_challenges
from src.research.relational_log import RelationalLogLearner
from src.research.relational_log_worker import ReadGuard
from src.research.generalization_protocol import metrics, stats, evaluation_logs
from src.research.population_generator_v1 import generate, write_json
from src.research.reporting import oral_catalogue_text, oral_rules_text
from src.research.io import rule_from_json
from experiments.run_relational_log_ab import write_log
from experiments.evaluate_relational_population_transfer import rebind_guards

OLD = ROOT/'outputs/research/population_generalization_2026-10-08_v2'
OUT = ROOT/'outputs/research/negative_pattern_2026-10-09_v1'
PYTHON = ROOT/'.research-venv/bin/python'


def source_files():
    return [Path(__file__), ROOT/'experiments/run_relational_log_ab.py',
            ROOT/'experiments/evaluate_relational_population_transfer.py', *sorted((ROOT/'src/research').glob('*.py'))]


def source_hash(): return hashlib.sha256(b''.join(str(p.relative_to(ROOT)).encode()+p.read_bytes() for p in source_files())).hexdigest()


def guarded(config, function, inputs):
    spec = json.loads(Path(config).read_text()); out = Path(spec['output']); out.mkdir(parents=True, exist_ok=True)
    guard = ReadGuard(inputs=[config, *inputs(spec)], output=out); sys.addaudithook(guard.hook)
    try: return function(spec, out)
    finally: write_json(out/'access_audit.json', dict(allowed_inputs=sorted(guard.inputs), data_reads=sorted(guard.reads),
        blocked_reads=guard.blocked, boundary='Python open audit allowlist, not OS sandbox'))


def oracle(spec, out):
    if file_hash(spec['truth']) != spec['truth_sha256']: raise ValueError('oracle truth changed')
    truth = json.loads(Path(spec['truth']).read_text()); pool = set(map(tuple, truth['pool']))
    requests = list(map(tuple, spec['requests']))
    if len(requests) != len(set(requests)) or not set(requests) <= pool: raise ValueError('invalid oracle request')
    write_json(out/'labels.json', [dict(request=r, label=truth['labels']['\t'.join(r)]) for r in requests])


def fingerprint(atoms, matrix, labels):
    return dict(dictionary_sha256=hashlib.sha256(repr(tuple(a.key for a in atoms)).encode()).hexdigest(),
                matrix_sha256=hashlib.sha256(matrix.tobytes()+labels.tobytes()).hexdigest())


def timeline(spec, out):
    for k in ['graph','train','pool']:
        if file_hash(spec[k]) != spec[k+'_sha256']: raise ValueError('public input changed')
    graph = load_catalogue(spec['graph']); train, _ = scoped_observations(read_log(spec['train']), graph, as_of=0, policy_epoch='0')
    train = list(train); pool = list(map(tuple, json.loads(Path(spec['pool']).read_text())))
    initial = {o.permission for o in train}
    if initial & set(pool) or len(pool) != len(set(pool)): raise ValueError('invalid initial/pool split')
    cache = GraphPatternCache(graph, spec['bounds']); used = set(); trace = []; models = []; matched = []; previous = None
    for budget in [0,50,100,150,200]:
        stage = out/f'budget_{budget:03d}'; stage.mkdir()
        if budget:
            if spec['strategy'] == 'random':
                requests = random.Random(spec['seed']+budget).sample([r for r in pool if r not in used],50)
                acquisition = dict(random=50, grant_challenge=0, underobserved=0, fallback=0)
            else:
                requests, acquisition = select_challenges(graph, previous.policy, pool, used, train, seed=spec['seed']+budget)
            if len(requests)!=50 or set(requests)&used or not set(requests)<=set(pool): raise ValueError('query constraint failed')
            cfg=stage/'oracle_config.json'; answer_folder=stage/'oracle'
            write_json(cfg, dict(truth=spec['truth'],truth_sha256=spec['truth_sha256'], requests=requests, output=str(answer_folder)))
            process=run_process([PYTHON,Path(__file__),'--oracle',cfg],stage/'oracle_process',timeout=60,memory_gib=2)
            require_success(process,'request-only train oracle'); answers=json.loads((answer_folder/'labels.json').read_text())
            if [tuple(a['request']) for a in answers] != requests: raise ValueError('oracle returned unrequested labels')
            for answer in answers:
                request=tuple(answer['request']);label=Label(answer['label']);used.add(request)
                train.append(Observation(request,label,label,0,'0','requested_train_oracle'))
                trace.append(dict(request=request,label=label.value,budget=budget))
            acquisition['labels']=dict(Counter(a['label'] for a in answers));write_json(stage/'query.json',acquisition)
        log=stage/'train.jsonl';write_log(log,train); events=read_log(log)
        catalogues={}; learned={}
        # Mine once per stage and reuse the exact candidates for the P/PD ablation.
        for method, allow in [('Patterns_P',False),('Patterns_PD',True)]:
            miner=NegativePatternMiner(allow_deny=allow,cache=cache,**spec['bounds']);miner.fit(graph,events,catalogues=catalogues)
            miner.export(stage/method);learned[method]=miner
        previous=learned['Patterns_PD']
        if budget in [0,200]:
            expected={tuple(r['partition']):{k:r[k] for k in ['dictionary_sha256','matrix_sha256']} for r in previous.report['partitions']}
            for method in ['A','B']:
                control=RelationalLogLearner(method=method,feature_cache=cache,path_limit=3,constraint_limit=7)
                control.fit(graph,events);control.export(stage/method,partition_artifacts=False);learned[method]=control
                actual={p.key:fingerprint(p.raw_features,p.raw_matrix,p.labels) for p in control.partitions}
                if actual != expected: raise ValueError('controls saw different raw dictionaries/matrices/labels')
                matched.append(dict(budget=budget,method=method,partitions=len(actual),matched=True,train_log_sha256=file_hash(log)))
            for method, learner in learned.items():
                models.append(dict(family=spec['family'],scenario='random_05',seed=spec['seed'],method=method,
                    strategy=spec['strategy'] if budget else 'none',budget=budget,graph=spec['graph'],
                    policy=str(stage/method/'policy.json'),policy_sha256=file_hash(stage/method/'policy.json'),
                    report=str(stage/method/'report.json'),report_sha256=file_hash(stage/method/'report.json'),
                    train_log=str(log),train_log_sha256=file_hash(log),training=learner.report['training'],
                    learner_status=learner.report['status'],fit_seconds=learner.report['total_seconds'],
                    query_labels=dict(Counter(t['label'] for t in trace)),
                    candidate_catalogue_shared=method.startswith('Patterns'),
                    fit_cost_note='Patterns_PD reuses candidate catalogue built by Patterns_P; individual times not comparable'))
        write_json(out/'progress.json',dict(budget=budget,training=previous.report['training'],
            permit_rules=len(previous.policy.permit),deny_rules=len(previous.policy.deny)))
    write_json(out/'queries.json',trace);write_json(out/'models.json',models);write_json(out/'matched_inputs.json',matched)


def prepare():
    if OUT.exists(): raise ValueError('output exists; use explicit resume for fixed fitting/evaluation')
    OUT.mkdir(parents=True)
    seeds=json.loads((OLD/'configs/selection.json').read_text())['seeds']
    protocol=dict(kind='pilot; fixed methods, no validation selection or claim of reproducing CODASPY paper',
        families=['eWorkforce','e-doc'],scenarios=['random_05'],seeds=seeds,
        methods=['Patterns_P','Patterns_PD','A','B'],bounds=DEFAULTS,
        strategies=['random','challenge'],query_budget=200,batch=50,
        query_challenge=dict(grant_fraction=.5,underobserved_partition_fraction=.3,random_fraction=.2,screen_size=8192),
        query_driver='Patterns_PD only; all four methods receive identical query labels within a timeline',
        graph_visibility='public source graph only; no target graph or labels in learners/selectors',
        semantics='explicit DENY overrides PERMIT; otherwise default DENY',
        selection='none; every fixed method reported, models locked before generating any target',
        quality_gates=[dict(precision=p,recall=.9,each_seed_each_population=True) for p in [.9,.95,.99]],
        workers=4,worker_seconds=1200,worker_memory_gib=4,
        holdouts=[dict(family=f,N=10 if f=='eWorkforce' else 100,seed=990003+1000*j+37*i,
                      density=d,odds=o,id=('npm_ewf_' if j==0 else 'npm_edoc_')+shift,shift=shift,role='test')
                  for j,f in enumerate(['eWorkforce','e-doc']) for i,(shift,d,o) in enumerate([('standard',1,1),('sparse_low',.5,.5),('dense_high',1.5,2)])],
        limitations=['same-family generator transfer, not new schemas or real organizations',
            'taxonomy objects lack public semantic names; no inferred/added anchors',
            'bounded conjunction search and observed-support alias collapse',
            'explicit DENY adds factorization but cannot distinguish identical full feature vectors',
            'no speed comparison: shared caches/candidate extraction and concurrent workers',
            'one log scenario; pilot transfer study, not all earlier eight scenarios',
            'minimum 50% positive purity for mixed PERMIT is fixed from design, not target tuning'],
        source_sha256=source_hash(),runtime=dict(python=platform.python_version(),platform=platform.platform()))
    write_json(OUT/'protocol.lock.json',protocol);jobs=[];anchor_audit=[]
    for family in protocol['families']:
        graph=OLD/'training_data'/family/'graph.json';g=load_catalogue(graph)
        anchor_audit.append(dict(family=family,opaque_types=[k for k in sorted(g.schema) if not g.fields(k)],
            primitive_fields={k:{field:spec for field,spec in g.fields(k).items() if spec[0] not in g.schema} for k in sorted(g.schema)},
            semantic_labels_added=False,id_constants_learned=False))
        for seed in seeds:
            for strategy in protocol['strategies']:
                out=OUT/'timelines'/family/f'seed_{seed}'/strategy;cfg=out.parent/(strategy+'_config.json')
                spec=dict(family=family,seed=seed,strategy=strategy,graph=str(graph),
                    train=str(OLD/'training_data'/family/'random_05'/f'seed_{seed}'/'initial.jsonl'),
                    pool=str(OLD/'training_data'/family/'random_05'/f'seed_{seed}'/'pool.json'),
                    truth=str(OLD/'train_oracle'/family/'random_05'/f'{seed}.json'),output=str(out),bounds=DEFAULTS)
                for k in ['graph','train','pool','truth']:spec[k+'_sha256']=file_hash(spec[k])
                write_json(cfg,spec);jobs.append(str(cfg))
    write_json(OUT/'jobs.lock.json',jobs);write_json(OUT/'schema_anchor_audit.json',anchor_audit)
    for file in source_files():
        target=OUT/'frozen_source'/file.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(file,target)


def fit_all():
    protocol=json.loads((OUT/'protocol.lock.json').read_text())
    if protocol['source_sha256']!=source_hash(): raise ValueError('source changed after lock')
    jobs=json.loads((OUT/'jobs.lock.json').read_text());receipts=[]
    def run(config):
        spec=json.loads(Path(config).read_text());out=Path(spec['output'])
        if (out/'models.json').exists() and (out/'access_audit.json').exists(): return config,'saved'
        process=run_process([PYTHON,Path(__file__),'--timeline',config],out.parent/(spec['strategy']+'_process'),timeout=1200,memory_gib=4)
        require_success(process,'guarded timeline');return config,'completed'
    with ThreadPoolExecutor(max_workers=protocol['workers']) as executor:
        futures=[executor.submit(run,cfg) for cfg in jobs]
        for n,f in enumerate(as_completed(futures),1):
            cfg,status=f.result();receipts.append(dict(config=cfg,status=status));print(json.dumps(dict(completed=n,total=len(jobs),config=cfg)),flush=True)
    models={};matched=[];audits=[]
    for cfg in jobs:
        spec=json.loads(Path(cfg).read_text());folder=Path(spec['output']);audit=json.loads((folder/'access_audit.json').read_text())
        if audit['blocked_reads']: raise ValueError('forbidden training read')
        requests=json.loads((folder/'queries.json').read_text());unique=set(tuple(r['request']) for r in requests)
        if len(requests)!=200 or len(unique)!=200:raise ValueError('invalid query transcript')
        oracle_audits=[json.loads((folder/f'budget_{b:03d}'/'oracle/access_audit.json').read_text()) for b in [50,100,150,200]]
        if any(a['blocked_reads'] for a in oracle_audits):raise ValueError('forbidden oracle read')
        audits.append(dict(family=spec['family'],seed=spec['seed'],strategy=spec['strategy'],queries=len(requests),
            labels=dict(Counter(r['label'] for r in requests)),forbidden_reads=0,oracle_calls=len(oracle_audits),data_reads=audit['data_reads']))
        matched.extend(json.loads((folder/'matched_inputs.json').read_text()))
        for m in json.loads((folder/'models.json').read_text()):
            key=tuple(m[k] for k in ['family','seed','method','strategy','budget'])
            if key in models:
                if models[key]['policy_sha256']!=m['policy_sha256'] or models[key]['train_log_sha256']!=m['train_log_sha256']:raise ValueError('budget zero controls differ')
            else:models[key]=m
    if source_hash()!=protocol['source_sha256']:raise ValueError('source changed during fit')
    write_json(OUT/'models.lock.json',list(models.values()));write_json(OUT/'matched_input_audit.json',matched)
    write_json(OUT/'query_audit.json',audits);write_json(OUT/'fit_receipts.json',receipts)
    write_json(OUT/'holdout_open.lock.json',dict(models_sha256=file_hash(OUT/'models.lock.json'),source_sha256=source_hash(),
        protocol_sha256=file_hash(OUT/'protocol.lock.json'),reason='all learned models/transcripts frozen before any fresh target generation'))


def load_policy(path):
    doc=json.loads(Path(path).read_text())
    return SignedPolicy.from_document(doc) if 'permit' in doc else SignedPolicy(tuple(rule_from_json(r) for r in doc['rules']))


def evaluate():
    protocol=json.loads((OUT/'protocol.lock.json').read_text());lock=json.loads((OUT/'holdout_open.lock.json').read_text())
    if lock['source_sha256']!=source_hash() or lock['models_sha256']!=file_hash(OUT/'models.lock.json') or lock['protocol_sha256']!=file_hash(OUT/'protocol.lock.json'):raise ValueError('freeze changed')
    models=json.loads((OUT/'models.lock.json').read_text());entries=[]
    for spec in protocol['holdouts']:
        folder=OUT/'fresh_test'/spec['id']
        if (folder/'manifest.json').exists():entry=json.loads((folder/'manifest.json').read_text())
        else:entry=generate(spec,folder);write_json(folder/'manifest.json',entry)
        entries.append(entry);print(json.dumps(dict(generated=spec['id'])),flush=True)
    write_json(OUT/'holdout_manifest.lock.json',entries)
    rows=[];errors=[];native_checks=[];effect_rows=[];sources={}
    for entry in entries:
        folder=OUT/'fresh_test'/entry['id'];g=load_catalogue(folder/'graph.json');e=Evaluator(g)
        truth=e.policy(tuple(rule_from_json(r) for r in json.loads((folder/'reference.json').read_text())['rules']))
        logs=evaluation_logs(g,991003,.05,1.2);native_cache={}
        def native_component(rules):
            signature=hashlib.sha256(repr(tuple(r.key for r in rules)).encode()).hexdigest()
            if signature not in native_cache:
                if not rules:
                    native_cache[signature]=0;return 0
                check=OUT/'native'/entry['id']/signature[:16];check.mkdir(parents=True,exist_ok=True)
                path=check/'component.oral';path.write_text(oral_catalogue_text(g)+oral_rules_text(rules))
                permissions,process=author_permissions(path,'ORAL2',check/'process',timeout=120)
                actual=e.permission_bits(permissions);expected=e.policy(rules)
                if actual!=expected:raise ValueError('native component disagreed')
                native_cache[signature]=actual;native_checks.append(dict(population=entry['id'],signature=signature,matched=True,process=process))
            return native_cache[signature]
        for m in [m for m in models if m['family']==entry['family']]:
            if file_hash(m['policy'])!=m['policy_sha256'] or file_hash(m['report'])!=m['report_sha256']:raise ValueError('model changed')
            if m['graph'] not in sources:sources[m['graph']]=load_catalogue(m['graph'])
            source=sources[m['graph']];original=load_policy(m['policy'])
            policy=SignedPolicy(rebind_guards(original.permit,source,g),rebind_guards(original.deny,source,g))
            permit=e.policy(policy.permit);denied=e.policy(policy.deny);predicted=permit&~denied&e.all_bits
            native=(native_component(policy.permit)&~native_component(policy.deny))&e.all_bits
            if native!=predicted:raise ValueError('native deny-overrides disagreed')
            identity={k:m[k] for k in ['family','scenario','seed','method','strategy','budget']};identity['population']=entry['id']
            effect_rows.append(dict(identity,permit_before_exceptions=permit.bit_count(),denied_grants=(permit&denied).bit_count(),
                false_grants_removed=(permit&denied&~truth).bit_count(),true_grants_removed=(permit&denied&truth).bit_count(),native_combined_matched=True))
            for scope,domain in [('universe',e.all_bits),*logs.items()]:
                rows.append(dict(identity,scope=scope,**metrics(predicted,truth,domain),wsc=policy.wsc,
                    permit_rules=len(policy.permit),deny_rules=len(policy.deny),rules=len(policy.permit)+len(policy.deny),
                    fit_seconds=m['fit_seconds'],learner_status=m['learner_status'],model_policy_sha256=m['policy_sha256'],
                    population_graph_sha256=entry['artifacts']['graph.json']))
            for category,bits in [('fp',predicted&~truth),('fn',truth&~predicted)]:
                groups=Counter((g.users[e.permission(i)[0]]['__type__'],g.resources[e.permission(i)[1]]['__type__'],e.permission(i)[2]) for i in positions(bits))
                errors.extend(dict(identity,error=category,partition=key,count=n) for key,n in groups.items())
        write_json(OUT/'results.partial.json',rows);write_json(OUT/'native_checks.partial.json',native_checks)
        print(json.dumps(dict(evaluated=entry['id'],rows=len(rows),native_components=len(native_checks))),flush=True)
    groups=defaultdict(list)
    for r in rows:groups[tuple(r[k] for k in ['family','scenario','method','strategy','budget','population','scope'])].append(r)
    summary=[]
    for key,items in sorted(groups.items()):
        summary.append(dict(zip(['family','scenario','method','strategy','budget','population','scope'],key),
            **{k:stats([r[k] for r in items]) for k in ['precision','recall','fpr','jaccard','fp','fn','wsc','rules','fit_seconds']}))
    grouped=defaultdict(list)
    for r in rows:
        if r['scope']=='universe':grouped[tuple(r[k] for k in ['family','method','strategy','budget'])].append(r)
    gates=[]
    for key,items in sorted(grouped.items()):
        for threshold in [.9,.95,.99]:
            quality=all(r['precision'] is not None and r['precision']>=threshold and r['recall'] is not None and r['recall']>=.9 for r in items)
            gates.append(dict(zip(['family','method','strategy','budget'],key),precision_threshold=threshold,recall_threshold=.9,
                quality_passed=quality,all_training_completed=all(r['learner_status']=='completed' for r in items),
                seeds=len({r['seed'] for r in items}),populations=len({r['population'] for r in items})))
    write_json(OUT/'results.json',rows);write_json(OUT/'summary.json',summary);write_json(OUT/'quality_gate.json',gates)
    write_json(OUT/'error_partitions.json',errors);write_json(OUT/'native_checks.json',native_checks);write_json(OUT/'deny_effects.json',effect_rows)
    fields=['family','scenario','method','strategy','budget','seed','population','scope','precision','recall','fpr','jaccard','tp','fp','tn','fn','universe','wsc','rules','permit_rules','deny_rules','fit_seconds','learner_status']
    with (OUT/'results.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fields,extrasaction='ignore');writer.writeheader();writer.writerows(rows)
    write_json(OUT/'complete.json',dict(models=len(models),rows=len(rows),populations=len(entries),native_components=len(native_checks),
        native_combined_checks=len(effect_rows),native_all_matched=True,source_sha256=source_hash(),
        quality_gate_cells=len(gates),quality_gate_passed=sum(g['quality_passed'] for g in gates)))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--prepare',action='store_true');ap.add_argument('--fit',action='store_true');ap.add_argument('--evaluate',action='store_true')
    ap.add_argument('--timeline',type=Path);ap.add_argument('--oracle',type=Path);args=ap.parse_args()
    if args.oracle:return guarded(args.oracle,oracle,lambda s:[s['truth']])
    if args.timeline:return guarded(args.timeline,timeline,lambda s:[s['graph'],s['train'],s['pool']])
    if args.prepare:prepare()
    if args.fit:fit_all()
    if args.evaluate:evaluate()


if __name__=='__main__':main()
