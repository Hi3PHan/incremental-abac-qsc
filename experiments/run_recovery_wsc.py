"""Locked recovery/WSC pilot, with isolated fits and validation before test."""
import argparse
from collections import defaultdict,Counter
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys
from time import perf_counter
import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.research.baselines import run_process,author_permissions
from src.research.log_adapter import load_catalogue,read_log,file_hash,catalogue_document,scoped_observations,LogEvent
from src.research.model import Label
from src.research.evaluate import Evaluator,encode,positions
from src.research.io import rule_from_json,rule_json
from src.research.reporting import oral_catalogue_text,oral_rules_text
from src.research.population_generator_v1 import generate,write_json,digest,SOURCE
from src.research.semantic_codes import constructor_vocabulary,categorical_mapping,enrich_catalogue,RecoveryCache
from src.research.recovery_wsc import BUDGETS,optimal_cover,greedy_cover,witness_candidates,complexity,union
from src.research.negative_pattern_mining import candidate_catalogue,DEFAULTS as PATTERN_DEFAULTS,merge_rules,greedy_exception_cover
from src.research.failure_guided_synthesis import enumerate_failure_rules,DEFAULTS as FAILURE_DEFAULTS
from src.research.typed_rule_synthesis import enumerate_rules,cover_portfolio
from src.research.relational_log import RelationalLogLearner,type_guards
from src.research.relational_log_worker import ReadGuard
from src.research.generalization_protocol import metrics
from experiments.evaluate_relational_population_transfer import rebind_guards

OLD=ROOT/'outputs/research/population_generalization_2026-10-08_v2'
DIAG=ROOT/'outputs/research/rebac_diagnostics_2026-10-09_v1'
PILOT=ROOT/'outputs/research/negative_pattern_2026-10-09_v1'
OUT=ROOT/'outputs/research/recovery_wsc_2026-10-10_v5'
PYTHON=ROOT/'.research-venv/bin/python'
METHODS=['A','B','Patterns_P','Failure_old','Patterns_opt','Witness_opt']
SEEDS=[830003,830011,830023,830041,830051]


def read(path):return json.loads(Path(path).read_text())
def source_files():return [Path(__file__),ROOT/'experiments/report_recovery_wsc.py',ROOT/'experiments/evaluate_relational_population_transfer.py',*sorted((ROOT/'src/research').glob('*.py'))]
def source_hash():return digest({str(p.relative_to(ROOT)):file_hash(p) for p in source_files()})
def load_rules(path):return tuple(rule_from_json(r) for r in read(path)['rules'])


def semantic_public(entry,folder,out):
    # Materialize object-only metadata before any mapping. No rules enter mapping.
    text=(folder/'original.abac_txt').read_text()
    public='\n'.join(line for line in text.splitlines() if line.strip().startswith(('object(','class(')))+'\n'
    path=out/'object_metadata.oral';path.parent.mkdir(parents=True,exist_ok=True);path.write_text(public)
    source=(SOURCE/'src/util/CaseStudyGenerator.java').read_text()
    vocabulary=constructor_vocabulary(source,entry['family'])
    mapping=categorical_mapping(public,entry['namespace'],entry['family'],vocabulary)
    actual=load_catalogue(folder/'graph.json')
    for identity,m in mapping.items():
        if identity not in actual.nodes or actual.nodes[identity]['__type__']!=m['type']:raise ValueError('semantic public mapping mismatch')
    write_json(out/'semantic_mapping.json',dict(population=entry['id'],family=entry['family'],mapping=mapping,
        vocabulary=vocabulary,source_sha256=file_hash(SOURCE/'src/util/CaseStudyGenerator.java'),
        object_metadata_sha256=file_hash(path),policy_parsed=False,instance_codes_created=False))
    return mapping


def prepare():
    if OUT.exists():raise ValueError('output exists; resume explicitly')
    OUT.mkdir(parents=True);manifest=read(OLD/'population_manifest.lock.json')['populations']
    targets=[]
    for f,family in enumerate(['eWorkforce','e-doc']):
        for role,count in [('validation',2),('test',3)]:
            for shift,density,odds in [('standard',1,1),('sparse_low',.5,.5),('dense_high',1.5,2)]:
                for replica in range(count):
                    targets.append(dict(id=f'rw_{f}_{role}_{shift}_{replica}',family=family,role=role,shift=shift,
                        N=10 if f==0 else 100,seed=1010003+f*10000+(0 if role=='validation' else 1000)+
                        ['standard','sparse_low','dense_high'].index(shift)*100+replica*17,density=density,odds=odds))
    protocol=dict(kind='recovery/WSC pilot; not publication readiness or algorithm novelty proof',
        families=['eWorkforce','e-doc'],representations=['R0','R1'],methods=METHODS,log_seeds=SEEDS,
        wsc_budgets=list(BUDGETS),body_main=3,body_ablation=6,
        labels='random_05 confirmed labels; full labels diagnostic only; UNKNOWN excluded',queries=0,
        semantics='ORAL2 PERMIT only; default DENY; native negated conditions allowed',
        semantic_codes='public constructor categorical vocabulary, object-only mapping; no policy whitelist',
        precision_thresholds=[.9,.95,.99],primary_precision=.9,recall_goal=.9,
        max_expansions=100000,max_candidates=6000,solver_seconds_per_stage=5,
        fit_seconds=1800,memory_gib=8,timed_workers=1,
        control_note='CART natural depth; beam body<=3; causal search/cover contrasts use matching body/atoms',
        selection='per family/representation/method/body: all seed/pop P90R90 then smallest mean WSC; else all P90 then max mean recall; otherwise no feasible policy',
        decision=dict(recall_gain=.05,wsc_reduction=.2,max_other_family_recall_loss=.02,primary_common_wsc=256,
            same_quality_recall_tolerance=.01,paired_ci_lower_required_positive=True),
        targets=targets,source_sha256=source_hash(),
        interpretation='two author-generated policy families; log seeds are not independent populations')
    write_json(OUT/'protocol.lock.json',protocol);jobs=[]
    old_inventory={str(p.relative_to(ROOT)):file_hash(p) for p in sorted((DIAG/'frozen_source').rglob('*.py'))}
    write_json(OUT/'previous_artifacts.lock.json',dict(diagnostics_models=file_hash(DIAG/'models.lock.json'),
        diagnostics_scores=file_hash(DIAG/'scores.json'),negative_models=file_hash(PILOT/'models.lock.json'),frozen_inventory=old_inventory))
    for family in protocol['families']:
        mapping={}
        for entry in [p for p in manifest if p['family']==family and p['role']=='train']:
            mapping.update(semantic_public(entry,OLD/'populations'/entry['id'],OUT/'semantic_source'/entry['id']))
        raw=load_catalogue(OLD/'training_data'/family/'graph.json')
        for representation,graph in [('R0',raw),('R1',enrich_catalogue(raw,mapping))]:
            public=OUT/'inputs'/family/representation/'graph.json';write_json(public,catalogue_document(graph))
            data=np.load(DIAG/'inputs'/family/'full_labels.npz');labels=public.parent/'full_labels.npz'
            np.savez_compressed(labels,indexes=data['indexes'],labels=data['labels'])
            write_json(public.parent/'domain.json',read(DIAG/'inputs'/family/'domain.json'))
            for supervision in ['full',*[f'sparse_{seed}' for seed in SEEDS]]:
                labelpath=labels if supervision=='full' else OLD/'training_data'/family/'random_05'/f'seed_{supervision.split("_")[1]}'/'initial.jsonl'
                for method in METHODS:
                    for body in ([3,6] if method in ['Failure_old','Witness_opt'] else [3]):
                        name=f'{family}_{representation}_{supervision}_{method}_b{body}'
                        out=OUT/'fits'/name;config=OUT/'jobs'/(name+'.json')
                        spec=dict(id=name,family=family,representation=representation,supervision=supervision,
                            method=method,body=body,graph=str(public),labels=str(labelpath),output=str(out),
                            graph_sha256=file_hash(public),labels_sha256=file_hash(labelpath),source_sha256=source_hash())
                        write_json(config,spec);jobs.append(str(config))
    write_json(OUT/'jobs.lock.json',jobs)
    for p in source_files():
        target=OUT/'frozen_source'/p.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,target)


def events_for(spec,graph):
    if spec['supervision']!='full':return list(read_log(spec['labels']))
    evaluator=Evaluator(graph);data=np.load(spec['labels'])
    return [LogEvent(evaluator.permission(int(i)),0,'0','0',Label.PERMIT if y else Label.DENY,
        Label.PERMIT if y else Label.DENY,'full_train_diagnostic') for i,y in zip(data['indexes'],data['labels'])]


def worker(config):
    spec=read(config);out=Path(spec['output']);out.mkdir(parents=True,exist_ok=True)
    if source_hash()!=spec['source_sha256']:raise ValueError('source changed')
    for key in ['graph','labels']:
        if file_hash(spec[key])!=spec[key+'_sha256']:raise ValueError('input changed')
    guard=ReadGuard(inputs=[config,spec['graph'],spec['labels']],output=out);sys.addaudithook(guard.hook)
    try:
        start=perf_counter();graph=load_catalogue(spec['graph']);events=events_for(spec,graph)
        observations,scope=scoped_observations(events,graph,as_of=0,policy_epoch='0')
        rows=[o for o in observations if o.confirmed_label!=Label.UNKNOWN]
        cache=RecoveryCache(graph);models=[];partitions=[];candidates=[];candidate_hashes=[]
        if spec['method'] in ['A','B']:
            learner=RelationalLogLearner(method=spec['method'],feature_cache=cache,path_limit=3,constraint_limit=7,max_atoms=3)
            learner.fit(graph,events);learner.export(out/'natural',partition_artifacts=False)
            variants=[(None,learner.rules,dict(status='incomplete' if learner.report['status']=='incomplete' else 'feasible',
                optimal=False,certificate_scope='natural CART/beam output',learner=learner.report))]
        else:
            groups=defaultdict(list)
            for o in rows:
                s,r,a=o.permission;groups[graph.users[s]['__type__'],graph.resources[r]['__type__'],a].append(o)
            positive_offset=0;old_policies=[]
            for key,part in sorted(groups.items()):
                if not any(o.confirmed_label==Label.PERMIT for o in part):continue
                atoms,matrix=cache.matrix(key,part);labels=np.array([o.confirmed_label==Label.PERMIT for o in part],dtype=np.uint8)
                cfg=dict(PATTERN_DEFAULTS,max_body=spec['body']);guards=type_guards(graph,*key[:2])
                fingerprints=dict(dictionary_sha256=digest(tuple(a.key for a in atoms)),matrix_sha256=hashlib.sha256(matrix.tobytes()+labels.tobytes()).hexdigest())
                if spec['method'] in ['Patterns_P','Patterns_opt']:
                    pool,search=candidate_catalogue(atoms,matrix,labels,guards,key[2],cfg)
                    positive=encode(labels);negative=((1<<len(labels))-1)^positive
                    pool=[(r,m&positive) for r,m in pool if m&positive and not m&negative]
                    if spec['method']=='Patterns_P':
                        old,_,_=greedy_exception_cover(pool,positive,negative,False,.5);old_policies.extend(old)
                elif spec['method']=='Failure_old':
                    failure_cfg=dict(FAILURE_DEFAULTS,max_body=spec['body'],max_expansions=100000,max_candidates=6000,portfolio_size=1)
                    pool,search=enumerate_failure_rules(atoms,matrix,labels,guards,key[2],failure_cfg)
                    portfolio,receipt=cover_portfolio(pool,failure_cfg);old_policies.extend(portfolio[0]);search['cover']=receipt
                else:
                    initial_cfg=dict(FAILURE_DEFAULTS,max_body=min(3,spec['body']),max_expansions=50000,max_candidates=2000)
                    initial,initial_report=enumerate_rules(atoms,matrix,labels,guards,key[2],initial_cfg)
                    _,_,public_matrix=cache.part(key)
                    pool,search=witness_candidates(atoms,matrix,labels,guards,key[2],public_matrix,initial,
                        max_body=spec['body'],max_expansions=100000,max_candidates=6000)
                    search['initial']=initial_report
                positive_rows=list(positions(encode(labels)));indices={i:positive_offset+j for j,i in enumerate(positive_rows)}
                global_pool=[]
                for rule,mask in pool:
                    support=0
                    for i in positions(mask):support|=1<<indices[i]
                    global_pool.append((rule,support))
                candidates.extend(global_pool);positive_offset+=len(positive_rows)
                candidate_hashes.append(dict(partition=key,sha256=digest([(r.key,str(m)) for r,m in pool]),**fingerprints))
                partitions.append(dict(partition=key,features=len(atoms),rows=len(part),permits=int(labels.sum()),
                    candidate_union=int(union(pool).bit_count()),search=search,**fingerprints))
            write_json(out/'candidate_receipt.json',dict(partitions=partitions,candidate_hashes=candidate_hashes,
                candidates=len(candidates),union_positive=union(candidates).bit_count(),seconds=perf_counter()-start))
            variants=[]
            if spec['method']=='Failure_old':variants=[(None,merge_rules(old_policies),dict(status='feasible',optimal=False,certificate_scope='existing failure-guided search and partition covers'))]
            else:
                for budget in BUDGETS:
                    stage=perf_counter()
                    if spec['method']=='Patterns_P' and budget is None:
                        rules=merge_rules(old_policies);receipt=dict(status='feasible',optimal=False,certificate_scope='original partition greedy; unbounded',covered_positive=union(candidates).bit_count())
                    else:rules,receipt=(greedy_cover(candidates,budget) if spec['method']=='Patterns_P' else optimal_cover(candidates,budget,seconds=5))
                    receipt['cover_seconds']=perf_counter()-stage;variants.append((budget,rules,receipt))
        evaluator=Evaluator(graph)
        observed_indexes=[evaluator.index(o.permission) for o in rows]
        domain=encode(np.isin(np.arange(evaluator.n),observed_indexes))
        truth=evaluator.permission_bits(o.permission for o in rows if o.confirmed_label==Label.PERMIT)
        for budget,rules,receipt in variants:
            predicted=evaluator.policy(rules);training=metrics(predicted,truth,domain)
            if training['fp']:raise ValueError('learned policy contradicts confirmed DENY')
            name='unbounded' if budget is None else f'wsc_{budget}'
            folder=out/name;write_json(folder/'policy.json',dict(rules=[rule_json(r) for r in rules],semantics='PERMIT_default_DENY'))
            (folder/'policy.oral').write_text(oral_rules_text(rules))
            search_truncated=any(p['search'].get('truncated',False) or p['search'].get('initial',{}).get('truncated',False) for p in partitions)
            report=dict(training=training,scope=scope,complexity=complexity(rules),solver=receipt,partitions=partitions,
                status=receipt['status'],search_incomplete=search_truncated,grammar_complete=False,
                total_seconds=perf_counter()-start,identity_instance_constants_allowed=False,queries=0,
                complete_acl_used=spec['supervision']=='full',target_access=False)
            write_json(folder/'report.json',report)
            models.append(dict(**{k:spec[k] for k in ['family','representation','supervision','method','body','graph']},
                budget=budget,fit_id=spec['id'],policy=str(folder/'policy.json'),policy_sha256=file_hash(folder/'policy.json'),
                report=str(folder/'report.json'),report_sha256=file_hash(folder/'report.json'),**complexity(rules),
                fit_seconds=report['total_seconds'],status=report['status'],search_incomplete=search_truncated))
        write_json(out/'models.json',models)
    finally:write_json(out/'access_audit.json',dict(allowed_inputs=sorted(guard.inputs),data_reads=sorted(guard.reads),blocked_reads=guard.blocked))


def fit_all():
    protocol=read(OUT/'protocol.lock.json')
    if source_hash()!=protocol['source_sha256']:raise ValueError('source changed after lock')
    jobs=read(OUT/'jobs.lock.json');records=[]
    for i,config in enumerate(jobs):
        spec=read(config);out=Path(spec['output']);terminal=out/'models.json'
        processfile=out.parent/(out.name+'_process')/'process.json'
        if not terminal.exists() and not processfile.exists():
            process=run_process([PYTHON,Path(__file__),'--worker',config],processfile.parent,timeout=1800,memory_gib=8)
            print(json.dumps(dict(completed=i+1,total=len(jobs),job=spec['id'],status=process['status'])),flush=True)
        process=read(processfile)
        records.append(dict(id=spec['id'],config=config,**process))
        # Runtime resource failures remain outcomes; implementation failures stop.
        if process['status']=='failed':raise RuntimeError(f'fit failed: {spec["id"]}; inspect process output')
    models=[m for cfg in jobs for m in (read(Path(read(cfg)['output'])/'models.json') if (Path(read(cfg)['output'])/'models.json').exists() else [])]
    write_json(OUT/'fit_processes.json',records);write_json(OUT/'models.lock.json',models)
    write_json(OUT/'fit_freeze.json',dict(source_sha256=source_hash(),models_sha256=file_hash(OUT/'models.lock.json'),protocol_sha256=file_hash(OUT/'protocol.lock.json')))


def capacities():
    from experiments.run_rebac_diagnostics import capacity_worker
    output=[]
    datasets=read(DIAG/'datasets.lock.json')
    entries=read(PILOT/'holdout_manifest.lock.json')
    for d in datasets:
        for rep in ['R0','R1']:
            folder=OUT/'capacity'/(d['id']+'_'+rep);terminal=folder/'capacity.json'
            if terminal.exists():output.append(read(terminal));continue
            # Capacity implementation is reused with the new public cache by local binding.
            import experiments.run_rebac_diagnostics as diagnostics
            diagnostics.FastPatternCache=RecoveryCache
            graph=OUT/'inputs'/d['family']/rep/'graph.json'
            if d['role']!='development_train':
                entry=next(e for e in entries if e['id']==d['id']);original=PILOT/'fresh_test'/entry['id']
                mapping=semantic_public(entry,original,OUT/'semantic_development'/entry['id'])
                g=load_catalogue(original/'graph.json');graph=OUT/'development'/entry['id']/rep/'graph.json'
                write_json(graph,catalogue_document(enrich_catalogue(g,mapping) if rep=='R1' else g))
            spec=dict(d,graph=str(graph),dictionary_graph=str(OUT/'inputs'/d['family']/rep/'graph.json'))
            folder.mkdir(parents=True,exist_ok=True);capacity_worker(spec,folder)
            result=read(terminal);result['representation']=rep;write_json(terminal,result)
            output.append(result);print(json.dumps(dict(capacity=d['id'],representation=rep)),flush=True)
    write_json(OUT/'capacity_summary.json',output)


def native_check(graph,rules,folder):
    folder=Path(folder);receipt=folder/'matched.json'
    if receipt.exists():return read(receipt)
    folder.mkdir(parents=True,exist_ok=True)
    if not rules:result=dict(matched=True,empty_policy=True)
    else:
        path=folder/'policy.oral';path.write_text(oral_catalogue_text(graph)+oral_rules_text(rules))
        permissions,process=author_permissions(path,'ORAL2',folder/'process',timeout=120)
        evaluator=Evaluator(graph)
        if evaluator.permission_bits(permissions)!=evaluator.policy(rules):raise ValueError('native exported policy differs')
        result=dict(matched=True,process=process)
    write_json(receipt,result);return result


def score_source():
    models=read(OUT/'models.lock.json');rows=[];checks=[]
    for family in ['eWorkforce','e-doc']:
        full=np.load(OUT/'inputs'/family/'R0/full_labels.npz');indexes=full['indexes'];labels=full['labels']
        for rep in ['R0','R1']:
            g=load_catalogue(OUT/'inputs'/family/rep/'graph.json');e=Evaluator(g)
            mask=np.zeros(e.n,dtype=np.uint8);mask[indexes]=1;domain=encode(mask)
            mask[:]=0;mask[indexes]=labels;truth=encode(mask)
            for model in [m for m in models if m['family']==family and m['representation']==rep]:
                rules=load_rules(model['policy']);predicted=e.policy(rules)
                observed=domain if model['supervision']=='full' else e.permission_bits(o.permission for o in read_log(OLD/'training_data'/family/'random_05'/f'seed_{model["supervision"].split("_")[1]}'/'initial.jsonl') if o.confirmed_label!=Label.UNKNOWN)
                check=native_check(g,rules,OUT/'native_source'/family/rep/model['policy_sha256'][:20]);checks.append(dict(fit_id=model['fit_id'],budget=model['budget'],**check))
                for scope,mask in [('universe',domain),('unlogged',domain&~observed)]:
                    rows.append(dict(model,role='development_train',population=family+'_train',shift='merged',scope=scope,
                        **metrics(predicted,truth,mask),exact_recovery=(predicted&mask)==(truth&mask)))
            print(json.dumps(dict(source_scored=family,representation=rep)),flush=True)
    write_json(OUT/'source_scores.json',rows);write_json(OUT/'native_source_checks.json',checks)


def generate_and_score(role):
    freeze=read(OUT/'fit_freeze.json')
    if freeze['source_sha256']!=source_hash() or freeze['models_sha256']!=file_hash(OUT/'models.lock.json'):raise ValueError('fit freeze changed')
    if role=='test' and not (OUT/'selection.lock.json').exists():raise ValueError('test requires locked validation selection')
    protocol=read(OUT/'protocol.lock.json');models=read(OUT/'models.lock.json');scores=[];entries=[]
    selected={p for choice in read(OUT/'selection.lock.json')['choices'] for p in choice.get('policies',[])} if role=='test' else set()
    for spec in [s for s in protocol['targets'] if s['role']==role]:
        folder=OUT/role/spec['id'];manifest=folder/'manifest.json'
        if manifest.exists():entry=read(manifest)
        else:entry=generate(spec,folder);write_json(manifest,entry)
        entries.append(entry);mapping=semantic_public(entry,folder,OUT/'semantic_targets'/spec['id'])
        original=load_catalogue(folder/'graph.json');reference=tuple(rule_from_json(r) for r in read(folder/'reference.json')['rules'])
        for rep in ['R0','R1']:
            graph=enrich_catalogue(original,mapping) if rep=='R1' else original;write_json(folder/rep/'graph.json',catalogue_document(graph))
            evaluator=Evaluator(graph);truth=evaluator.policy(reference)
            source=load_catalogue(OUT/'inputs'/spec['family']/rep/'graph.json')
            for model in [m for m in models if m['family']==spec['family'] and m['representation']==rep]:
                if file_hash(model['policy'])!=model['policy_sha256']:raise ValueError('policy changed')
                rules=rebind_guards(load_rules(model['policy']),source,graph);predicted=evaluator.policy(rules)
                if model['policy'] in selected:native_check(graph,rules,OUT/'native_selected'/spec['id']/rep/model['policy_sha256'][:20])
                scores.append(dict(model,role=role,population=spec['id'],shift=spec['shift'],scope='universe',
                    **metrics(predicted,truth,evaluator.all_bits),exact_recovery=predicted==truth))
        write_json(OUT/(role+'_scores.partial.json'),scores)
        print(json.dumps(dict(evaluated=spec['id'],rows=len(scores))),flush=True)
    write_json(OUT/(role+'_manifest.lock.json'),entries);write_json(OUT/(role+'_scores.json'),scores)


def select():
    rows=[r for r in read(OUT/'validation_scores.json') if r['supervision']!='full'];groups=defaultdict(list)
    for r in rows:groups[r['family'],r['representation'],r['method'],r['body']].append(r)
    choices=[]
    for key,items in sorted(groups.items()):
        candidates=[]
        for budget in {r['budget'] for r in items}:
            subset=[r for r in items if r['budget']==budget]
            if len(subset)!=30:continue
            precision=all(r['precision'] is not None and r['precision']>=.9 for r in subset)
            goal=precision and all(r['recall'] is not None and r['recall']>=.9 for r in subset)
            if precision:candidates.append((0 if goal else 1,np.mean([r['wsc'] for r in subset]) if goal else -np.mean([r['recall'] for r in subset]),
                np.mean([r['wsc'] for r in subset]),-1 if budget is None else budget,subset,goal))
        if not candidates:choices.append(dict(zip(['family','representation','method','body'],key),status='no_feasible_policy',policies=[]));continue
        best=min(candidates,key=lambda x:x[:4]);subset=best[4]
        choices.append(dict(zip(['family','representation','method','body'],key),budget=subset[0]['budget'],
            status='goal_met' if best[5] else 'precision_met_recall_below_goal',policies=sorted({r['policy'] for r in subset}),
            validation_mean_precision=float(np.mean([r['precision'] for r in subset])),validation_mean_recall=float(np.mean([r['recall'] for r in subset])),wsc=float(np.mean([r['wsc'] for r in subset]))))
    write_json(OUT/'selection.lock.json',dict(choices=choices,source_sha256=source_hash(),models_sha256=file_hash(OUT/'models.lock.json'),
        validation_sha256=file_hash(OUT/'validation_scores.json'),selection_rule=read(OUT/'protocol.lock.json')['selection'],test_generated=False))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--worker',type=Path)
    for stage in ['prepare','fit','capacity','source','validation','select','test']:ap.add_argument('--'+stage,action='store_true')
    args=ap.parse_args()
    if args.worker:return worker(args.worker)
    if args.prepare:prepare()
    if args.fit:fit_all()
    if args.capacity:capacities()
    if args.source:score_source()
    if args.validation:generate_and_score('validation')
    if args.select:select()
    if args.test:generate_and_score('test')


if __name__=='__main__':main()
