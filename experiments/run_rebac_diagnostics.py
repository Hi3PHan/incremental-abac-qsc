"""Separate evaluator-only representation/full-label/semantic diagnostics."""
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor,as_completed
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
from time import perf_counter
import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.research.evaluate import Evaluator,positions
from src.research.log_adapter import load_catalogue,read_log,file_hash,catalogue_document,LogEvent
from src.research.model import Label
from src.research.io import rule_from_json,rule_json
from src.research.population_generator_v1 import write_json,digest
from src.research.generalization_protocol import metrics
from src.research.negative_pattern_mining import NegativePatternMiner,SignedPolicy,DEFAULTS,graph_patterns
from src.research.representation_diagnostics import FastPatternCache,ideal_group_ceiling
from src.research.relational_log import RelationalLogLearner
from src.research.relational_log_worker import ReadGuard
from src.research.baselines import run_process,require_success,author_permissions
from src.research.reporting import oral_catalogue_text,oral_rules_text
from src.research.parser import parse
from src.research.relational_populations import namespace_catalogue,namespace_rules
from experiments.evaluate_relational_population_transfer import rebind_guards

OLD=ROOT/'outputs/research/population_generalization_2026-10-08_v2'
PILOT=ROOT/'outputs/research/negative_pattern_2026-10-09_v1'
OUT=ROOT/'outputs/research/rebac_diagnostics_2026-10-09_v1'
PYTHON=ROOT/'.research-venv/bin/python'


def files():return [Path(__file__),ROOT/'experiments/evaluate_relational_population_transfer.py',*sorted((ROOT/'src/research').glob('*.py'))]
def code_hash():return digest({str(p.relative_to(ROOT)):file_hash(p) for p in files()})
def read(path):return json.loads(Path(path).read_text())
def policy(path):
    d=read(path)
    return SignedPolicy.from_document(d) if 'permit' in d else SignedPolicy(tuple(rule_from_json(r) for r in d['rules']))


def unpack(bits,size):return np.unpackbits(np.frombuffer(bits.to_bytes((size+7)//8,'little'),dtype=np.uint8),bitorder='little')[:size]


def prepare():
    if OUT.exists():raise ValueError('diagnostic output exists')
    OUT.mkdir(parents=True);manifest=read(OLD/'population_manifest.lock.json')['populations'];datasets=[];jobs=[]
    protocol=dict(kind='post-pilot diagnostics, not independent confirmation or deployable oracle learner',
        capacity='all raw public features + exact type/action; whole feature groups; global precision constraint',
        optimization='bounded integer knapsack aggregated by (PERMIT,DENY) counts; 60s, report exact or certified upper bound',
        thresholds=[.9,.95,.99],recall_required=.9,
        full_labels='entire original within-population train domains, never cross-population requests',
        sparse='same original random_05 logs, five seeds, no queries',methods=['Patterns_P','Patterns_PD','A','B'],
        bounds=DEFAULTS,full_fit_memory_gib=8,full_fit_seconds=1200,workers=2,
        source_sha256=code_hash(),pilot_models_sha256=file_hash(PILOT/'models.lock.json'),
        transfer='already-viewed pilot populations reused only for diagnostics; no fresh confirmation claim',
        semantic_mapping='original generator IDs/mappings only for evaluator audit, never supplied to learner',
        stage_separation='learner inputs: public source graph + confirmed train label file; no reference or target')
    write_json(OUT/'protocol.lock.json',protocol)
    prior=read(PILOT/'models.lock.json')
    for family in ['eWorkforce','e-doc']:
        graph=OLD/'training_data'/family/'graph.json';g=load_catalogue(graph);e=Evaluator(g);indexes=[];labels=[];parts=[]
        for entry in [p for p in manifest if p['family']==family and p['role']=='train']:
            folder=OLD/'populations'/entry['id'];local=load_catalogue(folder/'graph.json');le=Evaluator(local)
            rules=tuple(rule_from_json(r) for r in read(folder/'reference.json')['rules']);truth=le.policy(rules)
            u=np.array([e.ui[s] for s in le.users],dtype=np.int64);r=np.array([e.ri[t] for t in le.resources],dtype=np.int64)
            idx=((u[:,None]*len(e.resources)+r[None,:]).reshape(-1,1)*len(e.actions)+np.arange(len(e.actions))).ravel()
            indexes.append(idx);labels.append(unpack(truth,le.n));parts.append(dict(population=entry['id'],requests=le.n,permits=truth.bit_count(),reference_sha256=file_hash(folder/'reference.json'),native_preverified=read(folder/'validity.json')['native_matched']))
        idx=np.concatenate(indexes);lab=np.concatenate(labels);order=np.argsort(idx);idx=idx[order];lab=lab[order]
        if len(np.unique(idx))!=len(idx):raise ValueError('train domains overlap')
        truthfile=OUT/'inputs'/family/'full_labels.npz';truthfile.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(truthfile,indexes=idx,labels=lab)
        write_json(truthfile.parent/'domain.json',dict(family=family,requests=len(idx),permits=int(lab.sum()),merged_cartesian_requests=e.n,
            excluded_cross_population_requests=e.n-len(idx),components=parts,labels_role='privileged development diagnostic only'))
        datasets.append(dict(id=family+'_train',family=family,role='development_train',graph=str(graph),dictionary_graph=str(graph),labels=str(truthfile),labels_sha256=file_hash(truthfile)))
        public=OUT/'inputs'/family/'public.json';write_json(public,read(graph))
        for supervision in ['full',*[f'sparse_{s}' for s in read(PILOT/'protocol.lock.json')['seeds']]]:
            out=OUT/'learned'/family/supervision;cfg=out.parent/(supervision+'_config.json')
            prior_policies=[]
            if supervision=='full':labelpath=truthfile
            else:
                seed=int(supervision.split('_')[1]);labelpath=OLD/'training_data'/family/'random_05'/f'seed_{seed}'/'initial.jsonl'
                prior_policies=[dict(method=m['method'],path=m['policy'],sha256=m['policy_sha256']) for m in prior if m['family']==family and m['seed']==seed and m['strategy']=='none']
            spec=dict(family=family,supervision=supervision,graph=str(public),labels=str(labelpath),output=str(out),
                prior_policies=prior_policies,graph_sha256=file_hash(public),labels_sha256=file_hash(labelpath),source_sha256=code_hash())
            write_json(cfg,spec);jobs.append(str(cfg))
    for entry in read(PILOT/'holdout_manifest.lock.json'):
        folder=PILOT/'fresh_test'/entry['id'];graph=folder/'graph.json';g=load_catalogue(graph);e=Evaluator(g)
        truth=e.policy(tuple(rule_from_json(r) for r in read(folder/'reference.json')['rules']))
        labelfile=OUT/'inputs'/entry['id']/'full_labels.npz';labelfile.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(labelfile,indexes=np.arange(e.n,dtype=np.int64),labels=unpack(truth,e.n))
        datasets.append(dict(id=entry['id'],family=entry['family'],role='previously_viewed_target_diagnostic',graph=str(graph),
            dictionary_graph=str(OLD/'training_data'/entry['family']/'graph.json'),labels=str(labelfile),labels_sha256=file_hash(labelfile)))
    for d in datasets:
        d['graph_sha256']=file_hash(d['graph']);d['dictionary_graph_sha256']=file_hash(d['dictionary_graph'])
        d['output']=str(OUT/'capacity'/d['id']);cfg=OUT/'capacity_configs'/(d['id']+'.json');write_json(cfg,d);d['config']=str(cfg)
    write_json(OUT/'datasets.lock.json',datasets);write_json(OUT/'jobs.lock.json',jobs)
    for p in files():
        dest=OUT/'frozen_source'/p.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest)


def capacity_worker(spec,out):
    start=perf_counter();g=load_catalogue(spec['graph']);dictionary=load_catalogue(spec['dictionary_graph']);e=Evaluator(g)
    cache=FastPatternCache(g,dictionary);data=np.load(spec['labels']);indexes=data['indexes'];labels=data['labels']
    # Dense public-domain membership and labels are evaluator-only, about 8 MB.
    known=np.zeros(e.n,dtype=bool);known[indexes]=True;y=np.zeros(e.n,dtype=np.uint8);y[indexes]=labels
    known=known.reshape(e.pair_n,len(e.actions));y=y.reshape(e.pair_n,len(e.actions));groups=[];partition_stats=[]
    for st in sorted({n['__type__'] for n in g.users.values()}):
        for rt in sorted({n['__type__'] for n in g.resources.values()}):
            atoms,local,matrix=cache.part((st,rt))
            if not local.pair_n:continue
            u=np.array([e.ui[s] for s in local.users]);r=np.array([e.ri[t] for t in local.resources])
            globalpairs=(u[:,None]*len(e.resources)+r[None,:]).ravel()
            packed=np.packbits(matrix,axis=1,bitorder='little')
            signatures=packed.view(np.dtype((np.void,packed.shape[1])))[:,0] if packed.shape[1] else np.zeros(len(matrix),dtype=np.uint8)
            dictionary_hash=hashlib.sha256(repr(tuple(a.key for a in atoms)).encode()).hexdigest()
            for action_index,action in enumerate(e.actions):
                present=known[globalpairs,action_index];ix=np.flatnonzero(present)
                if not len(ix):continue
                unique,inverse,counts=np.unique(signatures[ix],return_inverse=True,return_counts=True)
                positive=np.bincount(inverse,weights=y[globalpairs[ix],action_index],minlength=len(unique)).astype(np.int64)
                negative=counts-positive
                for i,(p,n) in enumerate(zip(positive,negative)):
                    groups.append(dict(partition=[st,rt,action],feature_signature=bytes(unique[i]).hex() if packed.shape[1] else '',
                        permits=int(p),denies=int(n),dictionary_sha256=dictionary_hash))
                partition_stats.append(dict(partition=[st,rt,action],requests=len(ix),groups=len(unique),features=len(atoms),
                    collision_permits=int(positive[negative>0].sum())))
    if sum(r['permits']+r['denies'] for r in groups)!=len(indexes) or sum(r['permits'] for r in groups)!=int(labels.sum()):raise ValueError('feature groups lost requests')
    write_json(out/'groups.json',groups);counts=[(r['permits'],r['denies']) for r in groups]
    ceiling=[ideal_group_ceiling(counts,t) for t in [.9,.95,.99]]
    report=dict(dataset=spec['id'],family=spec['family'],role=spec['role'],requests=len(indexes),permits=int(labels.sum()),
        groups=len(groups),mixed_groups=sum(bool(p and n) for p,n in counts),
        collision_permits=sum(p for p,n in counts if n),partitions=partition_stats,ceilings=ceiling,
        interpretation='optimistic population-specific arbitrary Boolean function; no grammar/search/transfer restriction',seconds=perf_counter()-start)
    write_json(out/'capacity.json',report)


def learner_worker(spec,out):
    g=load_catalogue(spec['graph']);e=Evaluator(g);cache=FastPatternCache(g);models=[]
    def events():
        if spec['supervision']=='full':
            d=np.load(spec['labels'])
            for i,label in zip(d['indexes'],d['labels']):
                decision=Label.PERMIT if label else Label.DENY
                yield LogEvent(e.permission(int(i)),0,'0','0',decision,decision,'full_train_diagnostic')
        else:yield from read_log(spec['labels'])
    catalogues={};expected={r['method']:r for r in spec['prior_policies']}
    for method in ['Patterns_P','Patterns_PD','A','B']:
        if method.startswith('Patterns'):
            learner=NegativePatternMiner(allow_deny=method.endswith('PD'),cache=cache);learner.fit(g,events(),catalogues=catalogues);learner.export(out/method)
            learned=learner.policy
        else:
            learner=RelationalLogLearner(method=method,feature_cache=cache,path_limit=3,constraint_limit=7)
            learner.fit(g,events());learner.export(out/method,partition_artifacts=False);learned=SignedPolicy(learner.rules)
        if method in expected:
            prior=expected[method]
            if file_hash(prior['path'])!=prior['sha256'] or learned!=policy(prior['path']):raise ValueError('fast cache changed sparse pilot policy')
        models.append(dict(family=spec['family'],supervision=spec['supervision'],method=method,graph=spec['graph'],
            policy=str(out/method/'policy.json'),policy_sha256=file_hash(out/method/'policy.json'),
            report=str(out/method/'report.json'),report_sha256=file_hash(out/method/'report.json'),
            training=learner.report['training'],fit_seconds=learner.report['total_seconds'],
            status=learner.report['status'],sparse_replay_matched=method in expected))
        write_json(out/'progress.json',dict(method=method,training=learner.report['training']))
        # A/B retain large partition arrays; permit releasing before next method.
        del learner
    write_json(out/'models.json',models)


def guarded(config,function,inputs):
    spec=read(config);out=Path(spec['output']);out.mkdir(parents=True,exist_ok=True)
    for key in ['graph','labels','dictionary_graph']:
        if key in spec and file_hash(spec[key])!=spec[key+'_sha256']:raise ValueError('diagnostic input changed')
    if 'source_sha256' in spec and code_hash()!=spec['source_sha256']:raise ValueError('diagnostic source changed')
    guard=ReadGuard(inputs=[config,*inputs(spec)],output=out);sys.addaudithook(guard.hook)
    try:return function(spec,out)
    finally:write_json(out/'access_audit.json',dict(allowed_inputs=sorted(guard.inputs),data_reads=sorted(guard.reads),blocked_reads=guard.blocked))


def run_jobs(kind):
    protocol=read(OUT/'protocol.lock.json')
    if code_hash()!=protocol['source_sha256']:raise ValueError('source changed after lock')
    jobs=[d['config'] for d in read(OUT/'datasets.lock.json')] if kind=='capacity' else read(OUT/'jobs.lock.json')
    def run(config):
        spec=read(config);out=Path(spec['output']);terminal=out/('capacity.json' if kind=='capacity' else 'models.json')
        if terminal.exists():return config
        process=run_process([PYTHON,Path(__file__),'--'+kind+'-worker',config],out.parent/(out.name+'_process'),
            timeout=1200,memory_gib=8)
        require_success(process,kind+' diagnostic');return config
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures=[executor.submit(run,cfg) for cfg in jobs]
        for n,f in enumerate(as_completed(futures),1):print(json.dumps(dict(stage=kind,completed=n,total=len(jobs),config=f.result())),flush=True)
    if kind=='learn':
        models=[m for cfg in jobs for m in read(Path(read(cfg)['output'])/'models.json')]
        write_json(OUT/'models.lock.json',models)


def semantic_audit():
    entries=[]
    for p in read(OLD/'population_manifest.lock.json')['populations']:
        if p['role']=='train':entries.append((p,OLD/'populations'/p['id']))
    entries.extend((p,PILOT/'fresh_test'/p['id']) for p in read(PILOT/'holdout_manifest.lock.json'))
    rows=[];constants=[];rules_by_family=defaultdict(list);maps={};code=ROOT/'vendor/research/oral_greedy/ReBAC-Miner-Software-Release-06-28/greedy-algorithm/src/util/CaseStudyGenerator.java'
    for entry,folder in entries:
        original=parse(folder/'original.abac_txt',allow_source_repairs=False)
        renamed,mapping=namespace_catalogue(original.catalogue,entry['namespace']);actual=load_catalogue(folder/'graph.json')
        if json.dumps(catalogue_document(renamed),sort_keys=True)!=json.dumps(catalogue_document(actual),sort_keys=True):raise ValueError('namespace reconstruction differed')
        expected=namespace_rules(original.reference_rules,original.catalogue,mapping)
        actual_rules=tuple(rule_from_json(r) for r in read(folder/'reference.json')['rules'])
        if set(r.key for r in expected)!=set(r.key for r in actual_rules):raise ValueError('namespace policy reconstruction differed')
        template=tuple(sorted(r.key for r in original.reference_rules));rules_by_family[entry['family']].append((entry['id'],template))
        inverse={new:old for old,new in mapping.items()};maps[entry['id']]=mapping
        used=set()
        for r in actual_rules:
            for atom in r.atoms:
                if atom.side=='constraint' or atom.op=='isa' or atom.path.split('.')[-1]!='id':continue
                for v in atom.value:
                    for value in v if isinstance(v,frozenset) else [v]:
                        if value not in inverse:
                            constants.append(dict(population=entry['id'],family=entry['family'],path=atom.path,opaque_id=value,original_id=None,missing=True));continue
                        old=inverse[value];node=original.catalogue.nodes[old];used.add(old)
                        constants.append(dict(population=entry['id'],family=entry['family'],path=atom.path,opaque_id=value,original_id=old,
                            type=node['__type__'],public_fields=original.catalogue.fields(node['__type__']),missing=False))
        rows.append(dict(population=entry['id'],family=entry['family'],original_reference_template_sha256=digest(template),
            namespace_graph_matched=True,namespace_rules_matched=True,constant_roles=sorted(used),
            original_sha256=file_hash(folder/'original.abac_txt'),public_graph_sha256=file_hash(folder/'graph.json')))
    stability=[]
    for family,templates in rules_by_family.items():
        stable=all(t==templates[0][1] for _,t in templates)
        names={c['original_id'] for c in constants if c['family']==family and not c['missing']}
        cases=[]
        for name in sorted(names):
            instances=[c for c in constants if c['family']==family and c['original_id']==name]
            mapping_by_pop={c['population']:c['opaque_id'] for c in instances}
            suffixes={v.split('__')[-1] for v in mapping_by_pop.values()}
            cases.append(dict(original_role=name,type=instances[0]['type'],public_semantic_fields=instances[0]['public_fields'],
                mappings=mapping_by_pop,opaque_ordinals_differ=len(suffixes)>1))
        stability.append(dict(family=family,populations=len(templates),original_reference_templates_identical=stable,
            raw_opaque_ids_portable=False,named_constants=cases,
            interpretation='generator-level named roles stable; namespace obscures semantic labels; metadata is evaluator-only'))
    write_json(OUT/'semantic_constants.json',constants);write_json(OUT/'semantic_population_audit.json',rows)
    write_json(OUT/'semantic_stability.json',dict(families=stability,vendor_source=str(code),vendor_sha256=file_hash(code),
        learner_received_mapping=False,semantic_enrichment_performed=False,
        recommendation='publish explicit roleCode for justified categorical nodes, preserving instance-ID renaming invariance; separate enriched benchmark'))


def score():
    models=read(OUT/'models.lock.json');datasets=read(OUT/'datasets.lock.json');rows=[];native=[];cache={}
    for d in datasets:
        g=load_catalogue(d['graph']);e=Evaluator(g);source=load_catalogue(d['dictionary_graph']);data=np.load(d['labels'])
        domain=e.permission_bits(e.permission(int(i)) for i in data['indexes'])
        truth=e.permission_bits(e.permission(int(i)) for i,label in zip(data['indexes'],data['labels']) if label)
        checked={}
        for m in [m for m in models if m['family']==d['family']]:
            learned=policy(m['policy']);transferred=SignedPolicy(rebind_guards(learned.permit,source,g),rebind_guards(learned.deny,source,g))
            predicted=transferred.bits(e);components=[]
            for component in [transferred.permit,transferred.deny]:
                sig=digest(tuple(r.key for r in component))
                if sig not in checked:
                    if not component:checked[sig]=0
                    else:
                        folder=OUT/'native'/d['id']/sig[:16];folder.mkdir(parents=True,exist_ok=True)
                        path=folder/'policy.oral';path.write_text(oral_catalogue_text(g)+oral_rules_text(component))
                        permissions,process=author_permissions(path,'ORAL2',folder/'process',timeout=120)
                        bits=e.permission_bits(permissions)
                        if bits!=e.policy(component):raise ValueError('native diagnostic model mismatch')
                        checked[sig]=bits;native.append(dict(dataset=d['id'],signature=sig,matched=True,process=process))
                components.append(checked[sig])
            if components[0]&~components[1]&e.all_bits!=predicted:raise ValueError('deny overrides mismatch')
            row=dict(dataset=d['id'],role=d['role'],family=m['family'],supervision=m['supervision'],method=m['method'],
                **metrics(predicted,truth,domain),wsc=transferred.wsc,training_status=m['status'],native_matched=True)
            if d['role']=='development_train' and m['supervision']=='full':
                for metric in ['tp','fp','tn','fn']:
                    if row[metric]!=m['training'][metric]:raise ValueError('training report disagreed with independent full-domain score')
            rows.append(row)
        write_json(OUT/'scores.partial.json',rows);write_json(OUT/'native.partial.json',native)
        print(json.dumps(dict(scored=d['id'],rows=len(rows),native=len(native))),flush=True)
    write_json(OUT/'scores.json',rows);write_json(OUT/'native_checks.json',native)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--prepare',action='store_true');ap.add_argument('--capacity',action='store_true');ap.add_argument('--learn',action='store_true');ap.add_argument('--semantics',action='store_true');ap.add_argument('--score',action='store_true')
    ap.add_argument('--capacity-worker',type=Path);ap.add_argument('--learn-worker',type=Path);args=ap.parse_args()
    if args.capacity_worker:return guarded(args.capacity_worker,capacity_worker,lambda s:[s['graph'],s['dictionary_graph'],s['labels']])
    if args.learn_worker:return guarded(args.learn_worker,learner_worker,lambda s:[s['graph'],s['labels'],*[p['path'] for p in s['prior_policies']]])
    if args.prepare:prepare()
    if args.capacity:run_jobs('capacity')
    if args.learn:run_jobs('learn')
    if args.semantics:semantic_audit()
    if args.score:score()


if __name__=='__main__':main()
