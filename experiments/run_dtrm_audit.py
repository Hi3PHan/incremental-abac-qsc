"""Run the locked 2x2 DTRM configuration audit, sequentially and resumably."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from time import perf_counter
import yaml

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from experiments.validate_research_sources import entries, semantic_fingerprint
from src.research.author_runners import compile_native, native_config
from src.research.baselines import JAVA, run_process, require_success, verify_acl_csv
from src.research.evaluate import Evaluator, metrics
from src.research.io import prepare_source, rule_json
from src.research.parser import parse


def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def code_hash():
    names = ['src/research/dtrm_tree.py', 'experiments/dtrm_author_tree_hook.py',
             'experiments/run_dtrm_audit.py', 'experiments/java/ResearchNativeBridge.java',
             'experiments/java/ResearchLearningBridge.java', 'src/research/author_runners.py',
             'src/research/baselines.py', 'src/research/model.py', 'src/research/evaluate.py',
             'src/research/parser.py', 'src/research/io.py']
    h = hashlib.sha256()
    for name in names: h.update(name.encode()); h.update((ROOT/name).read_bytes())
    for p in sorted((ROOT/'vendor/research/dtrm/algorithms').rglob('*')):
        if p.is_file(): h.update(str(p.relative_to(ROOT)).encode()); h.update(p.read_bytes())
    return h.hexdigest()


def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2)+'\n'); temp.replace(path)


def validated_dataset(spec):
    entry = spec['entry']; source = ROOT/entry['path']
    if digest(source) != entry['sha256']: raise ValueError('source hash changed')
    gate_path = Path(spec['source_gate'])
    if digest(gate_path) != spec['source_gate_sha256']: raise ValueError('source validation artifact changed')
    gate = json.loads(gate_path.read_text())
    if gate['status'] != 'validated' or gate['semantic_sha256'] != semantic_fingerprint():
        raise ValueError('source validation is stale or failed')
    ds = parse(source, allow_source_repairs=True)
    e = Evaluator(ds.catalogue); truth = e.policy(ds.reference_rules)
    return ds, e, truth


def feature_worker(spec, folder):
    ds, e, truth = validated_dataset(spec)
    canonical = prepare_source(ds, ROOT/spec['entry']['path'], folder)
    data = folder/'learning/research_1/research_1_0'; data.mkdir(parents=True, exist_ok=True)
    config = folder/'generator.conf'
    template = ROOT/'vendor/research/dtrm/algorithms/learning-data-generator/configs/pm_rebac.conf'
    config.write_bytes(template.read_bytes())
    process = run_process([JAVA/'java','-XX:ActiveProcessorCount=1','-Xmx12g','-cp',compile_native('learning'),
        'ResearchLearningBridge',canonical,str(data)+'/','research_1_0',config],folder/'generator',
        timeout=spec['timeout_seconds'])
    require_success(process, 'native DTRM feature generation')
    audit = verify_acl_csv(data/'research_1_0_acList.csv',e,truth)
    files = {str(p.relative_to(folder)): digest(p) for p in sorted(folder.rglob('*.csv'))}
    return dict(status='completed',process=process,acl_audit=audit,feature_files=files,
        canonical_sha256=digest(canonical),generator_profile='release_pm_template_shared_audit_profile',
        generator_config_sha256=digest(config),end_to_end_feature_seconds=process['wall_seconds'],
        claim='runtime_configuration_audit_not_original_published_dataset_profile')


def tree_worker(spec, folder):
    ds, e, truth = validated_dataset(spec)
    feature_folder = Path(spec['feature_folder'])
    feature_result = json.loads((feature_folder/'result.json').read_text())
    if feature_result['status'] != 'completed': raise ValueError('feature generation gate failed')
    if feature_result['code_sha256'] != spec['code_sha256']: raise ValueError('feature generation code changed')
    for name, sha in feature_result['feature_files'].items():
        if digest(feature_folder/name) != sha: raise ValueError('fixed feature matrix changed')
    canonical = feature_folder/'canonical.abac_txt'
    if digest(canonical) != feature_result['canonical_sha256']: raise ValueError('canonical source changed')
    original = ROOT/'vendor/research/dtrm/algorithms/DTRM'
    compat = folder/'runtime'; compat.mkdir(parents=True, exist_ok=True); changes = []
    for p in original.glob('*.py'):
        before = p.read_text(); after = before
        if p.name == 'main.py':
            after = after.replace('from sklearn.tree.export import export_text',
                'from experiments.dtrm_author_tree_hook import export_text')
        if p.name == 'learning.py':
            after += '\nfrom experiments.dtrm_author_tree_hook import learn\n'
        (compat/p.name).write_text(after)
        if before != after: changes.append(dict(file=str(p.relative_to(ROOT)),original_sha256=digest(p),
            derived_sha256=digest(compat/p.name),reason='inject selected split learner and export complete tree'))
    shutil.copyfile(ROOT/'vendor/research/dtrm/LICENSE.txt',compat/'LICENSE.txt')
    config = folder/'tree.conf'; learned = folder/'learned'; logs = folder/'logs'
    learned.mkdir(exist_ok=True); logs.mkdir(exist_ok=True)
    config.write_text(f'policy_name=research_1\nnum_policies=1\ndata_path={feature_folder}/learning/\n'
        f'mining_with_negation=False\nscoring_metric={spec["criterion"]}\nlog_path={logs}/\noutput_path={learned}/\n')
    launcher = folder/'launcher.py'
    launcher.write_text('import runpy,sys,json\n'+
        f'sys.path.insert(0,{str(ROOT)!r})\nsys.path.insert(0,{str(compat)!r})\n'+
        'from experiments.dtrm_author_tree_hook import configure\n'+
        f'configure(json.loads({json.dumps(spec)!r}),{str(folder)!r})\n'+
        f'sys.argv=["main.py",{str(config)!r}]\nrunpy.run_path({str(compat/"main.py")!r},run_name="__main__")\n')
    tree = run_process([sys.executable,launcher],folder/'tree_process',timeout=spec['timeout_seconds'])
    require_success(tree, 'DTRM tree and negative elimination')
    out = folder/'rules.txt'; permissions = folder/'permissions.tsv'
    improve = run_process([JAVA/'java','-XX:ActiveProcessorCount=1','-Xmx12g','-cp',compile_native('dtrm'),
        'ResearchNativeBridge','dtrm',canonical,out,permissions,folder/'timing.json',native_config(folder),
        learned/'research_1_0.rules'],folder/'improve',timeout=spec['timeout_seconds'])
    require_success(improve, 'native merge/simplify')
    before = canonical.read_text()
    metadata = '\n'.join(line for line in before.splitlines() if not line.strip().startswith('rule('))
    policy = folder/'learned_policy.abac_txt'; policy.write_text(metadata+'\n'+out.read_text())
    rules = parse(policy).reference_rules
    predicted = e.permission_bits(tuple(line.split('\t')) for line in permissions.read_text().splitlines())
    if predicted != e.policy(rules): raise ValueError('native and project learned rule evaluators disagree')
    scores = metrics(predicted, truth)
    if scores['fp'] or scores['fn']: raise ValueError('final rules do not exactly recover the input ACL')
    timing = json.loads((folder/'timing.json').read_text())
    wsc = sum(r.wsc for r in rules)
    if wsc != timing['author_wsc']: raise ValueError('native and project WSC disagree')
    write_json(folder/'rules.json',[rule_json(r) for r in rules])
    trees = json.loads((folder/'trees.json').read_text()) if (folder/'trees.json').exists() else []
    return dict(status='completed',**scores,**timing,wsc=wsc,rule_count=len(rules),
        root_identity_rule_count=sum(any(a.side!='constraint' and a.path in {'id','uid','rid'} for a in r.atoms) for r in rules),
        path_id_constant_rule_count=sum(any(a.side!='constraint' and a.path.endswith('.id') for a in r.atoms) for r in rules),
        rule_permission_sha256=hashlib.sha256(predicted.to_bytes((e.n+7)//8,'little')).hexdigest(),
        tree_process=tree,improve_process=improve,
        learned_partition_count=len(trees),tree_fit_seconds=sum(t['tree_fit_seconds'] for t in trees),
        matrix_fingerprints=[t['matrix_sha256'] for t in trees],node_count=sum(len(t['tree']['nodes']) for t in trees),
        max_depth=max((t['tree']['max_depth'] for t in trees),default=0),
        feature_preparation_seconds=feature_result['end_to_end_feature_seconds'],
        compatibility_changes=changes,variant='runtime_split_audit_with_native_postprocessing',
        oracle_usage='benchmark_acl_training_and_independent_evaluation_only')


def worker(spec_path):
    spec=json.loads(spec_path.read_text());folder=spec_path.parent;start=perf_counter()
    try:
        if code_hash()!=spec['code_sha256']:raise ValueError('audit implementation changed')
        result=feature_worker(spec,folder) if spec['stage']=='features' else tree_worker(spec,folder)
    except Exception as exc:
        import traceback
        result=dict(status=getattr(exc,'status','failed'),error=f'{type(exc).__name__}: {exc}',traceback=traceback.format_exc())
    result.update(spec=spec,code_sha256=spec['code_sha256'],wall_seconds=perf_counter()-start)
    write_json(folder/'result.json',result)
    return result['status']!='completed'


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',type=Path,default=ROOT/'outputs/research/dtrm_audit')
    ap.add_argument('--source-validation',type=Path,default=Path('/home/hi3phan/Data/NCKH/policy-mining-ewm-ahp/outputs/research/source_validation'))
    ap.add_argument('--worker',type=Path);ap.add_argument('--resume',action='store_true');ap.add_argument('--ids',nargs='+')
    args=ap.parse_args()
    if args.worker:return worker(args.worker)
    config=yaml.safe_load((ROOT/'experiments/dtrm_integration_plan.yaml').read_text())
    profile=config['configuration_audit'];ids=args.ids or profile['dataset_ids'];sha=code_hash()
    corpus={e['id']:e for e in entries()};jobs=[]
    for identity in ids:
        if identity not in profile['dataset_ids']:raise ValueError(f'unknown audit dataset {identity}')
        gate=args.source_validation/identity/'validation.json'
        common=dict(dataset=identity,entry=corpus[identity],source_gate=str(gate),source_gate_sha256=digest(gate),
            code_sha256=sha,timeout_seconds=1800,tie_tolerance=1e-12)
        feature_folder=args.output/'features'/identity
        jobs.append((feature_folder,dict(common,stage='features')))
        for criterion in profile['criteria']:
            for tie in profile['tie_breakers']:
                for seed in config['seeds']['configuration_audit']:
                    spec=dict(common,stage='tree',criterion=criterion,tie_breaker=tie,seed=seed,
                              feature_folder=str(feature_folder))
                    jobs.append((args.output/'jobs'/identity/f'{criterion}_{tie}_{seed}',spec))
    args.output.mkdir(parents=True,exist_ok=True)
    write_json(args.output/'manifest.json',dict(code_sha256=sha,configuration_sha256=digest(ROOT/'experiments/dtrm_integration_plan.yaml'),
        tree_jobs=sum(spec['stage']=='tree' for _,spec in jobs),jobs=[dict(folder=str(folder),**spec) for folder,spec in jobs],
        feature_cache='one_fixed_native_matrix_per_dataset; preparation_cost_reported_separately',
        original_config_claim=False,threads=1,memory_gib=16))
    records=[]
    for folder,spec in jobs:
        if code_hash()!=sha:raise RuntimeError('audit code changed while campaign was running')
        folder.mkdir(parents=True,exist_ok=True);result_path=folder/'result.json'
        previous=json.loads(result_path.read_text()) if result_path.exists() else {}
        if args.resume and previous.get('code_sha256')==sha and previous.get('spec')==spec:
            record=previous
        else:
            write_json(folder/'spec.json',spec)
            process=run_process([sys.executable,Path(__file__),'--worker',folder/'spec.json'],folder/'process',
                timeout=spec['timeout_seconds'],memory_gib=16)
            if result_path.exists():record=json.loads(result_path.read_text())
            else:record=dict(status=process['status'],error='worker terminated before result',spec=spec,code_sha256=sha)
            record['worker_process']=process;write_json(result_path,record)
        records.append(record)
        write_json(args.output/'results.json',records)
        print(spec['dataset'],spec['stage'],spec.get('criterion',''),spec.get('tie_breaker',''),spec.get('seed',''),
              record['status'],record.get('wsc',record.get('error','')),flush=True)
    write_json(args.output/'status.json',dict(status='completed',counts=dict(Counter(r['status'] for r in records)),
        tree_counts=dict(Counter(r['status'] for r in records if r['spec']['stage']=='tree')),code_sha256=sha))
    return any(r['status']!='completed' for r in records)


if __name__=='__main__':raise SystemExit(main())
