"""Reuse only controls independent of the cover-incumbent repair."""
import ast
import hashlib
import json
from pathlib import Path
import shutil
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.run_recovery_wsc import OUT,read
from src.research.log_adapter import file_hash
from src.research.population_generator_v1 import write_json


def main():
    prior=ROOT/'outputs/research/recovery_wsc_2026-10-10_v4'
    dependencies=['semantic_codes','representation_diagnostics','negative_pattern_mining','failure_guided_synthesis',
        'typed_rule_synthesis','relational_log','dtrm_features','dtrm_tree','dtrm_rules','log_adapter',
        'evaluate','model','io','reporting','parser']
    receipts=[]
    for name in dependencies:
        relative=Path('src/research')/(name+'.py')
        before=prior/'frozen_source'/relative;after=ROOT/relative
        if file_hash(before)!=file_hash(after):raise ValueError('control dependency changed: '+name)
        receipts.append(dict(file=str(relative),sha256=file_hash(after)))
    def worker_ast(path):
        tree=ast.parse(path.read_text())
        return ast.dump(next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='worker'),include_attributes=False)
    if worker_ast(prior/'frozen_source/experiments/run_recovery_wsc.py')!=worker_ast(ROOT/'experiments/run_recovery_wsc.py'):
        raise ValueError('worker dispatch/body changed')
    shared_helpers={}
    before=ast.parse((prior/'frozen_source/src/research/recovery_wsc.py').read_text())
    after=ast.parse((ROOT/'src/research/recovery_wsc.py').read_text())
    for name in ['complexity','union']:
        left=ast.dump(next(n for n in before.body if isinstance(n,ast.FunctionDef) and n.name==name),include_attributes=False)
        right=ast.dump(next(n for n in after.body if isinstance(n,ast.FunctionDef) and n.name==name),include_attributes=False)
        if left!=right:raise ValueError('shared control helper changed: '+name)
        shared_helpers[name]=hashlib.sha256(right.encode()).hexdigest()
    unmodified_src={}
    for path in sorted((ROOT/'src/research').glob('*.py')):
        if path.name=='recovery_wsc.py':continue
        relative=path.relative_to(ROOT)
        if file_hash(path)!=file_hash(prior/'frozen_source'/relative):raise ValueError('source changed: '+str(relative))
        unmodified_src[str(relative)]=file_hash(path)
    jobs=[]
    for config in read(OUT/'jobs.lock.json'):
        spec=read(config)
        if spec['method'] not in ['A','B','Failure_old']:continue
        old=prior/'fits'/spec['id'];new=Path(spec['output'])
        if not (old/'models.json').exists():continue
        old_spec=read(prior/'jobs'/(spec['id']+'.json'))
        if file_hash(old_spec['graph'])!=file_hash(spec['graph']):raise ValueError('graph changed')
        if spec['supervision']=='full':
            a=np.load(old_spec['labels']);b=np.load(spec['labels'])
            if not all(np.array_equal(a[k],b[k]) for k in ['indexes','labels']):raise ValueError('full-label payload changed')
            label_proof=hashlib.sha256(a['indexes'].tobytes()+a['labels'].tobytes()).hexdigest()
        else:
            if file_hash(old_spec['labels'])!=file_hash(spec['labels']):raise ValueError('log changed')
            label_proof=file_hash(spec['labels'])
        shutil.copytree(old,new)
        models=read(new/'models.json')
        for model in models:
            for key in ['graph','policy','report']:model[key]=model[key].replace(str(prior),str(OUT))
            model['reused_control_source_sha256']=old_spec['source_sha256']
        write_json(new/'models.json',models)
        old_process=prior/'fits'/(spec['id']+'_process');new_process=OUT/'fits'/(spec['id']+'_process')
        shutil.copytree(old_process,new_process)
        jobs.append(dict(id=spec['id'],method=spec['method'],source_graph_sha256=file_hash(spec['graph']),
            labels_payload_sha256=label_proof,original_process=str(old_process/'process.json'),
            original_audit=str(old/'access_audit.json'),cold_runtime_retained=True))
    write_json(OUT/'control_reuse_equivalence.json',dict(jobs=jobs,dependencies=receipts,shared_helpers_ast=shared_helpers,unmodified_src_inventory=unmodified_src,
        worker_ast_unchanged=True,reason='fixed-candidate optimizer retains the best feasible incumbent and computes policy support in linear time; A/B/Failure_old never call the modified functions',
        affected_methods_reused=False,targets_opened=False))
    write_json(prior/'superseded.json',dict(final_campaign=OUT.name,validation_opened=False,test_opened=False,
        reason='retain a compact known feasible cover after second-phase timeout; replace repeated candidate/rule scans with a body-action support lookup; optimizer regressions pass'))
    print(json.dumps(dict(reused_controls=len(jobs))))


if __name__=='__main__':main()
