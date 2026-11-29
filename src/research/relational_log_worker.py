"""CLI learner with a read allowlist: graph + training log + config only."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter

from .log_adapter import file_hash,load_catalogue,read_log
from .relational_log import RelationalLogLearner

ROOT=Path(__file__).resolve().parents[2]


def implementation_hash():
    names=['relational_log.py','relational_refinement.py','relational_log_worker.py','dtrm_features.py','dtrm_rules.py',
           'dtrm_tree.py','evaluate.py','model.py','io.py','log_adapter.py','reporting.py','parser.py']
    return hashlib.sha256(b''.join(name.encode()+(ROOT/'src/research'/name).read_bytes() for name in names)).hexdigest()


class ReadGuard:
    """An audit guard for this Python worker; not an OS security boundary."""
    def __init__(self,*,inputs,output):
        self.inputs={str(Path(p).resolve()) for p in inputs};self.output=Path(output).resolve()
        self.code=ROOT/'src';self.runtime=[Path(sys.prefix).resolve(),Path(sys.base_prefix).resolve()]
        self.reads=set();self.blocked=[]

    def hook(self,event,args):
        if event!='open':return
        path,mode,flags=args
        if isinstance(path,int):return
        path=Path(os.fsdecode(path)).resolve()
        if str(path)=='/dev/null':return
        writing=(isinstance(mode,str) and any(token in mode for token in ['w','a','x','+'])) or bool(flags & (os.O_WRONLY|os.O_RDWR))
        if writing:
            if path.suffix=='.pyc' and (path.is_relative_to(self.code) or any(path.is_relative_to(p) for p in self.runtime)):
                return
            if not path.is_relative_to(self.output):
                self.blocked.append(str(path));raise PermissionError(f'worker write outside artifact folder: {path}')
            return
        if str(path) in self.inputs or path.is_relative_to(self.output):
            self.reads.add(str(path));return
        if path.is_relative_to(self.code) or any(path.is_relative_to(p) for p in self.runtime):return
        if path.is_relative_to('/proc') and path.name in {'stat','statm','status','children','cpuinfo','meminfo','uptime'}:
            return # resource-monitor counters only; not /proc/<pid>/root data
        self.blocked.append(str(path));raise PermissionError(f'worker data read outside graph/train/config allowlist: {path}')


def main(argv=None):
    started=perf_counter()
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config',type=Path,required=True)
    args=ap.parse_args(argv);config=args.config.resolve()
    spec=json.loads(config.read_text())
    expected={'graph','train_log','output','method','feature_mode','config','implementation_sha256','graph_sha256','train_log_sha256'}
    if set(spec)!=expected:raise ValueError('worker config admits only graph/train/config fields')
    if spec['implementation_sha256']!=implementation_hash():raise ValueError('implementation changed after freeze')
    output=Path(spec['output']).resolve();output.mkdir(parents=True,exist_ok=True)
    guard=ReadGuard(inputs=[config,spec['graph'],spec['train_log']],output=output)
    sys.addaudithook(guard.hook)
    try:
        if file_hash(spec['graph'])!=spec['graph_sha256'] or file_hash(spec['train_log'])!=spec['train_log_sha256']:
            raise ValueError('input changed after split freeze')
        catalogue=load_catalogue(spec['graph']);events=read_log(spec['train_log'])
        learner=RelationalLogLearner(method=spec['method'],feature_mode=spec['feature_mode'],**spec['config'])
        loaded=perf_counter()
        learner.fit(catalogue,events);learner.export(output)
        learner.report['load_prepare_seconds']=loaded-started
        learner.report['worker_seconds']=perf_counter()-started
        learner.report['input_hashes']=dict(graph=spec['graph_sha256'],train_log=spec['train_log_sha256'])
        learner.report['implementation_sha256']=spec['implementation_sha256']
        (output/'report.json').write_text(json.dumps(learner.report,indent=2)+'\n')
    finally:
        (output/'access_audit.json').write_text(json.dumps(dict(
            allowed_inputs=sorted(guard.inputs),data_reads=sorted(guard.reads),blocked_reads=guard.blocked,
            guard='Python open audit allowlist; not an OS sandbox',
            test_log_available_to_worker=False,reference_policy_available_to_worker=False),indent=2)+'\n')
    print(json.dumps(dict(status=learner.report['status'],method=spec['method'],rules=len(learner.rules),
                          training_errors=learner.report['training']['fp']+learner.report['training']['fn'])))
    return 0


if __name__=='__main__':raise SystemExit(main())
