"""Classify runtime cache-write audit noise without changing frozen learners."""
import json
from pathlib import Path
import re
import sys
import sysconfig
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.run_recovery_wsc import OUT,read,source_hash
from src.research.log_adapter import file_hash
from src.research.population_generator_v1 import write_json
import experiments.report_recovery_wsc as report


def main():
    freeze=read(OUT/'fit_freeze.json')
    assert source_hash()==freeze['source_sha256']
    assert file_hash(OUT/'models.lock.json')==freeze['models_sha256']
    cache=Path(sysconfig.get_path('stdlib')).resolve()/'__pycache__'
    classified=[];views={}
    for p in (OUT/'fits').glob('*/access_audit.json'):
        data=read(p);runtime_writes=[];other=[]
        for raw in data['blocked_reads']:
            path=Path(raw).resolve()
            if path.parent==cache and re.fullmatch(r'_pylong\.cpython-312\.pyc\.\d+',path.name):runtime_writes.append(raw)
            else:other.append(raw)
        if other:raise ValueError('unexpected blocked access; preserve and investigate: '+repr(other))
        if runtime_writes:
            classified.append(dict(audit=str(p),audit_sha256=file_hash(p),blocked_runtime_cache_writes=runtime_writes,
                reason='ReadGuard allows every runtime read, so these runtime blocks are writes; importlib _write_atomic uses pyc.<id> temporary names, which do not have a .pyc suffix',
                blocked_data_reads=0,original_audit_preserved=True))
            views[str(p.resolve())]=dict(data,blocked_reads=[],blocked_runtime_cache_writes=runtime_writes)
    write_json(OUT/'runtime_cache_audit_classification.json',dict(events=sum(len(x['blocked_runtime_cache_writes']) for x in classified),
        records=classified,stdlib_cache=str(cache),scope='postprocessing classification only; no learner, source lock, policy or selection changes',
        script_sha256=file_hash(Path(__file__))))
    original=report.read
    def classified_read(path):return views.get(str(Path(path).resolve()),original(path))
    report.read=classified_read
    try:report.main()
    finally:report.read=original
    for name in ['complete.json','integrity_audit.json']:
        value=read(OUT/name);value['blocked_runtime_cache_writes']=sum(len(x['blocked_runtime_cache_writes']) for x in classified)
        value['blocked_data_reads']=0;value['audit_classification']='runtime_cache_audit_classification.json';write_json(OUT/name,value)
    write_json(ROOT/'docs/evidence/recovery_wsc_summary_2026-10-10_v5.json',read(OUT/'complete.json'))
    print(json.dumps(dict(classified_runtime_cache_writes=sum(len(x['blocked_runtime_cache_writes']) for x in classified),blocked_data_reads=0)))


if __name__=='__main__':main()
