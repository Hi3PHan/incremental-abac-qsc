"""Lock source/protocol, execute the fixed external-comparator matrix, retain failures."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import argparse, hashlib, json, os, subprocess

BASE = Path(__file__).resolve().parent
PROJECT = BASE.parents[1]
OUT = PROJECT.parent/'reviews/external-comparison-20261103'
PY = PROJECT/'.research-venv/bin/python'

def read(p): return json.loads(p.read_text())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p, x): p.write_text(json.dumps(x, indent=2))
def sources():
    author = PROJECT/'vendor/research/abac_xu2014_logs/ABACMiningFromLogs/src'
    files = sorted(author.glob('edu/dar/algo/*.java'))+sorted(author.glob('edu/dar/util/*.java'))
    acl=PROJECT/'vendor/research/abac_xu2015/ABACMining/src'
    files += sorted(acl.glob('edu/dar/algo/*.java'))+sorted(acl.glob('edu/dar/util/*.java'))
    files += [PROJECT/'experiments/java/ResearchFlatExport.java',PROJECT/'vendor/qsc_v1/manifest.json']
    files += sorted(BASE.glob('*.py'))+sorted(BASE.glob('*.java'))+[BASE/'design.json']
    hashes={str(p.relative_to(PROJECT)):sha(p) for p in files}
    for classes in ['classes','classes_acl']:
        for p in sorted((OUT/classes).rglob('*.class')):
            hashes['compiled/'+str(p.relative_to(OUT))]=sha(p)
    return hashes

def execute(spec):
    key = '_'.join(str(spec[k]) for k in ('dataset','seed','strategy','method'))
    folder = OUT/'runs'/key
    if (folder/'summary.json').exists():
        row = read(folder/'summary.json')
        assert all(sha(folder/n)==h for n,h in row['artifact_hashes'].items())
        return row|{'folder':str(folder)}
    assert not folder.exists(), f'Incomplete cell retained; do not overwrite: {folder}'
    env = {k:v for k,v in os.environ.items() if not k.startswith('PYTHON')}
    env.update(PYTHONHASHSEED='0',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    try:
        with folder.with_suffix('.log').open('w') as f:
            rc = subprocess.run([str(PY),'-P','-s','-B',str(BASE/'worker.py'),
                '--spec',json.dumps(spec),'--output',str(folder)],cwd=PROJECT,env=env,
                stdout=f,stderr=subprocess.STDOUT,timeout=1800).returncode
        if rc: return dict(**spec,status='failed',returncode=rc,folder=str(folder))
    except subprocess.TimeoutExpired:
        return dict(**spec,status='failed',reason='stream timeout 1800s',folder=str(folder))
    return read(folder/'summary.json')|{'folder':str(folder)}

def main():
    p = argparse.ArgumentParser();p.add_argument('--workers',type=int,default=6);a=p.parse_args()
    design = read(BASE/'design.json')
    assert read(OUT/'preflight_audit.json')['passed']
    lock = OUT/'study_lock.json'
    if lock.exists(): assert read(lock)['sources']==sources()
    else:
        write(lock,dict(locked_at_utc=datetime.now(timezone.utc).isoformat(),sources=sources(),
            seeds=design['seeds'],main_external_outcomes_seen=False,
            preflight_audit_sha256=sha(OUT/'preflight_audit.json')))
        write(OUT/'study_design.json',design)
    (OUT/'runs').mkdir(exist_ok=True)
    specs = [dict(dataset=d,seed=s,strategy=t,method=design['method'])
        for d in design['domains'] for s in design['seeds'] for t in design['strategies']]
    assert len(specs)==design['cells']
    rows=[]
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for f in as_completed([pool.submit(execute,s) for s in specs]):
            r=f.result();rows.append(r)
            write(OUT/'progress.json',dict(completed=len(rows),total=len(specs),
                failed=sum(x['status']!='completed' for x in rows),latest={k:r[k] for k in ('dataset','seed','strategy','status')}))
            print(len(rows),len(specs),r['dataset'],r['seed'],r['strategy'],r['status'],flush=True)
    assert read(lock)['sources']==sources()
    rows.sort(key=lambda r:(r['dataset'],r['seed'],r['strategy']))
    write(OUT/'index.json',dict(rows=rows))
    write(OUT/'execution_complete.json',dict(attempted=len(rows),completed=sum(r['status']=='completed' for r in rows),
        failed=sum(r['status']!='completed' for r in rows),source_lock_unchanged=True))

if __name__=='__main__': main()
