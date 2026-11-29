"""Independent artifact readback; can also audit the preflight executions."""
from pathlib import Path
import gzip, hashlib, json
from worker import native_semantics, EvolutionScenario, EvolutionConfig, dataset_path, semantics_factory, serial, write, OUT

def read(p):
    if p.suffix=='.gz':
        with gzip.open(p,'rt') as f: return json.load(f)
    return json.loads(p.read_text())

def audit(folder, paired):
    summary=read(folder/'summary.json')
    assert all(hashlib.sha256((folder/k).read_bytes()).hexdigest()==v for k,v in summary['artifact_hashes'].items())
    ds,seed,strategy=(summary[k] for k in ('dataset','seed','strategy'))
    ref=EvolutionScenario.from_abac_file(dataset_path(ds),EvolutionConfig(total_batches=8,requests_per_batch=120,seed=seed),
        holdout_count=2,holdout_strategy=strategy,holdout_seed=seed+50000)
    sem=semantics_factory(ref.users,ref.objects)
    def plain(rs):
        from dataclasses import asdict
        return json.loads(json.dumps([asdict(r) for r in rs],default=serial))
    initial=sem(plain(ref.initial_policy()));current=set(initial)
    frames=read(folder/'review_trace.json.gz');states=read(folder/'policy_semantics.json.gz')
    archive=read(folder/'native_rules.json.gz')
    cover={i:native_semantics(x['native'],ref.users,ref.objects) for i,x in archive.items()}
    calls=approved=rules=0
    for frame,state in zip(frames,states):
        b=frame['batch'];truth=sem(plain(ref.ground_truth_rules(b)))
        assert len(frame['review_order'])<=10
        for i in frame['review_order']:
            new=cover[i]-current;valid=bool(new and new<=truth)
            assert (frame['outcomes'][i]=='approved')==valid
            calls+=1
            if valid:current|=new;approved+=1
        assert current==set(map(tuple,state)) and initial<=current and not current-truth
        nativefile=folder/f'batch-{b}/author.native.json'
        if nativefile.exists():
            natives=read(nativefile);java=read(folder/f'batch-{b}/author.semantics.json')['rules']
            union_native=set()
            for r,x in zip(natives,java):
                native=native_semantics(r,ref.users,ref.objects)
                assert native==set(map(tuple,x['permissions']))
                union_native|=native
                rules+=1
            if summary['method']=='XS-ACL-AHP':
                evidence={tuple(line.split('\t')[:3]) for line in (folder/f'batch-{b}/evidence.tsv').read_text().splitlines()}
                assert union_native==evidence, 'ACL input/output relation mismatch'
    assert len(frames)==8==len(states)
    assert calls==summary['metrics']['actual_feedback'] and approved==summary['metrics']['actual_approved']
    key=(ds,seed,strategy)
    assert summary['request_sha256']==paired[key]['request_sha256']
    reference_folder=Path(paired[key]['folder'])
    targets=read(reference_folder/'targets.json');ours=read(folder/'targets.json')
    assert len(targets)==len(ours)
    union=set();complete=0
    for old,new in zip(targets,ours):
        assert old['activation']==new['activation']
        delta=set(map(tuple,new['delta']));union|=delta
        first=next((b for b in range(new['activation'],8) if delta<=set(map(tuple,states[b]))),None)
        assert new['first']==first
        complete+=first is not None
    assert complete/len(ours)==summary['metrics']['full_recovery']
    assert len(union&current)/len(union)==summary['metrics']['permission_recovery']
    return dict(dataset=ds,seed=seed,strategy=strategy,passed=True,questions=calls,native_rules_checked=rules,
                tape_matched=True,reviewer_replayed=True,safe_each_batch=True)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--preflight',action='store_true');a=p.parse_args()
    root=OUT.parent/'flow-noise-stress-20261102'
    rows=read(root/'stress_index.json')['rows']
    paired={(r['dataset'],r['seed'],r['strategy']):r for r in rows if r['method']=='QSC' and r['scenario']=='clean'}
    if a.preflight:
        for folder in (root/'preflight').iterdir():
            if folder.is_dir() and folder.name.endswith('_QSC_clean'):
                x=read(folder/'summary.json');paired[x['dataset'],x['seed'],x['strategy']]=x|{'folder':str(folder)}
        folders=[OUT/'preflight/university_31119_diverse_XS-ACL-AHP',
                 OUT/'preflight/workforce_31119_diverse_XS-ACL-AHP',
                 OUT/'preflight/edocument_31119_diverse_XS-ACL-AHP']
    else: folders=[Path(r['folder']) for r in read(OUT/'index.json')['rows'] if r['status']=='completed']
    checks=[audit(f,paired) for f in folders]
    write(OUT/('preflight_audit.json' if a.preflight else 'final_audit.json'),dict(passed=True,cells=len(checks),checks=checks))
    print('AUDIT PASSED',len(checks))
