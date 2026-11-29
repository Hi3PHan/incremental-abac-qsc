"""Independent native-artifact, scoring and oracle-accounting verification."""
from collections import Counter,defaultdict
import concurrent.futures,csv,gzip,hashlib,json,multiprocessing,re,sys,statistics
from pathlib import Path
import argparse

SOURCE=Path(__file__).resolve().parent/'source'
sys.path[:0]=[str(SOURCE),str(SOURCE/'experiments')]
from completion_analysis import rule,evaluation_catalog
from run_revision import sha_file,write_json
from run_recovery_study import stable_hash
from src.incremental.policy import SemanticCache
from src.incremental.survival import restricted_mean
from src.incremental.replay import tape_hash

FEATURES=['coverage','reliability','support','stability','diversity']


def gz(path):
    with gzip.open(path,'rt') as f:return json.load(f)


def keys(value):
    if isinstance(value,dict):
        for k,v in value.items():yield k;yield from keys(v)
    elif isinstance(value,list):
        for v in value:yield from keys(v)


def check_run(task):
    root,row=task;out=Path(root);folder=out/row['folder']
    for name,digest in row['artifact_hashes'].items():assert sha_file(folder/name)==digest,(folder,name)
    frames=gz(folder/'operational_trace.json.gz');events=gz(folder/'ranking_trace.json.gz')
    ref=gz(folder/'evaluation_reference.json.gz');users,objects=evaluation_catalog(ref)
    assert not {'ground_truth','ground_truth_label','target_id','activation','truth_permit'}&set(keys(events))
    policies=json.loads((folder/'batch_policies.json').read_text());cfg=json.loads((folder/'config.json').read_text())
    cache=SemanticCache();sem=lambda rs:cache.policy([rule(r) for r in rs],users,objects)
    initial=sem(ref['initial_policy']);before=set(initial);after_batches=[];reviewed=approved=0
    for b,frame in enumerate(frames):
        truth=sem(ref['ground_truth'][b]);current=set(before)
        assert len(frame['review_order'])<=10 and len(frame['review_order'])==len(set(frame['review_order']))
        candidates={c['candidate_id']:c for c in frame['candidates']}
        for identity in frame['review_order']:
            reviewed+=1;new=cache.rule(rule(candidates[identity]['rule']),users,objects)-current
            expected='approved' if new and new<=truth else 'over_granting' if new else 'redundant_rejected'
            assert frame['outcomes'][identity]==expected,('feedback mismatch',row['dataset'],row['seed'],b,identity)
            if expected=='approved':current|=new;approved+=1
        after=sem(policies[b]);assert current==after and initial<=after<=truth
        assert frame['generation'].get('generalizations_attempted',0)<=128
        assert frame['generation'].get('partition_seed_proposals',0)<=128
        after_batches.append(after);before=after
    assert reviewed==row['total_reviewed'] and approved==row['total_approved']
    assert len(frames)==8 and row['total_records']==960 and row['batch_size']==120
    targets=list(csv.DictReader((folder/'targets.csv').open()));by={int(t['target_id']):t for t in targets}
    deltas=set();full=0
    for target in ref['targets']:
        delta={tuple(v) for v in target['delta']};deltas|=delta
        first=next((b for b in range(target['activation'],8) if delta<=after_batches[b]),None)
        t=by[target['target_id']];assert int(t['event'])==int(first is not None)
        assert int(t['followup'])==7-target['activation'] and int(t['followup'])>=3
        assert int(t['duration'])==(first if first is not None else 7)-target['activation']
        assert abs(float(t['partial_recovery'])-len(delta&before)/len(delta))<1e-12
        full+=first is not None
    if deltas:assert abs(row['target_coverage_micro']-len(deltas&before)/len(deltas))<1e-12
    if targets:assert abs(row['heldout_recovery_rate']-full/len(targets))<1e-12
    bounds_by_batch={};weights=None;scored=0
    review_events=defaultdict(list)
    for event in events:
        if not event['candidates']:continue
        if event['stage']=='review':review_events[event['batch']].append(event)
        bounds=event['normalization']['normalization_bounds']
        for c in event['candidates']:
            current_weights=[c['weights'][k] for k in FEATURES]
            if weights is None:weights=current_weights
            assert all(abs(a-b)<1e-12 for a,b in zip(weights,current_weights))
            benefit=0.
            for k,(low,high),weight in zip(FEATURES,bounds,current_weights):
                raw=c['raw'][k]
                expected=.5 if high==low else min(1.,max(0.,(raw-low)/(high-low)))
                assert abs(expected-c['normalized'][k])<1e-9,('normalization mismatch',row['method'],event['batch'],k)
                benefit+=expected*weight
                if row['method'] in {'N','N+P-all'} and event['stage']=='initial' and event['batch']>=2:
                    assert low-1e-12<=raw<=high+1e-12
            assert abs(benefit-c['benefit'])<1e-9
            assert abs(benefit/(1+c['wsc'])-c['score'])<1e-9
            scored+=1
        if event['stage']=='initial' and event['batch']>=2:bounds_by_batch[event['batch']]=bounds
        if event['stage']=='review' and event['batch']>=2:
            assert bounds==bounds_by_batch[event['batch']],('bounds changed within warmed batch',row['method'],event['batch'])
    for batch,frame in enumerate(frames):
        ranked=review_events[batch]
        assert len(ranked)==len(frame['review_order'])
        assert [e['candidates'][0]['candidate_id'] for e in ranked]==frame['review_order']
        assert [e['review_ordinal'] for e in ranked]==list(range(1,len(ranked)+1))
    rmst=restricted_mean([dict(duration=int(t['duration']),event=int(t['event'])) for t in targets],3) if targets else None
    # All censoring is at/after H=3, so this direct capped-duration mean is
    # an independent check of the survival helper at the registered horizon.
    assert rmst is None or abs(rmst-statistics.mean(min(int(t['duration']),3) for t in targets))<1e-12
    return dict(row_key=(row['dataset'],row['seed'],row['strategy'],row['method']),reviewed=reviewed,
        approved=approved,score_records=scored,weights=weights,
        target_count=len(targets),full_target_count=full,permission_total=len(deltas),permission_recovered=len(deltas&before),
        rmst_h3=rmst)


def check_aggregates(out,rows,checks):
    metrics=['heldout_recovery_rate','target_coverage_micro','review_precision','rmst_h3','final_policy_wsc']
    native={tuple(r['row_key']):r for r in checks};groups=defaultdict(list)
    for row in rows:
        c=native[row['dataset'],row['seed'],row['strategy'],row['method']]
        vals=dict(heldout_recovery_rate=c['full_target_count']/c['target_count'],
            target_coverage_micro=c['permission_recovered']/c['permission_total'],
            review_precision=c['approved']/c['reviewed'],rmst_h3=c['rmst_h3'],final_policy_wsc=row['final_policy_wsc'])
        groups[row['dataset'],row['seed'],row['method']].append(vals)
    seedvals={key:{m:statistics.mean(r[m] for r in rs) for m in metrics} for key,rs in groups.items()}
    published=list(csv.DictReader((out/'pilot_seed_metrics.csv').open()))
    assert len(published)==72
    for r in published:
        expected=seedvals[r['dataset'],int(r['seed']),r['profile']]
        for m in metrics:assert abs(float(r[m])-expected[m])<1e-12,(r['dataset'],r['seed'],r['profile'],m)
    summary={(ds,p):{m:statistics.mean(v[m] for (d,s,pr),v in seedvals.items() if d==ds and pr==p) for m in metrics}
        for ds,_,p in seedvals}
    for r in csv.DictReader((out/'pilot_summary.csv').open()):
        expected=summary[r['dataset'],r['profile']]
        for m in metrics:assert abs(float(r[m])-expected[m])<1e-12
        rs=[c for c in checks if c['row_key'][0]==r['dataset'] and c['row_key'][3]==r['profile']]
        for key,col in [('reviewed','pooled_reviewed'),('approved','pooled_approved'),('target_count','pooled_targets'),
                        ('full_target_count','pooled_full_targets'),('permission_total','pooled_permission_total'),('permission_recovered','pooled_permission_recovered')]:
            assert sum(c[key] for c in rs)==int(r[col])
    decisions=json.loads((out/'default_decision.json').read_text())
    for d in decisions['decisions']:
        p=d['profile'];gain=summary['edocument',p]['target_coverage_micro']-summary['edocument','M0']['target_coverage_micro']
        n=sum(v['target_coverage_micro']>seedvals[ds,s,'M0']['target_coverage_micro']+1e-12
            for (ds,s,pr),v in seedvals.items() if ds=='edocument' and pr==p)
        assert abs(100*gain-d['edocument_permission_gain_pp'])<1e-12 and n==d['positive_edocument_seeds']
        guards={ds:{name:(summary[ds,'M0'][m]>=summary[ds,p][m]-1e-12 if name=='RMST' else summary[ds,p][m]>=summary[ds,'M0'][m]-1e-12)
            for name,m in [('full','heldout_recovery_rate'),('permission','target_coverage_micro'),('RP','review_precision'),('RMST','rmst_h3')]}
            for ds in ['university','workforce','edocument']}
        assert guards==d['guards']
        assert d['eligible']==(gain>=.01-1e-12 and n>=4 and all(all(g.values()) for g in guards.values()))
    eligible=[d['profile'] for d in decisions['decisions'] if d['eligible']]
    order={'N':0,'P-all':1,'N+P-all':2}
    chosen=min(eligible,key=lambda p:(-summary['edocument',p]['target_coverage_micro'],
        -summary['edocument',p]['heldout_recovery_rate'],-statistics.mean(summary[ds,p]['review_precision'] for ds in ['university','workforce','edocument']),order[p])) if eligible else None
    assert decisions['selected_for_timing']==chosen
    return dict(seed_aggregates=72,domain_aggregates=12,eligibility_decisions=3,pooled_counts_verified=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--workers',type=int,default=4);a=p.parse_args();out=a.output.resolve()
    protocol=json.loads((out/'pilot_protocol.json').read_text());manifest=json.loads((out/'manifest.json').read_text())
    assert protocol['source_sha256']==manifest['source_sha256']
    assert all(sha_file(SOURCE/name)==digest for name,digest in protocol['source_files'].items())
    assert sha_file(out/'study_design.json')==protocol['design_sha256']
    assert sha_file(out/'seed_registry.json')==protocol['seed_registry_sha256']
    for name,n in [('regression_audit.json',54),('local_global_verification.json',36)]:
        audit=json.loads((out/name).read_text());assert audit['status']=='passed' and audit.get('logical_pairs',audit.get('pairs'))==n
        assert audit['source_sha256']==manifest['source_sha256']
    common=json.loads((out/'common_input_verification.json').read_text());assert common['pair_checks']==144 and common['snapshots']==72
    log=(out/'unit_tests.log').read_text();assert log.rstrip().endswith('OK');ntests=int(re.search(r'Ran (\d+) tests',log).group(1))
    raw=json.loads((out/'raw_pilot_index.json').read_text());assert raw['source_sha256']==manifest['source_sha256'] and len(raw['rows'])==216
    rows=raw['rows'];inputs={};configurations=protocol['configurations']
    expected={(ds,s,st,p) for ds in ['university','workforce','edocument'] for s in protocol['pilot_seeds'] for st in ['tail','diverse','random'] for p in ['M0','N','P-all','N+P-all']}
    assert {(r['dataset'],r['seed'],r['strategy'],r['method']) for r in rows}==expected
    for row in rows:
        assert row['measurement_started_utc']>protocol['recorded_at_utc'] and row['source_sha256']==manifest['source_sha256']
        cfg=json.loads((out/row['folder']/'config.json').read_text());assert cfg==configurations[row['dataset']][row['method']]
        assert row['pipeline_sha256']==stable_hash(cfg)
        assert tape_hash(json.loads((out/row['tape_path']).read_text()))==row['request_sha256']
        key=row['dataset'],row['seed'],row['strategy'];fingerprint=(row['request_sha256'],row['dataset_sha256'],stable_hash(row['changes']))
        if key in inputs:assert inputs[key]==fingerprint
        else:inputs[key]=fingerprint
    assert len(inputs)==54
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context('fork')) as pool:
        checks=list(pool.map(check_run,[(str(out),r) for r in rows]))
    aggregation=check_aggregates(out,rows,checks)
    active_weights=[c['weights'] for c in checks if c['weights'] is not None]
    assert all(all(abs(a-b)<1e-12 for a,b in zip(active_weights[0],w)) for w in active_weights)
    protected=json.loads((out/'protected_inputs.json').read_text())
    assert all(sha_file(Path(name))==digest for name,digest in protected['files'].items())
    baseline=json.loads((SOURCE.parent/'BASELINE.json').read_text())
    assert all(sha_file(SOURCE/name.removeprefix('source/'))==digest for name,digest in baseline['files'].items() if name.startswith('source/src/'))
    completion=json.loads((out/'completion.json').read_text());assert sha_file(out/'BAO_CAO_PILOT.md')==completion['report_sha256']
    assert not completion['default_changed'] and not completion['workflow_changed']
    for target in re.findall(r'\[[^\]]*\]\(([^)]+)\)',(out/'BAO_CAO_PILOT.md').read_text()):
        if not target.startswith(('https:','http:')) and target!='independent_delivery_audit.json':assert (out/target).exists(),target
    if (out/'timing_index.json').exists():
        timing=json.loads((out/'timing_index.json').read_text());assert len(timing['rows'])==126 and len(timing['warmups'])==18
        groups=Counter((r['dataset'],r['seed'],r['method']) for r in timing['rows'])
        assert len(groups)==18 and set(groups.values())=={7}
    else:assert (out/'timing_skipped.json').exists()
    result=dict(status='passed',unit_tests=ntests,baseline_pairs=54,local_global_pairs=36,common_input_pairs=144,
        quality_cells=216,paired_input_groups=54,feedback_decisions_verified=sum(c['reviewed'] for c in checks),
        approvals_verified=sum(c['approved'] for c in checks),score_records_verified=sum(c['score_records'] for c in checks),
        AHP_weights_unchanged=True,warmed_bounds_constant_within_batch=True,original_engine_byte_identical=True,
        protected_inputs_unchanged=True,source_sha256=manifest['source_sha256'],verifier_sha256=sha_file(Path(__file__)))
    result['aggregation']=aggregation
    write_json(out/'independent_delivery_audit.json',result)
    print(json.dumps(result,indent=2),flush=True)
    inventory={str(f.relative_to(out)):sha_file(f) for f in out.rglob('*') if f.is_file() and f.name!='artifact_inventory.json'}
    write_json(out/'artifact_inventory.json',dict(files=inventory,verifier_sha256=sha_file(Path(__file__))))


if __name__=='__main__':main()
