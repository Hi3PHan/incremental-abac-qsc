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
from src.incremental.policy import evaluate_policy
from src.incremental.models import Decision
from src.incremental.models import AuthorizationDecisionRecord,AuthorizationRequest
from src.incremental.demand_graph import DemandGraphStore
from src.incremental.local_biclique import LocalBicliqueMaintainer
from src.incremental.triage import DeniedDecisionTriage,TriageConfig
from dataclasses import asdict

FEATURES=['coverage','reliability','support','stability','diversity']


def public_value(value):
    if isinstance(value,dict):return {str(k):public_value(v) for k,v in sorted(value.items(),key=lambda p:str(p[0]))}
    if isinstance(value,(set,frozenset)):return sorted((public_value(v) for v in value),key=repr)
    if isinstance(value,(list,tuple)):return [public_value(v) for v in value]
    return value


def public_hash(value):
    return hashlib.sha256(json.dumps(public_value(value),sort_keys=True,separators=(',',':')).encode()).hexdigest()


def policy_hash(rules):
    return public_hash(sorted((asdict(r) for r in rules),key=lambda r:json.dumps(public_value(r),sort_keys=True)))


def structural_state(store,index):
    """Reproduce exported structure without importing the runtime evidence module."""
    graph={}
    for action,item in sorted(store.graphs.items()):
        edges=[]
        for left,right,metadata in item.edges(data=True):
            if item.nodes[left]['bipartite']!=0:left,right=right,left
            edges.append(dict(subject=left,object=right,metadata=public_value(metadata)))
        graph[action]=dict(nodes=[(n,public_value(d)) for n,d in sorted(item.nodes(data=True))],
            edges=sorted(edges,key=lambda e:(e['subject'],e['object'])))
    bicliques={action:[dict(subjects=sorted(b.users),objects=sorted(b.resources))
        for b in sorted(items,key=lambda b:(tuple(sorted(b.users)),tuple(sorted(b.resources))))]
        for action,items in sorted(index.index.items())}
    return dict(graph=graph,bicliques=bicliques,graph_sha256=public_hash(graph),biclique_index_sha256=public_hash(bicliques))


class IndependentEvidenceReplay:
    """P0 admission recomputed directly; uses the ordinary triage branch only.

    Temporary admission records describe P0 evaluation, not rewritten native
    operational records. The runtime FrozenEvidenceAdmission is never called.
    """
    def __init__(self,initial,users,objects,config):
        self.initial,self.users,self.objects=initial,users,objects
        self.triage=DeniedDecisionTriage(TriageConfig(**config['triage']))
        self.graphs=DemandGraphStore();self.index=LocalBicliqueMaintainer(config['biclique_min_support'])
        self.promoted={}

    def process(self,tape,batch):
        records=[];decisions={}
        for item in tape[batch*120:(batch+1)*120]:
            s,o,a=item['subject'],item['object'],item['action'];identity=f"tape-{item['index']:08d}"
            decision,matched=evaluate_policy(self.initial,self.users[s],self.objects[o],a)
            decisions[identity]=decision
            request=AuthorizationRequest(identity,batch,item['index'],s,o,a,dict(self.users[s]),dict(self.objects[o]),{'source':'fixed-request-tape'})
            records.append(AuthorizationDecisionRecord(request,decision,batch,tuple(matched),None))
        result=self.triage.process(records)
        for record in result.promoted:self.promoted[record.request.request_id]=record
        self.index.update(self.graphs.graphs,self.graphs.upsert(result.promoted))
        structure=structural_state(self.graphs,self.index)
        return dict(decisions=decisions,admitted=[r.request.request_id for r in records if r.decision is Decision.DENY],
            promoted=[r.request.request_id for r in result.promoted],structure=structure)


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
    evidence_checks=check_evidence(folder,frames,policies,ref,users,objects,cfg,row)
    # All censoring is at/after H=3, so this direct capped-duration mean is
    # an independent check of the survival helper at the registered horizon.
    assert rmst is None or abs(rmst-statistics.mean(min(int(t['duration']),3) for t in targets))<1e-12
    return dict(row_key=(row['dataset'],row['seed'],row['strategy'],row['method']),reviewed=reviewed,
        approved=approved,score_records=scored,weights=weights,
        target_count=len(targets),full_target_count=full,permission_total=len(deltas),permission_recovered=len(deltas&before),
        rmst_h3=rmst,evidence=evidence_checks)


def check_evidence(folder,frames,policies,ref,users,objects,cfg,row):
    history=gz(folder/'evidence_trace.json.gz');stats=json.loads((folder/'evidence_stats.json').read_text())
    if cfg['mining_evidence_mode']=='current_deny':
        assert not history and not stats
        return dict(mode='current_deny',records=0)
    assert cfg['mining_evidence_mode']=='initial_gap' and row['triage_precision'] is None
    assert len(history)==8 and not {'ground_truth','ground_truth_label','target_id','activation','truth_permit'}&set(keys(history))
    initial=[rule(r) for r in ref['initial_policy']];records={};promoted={};edges={};record_count=admitted_count=0
    expected_p0=policy_hash(initial);expected_catalogue=public_hash(dict(users=users,objects=objects))
    assert stats['initial_policy_sha256']==expected_p0 and stats['catalogue_sha256']==expected_catalogue
    tape=json.loads((folder.parents[3]/row['tape_path']).read_text())
    replay=IndependentEvidenceReplay(initial,users,objects,cfg)
    operational_permit_admissions=0
    for batch,(frame,h) in enumerate(zip(frames,history)):
        assert h['batch']==batch
        assert h['initial_policy_sha256']==expected_p0 and h['catalogue_sha256']==expected_catalogue
        estate=replay.process(tape,batch)
        before=[rule(r) for r in (ref['initial_policy'] if batch==0 else policies[batch-1])]
        live={r['id']:r for r in frame['records']};rows={r['id']:r for r in h['records']};assert live.keys()==rows.keys()
        admitted=set()
        for identity,r in live.items():
            permission=tuple(r['permission']);s,o,action=permission
            operational=evaluate_policy(before,users[s],objects[o],action)[0]
            baseline=evaluate_policy(initial,users[s],objects[o],action)[0]
            assert operational.value==r['decision']==rows[identity]['operational_decision']
            assert baseline.value==rows[identity]['initial_decision']
            assert rows[identity]['admitted']==(baseline is Decision.DENY)
            if baseline is Decision.DENY:admitted.add(identity)
            operational_permit_admissions+=baseline is Decision.DENY and operational is Decision.PERMIT
            records[identity]=r
        assert admitted==set(h['admission_ids']);record_count+=len(live);admitted_count+=len(admitted)
        assert h['promoted_ids']==frame['promoted']
        assert estate['promoted']==h['promoted_ids']
        for name in ['graph','bicliques','graph_sha256','biclique_index_sha256']:
            assert public_value(estate['structure'][name])==public_value(h[name]),(batch,name)
        for identity in h['promoted_ids']:
            assert identity in records and identity not in promoted
            record=records[identity];s,o,action=record['permission']
            assert evaluate_policy(initial,users[s],objects[o],action)[0] is Decision.DENY
            promoted[identity]=record
            key=(action,'u::'+s,'r::'+o);edge=edges.setdefault(key,dict(request_ids=set(),batches=set(),first_batch=record['batch'],last_batch=record['batch'],count=0))
            edge['request_ids'].add(identity);edge['batches'].add(record['batch']);edge['count']+=1
            edge['last_batch']=record['batch']
        active={identity for identity,r in promoted.items() if evaluate_policy(before,users[r['permission'][0]],objects[r['permission'][1]],r['permission'][2])[0] is Decision.DENY}
        assert active==set(h['outstanding_ids'])==set(frame['active'])
        assert set(h['covered_promoted_ids'])==set(promoted)-active
        assert h['structural_promoted_count']==len(promoted) and h['outstanding_count']==len(active)
        actual={}
        for action,graph in h['graph'].items():
            for e in graph['edges']:actual[action,e['subject'],e['object']]=e['metadata']
        assert actual.keys()==edges.keys()
        for key,edge in edges.items():
            for name,value in edge.items():
                assert actual[key][name]==(sorted(value) if isinstance(value,set) else value),(batch,key,name)
        assert {tuple(v) for v in frame['graph_permissions']}=={(s.removeprefix('u::'),o.removeprefix('r::'),a) for a,s,o in edges}
    assert stats['baseline_evaluations']==record_count==960 and stats['baseline_denied']==admitted_count
    assert stats['baseline_denied_operational_permit']==operational_permit_admissions
    batches=list(csv.DictReader((folder/'batch_metrics.csv').open()))
    assert all(b['triage_precision']=='' and b['promoted_precision']=='' for b in batches)
    return dict(mode='initial_gap',records=record_count,admitted=admitted_count,promoted=len(promoted),graph_edges=len(edges))


def check_snapshot(task):
    root,group,configurations,*optional=task;out=Path(root);folder=out/group['folder']
    invariant=optional[0] if optional else None
    for name,digest in group['artifacts'].items():assert sha_file(folder/name)==digest,(folder,name)
    inputs=gz(folder/'snapshot_input.json.gz');pools=gz(folder/'snapshot_pools.json.gz')
    reference=gz(folder/'evaluation_reference.json.gz');ledgers=gz(folder/'new_rights_ledger.json.gz')
    assert not {'ground_truth','ground_truth_label','target_id','activation','truth_permit'}&set(keys(inputs))
    users,objects=evaluation_catalog(reference);cache=SemanticCache();sem=lambda rules:cache.policy([rule(r) for r in rules],users,objects)
    audit=json.loads((folder/'replay_audit.json').read_text());prior=Path(audit['historical_folder'])
    historical=gz(prior/'operational_trace.json.gz');historical_policies=json.loads((prior/'batch_policies.json').read_text())
    tape=json.loads(Path(audit['tape_path']).read_text());assert tape_hash(tape)==audit['request_sha256']
    assert public_value(inputs['initial_policy'])==public_value(reference['initial_policy'])
    replay=IndependentEvidenceReplay([rule(r) for r in reference['initial_policy']],users,objects,configurations[group['dataset']]['E'])
    rows={(r['batch'],r['profile']):r for r in group['rows']};extra=lost=0;verified=[]
    for snap,pool,ledger in zip(inputs['frames'],pools,ledgers):
        b=snap['batch'];before=sem(snap['current_policy']);truth=sem(reference['ground_truth'][b])
        assert b==pool['batch']==ledger['batch']
        assert public_value(snap['current_policy'])==public_value(reference['initial_policy'] if b==0 else historical_policies[b-1])
        estate=replay.process(tape,b)
        if invariant is not None:
            checkpoint=invariant['batches'][b]
            assert checkpoint['batch']==b
            assert checkpoint['admission_sha256']==stable_hash(estate['decisions'])
            assert checkpoint['promotion_sha256']==stable_hash(estate['promoted'])
            assert checkpoint['structure_sha256']==stable_hash(estate['structure'])
            assert checkpoint['admitted']==len(estate['admitted']) and checkpoint['promoted']==len(estate['promoted'])
        e_inputs=snap['profiles']['E'];m0_inputs=snap['profiles']['M0']
        assert public_value(e_inputs['structure'])==public_value(estate['structure'])
        assert set(e_inputs['admission_record_ids'])==set(estate['admitted'])
        assert e_inputs['promoted_record_ids']==sorted(replay.promoted)
        current_rules=[rule(r) for r in snap['current_policy']]
        expected_active={identity for identity,r in replay.promoted.items() if evaluate_policy(current_rules,r.request.subject_attributes,r.request.object_attributes,r.request.action)[0] is Decision.DENY}
        assert {r['request']['request_id'] for r in e_inputs['outstanding_records']}==expected_active
        assert {r['request']['request_id'] for r in m0_inputs['outstanding_records']}==set(historical[b]['active'])
        assert set(m0_inputs['promoted_record_ids'])==set(identity for frame in historical[:b+1] for identity in frame['promoted'])
        assert public_value(snap['baseline_admission_decisions'])==public_value(estate['decisions'])
        assert {tuple(v) for v in historical[b]['graph_permissions']}=={
            (edge['subject'].removeprefix('u::'),edge['object'].removeprefix('r::'),action)
            for action,g in m0_inputs['structure']['graph'].items() for edge in g['edges']}
        delta=set().union(*({tuple(p) for p in t['delta']} for t in reference['targets'] if t['activation']<=b))
        residual=delta-before;covered={}
        for profile in ['M0','E']:
            requested={tuple(r['request'][k] for k in ['subject_id','object_id','action']) for r in snap['profiles'][profile]['outstanding_records']}
            valid=0;rights=set();signatures=set()
            item=pool['profiles'][profile]
            for c in item['candidates']:
                scope=cache.rule(rule(c['rule']),users,objects);new=scope-before
                signatures.add(stable_hash(sorted(scope)))
                risk=len(new-requested)/len(new) if new else 1.
                if new and new<=truth and risk<=configurations[group['dataset']][profile]['max_expansion_risk']:
                    valid+=1;rights|=new&residual
            r=rows[b,profile];assert r['residual_permissions']==len(residual) and r['correct_pool_rights']==len(rights)
            assert r['correct_pool_coverage']==(len(rights)/len(residual) if residual else None)
            assert r['candidate_count']==len(item['candidates']) and r['unique_semantics']==len(signatures) and r['valid_candidates']==valid
            assert item['generation'].get('generalizations_attempted',0)<=128 and item['generation'].get('partition_seed_proposals',0)<=128
            covered[profile]=rights
            verified.append(dict(dataset=group['dataset'],seed=group['seed'],strategy=group['strategy'],batch=b,profile=profile,coverage=r['correct_pool_coverage']))
        added=covered['E']-covered['M0'];missing=covered['M0']-covered['E']
        assert added=={tuple(p) for p in ledger['extra_residual_permissions']}
        assert missing=={tuple(p) for p in ledger['lost_residual_permissions']}
        for witness in ledger['witnesses']:
            new=cache.rule(rule(witness['rule']),users,objects)-before
            assert new and new<=truth and {tuple(p) for p in witness['extra_residual_permissions']}<=new&added
        extra+=len(added);lost+=len(missing)
    assert len(inputs['frames'])==len(pools)==len(ledgers)==8 and len(group['rows'])==16
    assert extra==group['extra_right_occurrences'] and lost==group['lost_right_occurrences']
    audit=json.loads((folder/'replay_audit.json').read_text());assert audit['status']=='passed' and audit['new_feedback_queries']==0
    prior=Path(audit['historical_folder'])
    assert sha_file(prior/'operational_trace.json.gz')==audit['historical_trace_sha256']
    assert gz(folder/'replay_operational_trace.json.gz')==historical
    assert json.loads((folder/'replay_batch_policies.json').read_text())==json.loads((prior/'batch_policies.json').read_text())
    return dict(dataset=group['dataset'],seed=group['seed'],strategy=group['strategy'],rows=verified,extra=extra,lost=lost,snapshots=8,generator_cells=16)


def check_invariance_context(out,invariant,configurations):
    """Verify public context/tape identities and operational-difference count."""
    workspace=SOURCE.parents[3];oldroot=workspace/'reviews/log-completion-20261027'
    rows=json.loads((oldroot/'dev_index.json').read_text())['rows']
    by={(r['dataset'],r['seed'],r['strategy']):r for r in rows if r['method']=='M0'}
    assert len(invariant['checks'])==54
    differences=0
    for item in invariant['checks']:
        row=by[item['dataset'],item['seed'],item['strategy']];folder=oldroot/row['folder']
        assert item['all_batches_exact'] and len(item['batches'])==8
        assert sha_file(folder/'operational_trace.json.gz')==item['historical_trace_sha256']
        ref=gz(folder/'evaluation_reference.json.gz');users,objects=evaluation_catalog(ref)
        initial=[rule(r) for r in ref['initial_policy']]
        policies=json.loads((folder/'batch_policies.json').read_text());tape=json.loads((oldroot/row['tape_path']).read_text())
        assert tape_hash(tape)==row['request_sha256']
        for batch in range(8):
            learned=initial if batch==0 else [rule(r) for r in policies[batch-1]]
            for record in tape[batch*120:(batch+1)*120]:
                attrs=users[record['subject']],objects[record['object']],record['action']
                differences+=evaluate_policy(learned,*attrs)[0] is not evaluate_policy(initial,*attrs)[0]
    assert invariant['operational_decision_differences']==differences
    case=json.loads((out/'case910_evidence.json').read_text())
    assert case['status']=='passed' and case['request_decisions']=={'M0':'Deny','recorded_R':'Permit'}
    assert case['P0_admission_decision']=='Deny' and case['both_graphs_contain_edge']
    assert case['edge_metadata'][0]==case['edge_metadata'][1]
    assert 'tape-00000910' in case['edge_metadata'][0]['request_ids']
    assert len(case['batch_checks'])==8
    native_folders=[Path(case['historical_sources'][name]) for name in ['M0','recorded_R']]
    native_policies=[json.loads((folder/'batch_policies.json').read_text()) for folder in native_folders]
    case_ref=gz(native_folders[0]/'evaluation_reference.json.gz');cu,co=evaluation_catalog(case_ref)
    request=next(r for r in gz(native_folders[0]/'operational_trace.json.gz')[7]['records'] if r['id']=='tape-00000910')
    subject,obj,action=request['permission']
    for name,policies in zip(['M0','recorded_R'],native_policies):
        decision=evaluate_policy([rule(r) for r in policies[6]],cu[subject],co[obj],action)[0].value
        assert decision==case['request_decisions'][name]
    assert evaluate_policy([rule(r) for r in case_ref['initial_policy']],cu[subject],co[obj],action)[0] is Decision.DENY
    return {(r['dataset'],r['seed'],r['strategy']):r for r in invariant['checks']}


def snapshot_gate(checks,published):
    streams=defaultdict(list)
    for c in checks:
        for r in c['rows']:
            if r['coverage'] is not None:streams[r['dataset'],r['seed'],r['strategy'],r['profile']].append(r['coverage'])
    seeds=defaultdict(list)
    for (ds,s,st,p),vs in streams.items():seeds[ds,s,p].append(statistics.mean(vs))
    means={}
    for ds in ['university','workforce','edocument']:
        means[ds]={p:statistics.mean(statistics.mean(vs) for (d,s,pr),vs in seeds.items() if d==ds and pr==p)
            if any(d==ds and pr==p for d,s,pr in seeds) else None for p in ['M0','E']}
        row=next(r for r in published['datasets'] if r['dataset']==ds)
        assert row['means']==means[ds]
        exclusive=sorted({c['seed'] for c in checks if c['dataset']==ds and c['extra']>0})
        assert exclusive==row['exclusive_seeds']
    edoc=next(r for r in published['datasets'] if r['dataset']=='edocument')
    eligible=len(edoc['exclusive_seeds'])>=2 and means['edocument']['E']>means['edocument']['M0']+1e-12
    assert published['gate_passed']==eligible and published['snapshots']==432 and published['generator_cells']==864
    return eligible


def check_quality(out,stage,protocol,workers):
    index=json.loads((out/f'raw_{stage}_index.json').read_text());assert index['source_sha256']==protocol['source_sha256']
    rows=index['rows'];seeds=protocol.get('pilot_seeds',list(range(31001,31007)))
    expected={(ds,s,st,p) for ds in ['university','workforce','edocument'] for s in seeds for st in ['tail','diverse','random'] for p in ['M0','E']}
    assert len(rows)==108 and {(r['dataset'],r['seed'],r['strategy'],r['method']) for r in rows}==expected
    inputs={}
    for row in rows:
        assert row['source_sha256']==protocol['source_sha256'] and row['measurement_started_utc']>protocol['recorded_at_utc']
        cfg=json.loads((out/row['folder']/'config.json').read_text());assert cfg==protocol['configurations'][row['dataset']][row['method']]
        assert stable_hash(cfg)==row['pipeline_sha256']
        assert tape_hash(json.loads((out/row['tape_path']).read_text()))==row['request_sha256']
        key=row['dataset'],row['seed'],row['strategy'];value=(row['request_sha256'],row['dataset_sha256'],stable_hash(row['changes']))
        assert key not in inputs or inputs[key]==value
        inputs[key]=value
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:checks=list(pool.map(check_run,[(str(out),r) for r in rows]))
    by={tuple(c['row_key']):c for c in checks};groups=defaultdict(list)
    for r in rows:
        c=by[r['dataset'],r['seed'],r['strategy'],r['method']]
        groups[r['dataset'],r['seed'],r['method']].append(dict(heldout_recovery_rate=c['full_target_count']/c['target_count'] if c['target_count'] else None,
            target_coverage_micro=c['permission_recovered']/c['permission_total'] if c['permission_total'] else None,
            review_precision=c['approved']/c['reviewed'] if c['reviewed'] else None,rmst_h3=c['rmst_h3'],final_policy_wsc=r['final_policy_wsc']))
    average=lambda values:statistics.mean([v for v in values if v is not None]) if any(v is not None for v in values) else None
    vals={key:{m:average([r[m] for r in rs]) for m in rs[0]} for key,rs in groups.items()}
    for r in csv.DictReader((out/f'{stage}_seed_metrics.csv').open()):
        for m,v in vals[r['dataset'],int(r['seed']),r['profile']].items():
            assert r[m]=='' if v is None else abs(float(r[m])-v)<1e-12
    mean=lambda ds,p,m:average([v[m] for (d,s,pr),v in vals.items() if d==ds and pr==p])
    gain=mean('edocument','E','target_coverage_micro')-mean('edocument','M0','target_coverage_micro')
    positive=sum(vals['edocument',s,'E']['target_coverage_micro']>vals['edocument',s,'M0']['target_coverage_micro']+1e-12 for s in seeds)
    decision=json.loads((out/f'{stage}_decision.json').read_text())
    assert abs(decision['edocument_permission_gain_pp']-100*gain)<1e-12 and decision['positive_edocument_seeds']==positive
    assert decision['proceed' if stage=='dev' else 'eligible']==(gain>1e-12 and positive>=2 if stage=='dev' else gain>=.01-1e-12 and positive>=4)
    return checks


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args();out=args.output.resolve();manifest=json.loads((out/'manifest.json').read_text());protocol=json.loads((out/'snapshot_protocol.json').read_text())
    assert protocol['source_sha256']==manifest['source_sha256']
    assert all(sha_file(SOURCE/n)==h for n,h in protocol['source_files'].items())
    assert sha_file(out/'study_design.json')==protocol['design_sha256'] and sha_file(out/'input_hashes.json')==protocol['input_hashes_sha256']
    inputs=json.loads((out/'input_hashes.json').read_text())
    assert inputs['recorded_at_utc']<protocol['recorded_at_utc']
    assert all(sha_file(SOURCE/'datasets'/'abac-datasets'/f'{ds}.abac')==digest for ds,digest in inputs['dataset_sha256'].items())
    assert sha_file(SOURCE.parent/'fixtures'/'regression.json.gz')==inputs['baseline_fixture_sha256']
    for ds,profiles in protocol['configurations'].items():
        m0=dict(profiles['M0']);e=dict(profiles['E']);assert m0.pop('mining_evidence_mode')=='current_deny' and e.pop('mining_evidence_mode')=='initial_gap' and m0==e
    for name,count in [('regression_audit.json',54),('local_global_verification.json',18)]:
        a=json.loads((out/name).read_text());assert a['status']=='passed' and a.get('pairs',a.get('logical_pairs'))==count and a['source_sha256']==protocol['source_sha256']
    invariant=json.loads((out/'evidence_invariance.json').read_text());assert invariant['status']=='passed' and invariant['paired_batches']==432 and invariant['generator_calls']==invariant['reviewer_calls']==0
    assert invariant['source_sha256']==manifest['source_sha256']
    invariance_by=check_invariance_context(out,invariant,protocol['configurations'])
    common=json.loads((out/'common_input_verification.json').read_text());assert common['status']=='passed' and common['snapshots']==72 and common['pair_checks']==72
    unit=(out/'unit_tests.log').read_text();assert unit.rstrip().endswith('OK');ntests=int(re.search(r'Ran (\d+) tests',unit).group(1))
    groups=json.loads((out/'historical_snapshot_index.json').read_text())['groups'];assert len(groups)==54
    assert {(g['dataset'],g['seed'],g['strategy']) for g in groups}=={(ds,s,st) for ds in ['university','workforce','edocument'] for s in range(31001,31007) for st in ['tail','diverse','random']}
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        checks=list(pool.map(check_snapshot,[(str(out),g,protocol['configurations'],invariance_by[g['dataset'],g['seed'],g['strategy']]) for g in groups]))
    gate=snapshot_gate(checks,json.loads((out/'historical_snapshot_audit.json').read_text()));quality=[]
    if gate:
        dp=json.loads((out/'dev_protocol.json').read_text());assert dp['source_sha256']==manifest['source_sha256']
        assert dp['configurations']==protocol['configurations']
        quality+=check_quality(out,'dev',dp,args.workers)
        if json.loads((out/'dev_decision.json').read_text())['proceed']:
            pp=json.loads((out/'pilot_protocol.json').read_text());assert sha_file(out/'seed_registry.json')==pp['seed_registry_sha256']
            assert pp['source_sha256']==manifest['source_sha256'] and pp['configurations']==protocol['configurations']
            quality+=check_quality(out,'pilot',pp,args.workers)
        else:assert not (out/'seed_registry.json').exists() and not (out/'raw_pilot_index.json').exists()
    else:
        assert not any((out/n).exists() for n in ['dev_protocol.json','raw_dev_index.json','seed_registry.json','pilot_protocol.json','raw_pilot_index.json'])
        assert (out/'dev_skipped.json').exists() and (out/'pilot_skipped.json').exists()
    protected=json.loads((out/'protected_inputs.json').read_text());assert all(sha_file(Path(n))==h for n,h in protected['files'].items())
    baseline=json.loads((SOURCE.parent/'BASELINE.json').read_text());allowed={'source/src/incremental/triage.py','source/src/incremental/pipeline.py'}
    assert all(sha_file(SOURCE/n.removeprefix('source/'))==h for n,h in baseline['files'].items() if n.startswith('source/src/') and n not in allowed)
    old={n.removeprefix('source/') for n in baseline['files'] if n.startswith('source/src/')}
    current={str(p.relative_to(SOURCE)) for p in (SOURCE/'src').rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc'}
    assert current-old=={'src/incremental/evidence.py'}
    completion=json.loads((out/'completion.json').read_text());assert sha_file(out/'BAO_CAO_PILOT.md')==completion['report_sha256'] and not completion['default_changed'] and not completion['workflow_changed']
    for target in re.findall(r'\[[^\]]*\]\(([^)]+)\)',(out/'BAO_CAO_PILOT.md').read_text()):
        if not target.startswith(('http:','https:')) and target!='independent_delivery_audit.json':assert (out/target).exists(),target
    if (out/'timing_index.json').exists():
        timing=json.loads((out/'timing_index.json').read_text());assert len(timing['rows'])==126 and len(timing['warmups'])==18
        assert json.loads((out/'pilot_decision.json').read_text())['eligible']
    else:assert (out/'timing_skipped.json').exists()
    result=dict(status='passed',unit_tests=ntests,baseline_pairs=54,local_global_pairs=18,common_input_pairs=72,
        evidence_invariance_paired_batches=432,snapshot_comparisons=432,generator_cells_verified=864,snapshot_gate_passed=gate,
        quality_cells_verified=len(quality),feedback_decisions_verified=sum(c['reviewed'] for c in quality),score_records_verified=sum(c['score_records'] for c in quality),
        generator_scorer_reviewer_and_other_engine_unchanged=True,protected_inputs_unchanged=True,source_sha256=protocol['source_sha256'],verifier_sha256=sha_file(Path(__file__)))
    write_json(out/'independent_delivery_audit.json',result);print(json.dumps(result,indent=2),flush=True)
    inventory={str(p.relative_to(out)):sha_file(p) for p in out.rglob('*') if p.is_file() and p.name!='artifact_inventory.json'}
    write_json(out/'artifact_inventory.json',dict(files=inventory,verifier_sha256=sha_file(Path(__file__))))


if __name__=='__main__':main()


