"""Independent native-artifact, scoring and oracle-accounting verification."""
from collections import Counter,defaultdict
import concurrent.futures,csv,gzip,hashlib,json,multiprocessing,re,sys,statistics
from pathlib import Path
import argparse
from math import log1p,fsum,exp
from src.incremental.approval_weights import MEANS,SCALES,INTERCEPT,WEIGHTS

SOURCE=Path(__file__).resolve().parents[1]/'source'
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
    cache=SemanticCache(maxsize=512);sem=lambda rs:cache.policy([rule(r) for r in rs],users,objects)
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
        assert len(ranked)==len(frame['review_order'])+int(bool(frame.get('review_stop')))
        if cfg.get('review_selection_mode','ahp_global')=='ahp_global':
            assert [e['candidates'][0]['candidate_id'] for e in ranked]==frame['review_order']
            assert not frame.get('review_selection')
        elif cfg.get('review_selection_mode')=='q_global':
            from fractions import Fraction
            all_records={r['id']:r for f in frames for r in f['records']}
            requested={tuple(all_records[i]['permission']) for i in frame['active']}
            current=sem(ref['initial_policy'] if batch==0 else policies[batch-1])
            pool={c['candidate_id']:c for c in frame['candidates']}
            decisions=frame['review_selection'];assert len(decisions)==len(frame['review_order'])
            stop_seen=False
            for position,event in enumerate(ranked):
                actual=frame['review_order'][position] if position<len(frame['review_order']) else None
                choice=decisions[position] if actual is not None else frame['review_stop']
                outstanding=requested-current
                public={}
                for identity,c in list(pool.items()):
                    cover=cache.rule(rule(c['rule']),users,objects);new=cover-current
                    n=len(new);d=len(new&outstanding)
                    if not n or (n-d)/n>cfg['max_expansion_risk']:
                        pool.pop(identity);continue
                    public[identity]=(n,d)
                q_scored={c['candidate_id']:c for c in event['candidates']}
                assert q_scored.keys()==public.keys(),('eligible pool mismatch',batch,position)
                q={i:Fraction(d*d,n)/(1+Fraction(str(q_scored[i]['wsc']))) for i,(n,d) in public.items()}
                approval={}
                if cfg['use_approval_ranker']:
                    for i,c in q_scored.items():
                        n,d=public[i];r=pool[i]['rule'];raw=c['raw']
                        features=[log1p(n),log1p(d),d/n,log1p(c['wsc']),log1p(raw['support']),raw['stability'],raw['diversity'],len(r['subject_conditions']),len(r['object_conditions']),c['score'],log1p(n-d)]
                        logit=INTERCEPT+fsum(w*(v-m)/s for w,v,m,s in zip(WEIGHTS,features,MEANS,SCALES))
                        approval[i]=(round(logit*100000000),logit,1/(1+exp(-logit)) if logit>=0 else exp(logit)/(1+exp(logit)))
                order=sorted(q_scored,key=lambda i:(-approval[i][0] if approval else 0,-q[i],-q_scored[i]['score'],repr(rule(pool[i]['rule']).canonical_key),i))
                should_stop=cfg['stop_low_approval'] and position>=1 and approval[order[0]][0]<0
                assert choice['candidate_id']==order[0]
                if should_stop:
                    assert actual is None and position==len(frame['review_order'])
                    assert choice['after_feedback']==position and choice['threshold_probability']==0.5 and choice['minimum_feedback']==1
                    assert choice['reason']=='max_quantized_approval_logit_negative' and 'feedback_position' not in choice
                    assert {i for i,v in frame['outcomes'].items() if v=='model_deferred'}==set(public)
                    stop_seen=True
                else:
                    assert actual==order[0] and choice['feedback_position']==position+1
                if approval:
                    assert choice['approval_score_int']==approval[order[0]][0]
                    assert abs(choice['approval_probability']-approval[order[0]][2])<1e-12
                assert choice['eligible_count']==len(public)
                assert choice['AHP_rank']==next(j for j,c in enumerate(event['candidates'],1) if c['candidate_id']==order[0])
                assert [c['candidate_id'] for c in choice['ranking']]==order
                for item in choice['ranking']:
                    i=item['candidate_id'];n,d=public[i]
                    if approval:
                        assert item['approval_score_int']==approval[i][0]
                        assert abs(item['approval_logit']-approval[i][1])<1e-12
                        assert abs(item['approval_probability']-approval[i][2])<1e-12
                    assert (item['new_allow_count'],item['demand_count'])==(n,d)
                    assert (item['q_numerator'],item['q_denominator'])==(q[i].numerator,q[i].denominator)
                    assert item['ahp_score']==q_scored[i]['score']
                    assert abs(q_scored[i]['raw']['coverage']-d/max(1,len(outstanding)))<1e-12
                    assert abs(q_scored[i]['raw']['reliability']-d/n)<1e-12
                if should_stop:break
                if frame['outcomes'][actual]=='approved':current|=cache.rule(rule(pool[actual]['rule']),users,objects)
                pool.pop(actual)
            assert stop_seen==bool(frame.get('review_stop'))
            if not stop_seen:assert 'model_deferred' not in frame['outcomes'].values()
        else:
            decisions=frame['review_selection'];assert len(decisions)==len(ranked)
            origins=frame['generation']['candidate_origins']
            for position,(e,actual,choice) in enumerate(zip(ranked,frame['review_order'],decisions)):
                ids=[c['candidate_id'] for c in e['candidates']]
                preferred='M0' if position%2==0 else 'Q'
                expected=next((i for i in ids if origins[i]==preferred),ids[0])
                assert expected==actual==choice['candidate_id']
                assert choice['feedback_position']==position+1
                assert choice['requested_source']==preferred and choice['actual_source']==origins[actual]
                assert choice['borrowed']==(preferred!=origins[actual])
                assert choice['borrow_reason']==('requested_source_empty_after_native_gates' if preferred!=origins[actual] else None)
                assert choice['AHP_rank']==ids.index(actual)+1 and choice['eligible_count']==len(ids)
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


def check_scope_run(task):
    result=check_run(task)
    root,row=task;out=Path(root);folder=out/row['folder']
    frames=gz(folder/'operational_trace.json.gz');ref=gz(folder/'evaluation_reference.json.gz')
    policies=json.loads((folder/'batch_policies.json').read_text());users,objects=evaluation_catalog(ref);cfg=json.loads((folder/'config.json').read_text())
    assert cfg['stop_low_approval']==(row['method']=='QA' and row['dataset']=='workforce')
    assert cfg['use_approval_ranker']==(row['method']=='QA' and row['dataset']=='workforce')
    assert cfg.get('q_single_subject_multi_object',False)==(row['method'] in {'QSW','QA'} and row['dataset']=='workforce')
    cache=SemanticCache(maxsize=512);sem=lambda rs:cache.policy([rule(r) for r in rs],users,objects)
    before=sem(ref['initial_policy']);records={};promoted={};q_checked=aliases=0
    for b,f in enumerate(frames):
        for r in f['records']:records[r['id']]=r
        for identity in f['promoted']:
            assert identity not in promoted;promoted[identity]=records[identity]
        active={i for i,r in promoted.items() if tuple(r['permission']) not in before}
        assert active==set(f['active'])
        graph_permissions={tuple(r['permission']) for r in promoted.values()}
        assert graph_permissions==set(map(tuple,f['graph_permissions']))
        d=f['generation'];origins=d.get('candidate_origins',{});pool={c['candidate_id']:c for c in f['candidates']}
        assert d.get('q_counters',{}).get('proposals',0)<=128 and d.get('q_counters',{}).get('intersections',0)<=65536
        requested={tuple(promoted[i]['permission']) for i in active}
        q_public={c['candidate_id']:c for c in d.get('q_public_candidates',[])}
        for exported in q_public.values():
            rr=rule(exported['rule']);cover=cache.rule(rr,users,objects)
            evidence=graph_permissions & cover
            assert set(map(tuple,exported['evidence_permissions']))==evidence
            us={p[0] for p in evidence};ob={p[1] for p in evidence}
            assert len(us)>=2 or (row['method'] in {'QSW','QA'} and cfg['q_single_subject_multi_object'] and len(us)==1 and len(ob)>=2)
            assert exported['distinct_subjects']==len(us)
            new=cover-before;assert new and new & requested
            assert exported['new_allow_count']==len(new)
            assert abs(exported['expansion_risk']-len(new-requested)/len(new))<1e-12
            assert rr.subject_conditions and rr.object_conditions and not rr.constraints
            assert all(k.lower() not in {'id','uid','rid'} for k,v in rr.subject_conditions+rr.object_conditions)
        for e in d.get('q_adapter_evidence',[]):
            ident=e['candidate_id'];assert origins[ident]=='Q' and ident in pool and ident in q_public
            rr=rule(pool[ident]['rule']);scope=cache.rule(rr,users,objects);new=scope-before
            matching={i:r for i,r in promoted.items() if tuple(r['permission']) in scope}
            subjects={r['permission'][0] for r in matching.values()};resources={r['permission'][1] for r in matching.values()}
            batches={r['batch'] for r in matching.values()};support=len(matching)
            assert set(e['request_ids'])==set(matching) and set(e['source_users'])==subjects and set(e['source_objects'])==resources
            assert e['support_event_count']==support and e['batches']==sorted(batches)
            expected=dict(coverage=len(new&requested)/max(1,len(requested)),reliability=1-len(new-requested)/len(new),
                support=float(support),stability=min(1.,len(batches)/max(1,b-min(batches)+1)),
                diversity=min(1.,(len(subjects)*len(resources))**.5/5.))
            assert (len(subjects)>=2 or (row['method'] in {'QSW','QA'} and cfg['q_single_subject_multi_object'] and len(subjects)==1 and len(resources)>=2)) and e['new_allow_count']==len(new) and e['wsc']==rr.complexity
            for k,v in expected.items():assert abs(e['raw_features'][k]-v)<1e-12
            actual=pool[ident]
            for k,field in [('coverage','coverage'),('support','support'),('stability','stability'),('diversity','diversity')]:
                assert abs(actual[field]-expected[k])<1e-12,(row['method'],b,ident,field)
            assert abs(1-actual['expansion_ratio']-expected['reliability'])<1e-12
            assert not rr.constraints and rr.subject_conditions and rr.object_conditions
            assert len(rr.subject_conditions)+len(rr.object_conditions)<=4
            assert all(k.lower() not in {'id','uid','rid'} for k,v in rr.subject_conditions+rr.object_conditions)
            q_checked+=1
        for a in d.get('q_aliases',[]):
            q=q_public[a['q_candidate_id']];kept=pool[a['retained_id']]
            assert (cache.rule(rule(q['rule']),users,objects)-before)==(cache.rule(rule(kept['rule']),users,objects)-before)
            aliases+=1
        if row['method']=='Q-only':assert all(v=='Q' for v in origins.values()) and len(origins)==len(pool)
        before=sem(policies[b])
    account=json.loads((folder/'scope_accounting.json').read_text())
    assert account['evaluation_cache_isolated'] and len(account['cache_batches'])==8
    assert account['cache_lanes_distinct']
    result.update(q_feature_records=q_checked,semantic_aliases=aliases,cache_isolation=True,
        feature_evidence_independently_recomputed=True,mode=row['method'])
    sequence=json.loads((folder/'review_sequence.json').read_text())
    assert sequence==[dict(batch=f['batch_id'],review_order=f['review_order'],outcomes=f['outcomes']) for f in frames]
    assert isinstance(result['score_records'],int)
    result['public_model_and_Q_selection_independently_verified']=True
    result['early_stopping_independently_verified']=True
    result['early_stop_batches']=sum(bool(f.get('review_stop')) for f in frames)
    result['exact_review_sequence_export_verified']=True
    print('AUDIT',row['dataset'],row['seed'],row['strategy'],row['method'],'passed',flush=True)
    return result

