"""Independent public selection, QSC proof, deployment and target readback."""
from pathlib import Path
from collections import defaultdict
from fractions import Fraction
import gzip,json
from src.abac_parser import Constraint
from src.incremental.policy import PolicyRule,SemanticCache

def read(p):
    with gzip.open(p,'rt') if p.suffix=='.gz' else p.open() as f:return json.load(f)
def rule(x):
    return PolicyRule(x['rule_id'],tuple((k,frozenset(v)) for k,v in x['subject_conditions']),tuple((k,frozenset(v)) for k,v in x['object_conditions']),frozenset(x['actions']),tuple(Constraint(**v) for v in x.get('constraints',[])),x.get('source','existing'))
def restore(x):return {i:{k:frozenset(v) if isinstance(v,list) else v for k,v in a.items()} for i,a in x.items()}

def verify_cell(folder,enabled):
    folder=Path(folder);ref=read(folder/'evaluation_reference.json.gz');frames=read(folder/'operational_trace.json.gz');ranking=read(folder/'ranking_trace.json.gz');cfg=read(folder/'config.json');policies=read(folder/'batch_policies.json');targets=read(folder/'targets.json')
    users,objects=restore(ref['users']),restore(ref['objects']);cache=SemanticCache(maxsize=512)
    sem=lambda rs:cache.policy([rule(r) for r in rs],users,objects)
    initial=sem(ref['initial_policy']);current=set(initial);records={r['id']:r for f in frames for r in f['records']};events=defaultdict(list)
    for event in ranking:
        if event['stage']=='review' and event['candidates']:events[event['batch']].append(event)
    feedback=approved=inferred=followups=feature_checks=0;after=[]
    for b,frame in enumerate(frames):
        truth=sem(ref['ground_truth'][b]);requested={tuple(records[i]['permission']) for i in frame['active']};pool={c['candidate_id']:c for c in frame['candidates']};nominal=frame['nominal_order'];choices=frame['nominal_review_selection']
        assert len(nominal)==len(choices)==len(events[b])<=10
        previous=None;used=False;negative=[];proofs={};actual=[];revision=0;count_cache={}
        for pos,(identity,choice,event) in enumerate(zip(nominal,choices,events[b]),1):
            public={};outstanding=requested-current
            for cid,c in list(pool.items()):
                if (cid,revision) not in count_cache:
                    cover=cache.rule(rule(c['rule']),users,objects)
                    count_cache[cid,revision]=(len(cover)-len(cover & current),len(cover & outstanding))
                n,d=count_cache[cid,revision]
                if not n or (n-d)/n>cfg['max_expansion_risk']:
                    assert frame['outcomes'][cid]==('redundant_skipped' if not n else 'risk_filtered');del pool[cid]
                else:public[cid]=(n,d)
            scored={c['candidate_id']:c for c in event['candidates']};assert scored.keys()==public.keys()
            bounds=event['normalization']['normalization_bounds']
            for cid,c in scored.items():
                n,d=public[cid];raw=c['raw'];original=pool[cid]
                assert set(raw)=={'coverage','reliability','support','stability','diversity'}
                assert abs(raw['coverage']-d/max(1,len(requested-current)))<1e-10 and abs(raw['reliability']-d/n)<1e-10
                for key in ('support','stability','diversity'):assert raw[key]==original[key]
                benefit=0.
                for key,(lo,hi) in zip(('coverage','reliability','support','stability','diversity'),bounds):
                    value=.5 if lo==hi else min(1.,max(0.,(raw[key]-lo)/(hi-lo)))
                    assert abs(value-c['normalized'][key])<1e-10;benefit+=value*c['weights'][key]
                assert abs(benefit/(1+c['wsc'])-c['score'])<1e-10;feature_checks+=1
            q={cid:Fraction(d*d,n)/(1+Fraction(str(scored[cid]['wsc']))) for cid,(n,d) in public.items()}
            order=sorted(public,key=lambda cid:(-q[cid],-scored[cid]['score'],repr(rule(pool[cid]['rule']).canonical_key),cid))
            expected=order[0];fired=False
            if enabled and previous is not None and not used:
                winner,runner,winner_scope,runner_scope,runner_demand=previous
                if (frame['outcomes'][winner]=='approved' and runner in public and winner_scope<runner_scope
                        and runner_demand>0 and public[runner][1]==0 and order.index(runner)>1):
                    expected=runner;fired=True;used=True
            assert identity==expected and choice['candidate_id']==expected
            assert choice['feedback_position']==pos and choice['eligible_count']==len(public)
            assert [r['candidate_id'] for r in choice['ranking']]==order
            for r in choice['ranking']:
                cid=r['candidate_id'];assert (r['new_allow_count'],r['demand_count'])==public[cid]
                assert Fraction(r['q_numerator'],r['q_denominator'])==q[cid]
                assert r['ahp_score']==scored[cid]['score']
            assert (choice['new_allow_count'],choice['demand_count'])==public[identity]
            assert Fraction(choice['q_numerator'],choice['q_denominator'])==q[identity]
            assert choice['AHP_rank']==next(j for j,c in enumerate(event['candidates'],1) if c['candidate_id']==identity)
            if enabled:
                assert choice['followup']==fired and choice['base_candidate_id']==order[0] and choice['Q_rank']==order.index(identity)+1
                if fired:
                    winner,runner,wn,rn,rd=previous
                    evidence=choice['followup_evidence'];assert evidence==dict(previous_winner=winner,previous_runner=runner,previous_position=pos-1,previous_winner_new=len(wn),previous_runner_new=len(rn),previous_runner_demand=rd,current_Q_rank=order.index(runner)+1)
                else:assert choice['followup_evidence'] is None
            previous=None
            if enabled and not used and len(order)>1:
                a,z=order[:2];previous=(a,z,frozenset(cache.rule(rule(pool[a]['rule']),users,objects)-current),frozenset(cache.rule(rule(pool[z]['rule']),users,objects)-current),public[z][1])
            new=cache.rule(rule(pool[identity]['rule']),users,objects)-current;witness=next(((cid,scope-current,position) for cid,scope,position in negative if scope-current and scope-current<=new),None)
            if witness is not None:
                cid,residual,position=witness
                assert not new<=truth and frame['outcomes'][identity]=='rejection_implied'
                proofs[identity]=dict(rejected_candidate_id=cid,rejected_feedback_position=position,residual_rejected_count=len(residual),candidate_new_allow_count=len(new),nominal_position=pos,after_feedback=len(actual));inferred+=1
            else:
                actual.append(identity);feedback+=1
                if new<=truth:
                    assert frame['outcomes'][identity]=='approved';current|=new;approved+=1;revision+=1
                else:
                    assert frame['outcomes'][identity]=='over_granting';negative.append((identity,frozenset(new),len(actual)))
            followups+=fired;del pool[identity]
        assert frame['review_order']==actual and frame['rejection_proofs']==proofs
        assert current==sem(policies[b]) and initial<=current<=truth
        assert sum(c.get('followup',False) for c in choices)<=1
        selected={c['candidate_id']:(i,c) for i,c in enumerate(choices,1)}
        assert frame['review_selection']==[dict(selected[cid][1],nominal_position=selected[cid][0],feedback_position=i) for i,cid in enumerate(actual,1)]
        after.append(set(current))
    assert current==sem(read(folder/'final_policy.json'))
    for t in ref['targets']:
        delta=set(map(tuple,t['delta']));first=next((b for b in range(t['activation'],8) if delta<=after[b]),None);saved=next(x for x in targets if x['target_id']==t['target_id'])
        assert saved['event']==int(first is not None) and saved['duration']==(first if first is not None else 7)-t['activation']
        assert abs(saved['partial_recovery']-len(delta&current)/len(delta))<1e-10 and saved['residual_permissions']==len(delta-current)
    return dict(status='passed',actual_feedback=feedback,actual_approved=approved,inferred_rejections=inferred,followups=followups,batches=len(frames),feature_records_checked=feature_checks,whole_NewAllow_and_all_batch_safety=True,P0_and_compaction_preserved=True,public_trigger_independently_reconstructed=True,nominal_K10_and_single_followup_verified=True,targets_recomputed=True)
