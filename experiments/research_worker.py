"""One isolated experimental job. Never pass a reference policy to a miner."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random
import sys
from time import perf_counter
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.research.baselines import author_permissions,ProcessFailure
from src.research.evaluate import Evaluator,metrics,positions
from src.research.io import abac_text,rule_json
from src.research.miners import BottomUpMiner,IyerPatternMiner,EvidenceStore
from src.research.dtrm import DTRMMiner
from src.research.model import Label,Observation
from src.research.parser import parse
from src.research.protocol import observations,sample_bits,dynamic_tape
from src.research.review import ProposalRanker,ReviewMemory,SimulatedReviewer,review_proposals,compact,apply_proposal


def backend(c,spec,complete=False):
    selected=spec.get('backend', 'dtrm' if spec['method']=='dtrm' else 'iyer' if spec.get('language')=='PATH' or spec['method']=='iyer' else 'bottomup')
    if selected not in {'bottomup','iyer','dtrm'}:raise ValueError(f'unknown mining backend: {selected}')
    if selected=='dtrm':
        if spec.get('language')=='PATH':raise ValueError('DTRM does not use the Iyer PATH grammar')
        return DTRMMiner(c,complete_acl=complete,path_limit=spec.get('path_length',3),
            constraint_limit=spec.get('constraint_limit',6),criterion=spec.get('criterion','gini'),
            tie_tolerance=spec.get('tie_tolerance',1e-12),constraint_extra_distance=spec.get('constraint_extra_distance',0))
    if selected=='iyer':
        return IyerPatternMiner(c,complete_acl=complete,max_length=spec.get('path_length',4),
                                max_patterns=spec.get('max_patterns',50000))
    return BottomUpMiner(c,complete_acl=complete,path_limit=spec.get('path_length',3),
                         constraint_limit=spec.get('constraint_limit',6),
                         legacy_cap=spec['method'] in {'legacy2','legacy2_quality'})


def result_metrics(miner,rules,truth,reference,domain=None):
    e=miner.evaluator;pred=e.policy(rules)
    row=metrics(pred,truth,domain=domain)
    wsc=sum(r.wsc for r in rules)
    ref_wsc=sum(r.wsc for r in reference)
    same=not isinstance(miner,IyerPatternMiner) and all(r.language==e.catalogue.language for r in rules)
    row.update(wsc=wsc,reference_wsc=ref_wsc if same else None,
               wsc_ratio=wsc/ref_wsc if same and ref_wsc else None,
               rule_count=len(rules),identity_rule_count=sum(r.uses_identity for r in rules),
               root_identity_rule_count=sum(any(a.side!='constraint' and a.path in {'uid','rid','id'} for a in r.atoms) for r in rules),
               path_id_constant_rule_count=sum(any(a.side!='constraint' and a.path.endswith('.id') for a in r.atoms) for r in rules),
               per_rule_wsc=[r.wsc for r in rules],language='PATH' if isinstance(miner,IyerPatternMiner) else e.catalogue.language,
               rule_jaccard=(len({r.key for r in rules}&{r.key for r in reference}) /
                              len({r.key for r in rules}|{r.key for r in reference}) if same and (rules or reference) else None))
    return row


def quality(ds,spec,folder):
    start=perf_counter(); e=Evaluator(ds.catalogue);truth=e.policy(ds.reference_rules)
    evaluation_prepare=perf_counter()-start
    complete=spec['track']=='full_acl'
    if spec['method'].startswith('author_'):
        from src.research.author_runners import run_author
        return run_author(ds,spec,folder,e,truth)
    positive=truth if complete else sample_bits(truth,spec.get('completeness',.8),spec['seed'])
    obs=observations(e,positive,provenance='benchmark_acl' if complete else 'confirmed_log')
    rng=random.Random(spec['seed']); neg_fraction=spec.get('negative_fraction',0)
    if neg_fraction:
        neg=sample_bits(e.all_bits & ~truth,neg_fraction,spec['seed']+1)
        obs += [Observation(e.permission(i),Label.DENY,Label.DENY,provenance='confirmed_negative_log') for i in positions(neg)]
    noisy=spec.get('label_noise',0)
    if noisy:
        altered=set(rng.sample(range(len(obs)),round(len(obs)*noisy)))
        obs=[Observation(o.permission,o.observed_decision,
                         Label.DENY if o.confirmed_label==Label.PERMIT else Label.PERMIT,
                         provenance='synthetic_label_noise') if i in altered else o for i,o in enumerate(obs)]
    start=perf_counter(); miner=backend(ds.catalogue,spec,complete)
    preparation=perf_counter()-start
    miner.fit(obs)
    start=perf_counter();row=result_metrics(miner,miner.rules,truth,ds.reference_rules)
    heldout=e.all_bits & ~e.permission_bits(o.permission for o in obs)
    row['heldout']=metrics(miner.evaluator.policy(miner.rules),truth,domain=heldout)
    row.update(status='completed',training_positive_permissions=positive.bit_count(),
               training_confirmed_labels=len(obs),evaluation_seconds=perf_counter()-start,
               evaluation_preparation_seconds=evaluation_prepare,miner_preparation_seconds=preparation,
               )
    row.update(miner.stats)
    (folder/'rules.json').write_text(json.dumps([rule_json(r) for r in miner.rules],indent=2)+'\n')
    if hasattr(miner,'artifacts'):(folder/'trees.json').write_text(json.dumps(miner.artifacts,indent=2)+'\n')
    return row


def dynamic(ds,spec,folder):
    start=perf_counter()
    tape,tape_hash,serial=dynamic_tape(ds,spec['scenario'],spec['seed'],spec.get('requests',1000),spec.get('edge_fraction',.05),
                                    spec.get('batches',8),spec.get('change_batches',(3,5,7)))
    (folder/'tape.json').write_text(json.dumps(serial,indent=2)+'\n')
    evaluation_prepare=perf_counter()-start
    first=tape[0]; miner=backend(first['catalogue'],spec,True)
    miner.fit(observations(miner.evaluator,first['truth']))
    deployed=miner.rules; initial_stats=dict(miner.stats)
    supervised=spec['track']=='dynamic_supervised'
    miner.complete_acl=supervised;miner.store=EvidenceStore(spec.get('ttl',2))
    ranking=spec.get('ranking',{})
    ranker=ProposalRanker(enabled=spec['method'] in {'incremental_ewm','incremental_feedback','incremental_reuse','incremental_compact'},
        lam=ranking.get('lambda',.5),warmup=ranking.get('warmup_batches',3),consistency_threshold=ranking.get('consistency_threshold',.1))
    memory=ReviewMemory(spec.get('ttl',2)); feedback=spec['method'] in {'incremental_feedback','incremental_reuse','incremental_compact'}
    reuse=spec['method'] in {'incremental_reuse','incremental_compact'}
    rows=[];pending=[];seen=0;total_add=total_remove=0;last_version=first['catalogue'].graph_version
    adaptation=[];active_events=[]
    for s in tape:
        b=s['batch'];c=s['catalogue'];truth=s['truth']
        if c.graph_version != last_version:
            seen=0;pending=[];last_version=c.graph_version
        miner.store.expire(b,c.graph_version,spec.get('ttl',2))
        newe=Evaluator(c)
        if supervised:
            obs=observations(newe,truth,b)
            miner.store=EvidenceStore() # ACL replacement includes explicit revocation
        else:
            before_eval=Evaluator(c)
            if miner.evaluator.pattern_index:
                before_eval.pattern_index=miner.evaluator.pattern_index
                # Compute observed decisions after index update, below.
            # Only an allowed request has a confirmed positive log label.
            # An observed blocked request remains UNKNOWN until review.
            obs=[]
            for i in s['requests']:
                permission=newe.permission(i)
                # evaluator is invalidated before policy decisions when graph changes
                obs.append(Observation(permission,Label.UNKNOWN,timestamp=b,graph_version=c.graph_version))
            obs+=pending;pending=[]
        if spec['method']=='recompute':
            old=miner.store
            start=perf_counter()
            miner=backend(c,spec,supervised);miner.store=old
            if isinstance(miner,DTRMMiner):miner.rules=deployed;miner.reviewed_rules=deployed
            index_seconds=perf_counter()-start
            miner.store.update(obs,b);miner._mine()
            miner.stats['index_update_seconds']=index_seconds
        else:
            if isinstance(miner,DTRMMiner):miner.reviewed_rules=deployed
            miner.update(obs,catalogue=c if b==1 or s['event'] else None,now=b,changed_fields=s['changed_fields'])
        first_stats=dict(miner.stats)
        if not supervised:
            decisions=miner.evaluator.policy(deployed)
            log=[]
            for i in s['requests']:
                allowed=bool(decisions & (1<<i))
                # Benchmark executions succeed only for genuinely authorized requests.
                confirmed=Label.PERMIT if allowed and truth & (1<<i) else Label.UNKNOWN
                log.append(Observation(newe.permission(i),Label.PERMIT if allowed else Label.DENY,
                                       confirmed,b,c.graph_version,'confirmed_log' if confirmed!=Label.UNKNOWN else 'unconfirmed'))
                if confirmed!=Label.UNKNOWN:seen |= 1<<i
            miner.store.update(log,b)
            miner._mine()
            for key in ['mining_seconds','feature_seconds']:
                miner.stats[key]=miner.stats.get(key,0)+first_stats.get(key,0)
            miner.stats['index_update_seconds']=first_stats.get('index_update_seconds',0)
        seen=(newe.all_bits if supervised else miner.evaluator.permission_bits(
            o.permission for o in miner.store.confirmed.values() if o.graph_version==c.graph_version))
        pred=miner.evaluator.policy(miner.rules)
        pre=metrics(pred,truth)
        ranking_seconds=0;ranking_details={};proposal_metrics={}
        review_stats=dict(review_calls=0,review_reused=0,review_repeated=0,review_seconds=0,review_checks=0,review_skips=0)
        if supervised:deployed=miner.rules
        else:
            proposals=miner.propose(deployed);start=perf_counter()
            proposals,ranking_details=ranker.rank(proposals,deployed,miner.evaluator,miner.store,b)
            ranking_seconds=perf_counter()-start
            # Independent audit after ranking. None of these values enter it.
            start=perf_counter();safe=0;count_add=count_remove=correct_add=correct_remove=0
            current=miner.evaluator.policy(deployed)
            for p in proposals:
                replacement=apply_proposal(deployed,p)
                if replacement is None:continue
                candidate=miner.evaluator.policy(replacement);a=candidate & ~current;r=current & ~candidate
                safe+=not bool((a & ~truth)|(r & truth));count_add+=a.bit_count();count_remove+=r.bit_count()
                correct_add+=(a & truth).bit_count();correct_remove+=(r & ~truth).bit_count()
            proposal_metrics=dict(proposals=len(proposals),safe_fraction=safe/len(proposals) if proposals else None,
                added_precision=correct_add/count_add if count_add else None,removed_precision=correct_remove/count_remove if count_remove else None,
                audit_seconds=perf_counter()-start)
            top=proposals[:spec.get('top_k',10)];top_safe=0
            for p in top:
                replacement=apply_proposal(deployed,p)
                if replacement is None:continue
                candidate=miner.evaluator.policy(replacement)
                top_safe+=not bool(((candidate&~current)&~truth)|((current&~candidate)&truth))
            proposal_metrics['top_k_count']=len(top)
            proposal_metrics['top_k_safe_fraction']=top_safe/len(top) if top else None
            batch_folder=folder/'batch_artifacts'/str(b);batch_folder.mkdir(parents=True,exist_ok=True)
            (batch_folder/'ranked_proposals.json').write_text(json.dumps([dict(operation=p.operation,
                rule=rule_json(p.rule) if p.rule else None,previous=rule_json(p.previous) if p.previous else None)
                for p in proposals],indent=2)+'\n')
            # Ground truth enters only this simulated reviewer, after ranking.
            deployed,pending,review_stats=review_proposals(proposals,deployed,miner.evaluator,
                SimulatedReviewer(truth),memory,b,top_k=spec.get('top_k',10),feedback=feedback,reuse=reuse)
            if spec['method']=='incremental_compact':deployed=compact(deployed,miner.evaluator)
        start=perf_counter();row=result_metrics(miner,deployed,truth,s['target'])
        total_add |= s['added'];total_remove |= s['removed']
        after=miner.evaluator.policy(deployed)
        recover_add=(after & truth & total_add).bit_count();denom_add=(truth & total_add).bit_count()
        revoke=(total_remove & ~truth & ~after).bit_count();denom_rev=(total_remove & ~truth).bit_count()
        if s['added'] or s['removed']:active_events.append((b,s['added'],s['removed']))
        for event in list(active_events):
            eb,ea,er=event
            if ea & truth & ~after == 0 and er & ~truth & after == 0:
                # An event cancelled by a later truth change is censored.
                if ea & ~truth or er & truth:continue
                adaptation.append(dict(event_batch=eb,recovered_batch=b,latency_batches=b-eb))
                active_events.remove(event)
        row.update(batch=b,event=s['event'],pre_review=pre,pre_review_proposals=proposal_metrics,
                   mined_permission_sha256=hashlib.sha256(pred.to_bytes((newe.n+7)//8,'little')).hexdigest(),
                   deployed_permission_sha256=hashlib.sha256(after.to_bytes((newe.n+7)//8,'little')).hexdigest(),
                   graph_version=c.graph_version,
                   ranking_seconds=ranking_seconds,ranking_details=ranking_details,
                   evaluation_seconds=perf_counter()-start,full_added_recovery=recover_add/denom_add if denom_add else None,
                   revocation_rate=revoke/denom_rev if denom_rev else None,
                   evidenced_delta_recovery=metrics(after,truth,domain=(total_add|total_remove)&seen),
                   delta_seen_permissions=((total_add|total_remove)&seen).bit_count(),
                   **miner.stats,**review_stats)
        rows.append(row)
        batch_folder=folder/'batch_artifacts'/str(b);batch_folder.mkdir(parents=True,exist_ok=True)
        (batch_folder/'mined_rules.json').write_text(json.dumps([rule_json(r) for r in miner.rules],indent=2)+'\n')
        (batch_folder/'deployed_rules.json').write_text(json.dumps([rule_json(r) for r in deployed],indent=2)+'\n')
        if hasattr(miner,'artifacts'):(batch_folder/'trees.json').write_text(json.dumps(miner.artifacts,indent=2)+'\n')
        (folder/'batches.json').write_text(json.dumps(rows,indent=2)+'\n')
        (folder/'rules.json').write_text(json.dumps([rule_json(r) for r in deployed],indent=2)+'\n')
    return dict(rows[-1],status='completed',tape_sha256=tape_hash,batches=len(rows),
                total_review_calls=sum(r['review_calls'] for r in rows),total_review_reused=sum(r['review_reused'] for r in rows),
                total_review_repeated=sum(r['review_repeated'] for r in rows),
                total_mining_seconds=sum(r['mining_seconds'] for r in rows),
                total_index_update_seconds=sum(r.get('index_update_seconds',0) for r in rows),
                total_ranking_seconds=sum(r['ranking_seconds'] for r in rows),
                total_review_seconds=sum(r['review_seconds'] for r in rows),
                adaptation_batches=adaptation,unadapted_events=[dict(event_batch=b,added=a.bit_count(),removed=r.bit_count()) for b,a,r in active_events],
                initial_mining=initial_stats,evaluation_preparation_seconds=evaluation_prepare)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('spec',type=Path);args=ap.parse_args()
    args.spec=args.spec.resolve();spec=json.loads(args.spec.read_text());folder=args.spec.parent
    __import__('os').environ['RESEARCH_SEED']=str(spec['seed'])
    start=perf_counter();result=dict(spec)
    try:
        from experiments.run_research import fingerprint
        if fingerprint()!=spec['code_sha256']:raise ValueError('code changed after job manifest was created')
        path=ROOT/spec['path']
        if hashlib.sha256(path.read_bytes()).hexdigest()!=spec['source_sha256']:raise ValueError('source SHA mismatch')
        ds=parse(path,allow_source_repairs=True)
        result['input_preparation_seconds']=perf_counter()-start
        row=dynamic(ds,spec,folder) if spec['track'].startswith('dynamic') else quality(ds,spec,folder)
        result.update(row)
    except Exception as exc:
        traceback.print_exc();result.update(status=exc.status if isinstance(exc,ProcessFailure) else 'failed',error=f'{type(exc).__name__}: {exc}')
        if isinstance(exc,ProcessFailure):result['failed_stage_process']=exc.process_result
        message=str(exc)
        result['failure_kind']=('resource_limit' if isinstance(exc,ProcessFailure) and exc.status in {'timeout','memory_limit'} else
            'semantic_gate_failure' if any(s in message for s in ['evaluator disagreement','WSC disagrees','ACL differs']) or type(exc).__name__=='ParseError' else
            'reproducibility_gate_failure' if 'SHA mismatch' in message or 'code changed' in message else
            'representation_budget' if 'budget' in message else 'execution_failure')
    result['worker_wall_seconds']=perf_counter()-start
    (folder/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result.get(k) for k in ['dataset','method','track','status','f1','wsc','error']}),flush=True)
    return result['status']!='completed'

if __name__=='__main__':raise SystemExit(main())
