"""End-to-end log + policy-free object graph -> draft ORAL2 policy.

CLI: python -m src.research.log_to_rebac --help
The learner has no ground-truth policy or complete-ACL input.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
from time import perf_counter

from .dtrm import DTRMMiner
from .evaluate import Evaluator, positions
from .io import rule_json, rule_from_json
from .log_adapter import (LogEvent,catalogue_document,catalogue_from_document,load_catalogue,
                          read_log,scoped_observations,file_hash)
from .miners import EvidenceStore
from .model import Label
from .partial_candidates import PartialReBACMiner
from .parser import parse
from .reporting import oral_rules_text,oral_catalogue_text
from .review import compact


class LogToReBAC:
    """Recompute per explicit snapshot; no unsupported incremental speedup claim."""

    def __init__(self,*,backend='hybrid',max_unknown_fraction=.8,path_limit=3,
                 constraint_limit=6,beam_width=12,max_atoms=4,max_expansions=100000,
                 min_support=2,identity_fallback=True):
        if backend not in {'vt','dtrm','hybrid'}:raise ValueError('unknown log mining backend')
        if not 0<=max_unknown_fraction<1:raise ValueError('max_unknown_fraction must be in [0,1)')
        self.backend=backend;self.alpha=max_unknown_fraction
        self.search=dict(path_limit=path_limit,constraint_limit=constraint_limit,beam_width=beam_width,
                         max_atoms=max_atoms,max_expansions=max_expansions,min_support=min_support,
                         identity_fallback=identity_fallback,max_unknown_fraction=max_unknown_fraction)
        self.rules=();self.report={};self.evaluator=None;self.component_stats=[]

    def _learn(self,catalogue,observations,as_of):
        e=Evaluator(catalogue);store=EvidenceStore();store.update(observations,as_of)
        positive,negative=store.bits(e,False);rules=[];components=[]
        if self.backend in {'dtrm','hybrid'}:
            miner=DTRMMiner(catalogue,complete_acl=False,path_limit=self.search['path_limit'],
                            constraint_limit=self.search['constraint_limit'])
            try:
                miner.fit(observations,as_of)
                kept=[]
                for rule in miner.rules:
                    bits=e.rule(rule);unknown=(bits&~(positive|negative)).bit_count()/max(1,bits.bit_count())
                    if bits&positive and not bits&negative and unknown<=self.alpha:kept.append(rule)
                rules.extend(kept)
                components.append(dict(miner.stats,component='dtrm',accepted_rules=len(kept),
                                       rejected_rules=len(miner.rules)-len(kept)))
            except (ValueError,RuntimeError) as exc:
                if self.backend=='dtrm':raise
                components.append(dict(component='dtrm',status='failed',error=f'{type(exc).__name__}: {exc}'))
        if self.backend=='vt' or (self.backend=='hybrid' and positive&~e.policy(rules)):
            miner=PartialReBACMiner(catalogue,**self.search);miner.fit(observations,as_of)
            rules.extend(miner.rules);components.append(dict(miner.stats,component='vt_inspired'))
        self.rules=compact(tuple({r.key:r for r in rules}.values()),e)
        predicted=e.policy(self.rules)
        if predicted&negative:raise ValueError('final policy violates confirmed DENY')
        self.evaluator=e;self.component_stats=components
        support=[]
        for rule in self.rules:
            bits=e.rule(rule);total=bits.bit_count();p=(bits&positive).bit_count();n=(bits&negative).bit_count()
            fraction=(total-p-n)/max(1,total)
            if fraction>self.alpha+1e-12:raise ValueError('postprocessing exceeded unknown-coverage bound')
            support.append(dict(rule_id=rule.rule_id,confirmed_permits=p,confirmed_denies=n,
                                unknown_requests=total-p-n,coverage=total,unknown_fraction=fraction))
        missing=(positive&~predicted).bit_count()
        status='insufficient_evidence' if not positive else ('incomplete_draft' if missing else 'draft')
        self.report=dict(status=status,
                         complete_acl_used=False,language='ORAL2',backend=self.backend,
                         positive_labels=positive.bit_count(),negative_labels=negative.bit_count(),
                         unknown_requests=e.n-(positive|negative).bit_count(),universe=e.n,
                         predicted_permits=predicted.bit_count(),unrecovered_confirmed_permits=missing,
                         confirmed_deny_violations=0,rules=len(self.rules),wsc=sum(r.wsc for r in self.rules),
                         identity_rules=sum(r.uses_identity for r in self.rules),
                         relational_rules=sum(any(a.side=='constraint' for a in r.atoms) for r in self.rules),
                         support=support,components=components,config=self.search,
                         failed_components=[c['component'] for c in components if c.get('status')=='failed'],
                         permission_sha256=hashlib.sha256(predicted.to_bytes((e.n+7)//8,'little')).hexdigest(),
                         deployment='requires_review',unknown_fraction_is_not_false_positive_rate=True)

    def fit(self,catalogue,events,*,policy_epoch='0',as_of=0,valid_from=0,
            labeler=None,query_budget=0,query_strategy='random',query_pool=None,seed=0):
        start=perf_counter()
        if type(query_budget) is not int or query_budget<0:raise ValueError('invalid query budget')
        if query_budget and labeler is None:raise ValueError('query budget requires an explicit label provider')
        if query_strategy not in {'random','expansion'}:raise ValueError('invalid query strategy')
        # Roundtrip validates even in-memory callers and separates mutable inputs.
        catalogue=catalogue_from_document(catalogue_document(catalogue))
        events=list(events);trace=[];rng=random.Random(seed);queried=set();rounds=[]
        observations,scope=scoped_observations(events,catalogue,policy_epoch=policy_epoch,as_of=as_of,valid_from=valid_from)
        self._learn(catalogue,observations,as_of);rounds.append(self.report)
        e=self.evaluator
        if query_pool is not None:
            pool=e.permission_bits(query_pool)
        else:pool=e.all_bits
        for number in range(query_budget):
            store=EvidenceStore();store.update(observations,as_of);p,n=store.bits(e,False)
            available=pool&~(p|n)
            for i in queried:available &= ~(1<<i)
            if not available:break
            target=available
            if query_strategy=='expansion' and number%2==0:
                expansion=available&e.policy(self.rules)
                if expansion:target=expansion
            # Uniform over the current eligible set, independent of hidden truth.
            index=rng.choice(list(positions(target)));permission=e.permission(index);queried.add(index)
            label=Label(labeler(permission,catalogue.graph_version,policy_epoch))
            trace.append(dict(permission=permission,label=label.value))
            if label!=Label.UNKNOWN:
                events.append(LogEvent(permission,as_of,catalogue.graph_version,policy_epoch,
                                       Label.UNKNOWN,label,'budgeted_label_provider'))
                observations,_=scoped_observations(events,catalogue,policy_epoch=policy_epoch,as_of=as_of,valid_from=valid_from)
                self._learn(catalogue,observations,as_of);e=self.evaluator;rounds.append(self.report)
        self.report=dict(self.report,scope=scope,graph_version=catalogue.graph_version,policy_epoch=policy_epoch,
                         as_of=as_of,valid_from=valid_from,label_queries=len(trace),
                         labels_received=sum(q['label']!='UNKNOWN' for q in trace),query_trace=trace,
                         query_strategy=query_strategy,learning_rounds=[dict(status=r['status'],components=r['components']) for r in rounds],
                         total_seconds=perf_counter()-start)
        return self.rules

    def export(self,folder):
        if self.evaluator is None:raise ValueError('fit before export')
        folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
        rows=[rule_json(r) for r in self.rules]
        restored=tuple(rule_from_json(r) for r in rows)
        if self.evaluator.policy(restored)!=self.evaluator.policy(self.rules):
            raise ValueError('policy JSON roundtrip changed decisions')
        (folder/'policy.json').write_text(json.dumps(dict(format='rebac-policy-v1',
            graph_version=self.report['graph_version'],policy_epoch=self.report['policy_epoch'],
            default_decision='DENY',effect='PERMIT',rules=rows),indent=2)+'\n')
        (folder/'policy.oral').write_text(oral_rules_text(self.rules))
        (folder/'objects.oral').write_text(oral_catalogue_text(self.evaluator.catalogue))
        combined=folder/'combined.oral'
        combined.write_text((folder/'objects.oral').read_text()+(folder/'policy.oral').read_text())
        if self.rules:
            decoded=parse(combined)
            if (decoded.catalogue.nodes!=self.evaluator.catalogue.nodes or
                    self.evaluator.policy(decoded.reference_rules)!=self.evaluator.policy(self.rules)):
                raise ValueError('native ORAL roundtrip changed objects or policy decisions')
            self.report['export_validation']='json_and_oral_roundtrip_matched'
        else:
            # The dataset parser requires reference rules; an empty policy is
            # still a valid default-DENY output with no grants.
            self.report['export_validation']='json_matched_empty_oral_policy'
        (folder/'report.json').write_text(json.dumps(self.report,indent=2)+'\n')


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    inputs=ap.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--graph',type=Path,help='policy-free rebac-catalogue-v1 JSON')
    inputs.add_argument('--snapshots',type=Path,help='JSON list of graph/policy_epoch/valid_from/as_of records')
    ap.add_argument('--log',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--policy-epoch',default='0');ap.add_argument('--as-of',type=int)
    ap.add_argument('--valid-from',type=int,default=0)
    ap.add_argument('--authoritative-decisions',action='store_true',help='explicitly trust logged decisions as target labels')
    ap.add_argument('--backend',choices=['vt','dtrm','hybrid'],default='hybrid')
    ap.add_argument('--max-unknown-fraction',type=float,default=.8)
    ap.add_argument('--max-expansions',type=int,default=100000)
    ap.add_argument('--beam-width',type=int,default=12);ap.add_argument('--max-atoms',type=int,default=4)
    ap.add_argument('--no-identity-fallback',action='store_true')
    args=ap.parse_args(argv)
    events=read_log(args.log,authoritative_decisions=args.authoritative_decisions)
    if args.snapshots:
        snapshots=json.loads(args.snapshots.read_text())
        if not isinstance(snapshots,list) or not snapshots:raise ValueError('nonempty snapshot list required')
        for s in snapshots:
            if set(s)!={'graph','policy_epoch','valid_from','as_of'}:raise ValueError('invalid snapshot manifest')
        if any(a['as_of']>=b['as_of'] for a,b in zip(snapshots,snapshots[1:])):
            raise ValueError('snapshot evaluation times must strictly increase')
        for s in snapshots:s['graph']=args.snapshots.parent/Path(s['graph'])
    else:
        if args.as_of is None:ap.error('--as-of is required with --graph')
        snapshots=[dict(graph=args.graph,policy_epoch=args.policy_epoch,as_of=args.as_of,valid_from=args.valid_from)]
    summaries=[]
    for i,snapshot in enumerate(snapshots):
        graph=load_catalogue(snapshot['graph'])
        flow=LogToReBAC(backend=args.backend,max_unknown_fraction=args.max_unknown_fraction,
                       max_expansions=args.max_expansions,beam_width=args.beam_width,max_atoms=args.max_atoms,
                       identity_fallback=not args.no_identity_fallback)
        flow.fit(graph,events,policy_epoch=snapshot['policy_epoch'],as_of=snapshot['as_of'],valid_from=snapshot['valid_from'])
        flow.report['inputs']=dict(graph_sha256=file_hash(snapshot['graph']),log_sha256=file_hash(args.log),
                                   authoritative_decisions=args.authoritative_decisions)
        folder=args.output/(f'snapshot_{i:03d}') if args.snapshots else args.output
        flow.export(folder)
        summaries.append(dict(snapshot=i,status=flow.report['status'],rules=len(flow.rules),
                              confirmed_deny_violations=flow.report['confirmed_deny_violations'],output=str(folder)))
    if args.snapshots:
        (args.output/'stream.json').write_text(json.dumps(summaries,indent=2)+'\n')
    print(json.dumps(summaries))
    return 0


if __name__=='__main__':raise SystemExit(main())
