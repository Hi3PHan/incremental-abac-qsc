"""Audit persisted provenance, request identity, reduction and recovery evidence."""
from __future__ import annotations
import argparse
import ast
from collections import Counter
import hashlib
from pathlib import Path
import re
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.abac_parser import Constraint
from src.incremental.json_balanced import CatalogueSemantics, reference_aliases
from src.incremental.json_mining import encode_entities, read_document, write_json
from src.incremental.policy import PolicyRule
from src.incremental.models import Candidate
from experiments.evaluate_json_balanced import code_hashes, DEV, CONFIRM


def rule(document):
    return PolicyRule(document['rule_id'],
        tuple((k,frozenset(v)) for k,v in sorted(document['subject_conditions'].items())),
        tuple((k,frozenset(v)) for k,v in sorted(document['object_conditions'].items())),
        frozenset(document['actions']),tuple(Constraint(**c) for c in document['constraints']))


def audit(root,phases,only_seeds=None):
    counters=Counter();cat=read_document(root/'catalogue.json')
    frozen=read_document(root/'selection.json') if (root/'selection.json').exists() else None
    expected=code_hashes()
    if frozen:assert frozen['implementation_sha256']==expected
    original_protocol=read_document(root/'development/protocol.json')
    for phase in phases:
        folder=root/phase;protocol=read_document(folder/'protocol.json')
        if phase=='development':
            archive=root/'development_evaluated_source'
            assert all(hashlib.sha256((archive/name).read_bytes()).hexdigest()==value
                       for name,value in protocol['implementation_sha256'].items())
            for name,value in protocol['implementation_sha256'].items():
                if not name.startswith('src/incremental/'):continue
                before=(archive/name).read_text();after=(ROOT/name).read_text()
                if name.endswith('/json_balanced.py'):
                    after=after.replace("VARIANTS['evidence-v3-rg'] = BalancedOptions(reduce=True, grammar=True)\n",'')
                assert before==after,(name,'algorithm changed beyond registry-only extension')
            def functions(path):
                return {node.name:ast.dump(node,include_attributes=False) for node in ast.parse(path.read_text()).body
                        if isinstance(node,ast.FunctionDef)}
            old_driver=functions(archive/'experiments/evaluate_json_balanced.py')
            current_driver=functions(ROOT/'experiments/evaluate_json_balanced.py')
            for name in ['run_seed','inputs','macro']:
                assert old_driver[name]==current_driver[name],(name,'evaluation implementation changed')
        else:assert protocol['implementation_sha256']==expected,(phase,'source changed')
        for key in ['source_sha256','repairs_sha256','catalogue_sha256']:
            assert protocol[key]==original_protocol[key],(phase,key)
        seeds=[s for s in protocol['seeds'] if only_seeds is None or s in only_seeds]
        rows=read_document(folder/'results.json') if (folder/'results.json').exists() else [r for s in seeds for r in read_document(folder/f'seed_{s}/results.json')]
        rows=[r for r in rows if r['seed'] in seeds]
        assert {r['seed'] for r in rows}==set(seeds)
        assert len(rows)==len(seeds)*len(protocol['profiles'])
        for seed in seeds:
            p=folder/f'seed_{seed}';targets=read_document(p/'split.json')['targets']
            if phase.startswith('sensitivity_'):
                assert read_document(p/'split.json')==read_document(root/f'confirmation/seed_{seed}/split.json')
                counters['identical_budget_split_seeds']+=1
            for item in read_document(p/'equivalence.json'):
                assert item['equal'];counters['local_global_equal_batches']+=1
            for profile in protocol['profiles']:
                counters['seed_profiles']+=1
                if profile=='p0':continue
                covered_by_batch={}
                for ctx in [c['id'] for c in cat['contexts']]:
                    leaf=p/ctx/profile/'local';tape=read_document(p/ctx/'tape.json')
                    if phase=='sensitivity_batches':
                        assert tape[:8]==read_document(root/f'confirmation/seed_{seed}/{ctx}/tape.json')
                        counters['shared_horizon_prefix_context_profiles']+=1
                    gate_ids=set();triage_ids=set()
                    for row in read_document(leaf/'record_trace.json'):
                        match=re.fullmatch(re.escape(ctx)+r':b(\d+):r(\d+)',row['request_id'])
                        assert match,row
                        b,index=map(int,match.groups())
                        assert row['request_batch']==b
                        assert tuple(tape[b][index])==tuple(row['permission'])
                        for key,seen in [('gate',gate_ids),('triage',triage_ids)]:
                            if row[key]:assert row['request_id'] not in seen;(seen.add(row['request_id']))
                        counters['verified_original_records']+=1
                    batches=read_document(leaf/'batches.json')
                    assert len(batches)==protocol['batches']
                    assert all(b['records']==protocol['requests'] and b['reviewed']<=10 and
                        b['biclique_recall']==1 and b['candidate_recall']==1 for b in batches)
                    counters['verified_budget_batches']+=len(batches)
                    final={tuple(q) for q in read_document(leaf/'permissions.json')}
                    perbatch={b:set() for b in range(protocol['batches'])}
                    for row in read_document(leaf/'permission_trace.json'):
                        if row['covered_after']:perbatch[row['batch']].add(tuple(row['permission']))
                        if row['batch']==protocol['batches']-1:assert row['covered_after']==(tuple(row['permission']) in final)
                    covered_by_batch[ctx]=perbatch
                    stages=read_document(leaf/'candidate_stages.json');rules={r['candidate_id']:rule(r['rule']) for r in stages}
                    policy=read_document(leaf/'policy.json')
                    users=encode_entities(cat['subjects'],'uid')
                    if policy.get('reference_aliases'):users=reference_aliases(users)
                    semantics=CatalogueSemantics(users,encode_entities(cat['objects'],'rid'))
                    reductions=leaf/'reductions.json'
                    if reductions.exists():
                        for row in read_document(reductions):
                            # A queued original may already be a previously reduced rule.
                            assert row['original'] in rules,row
                            reduced=rules.get(row['reduced'])
                            if reduced is None:
                                original=rules[row['original']]
                                reduced=semantics.reduce(Candidate(row['original'],original,frozenset(),frozenset())).rule
                                assert reduced.rule_id==row['reduced']
                            assert semantics.cover(rules[row['original']])==semantics.cover(reduced)
                            counters['verified_equivalent_reductions']+=1
                    extra=leaf/'extra_search.json'
                    if extra.exists():assert all(r['emitted']<=100 for r in read_document(extra))
                survival=read_document(p/profile/'local/survival.json')
                for t,row in zip(targets,survival):
                    assert t['id']==row['target_id']
                    first=next((b for b in range(2,protocol['batches']) if all(tuple(q[1:]) in covered_by_batch[q[0]][b] for q in t['delta'])),None)
                    assert first==row['first_recovery_batch']
                    assert row['event']==(first is not None)
                    assert row['duration']==(first if first is not None else protocol['batches']-1)-2
                    counters['verified_target_survival_rows']+=1
    # Reproduce old JSON controls where the exact seed/tape already existed.
    if 'development' in phases:
        oldroots=[ROOT/'outputs/json_improvement_development_20261024',ROOT/'outputs/json_improvement_confirmation_20261024']
        old=[r for p in oldroots for r in read_document(p/'results.json')]
        new=read_document(root/'development/results.json') if (root/'development/results.json').exists() else [r for s in only_seeds for r in read_document(root/f'development/seed_{s}/results.json')]
        if only_seeds is not None:new=[r for r in new if r['seed'] in only_seeds]
        for r in new:
            if r['profile'] not in ['baseline','evidence-v2']:continue
            before=next(x for x in old if (x['seed'],x['profile'])==(r['seed'],r['profile']))
            for key in ['targets','recovered','censored','reviewed','approved','review_precision','target_permissions',
                        'recovered_permissions','permission_recovery_rate','rmst','final_rules','final_wsc']:
                assert before[key]==r[key],(r['seed'],r['profile'],key,before[key],r[key])
                counters['unchanged_json_control_fields']+=1
    report=dict(passed=True,partial_seeds=only_seeds,phases=phases,counts=dict(counters),development_seeds=DEV,confirmation_seeds=CONFIRM)
    write_json(root/('audit_partial.json' if only_seeds else 'audit_results.json'),report)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,default=ROOT/'outputs/json_balanced_20261024')
    parser.add_argument('--phases',nargs='+',default=['development','development_extension','confirmation','sensitivity_batches','sensitivity_requests'])
    parser.add_argument('--seeds',type=int,nargs='+')
    args=parser.parse_args();print(audit(args.root,args.phases,args.seeds))
