"""Post-hoc development diagnosis of frozen ReBAC predictions, never a learner.

Examines observed errors and train evidence. Signature distinguishability is
relative to observed training rows, not proof of policy recovery on a universe.
"""
from __future__ import annotations

import argparse
from collections import Counter,defaultdict
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.research.dtrm_features import generate_partition_features,feature_cost
from src.research.evaluate import Evaluator
from src.research.io import from_json_value,json_value,rule_from_json,rule_json
from src.research.log_adapter import file_hash,load_catalogue,read_log,scoped_observations
from src.research.model import Atom,Label
from src.research.relational_log import RowEvaluator,negate,type_guards
from src.research.relational_log_worker import implementation_hash
from src.research.reporting import oral_rules_text


def dump(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n')


def atom_json(a):
    return dict(side=a.side,path=a.path,op=a.op,value=json_value(a.value),other_path=a.other_path)


def atom_from_json(a):
    return Atom(a['side'],a['path'],a['op'],from_json_value(a.get('value',[])),a.get('other_path',''))


def identity_constant(a):
    return a.op!='isa' and a.side!='constraint' and a.path.split('.')[-1] in {'id','uid','rid'}


def atom_order(a):
    return (identity_constant(a),a.side!='constraint',feature_cost(a,'ORAL2'),a.key)


def key_for(graph,permission):
    s,r,a=permission
    return graph.users[s]['__type__'],graph.resources[r]['__type__'],a


def matching_rows(matrix,vector,labels,opposite):
    return np.flatnonzero((labels==opposite)&np.all(matrix==vector,axis=1)).tolist()


def inspect_signature(full_matrix,selected_indices,vector,labels,positive):
    """Returns collisions with opposite-labelled train rows before/after filtering."""
    full=matching_rows(full_matrix,vector,labels,not positive)
    selected=matching_rows(full_matrix[:,selected_indices],vector[selected_indices],labels,not positive)
    return dict(full_opposite_indices=full,selected_opposite_indices=selected,
        full_distinguishes_opposite=not full,selected_distinguishes_opposite=not selected,
        filtering_lost_distinction=bool(selected) and not full)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('campaign',type=Path)
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args();campaign=args.campaign.resolve();out=args.output.resolve()
    if (out/'diagnosis.json').exists():raise ValueError('use a new diagnosis folder')
    manifest=json.loads((campaign/'manifest.json').read_text())
    if implementation_hash()!=manifest['implementation_sha256']:
        raise ValueError('diagnosis must use the frozen baseline implementation')
    ledger=json.loads((campaign/'error_ledger.json').read_text())
    chosen=[e for e in ledger['examples'] if
        (e['family']=='eWorkforce' and e['error']=='FP') or
        (e['family']=='e-doc' and e['error']=='FN' and e['split'] in {'subject','entity'})]
    by_job=defaultdict(list)
    for e in chosen:by_job[f"{e['family']}/{e['split']}/seed_{e['seed']}/{e['arm']}"].append(e)
    jobs={j['key']:j for j in manifest['jobs']}
    graphs={};vocabulary_cache={};cases=[];rule_cards={};feature_rows=[]
    for number,(job_key,errors) in enumerate(sorted(by_job.items()),1):
        job=jobs[job_key];family=job['family']
        if family not in graphs:graphs[family]=load_catalogue(job['graph'])
        graph=graphs[family];row_e=RowEvaluator(graph)
        train,_=scoped_observations(read_log(job['train']),graph,as_of=0,policy_epoch='0')
        train_groups=defaultdict(list)
        for observation in train:train_groups[key_for(graph,observation.permission)].append(observation)
        learned=Path(job['worker']).parent/'learned'
        report=json.loads((learned/'report.json').read_text());config=report['config']
        rules=[rule_from_json(r) for r in json.loads((learned/'policy.json').read_text())['rules']]
        partitions={tuple(p['partition']):(i,p) for i,p in enumerate(report['partitions'])}
        errors_by_partition=defaultdict(list)
        for e in errors:errors_by_partition[tuple(e['partition'])].append(e)
        for partition,local_errors in sorted(errors_by_partition.items()):
            training=train_groups[partition];pinfo=partitions.get(partition)
            eligible=[r for r in rules if partition[2] in r.actions and
                next(a.value[0] for a in r.atoms if a.side=='subject' and a.op=='isa')==partition[0] and
                next(a.value[0] for a in r.atoms if a.side=='resource' and a.op=='isa')==partition[1]]
            for rule in eligible:
                card_key=job_key+'|'+rule.rule_id
                support=[o.permission for o in training if row_e.rule(o.permission,rule) and o.confirmed_label==Label.PERMIT]
                contradictions=[o.permission for o in training if row_e.rule(o.permission,rule) and o.confirmed_label==Label.DENY]
                guards=type_guards(graph,*partition[:2])
                rule_cards[card_key]=dict(job=job_key,partition=partition,**rule_json(rule),
                    oral=oral_rules_text([rule]).strip(),train_permit_support=support,train_deny_contradictions=contradictions,
                    type_action_only=all(a in guards for a in rule.atoms),
                    learned_identity_literals=[atom_json(a) for a in rule.atoms if a not in guards and identity_constant(a)])
            vocabulary=None
            if pinfo:
                index,p=pinfo;sub=learned/f'partition_{index:03d}'
                selected=[atom_from_json(a) for a in json.loads((sub/'features.json').read_text())]
                saved_rows=json.loads((sub/'rows.json').read_text())
                permissions=[tuple(r['permission']) for r in saved_rows]
                labels=np.array([r['label']=='PERMIT' for r in saved_rows],dtype=bool)
                cache_key=(family,job['split'],job['seed'],partition)
                if cache_key not in vocabulary_cache:
                    full=generate_partition_features(Evaluator(graph),*partition[:2],
                        path_limit=config['path_limit'],constraint_limit=config['constraint_limit'],max_features=config['max_features'])
                    matrix=np.array([[row_e.atom(permission,a) for a in full] for permission in permissions],dtype=bool)
                    if not full:matrix=np.empty((len(permissions),0),dtype=bool)
                    indices={a.key:i for i,a in enumerate(full)}
                    selected_indices=[indices[a.key] for a in selected]
                    with np.load(sub/'matrix.npz') as archive:
                        assert np.array_equal(matrix[:,selected_indices],archive['X'])
                        assert np.array_equal(labels,archive['y'])
                    signatures=defaultdict(list)
                    for i in range(len(full)):signatures[np.packbits(matrix[:,i]).tobytes()].append(i)
                    vocabulary_cache[cache_key]=(full,matrix,indices,selected_indices,permissions,labels,signatures)
                vocabulary=vocabulary_cache[cache_key]
                assert [a.key for a in selected]==[vocabulary[0][i].key for i in vocabulary[3]]
            for e in local_errors:
                permission=tuple(e['permission']);positive=e['label']=='PERMIT'
                predicted=row_e.policy(permission,rules)
                assert predicted==(e['predicted']=='PERMIT') and predicted!=positive
                matched=[r for r in eligible if row_e.rule(permission,r)]
                assert sorted(r.rule_id for r in matched)==sorted(e['matched_rules'])
                nearest=sorted(eligible,key=lambda r:(sum(not row_e.atom(permission,a) for a in r.atoms),r.wsc,r.rule_id))[:3]
                examined=matched if matched else nearest
                record=dict(case_id=f'case_{len(cases)+1:04d}',job=job_key,**e,
                    train_permits=sum(o.confirmed_label==Label.PERMIT for o in training),
                    train_denies=sum(o.confirmed_label==Label.DENY for o in training),
                    subject_class_train_requests=sum(key_for(graph,o.permission)[0]==partition[0] for o in train),
                    train_requests=[dict(permission=o.permission,label=o.confirmed_label.value) for o in training],
                    same_subject_train_requests=sum(o.permission[0]==permission[0] for o in train),
                    same_resource_train_requests=sum(o.permission[1]==permission[1] for o in train),
                    partition_present=pinfo is not None,
                    learner_status=pinfo[1]['status'] if pinfo else 'no_training_partition',
                    search_expansions=pinfo[1]['search_expansions'] if pinfo else 0,
                    budget_exhausted=bool(pinfo and pinfo[1]['status']=='search_budget_exhausted'),
                    examined_rule_ids=[r.rule_id for r in examined],
                    nearest_permit_rules=[] if matched else [r.rule_id for r in nearest],
                    feature_evaluations=[],alias_replacements=[])
                for rule in examined:
                    guards=type_guards(graph,*partition[:2])
                    for atom in rule.atoms:
                        if atom.op=='isa':continue
                        left=row_e.resolve('subject' if atom.side=='constraint' else atom.side,
                            permission[0] if atom.side in {'constraint','subject'} else permission[1],atom.path)
                        right=row_e.resolve('resource',permission[1],atom.other_path) if atom.side=='constraint' else atom.value
                        item=dict(rule_id=rule.rule_id,atom=atom_json(atom),satisfied=bool(row_e.atom(permission,atom)),
                            left_value=json_value(left),right_value=json_value(right),
                            exact_type_guard=atom in guards,identity_constant=identity_constant(atom) and atom not in guards)
                        record['feature_evaluations'].append(item)
                        feature_rows.append(dict(case_id=record['case_id'],job=job_key,rule_id=rule.rule_id,
                            error=e['error'],feature=json.dumps(atom_json(atom),ensure_ascii=False),
                            satisfied=item['satisfied'],identity_constant=item['identity_constant']))
                if vocabulary:
                    full,matrix,indices,selected_indices,permissions,labels,signatures=vocabulary
                    vector=np.array([row_e.atom(permission,a) for a in full],dtype=bool)
                    signature=inspect_signature(matrix,selected_indices,vector,labels,positive)
                    record['vocabulary']=dict({k:v for k,v in signature.items() if not k.endswith('_indices')},
                        full_features=len(full),selected_features=len(selected_indices),
                        full_opposite_collisions=[permissions[i] for i in signature['full_opposite_indices']],
                        selected_opposite_collisions=[permissions[i] for i in signature['selected_opposite_indices']])
                    dropped=[];selected_set=set(selected_indices)
                    for i,a in enumerate(full):
                        if i in selected_set:continue
                        distinguishing=[j for j in signature['selected_opposite_indices'] if matrix[j,i]!=vector[i]]
                        if distinguishing:
                            constant=bool(np.all(matrix[:,i]==matrix[0,i]))
                            dropped.append(dict(atom=atom_json(a),drop_reason='constant' if constant else 'alias',
                                error_value=bool(vector[i]),distinguishes_requests=[permissions[j] for j in distinguishing]))
                    record['vocabulary']['dropped_distinguishing_features']=dropped
                    # Isolate a single alias substitution: same TRAIN literal truth vector,
                    # different value on the error. This is a diagnostic witness, not a tuned model.
                    for rule in examined:
                        for atom in rule.atoms:
                            base=negate(atom) if atom.op.startswith('not_') else atom
                            if base.key not in indices:continue
                            i=indices[base.key];sign=atom.op.startswith('not_')
                            for j in sorted(signatures[np.packbits(matrix[:,i]).tobytes()],key=lambda j:atom_order(full[j])):
                                if j==i or vector[j]==vector[i]:continue
                                replacement=negate(full[j]) if sign else full[j]
                                changed_atoms=tuple(replacement if a==atom else a for a in rule.atoms)
                                from src.research.model import Rule
                                alternative=Rule(changed_atoms,rule.actions,rule.language)
                                new_rules=tuple(alternative if r==rule else r for r in rules)
                                # Whole-policy effect matters when PERMIT rules overlap.
                                fixes=row_e.policy(permission,new_rules)==positive
                                record['alias_replacements'].append(dict(rule_id=rule.rule_id,original=atom_json(atom),
                                    replacement=atom_json(replacement),training_literal_equivalent=True,
                                    error_original_value=bool(row_e.atom(permission,atom)),
                                    error_replacement_value=bool(row_e.atom(permission,replacement)),
                                    fixes_this_error=fixes,replacement_in_selected= j in selected_set))
                    # Only a FULL vocabulary collision justifies testing longer paths here.
                    if signature['full_opposite_indices']:
                        extended=generate_partition_features(Evaluator(graph),*partition[:2],path_limit=4,
                            constraint_limit=8,max_features=50000,constraint_extra_distance=1)
                        novel=sorted([a for a in extended if a.key not in indices],key=atom_order)
                        witnesses=[];unseparated=[]
                        for j in signature['full_opposite_indices']:
                            found=next((a for a in novel if row_e.atom(permission,a)!=row_e.atom(permissions[j],a)),None)
                            if found:witnesses.append(dict(training_request=permissions[j],atom=atom_json(found),
                                error_value=bool(row_e.atom(permission,found)),train_value=bool(row_e.atom(permissions[j],found))))
                            else:unseparated.append(permissions[j])
                        record['extended_vocabulary_probe']=dict(path_limit=4,constraint_limit=8,constraint_extra_distance=1,
                            new_features=len(novel),witnesses=witnesses,unseparated_requests=unseparated,
                            scope='diagnostic probe of a richer bound; no test-informed learner change')
                else:
                    record['vocabulary']=dict(status='not_applicable_no_train_partition',
                        reason='no learner/dictionary was fitted for this type/action; absence of a rule precedes feature selection')
                cases.append(record)
        print(f'diagnosed {number}/{len(by_job)} jobs; {len(cases)} error occurrences',flush=True)
    groups=defaultdict(list)
    for c in cases:groups[(c['family'],c['split'],c['arm'],tuple(c['partition']))].append(c)
    counts=[]
    for (family,split,arm,partition),group in sorted(groups.items()):
        counts.append(dict(family=family,split=split,arm=arm,partition=partition,errors=len(group),
            unique_requests=len({tuple(c['permission']) for c in group}),
            unseen_partition=sum(not c['partition_present'] for c in group),
            permit_only=sum(c['train_permits']>0 and c['train_denies']==0 for c in group),
            mixed_class=sum(c['train_permits']>0 and c['train_denies']>0 for c in group),
            full_vocabulary_collision=sum(bool(c['vocabulary'].get('full_opposite_collisions')) for c in group),
            filtering_lost_distinction=sum(bool(c['vocabulary'].get('filtering_lost_distinction')) for c in group),
            alias_single_swap_witness=sum(any(a['fixes_this_error'] for a in c['alias_replacements']) for c in group),
            identity_literal_in_examined_rule=sum(any(a['identity_constant'] for a in c['feature_evaluations']) for c in group),
            budget_exhausted=sum(c['budget_exhausted'] for c in group)))
    result=dict(kind='development_error_diagnosis_v1',campaign=str(campaign),
        implementation_sha256=implementation_hash(),ledger_sha256=file_hash(campaign/'error_ledger.json'),
        input_role='previously viewed test labels are now development diagnostics',
        cases=cases,partition_counts=counts,rules=list(rule_cards.values()),
        limits=['Counts are error occurrences across overlapping seeds/methods, not independent samples.',
                'Feature sufficiency compares only opposite-labelled observed train rows, with unrestricted signed conjunction length.',
                'An alias witness is a local counterfactual preserving train; it does not establish validation improvement.',
                'No source/reference policy or additional labels used.'])
    dump(out/'diagnosis.json',result)
    for name,items in [('partition_errors',counts),('feature_errors',feature_rows)]:
        with (out/(name+'.csv')).open('w',newline='') as stream:
            fields=list(items[0]) if items else []
            writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
            for item in items:writer.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(tuple,list,dict)) else v for k,v in item.items()})
    rule_rows=[]
    for card_key,card in rule_cards.items():
        affected=[c for c in cases if c['job']==card['job'] and card['rule_id'] in c['examined_rule_ids']]
        rule_rows.append(dict(job=card['job'],rule_id=card['rule_id'],oral=card['oral'],
            train_permit_support=len(card['train_permit_support']),train_deny_contradictions=len(card['train_deny_contradictions']),
            matched_FP=sum(c['error']=='FP' for c in affected),nearest_FN=sum(c['error']=='FN' for c in affected),
            identity_literals=len(card['learned_identity_literals']),type_action_only=card['type_action_only']))
    with (out/'rule_errors.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rule_rows[0]) if rule_rows else []);writer.writeheader();writer.writerows(rule_rows)
    print(json.dumps(dict(cases=len(cases),partitions=len(counts),rules=len(rule_cards),output=str(out))))


if __name__=='__main__':main()
