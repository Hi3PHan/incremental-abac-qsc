"""Train-only guards and full-public-universe policy equivalence checks.

No reference-policy, truth or validation arguments are admitted here.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
from itertools import combinations, product

import numpy as np

from .dtrm_features import feature_cost
from .dtrm_rules import canonical_rule
from .evaluate import Evaluator
from .io import rule_json
from .model import Atom, Label


def identity_constant(atom):
    return atom.side!='constraint' and atom.op!='isa' and atom.path.split('.')[-1] in {'id','uid','rid'}


def permission_hash(bits,evaluator):
    universe=repr((evaluator.users,evaluator.resources,evaluator.actions)).encode()
    return hashlib.sha256(universe+bits.to_bytes((evaluator.n+7)//8,'little')).hexdigest()


def feature_metadata(part):
    selected={np.packbits(part.matrix[:,i],bitorder='little').tobytes():a
              for i,a in enumerate(part.features)}
    rows=[]
    for i,atom in enumerate(part.raw_features):
        col=part.raw_matrix[:,i];signature=np.packbits(col,bitorder='little').tobytes()
        representative=selected.get(signature)
        rows.append(dict(atom=rule_json(canonical_rule([atom],[],'ORAL2'))['atoms'][0],
            column_sha256=hashlib.sha256(signature).hexdigest(),
            constant=bool(len(col) and np.all(col==col[0])),
            constant_value=bool(col[0]) if len(col) and np.all(col==col[0]) else None,
            representative=None if representative is None else repr(representative.key),
            selected=atom in part.features,identity_constant=identity_constant(atom)))
    return rows


def select_guards(part,rules,observations,evaluator,mode):
    from .relational_log import RowEvaluator, negate
    row=RowEvaluator(evaluator.catalogue);lookup={a.key:i for i,a in enumerate(part.raw_features)}
    output=[];trace=[]
    for rule in rules:
        candidates={};allowed=[o for o in observations if row.rule(o.permission,rule)]
        for literal in rule.atoms:
            base=negate(literal) if literal.op.startswith('not_') else literal
            if base.key not in lookup:continue
            column=part.raw_matrix[:,lookup[base.key]]
            for i,atom in enumerate(part.raw_features):
                if atom==base or identity_constant(atom) or not np.array_equal(column,part.raw_matrix[:,i]):continue
                candidate=negate(atom) if literal.op.startswith('not_') else atom
                if candidate not in rule.atoms:candidates[candidate.key]=(candidate,'alias')
        if mode=='supplemental' and allowed:
            for atom in part.raw_features:
                if identity_constant(atom):continue
                for literal in [atom,negate(atom)]:
                    if literal not in rule.atoms and all(row.atom(o.permission,literal) for o in allowed):
                        candidates.setdefault(literal.key,(literal,'all_train_grants'))
        before=evaluator.rule(rule);choices=[]
        for literal,source in candidates.values():
            updated=canonical_rule([*rule.atoms,literal],rule.actions,'ORAL2')
            if not all(row.rule(o.permission,updated)==row.rule(o.permission,rule) for o in observations):continue
            after=evaluator.rule(updated);reduction=(before&~after).bit_count()
            if mode=='supplemental' and reduction==0:continue
            rank=(-reduction,updated.wsc,literal.key) if mode=='supplemental' else (feature_cost(literal,'ORAL2'),literal.key)
            choices.append((rank,updated,literal,source,after,reduction))
        if choices:
            _,updated,literal,source,after,reduction=min(choices,key=lambda x:x[0])
            trace.append(dict(operation='add_guard',mode=mode,partition=part.key,
                before_rule=rule_json(rule),after_rule=rule_json(updated),candidate_source=source,
                added_literal=repr(literal.key),wsc_before=rule.wsc,wsc_after=updated.wsc,
                permission_sha256_before=permission_hash(before,evaluator),
                permission_sha256_after=permission_hash(after,evaluator),removed_grants=reduction,
                candidates_considered=len(candidates),train_decisions_preserved=True,
                verification_scope='all supplied train requests, including UNKNOWN; public train graph universe',
                unknown_requests_labelled_deny=0,
                interpretation='permission-narrowing heuristic; removed requests have no inferred DENY label'))
            output.append(updated)
        else:output.append(rule)
    return output,trace


def _protected(rule,catalogue):
    from .relational_log import type_guards
    st=next((a.value[0] for a in rule.atoms if a.side=='subject' and a.op=='isa'),None)
    rt=next((a.value[0] for a in rule.atoms if a.side=='resource' and a.op=='isa'),None)
    return set(type_guards(catalogue,st,rt)) if st and rt else {a for a in rule.atoms if a.op=='isa'}


def _edits(rules,catalogue,stage):
    for i,rule in enumerate(rules):
        if stage==0:
            yield 'delete_rule',rules[:i]+rules[i+1:]
            if len(rule.actions)>1:
                for action in sorted(rule.actions):
                    yield 'delete_action',rules[:i]+(canonical_rule(rule.atoms,rule.actions-{action},'ORAL2'),)+rules[i+1:]
        elif stage==1:
            for atom in rule.atoms:
                if atom not in _protected(rule,catalogue):
                    yield 'delete_literal',rules[:i]+(canonical_rule([a for a in rule.atoms if a!=atom],rule.actions,'ORAL2'),)+rules[i+1:]
    if stage!=2:return
    for i,j in combinations(range(len(rules)),2):
        left,right=rules[i],rules[j];protected=_protected(left,catalogue)
        if protected!=_protected(right,catalogue):continue
        remaining=tuple(r for k,r in enumerate(rules) if k not in {i,j})
        if left.atoms==right.atoms:
            yield 'merge_identical',remaining+(canonical_rule(left.atoms,left.actions|right.actions,'ORAL2'),)
        if left.actions!=right.actions:continue
        lc={a for a in left.atoms if a.side=='constraint'};rc={a for a in right.atoms if a.side=='constraint'}
        if lc!=rc:continue
        common=set(left.atoms)&set(right.atoms)
        yield 'merge_compatible_common',remaining+(canonical_rule(common,left.actions,'ORAL2'),)
        ld=set(left.atoms)-common;rd=set(right.atoms)-common
        if len(ld)==len(rd)==1:
            a,b=next(iter(ld)),next(iter(rd))
            if (a.side,a.path,a.op)==(b.side,b.path,b.op) and a.side!='constraint' and a.op=='in':
                merged=Atom(a.side,a.path,a.op,tuple(sorted(set(a.value)|set(b.value),key=repr)))
                yield 'merge_compatible_values',remaining+(canonical_rule([*common,merged],left.actions,'ORAL2'),)


def simplify_verified(rules,catalogue,*,budget=10000):
    if type(budget) is not int or not 1<=budget<=10000:raise ValueError('invalid equivalence-check budget')
    evaluator=Evaluator(catalogue);rules=tuple(sorted(rules,key=lambda r:r.key))
    original=evaluator.policy(rules);checks=0;trace=[];exhausted=False
    while True:
        changed=False
        for stage in range(3):
            while True:
                cost=sum(r.wsc for r in rules);choices=[];seen=set()
                for operation,trial in _edits(rules,catalogue,stage):
                    trial=tuple(sorted(trial,key=lambda r:r.key));key=tuple(r.key for r in trial)
                    saving=cost-sum(r.wsc for r in trial)
                    if saving<=0 or key in seen:continue
                    seen.add(key)
                    if checks>=budget:exhausted=True;break
                    checks+=1
                    if evaluator.policy(trial)==original:choices.append((-saving,key,operation,trial))
                if choices:
                    _,_,operation,trial=min(choices,key=lambda c:(c[0],c[1],c[2]))
                    trace.append(dict(operation=operation,wsc_before=cost,wsc_after=sum(r.wsc for r in trial),
                        permission_sha256_before=permission_hash(original,evaluator),
                        permission_sha256_after=permission_hash(evaluator.policy(trial),evaluator),
                        verification_scope='entire Cartesian universe of public train graph',universe=evaluator.n,
                        equivalence_checks=checks,before_rules=[rule_json(r) for r in rules],after_rules=[rule_json(r) for r in trial]))
                    rules=trial;changed=True
                if exhausted or not choices:break
            if exhausted:break
        if exhausted or not changed:break
    return rules,dict(status='budget_exhausted' if exhausted else 'fixed_point',checks=checks,budget=budget,
        universe=evaluator.n,permission_sha256=permission_hash(original,evaluator),
        permissions_preserved=True,reference_policy_used=False,scope='train graph only; no cross-graph equivalence claim'),trace


def policy_complexity(rules,catalogue):
    guards=[_protected(r,catalogue) for r in rules]
    guard_cost=sum(feature_cost(a,'ORAL2') for r,g in zip(rules,guards) for a in r.atoms if a in g)
    return dict(wsc=sum(r.wsc for r in rules),wsc_guard=guard_cost,
        wsc_without_guard=sum(r.wsc for r in rules)-guard_cost,rules=len(rules),
        literals=sum(a.op!='isa' for r in rules for a in r.atoms),
        type_guards=sum(a.op=='isa' for r in rules for a in r.atoms),
        identity_constants=sum(len(a.value) for r,g in zip(rules,guards) for a in r.atoms if identity_constant(a) and a not in g),
        identity_guard_constants=sum(len(a.value) for r,g in zip(rules,guards) for a in r.atoms if identity_constant(a) and a in g),
        negated_literals=sum(a.op.startswith('not_') for r in rules for a in r.atoms))


def coverage_report(catalogue,train,validation=(),rules=()):
    from .relational_log import RowEvaluator
    groups=defaultdict(Counter);seen_subjects=set()
    for o in train:
        if o.confirmed_label==Label.UNKNOWN:continue
        s,r,a=o.permission;seen_subjects.add(catalogue.users[s]['__type__'])
        groups[(catalogue.users[s]['__type__'],catalogue.resources[r]['__type__'],a)][o.confirmed_label.value]+=1
    sts=sorted({n['__type__'] for n in catalogue.users.values()});rts=sorted({n['__type__'] for n in catalogue.resources.values()})
    partitions=[dict(partition=key,permits=groups[key]['PERMIT'],denies=groups[key]['DENY'],
        supervision='unseen' if not groups[key] else 'two_labels' if len(groups[key])==2 else 'one_label')
        for key in product(sts,rts,catalogue.actions)]
    errors=Counter();row=RowEvaluator(catalogue)
    for o in validation:
        if o.confirmed_label==Label.PERMIT and not row.policy(o.permission,rules):
            s,r,a=o.permission;key=(catalogue.users[s]['__type__'],catalogue.resources[r]['__type__'],a)
            errors['fn_unseen_partition' if not groups[key] else 'fn_seen_partition']+=1
            if catalogue.users[s]['__type__'] not in seen_subjects:errors['fn_absent_subject_class']+=1
    return dict(partitions=partitions,counts=dict(Counter(p['supervision'] for p in partitions)),
        absent_subject_classes=sorted(set(sts)-seen_subjects),status='missing_supervision' if set(sts)-seen_subjects else 'observed_subject_classes',
        fn_unseen_partition=errors['fn_unseen_partition'],fn_seen_partition=errors['fn_seen_partition'],
        fn_absent_subject_class=errors['fn_absent_subject_class'],
        scope='public exact-type/action partitions, including structurally possible but unsupported combinations')
