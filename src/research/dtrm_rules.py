"""Semantically checked DTRM negative elimination and policy transformations.

The five elimination stages follow section 5.2.1 of Bui--Stoller (2020).
This Python integration variant is separate from the native postprocessing arm.
Finite exhaustive search budgets are reported as failures, never silent caps.
"""
from __future__ import annotations
from itertools import combinations, product
from time import perf_counter
from .evaluate import positions
from .model import Atom, Rule, canonical_key_value
from .dtrm_features import feature_cost


def canonical_rule(atoms, actions, language):
    # Conjunctions can contain several positive tests on the same unary path.
    # Consolidate before merging: overwriting a dict entry would lose a test.
    grouped={};rest=[]
    for atom in atoms:
        # Native ORAL's Boolean CONTAINS reads only constant[0]. Keep the
        # conjunction as singleton conditions, including their actual WSC,
        # instead of serializing a multi-value Boolean condition.
        if language=='ORAL2' and atom.side!='constraint' and atom.op=='contains_all' and atom.value and all(type(v) is bool for v in atom.value):
            rest.extend(Atom(atom.side,atom.path,atom.op,(v,),atom.other_path) for v in atom.value)
            continue
        if atom.side=='constraint' or atom.op not in {'in','contains_all'}:
            rest.append(atom);continue
        key=(atom.side,atom.path,atom.op)
        values={repr(canonical_key_value(v)):v for v in atom.value}
        if key not in grouped:grouped[key]=values
        elif atom.op=='in':grouped[key]={k:v for k,v in grouped[key].items() if k in values}
        else:grouped[key].update(values)
    rest += [Atom(side,path,op,tuple(v for _,v in sorted(values.items())))
             for (side,path,op),values in grouped.items()]
    return Rule(tuple(sorted(set(rest),key=lambda a:a.key)),frozenset(actions),language)


def simplify_inherited_policy(rules,evaluator,positive,negative,search_budget=200000):
    """Schema-checked inheritance extension, using only supplied ACL labels.

    Exact-type trees require root-ID clamps. At policy level descendants may
    already be authorized, so removing those clamps or lifting a type can be
    safe. Every accepted generalization is checked against all confirmed denies.
    """
    if evaluator.catalogue.language!='ORAL2':return tuple(rules),{}
    from .parser import validate_path,ParseError
    start=perf_counter();c=evaluator.catalogue
    processor=RuleProcessor(evaluator,positive,negative,search_budget=search_budget)
    working=list(sorted(set(rules),key=lambda r:r.key));removed=lifted=0;changed=True
    while changed:
        changed=False
        for index in range(len(working)):
            rule=working[index]
            for atom in tuple(rule.atoms):
                required=c.required_subject if atom.side=='subject' else c.required_resource
                if atom.side=='constraint' or atom.path!='id' or atom.path in required:continue
                trial=canonical_rule([a for a in rule.atoms if a!=atom],rule.actions,rule.language)
                if processor.valid(trial):
                    rule=working[index]=trial;removed+=1;changed=True
            for side in ['subject','resource']:
                kind=next((a.value[0] for a in rule.atoms if a.side==side and a.op=='isa'),None)
                if kind is None:continue
                for ancestor in c.ancestors(kind)[1:]:
                    try:
                        for atom in rule.atoms:
                            if atom.op=='isa':continue
                            if atom.op.removeprefix('not_')=='shared3':continue
                            if atom.side==side:validate_path(c,side,atom.path,ancestor)
                            elif atom.side=='constraint':
                                validate_path(c,side,atom.path if side=='subject' else atom.other_path,ancestor)
                    except (ParseError,ValueError):continue
                    atoms=[Atom(side,'__type__','isa',(ancestor,)) if a.side==side and a.op=='isa' else a for a in rule.atoms]
                    trial=canonical_rule(atoms,rule.actions,rule.language)
                    if processor.valid(trial):
                        rule=working[index]=trial;lifted+=1;changed=True
    result=processor.optimize(working)
    return result,dict(inheritance_simplification_seconds=perf_counter()-start,
        removed_root_id_conditions=removed,lifted_type_declarations=lifted,
        inheritance_checks=processor.checks,
        inheritance_profile='global_acl_semantics_and_schema_checked_extension')


class RuleProcessor:
    def __init__(self,evaluator,positive,negative,*,search_budget=200000):
        self.e=evaluator;self.positive=positive;self.negative=negative
        self.search_budget=search_budget;self.checks=0;self.stats={}

    def bits(self,rule):
        # A false Boolean feature is its complement in the public pair domain.
        # ABAC absence has no native negative syntax; elimination must express
        # the complement positively before using the standard evaluator.
        pairs=self.e.pair_all
        for atom in rule.atoms:
            if atom.op.startswith('not_'):
                base=Atom(atom.side,atom.path,atom.op[4:],atom.value,atom.other_path)
                pairs &= self.e.pair_all & ~self.e.atom_pairs(base)
            else:pairs &= self.e.atom_pairs(atom)
        return self.e.expand_pairs(pairs) & self.e.action_bits(rule.actions)

    def policy(self,rules):
        bits=0
        for rule in rules:bits |= self.bits(rule)
        return bits

    def valid(self,rule):
        self.checks+=1
        if self.checks>self.search_budget:
            raise RuntimeError(f'explicit postprocessing search budget {self.search_budget} exceeded')
        return not self.bits(rule)&self.negative

    def replacement_valid(self,rules,index,trial):
        if not self.valid(trial):return False
        others=rules[:index]+[trial]+rules[index+1:]
        return not self.positive & ~self.policy(others)

    def eliminate_negatives(self,rules,features):
        start=perf_counter();rules=list(rules)
        pool=sorted(set(features),key=lambda a:(feature_cost(a,self.e.catalogue.language),a.key))
        for index in range(len(rules)):
            for negative_atom in tuple(a for a in rules[index].atoms if a.op.startswith('not_')):
                if negative_atom not in rules[index].atoms:continue
                rule=rules[index];without=[a for a in rule.atoms if a!=negative_atom]
                trial=canonical_rule(without,rule.actions,rule.language)
                if self.replacement_valid(rules,index,trial):rules[index]=trial;continue
                replaced=False
                for atom in pool:
                    if atom in without:continue
                    trial=canonical_rule(without+[atom],rule.actions,rule.language)
                    if self.replacement_valid(rules,index,trial):
                        rules[index]=trial;replaced=True;break
                if replaced:continue
                # Scalar complement of all negative conditions on one path.
                if negative_atom.side!='constraint' and negative_atom.op=='not_in':
                    side=negative_atom.side;path=negative_atom.path
                    values=self.e.values(side,path)
                    if all(v is None or not isinstance(v,frozenset) for v in values):
                        same=[a for a in rule.atoms if a.side==side and a.path==path and a.op=='not_in']
                        excluded={repr(canonical_key_value(v)) for a in same for v in a.value}
                        possible={repr(canonical_key_value(v)):v for v in values if v is not None}
                        allowed=tuple(v for key,v in sorted(possible.items()) if key not in excluded)
                        trial=canonical_rule([a for a in rule.atoms if a not in same]+[Atom(side,path,'in',allowed)],rule.actions,rule.language)
                        if self.replacement_valid(rules,index,trial):rules[index]=trial;continue
                # Replace every unary condition on the affected side by IDs.
                if negative_atom.side!='constraint':
                    side=negative_atom.side;covered=self.bits(rule);offset=0 if side=='subject' else 1
                    identities=tuple(sorted({self.e.permission(i)[offset] for i in positions(covered)}))
                    path=('uid' if side=='subject' else 'rid') if rule.language=='ABAC' else 'id'
                    kept=[a for a in rule.atoms if a.side!=side or a.op=='isa']
                    trial=canonical_rule(kept+[Atom(side,path,'in',identities)],rule.actions,rule.language)
                    if self.replacement_valid(rules,index,trial):rules[index]=trial;continue
                # Constraint-only final stage. Try all positive conjunctions,
                # ordered by total WSC within cardinality, under explicit budget.
                available=[a for a in pool if a not in without]
                import heapq
                if len(available)*(len(available)-1)//2>self.search_budget-self.checks:
                    raise RuntimeError('explicit negative-constraint combination budget exceeded')
                costs=[feature_cost(a,rule.language) for a in available]
                heap=[(costs[i]+costs[j],(i,j)) for i in range(len(available)) for j in range(i+1,len(available))]
                heapq.heapify(heap)
                while heap:
                    cost,indices=heapq.heappop(heap)
                    trial=canonical_rule(without+[available[i] for i in indices],rule.actions,rule.language)
                    if self.replacement_valid(rules,index,trial):rules[index]=trial;replaced=True;break
                    for j in range(indices[-1]+1,len(available)):
                        if len(heap)>=self.search_budget-self.checks:
                            raise RuntimeError('explicit negative-constraint combination queue budget exceeded')
                        heapq.heappush(heap,(cost+costs[j],indices+(j,)))
                if not replaced:raise ValueError('negative tree branch cannot be expressed by positive conditions within the declared grammar')
        if any(a.op.startswith('not_') for r in rules for a in r.atoms):raise ValueError('negative elimination left a negative atom')
        if self.e.policy(rules)!=self.policy(rules):raise ValueError('positive rule evaluator disagreement')
        self.stats['negation_seconds']=perf_counter()-start
        return rules

    def quality(self,rule):
        constraints=[a for a in rule.atoms if a.side=='constraint']
        return ((self.bits(rule)&self.positive).bit_count()/max(1,rule.wsc),
                len(constraints),-sum(feature_cost(a,rule.language) for a in constraints))

    def _simplify_group(self,rule,side_kind):
        removable=[];c=self.e.catalogue
        for a in rule.atoms:
            if a.op=='isa':continue
            required=c.required_subject if a.side=='subject' else c.required_resource
            if a.path in required:continue
            if (a.side=='constraint')==side_kind:removable.append(a)
        if 2**len(removable)>self.search_budget-self.checks:
            raise RuntimeError('explicit condition-removal subset budget exceeded')
        best=rule;quality=self.quality(rule)
        for size in range(1,len(removable)+1):
            for removed in combinations(removable,size):
                trial=canonical_rule([a for a in rule.atoms if a not in removed],rule.actions,rule.language)
                if self.valid(trial):
                    q=self.quality(trial)
                    if q>quality or q==quality and trial.key<best.key:best=trial;quality=q
        return best

    @staticmethod
    def _merge(a,b):
        a=canonical_rule(a.atoms,a.actions,a.language)
        b=canonical_rule(b.atoms,b.actions,b.language)
        ac=tuple(x for x in a.atoms if x.side=='constraint' or x.op=='isa')
        bc=tuple(x for x in b.atoms if x.side=='constraint' or x.op=='isa')
        if ac!=bc:return None
        aa={(x.side,x.path,x.op):x for x in a.atoms if x not in ac}
        bb={(x.side,x.path,x.op):x for x in b.atoms if x not in bc}
        merged=list(ac)
        for key in sorted(aa.keys() & bb.keys()):
            x,y=aa[key],bb[key]
            if x.op=='in':
                vals={repr(canonical_key_value(v)):v for v in x.value+y.value}
                merged.append(Atom(x.side,x.path,x.op,tuple(v for _,v in sorted(vals.items()))))
            elif x==y:merged.append(x)
            elif x.op=='contains_all':
                common=tuple(v for v in x.value if any(canonical_key_value(v)==canonical_key_value(w) for w in y.value))
                if common:merged.append(Atom(x.side,x.path,x.op,common))
            else:return None
        return canonical_rule(merged,a.actions|b.actions,a.language)

    def optimize(self,rules):
        start=perf_counter();rules=sorted(set(rules),key=lambda r:r.key)
        changed=True
        while changed:
            changed=False
            for i,a in enumerate(rules):
                for j in range(i+1,len(rules)):
                    b=rules[j];merged=self._merge(a,b)
                    if (merged is not None and merged.wsc<a.wsc+b.wsc and self.valid(merged)
                        and not (self.bits(a)|self.bits(b))&self.positive&~self.bits(merged)):
                        rules=sorted(set([r for k,r in enumerate(rules) if k not in {i,j}]+[merged]),key=lambda r:r.key)
                        changed=True;break
                if changed:break
        rules=[self._simplify_group(self._simplify_group(r,False),True) for r in rules]
        # Constant propagation and cycle removal are semantics gated. A path
        # shortcut is accepted only when it preserves global positive coverage.
        for index in range(len(rules)):
            rule=rules[index]
            for constraint in tuple(a for a in rule.atoms if a.side=='constraint' and a.op!='shared3'):
                for side,path,other_side,other_path in [('subject',constraint.path,'resource',constraint.other_path),
                                                       ('resource',constraint.other_path,'subject',constraint.path)]:
                    static=next((a for a in rule.atoms if a.side==side and a.path==path and a.op=='in' and len(a.value)==1),None)
                    if constraint.op=='eq' and static:
                        trial=canonical_rule([a for a in rule.atoms if a!=constraint]+[Atom(other_side,other_path,'in',static.value)],rule.actions,rule.language)
                        if self.replacement_valid(rules,index,trial) and trial.wsc<=rule.wsc:
                            rules[index]=rule=trial
                # Constant-valued constraint sides can become unary conditions.
                # Use only values in the declared type partition, never labels
                # from an evaluator or reference policy to select a constant.
                for side,path,other_side,other_path in [('subject',constraint.path,'resource',constraint.other_path),
                                                       ('resource',constraint.other_path,'subject',constraint.path)]:
                    entities=self.e.catalogue.users if side=='subject' else self.e.catalogue.resources
                    kind=next((a.value[0] for a in rule.atoms if a.side==side and a.op=='isa'),None)
                    values=[self.e.catalogue.resolve(side,k,path) for k,v in entities.items() if kind is None or v['__type__']==kind]
                    unique={repr(canonical_key_value(v)):v for v in values}
                    if len(unique)!=1:continue
                    value=next(iter(unique.values()));unary=None
                    if value is None or value==frozenset():continue
                    if constraint.op=='eq' and not isinstance(value,frozenset):
                        unary=Atom(other_side,other_path,'in',(value,))
                    elif isinstance(value,frozenset) and ((side=='subject' and constraint.op=='contains') or (side=='resource' and constraint.op=='elem_of')):
                        unary=Atom(other_side,other_path,'in',tuple(sorted(value,key=repr)))
                    elif not isinstance(value,frozenset) and ((side=='subject' and constraint.op=='elem_of') or (side=='resource' and constraint.op=='contains')):
                        unary=Atom(other_side,other_path,'contains_all',(value,))
                    elif isinstance(value,frozenset) and ((side=='resource' and constraint.op=='superset') or (side=='subject' and constraint.op=='subset')):
                        unary=Atom(other_side,other_path,'contains_all',tuple(sorted(value,key=repr)))
                    if unary:
                        trial=canonical_rule([a for a in rule.atoms if a!=constraint]+[unary],rule.actions,rule.language)
                        if self.replacement_valid(rules,index,trial) and trial.wsc<=rule.wsc:rules[index]=rule=trial
            if rule.language in {'ORAL2','ORAL2_SHARED3'}:
                for atom in tuple(rule.atoms):
                    if atom.op in {'isa','shared3'} or atom.path=='__type__':continue
                    sides=[('subject',atom.path),('resource',atom.other_path)] if atom.side=='constraint' else [(atom.side,atom.path)]
                    for side,path in sides:
                        kind=next((a.value[0] for a in rule.atoms if a.side==side and a.op=='isa'),None)
                        if kind is None:continue
                        segments=path.split('.');kinds=[kind];current=kind
                        for segment in segments[:-1]:
                            target=self.e.catalogue.fields(current).get(segment)
                            if target is None or target[0] not in self.e.catalogue.schema:break
                            current=target[0];kinds.append(current)
                        for end in range(1,len(kinds)):
                            for begin in range(end):
                                if kinds[begin]!=kinds[end]:continue
                                shorter='.'.join(segments[:begin]+segments[end:])
                                trial_atom=Atom(atom.side,shorter if side=='subject' or atom.side!='constraint' else atom.path,
                                    atom.op,atom.value,shorter if atom.side=='constraint' and side=='resource' else atom.other_path)
                                trial=canonical_rule([a for a in rule.atoms if a!=atom]+[trial_atom],rule.actions,rule.language)
                                if self.replacement_valid(rules,index,trial):rules[index]=rule=trial
            # Eliminate whole redundant actions against semantic coverage.
        for index in reversed(range(len(rules))):
            rule=rules[index];other=self.policy(rules[:index]+rules[index+1:]);kept=[]
            for action in sorted(rule.actions):
                single=canonical_rule(rule.atoms,{action},rule.language)
                if self.bits(single)&self.positive&~other:kept.append(action)
            if kept:rules[index]=canonical_rule(rule.atoms,kept,rule.language)
            else:rules.pop(index)
        predicted=self.e.policy(rules)
        if self.positive&~predicted or predicted&self.negative:
            raise ValueError('postprocessing changed confirmed authorization semantics')
        self.stats.update(merge_simplify_seconds=perf_counter()-start,postprocessing_checks=self.checks,
            postprocessing_variant='python_semantic_elimination_merge_subset_simplification',
            fidelity_claim='semantics_checked_reimplementation_with_canonical_traversal_and_explicit_budget')
        return tuple(sorted(set(rules),key=lambda r:r.key))
