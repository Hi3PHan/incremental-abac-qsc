"""Small, isolated development ablations; the frozen baseline stays unchanged."""
from __future__ import annotations

import hashlib
from time import perf_counter

import numpy as np

from .dtrm_features import generate_partition_features,feature_cost
from .dtrm_rules import canonical_rule
from .evaluate import Evaluator
from .relational_log import RelationalLogLearner,RowEvaluator,negate


def identity_condition(atom):
    return atom.op!='isa' and atom.side!='constraint' and atom.path.split('.')[-1] in {'id','uid','rid'}


class RelationalLogAblation(RelationalLogLearner):
    """A prototype wrapper: reconstruction overhead is included in fit time.

    no_id_conditions excludes unary ID constants BEFORE equivalence grouping.
    alias_guard adds at most one non-ID, train-equivalent alias to each rule.
    The latter preserves all rule decisions on train and only narrows permits.
    Neither intervention uses validation labels or requests for selection.
    """
    def __init__(self,*,variant='baseline',**kwargs):
        if variant not in {'baseline','no_id_conditions','alias_guard'}:raise ValueError('invalid variant')
        super().__init__(**kwargs)
        self.variant=variant;self.intervention_seconds=0.;self.interventions=[]

    def _raw(self,part):
        atoms=generate_partition_features(Evaluator(self.catalogue),*part.key[:2],
            path_limit=self.config['path_limit'],constraint_limit=self.config['constraint_limit'],
            max_features=self.config['max_features'])
        row=RowEvaluator(self.catalogue)
        matrix=np.array([[row.atom(o.permission,a) for a in atoms] for o in part.observations],dtype=np.uint8)
        if not atoms:matrix=np.empty((len(part.labels),0),dtype=np.uint8)
        return atoms,matrix

    def _without_identity(self,part):
        atoms,matrix=self._raw(part);representatives={};constants=equivalent=removed=0
        for i,atom in enumerate(atoms):
            if identity_condition(atom):removed+=1;continue
            column=matrix[:,i]
            if np.all(column==column[0]):constants+=1;continue
            signature=np.packbits(column,bitorder='little').tobytes()
            previous=representatives.get(signature)
            if previous is not None:
                equivalent+=1
                if (feature_cost(atom,'ORAL2'),atom.key)>=(feature_cost(previous[0],'ORAL2'),previous[0].key):continue
            representatives[signature]=(atom,column)
        selected=sorted(representatives.values(),key=lambda p:p[0].key)
        part.features=tuple(a for a,_ in selected)
        part.matrix=np.column_stack([c for _,c in selected]) if selected else np.empty((len(part.labels),0),dtype=np.uint8)
        part.dictionary_sha256=hashlib.sha256(repr(tuple(a.key for a in part.features)).encode()).hexdigest()
        part.matrix_sha256=hashlib.sha256(part.matrix.tobytes()+repr(part.matrix.shape).encode()).hexdigest()
        part.generated_features=len(atoms)-removed;part.constant_features=constants;part.equivalent_columns=equivalent
        self.interventions.append(dict(partition=part.key,removed_unary_identity_features=removed))

    def _guard_alias(self,part,rules):
        atoms,matrix=self._raw(part);lookup={a.key:i for i,a in enumerate(atoms)}
        row=RowEvaluator(self.catalogue);output=[]
        for rule in rules:
            alternatives=[]
            for atom in rule.atoms:
                base=negate(atom) if atom.op.startswith('not_') else atom
                if base.key not in lookup:continue
                column=matrix[:,lookup[base.key]]
                for i,candidate in enumerate(atoms):
                    if identity_condition(candidate) or candidate==base or not np.array_equal(column,matrix[:,i]):continue
                    literal=negate(candidate) if atom.op.startswith('not_') else candidate
                    if literal in rule.atoms:continue
                    alternatives.append(literal)
            guard=min(alternatives,key=lambda a:(feature_cost(a,'ORAL2'),a.key)) if alternatives else None
            updated=canonical_rule([*rule.atoms,guard],rule.actions,'ORAL2') if guard is not None else rule
            assert all(row.rule(o.permission,updated)==row.rule(o.permission,rule) for o in part.observations)
            output.append(updated)
            self.interventions.append(dict(partition=part.key,base_rule=rule.rule_id,updated_rule=updated.rule_id,
                added_alias=None if guard is None else repr(guard.key),train_rule_decisions_preserved=True))
        return output

    def _learn_variant(self,part,guards,method):
        start=perf_counter()
        if self.variant=='no_id_conditions':self._without_identity(part)
        self.intervention_seconds+=perf_counter()-start
        rules,artifact=method(part,guards)
        start=perf_counter()
        if self.variant=='alias_guard':rules=self._guard_alias(part,rules)
        self.intervention_seconds+=perf_counter()-start
        artifact['variant']=self.variant
        return rules,artifact

    def _tree(self,part,guards):return self._learn_variant(part,guards,super()._tree)

    def _cover(self,part,guards):return self._learn_variant(part,guards,super()._cover)

    def fit(self,*args,**kwargs):
        self.interventions=[];self.intervention_seconds=0.
        result=super().fit(*args,**kwargs)
        self.report.update(variant=self.variant,intervention_seconds=self.intervention_seconds,
            intervention_trace=self.interventions,
            timing_note='prototype intervention reconstruction is included in learning/fit time; no standalone speed claim')
        return result
