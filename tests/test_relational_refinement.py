import copy

import numpy as np
import pytest

from tests.test_relational_log_ab import multihop_graph,training_events,event
from src.research.dtrm_rules import canonical_rule
from src.research.evaluate import Evaluator
from src.research.log_adapter import LogEvent
from src.research.model import Atom,Label
from src.research.relational_log import RelationalLogLearner,RowEvaluator,type_guards
from src.research.relational_refinement import simplify_verified,coverage_report,select_guards,feature_metadata


@pytest.mark.parametrize('method',['A','B'])
def test_supplemental_preserves_dictionary_train_and_unknown_without_creating_labels(method):
    graph=multihop_graph();graph.users['u1peer']['active']=False
    unknown=LogEvent(('u1peer','d1','read'),0,'0','0',Label.DENY,Label.UNKNOWN,'unconfirmed')
    base=RelationalLogLearner(method=method);updated=RelationalLogLearner(method=method,guard_selection='supplemental')
    for learner in [base,updated]:learner.fit(graph,[*training_events(),unknown])
    assert base.report['training_requests']==updated.report['training_requests']==6
    assert base.partitions[0].dictionary_sha256==updated.partitions[0].dictionary_sha256
    row=RowEvaluator(graph)
    assert all(row.policy(o.permission,base.rules)==row.policy(o.permission,updated.rules) for o in [*training_events(),unknown])
    assert updated.report['unlogged_labels_created']==0
    assert any(m['constant'] for m in feature_metadata(updated.partitions[0]))


def test_constant_guard_handles_permit_only_and_chooses_maximum_narrowing():
    graph=multihop_graph();graph.users['u2']['active']=False;graph.users['u2peer']['active']=False
    learner=RelationalLogLearner(guard_selection='supplemental');learner.fit(graph,[event('u1','d1')])
    assert learner.partitions[0].matrix.shape[1]==0
    assert learner.report['training']['fn']==0
    trace=learner.transformation_trace[0]
    rule=canonical_rule(type_guards(graph,'User','Document'),{'read'},'ORAL2');e=Evaluator(graph)
    candidates=[];row=RowEvaluator(graph)
    from src.research.relational_log import negate
    from src.research.relational_refinement import identity_constant
    for atom in learner.partitions[0].raw_features:
        if identity_constant(atom):continue
        for literal in [atom,negate(atom)]:
            if row.atom(('u1','d1','read'),literal):
                candidates.append((e.rule(rule)&~e.rule(canonical_rule([*rule.atoms,literal],rule.actions,'ORAL2'))).bit_count())
    assert trace['removed_grants']==max(candidates)>0
    assert trace['candidate_source']=='all_train_grants'
    assert len(learner.rules[0].atoms)<=len(rule.atoms)+1


@pytest.mark.parametrize('negated',[False,True])
def test_reducer_handles_overlaps_actions_empty_relations_and_negation(negated):
    graph=multihop_graph();graph.actions=('read','write')
    graph.users['u1']['teams']=frozenset()
    guards=type_guards(graph,'User','Document')
    relation=Atom('constraint','teams.projects.id','not_contains' if negated else 'contains',other_path='project.id')
    active=Atom('subject','active','in',(True,))
    rules=[canonical_rule([*guards,relation],{'read','write'},'ORAL2'),
           canonical_rule([*guards,relation,active],{'read'},'ORAL2')]
    simplified,report,trace=simplify_verified(rules,graph)
    e=Evaluator(graph)
    assert e.policy(rules)==e.policy(simplified)
    assert sum(r.wsc for r in simplified)<sum(r.wsc for r in rules)
    assert report['status']=='fixed_point' and report['checks']<=10000
    assert all(t['wsc_after']<t['wsc_before'] and t['permission_sha256_before']==t['permission_sha256_after'] for t in trace)


def test_reducer_retains_exact_inheritance_guards_and_stops_with_verified_policy():
    graph=multihop_graph();graph.schema['Child']={'parent':'User','fields':{}}
    graph.nodes['child']={'id':'child','__type__':'Child','teams':frozenset({'t1'}),'active':True}
    graph.users['child']=graph.nodes['child']
    guards=type_guards(graph,'User','Document');rules=[canonical_rule([*guards,Atom('subject','active','in',(True,))],{'read'},'ORAL2')]
    result,report,trace=simplify_verified(rules,graph,budget=1)
    assert report['checks']==1 and report['status']=='budget_exhausted'
    assert Evaluator(graph).policy(result)==Evaluator(graph).policy(rules)
    assert all(a in result[0].atoms for a in guards)
    assert not RowEvaluator(graph).policy(('child','d1','read'),result)


def test_reducer_merges_compatible_unary_values_and_rejects_overgrant():
    graph=multihop_graph();guards=type_guards(graph,'User','Document')
    rules=[canonical_rule([*guards,Atom('resource','project.id','in',(p,))],{'read'},'ORAL2') for p in ['p1','p2']]
    result,report,trace=simplify_verified(rules,graph)
    assert len(result)==1 and result[0].wsc<sum(r.wsc for r in rules)
    assert not RowEvaluator(graph).policy(('u1','d3','read'),result)
    assert any(t['operation']=='merge_compatible_values' for t in trace)


def test_coverage_counts_missing_subject_class_and_fn_partition_separately():
    graph=multihop_graph();graph.schema['Admin']={'fields':{}}
    graph.nodes['admin']={'id':'admin','__type__':'Admin'};graph.users['admin']=graph.nodes['admin']
    report=coverage_report(graph,[event('u1','d1')],[event('admin','d1'),event('u2','d2')],())
    assert report['absent_subject_classes']==['Admin'] and report['status']=='missing_supervision'
    assert (report['fn_unseen_partition'],report['fn_seen_partition'],report['fn_absent_subject_class'])==(1,1,1)
    assert report['counts']['one_label']==report['counts']['unseen']==1
