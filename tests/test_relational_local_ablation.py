import numpy as np
import pytest

from tests.test_relational_log_ab import multihop_graph,training_events
from src.research.relational_log import RelationalLogLearner,RowEvaluator
from src.research.relational_log_ablation import RelationalLogAblation,identity_condition
from experiments.diagnose_relational_baseline import inspect_signature


def test_signature_diagnosis_distinguishes_filtering_loss_from_full_collision():
    matrix=np.array([[0,0],[1,1]],dtype=bool)
    labels=np.array([False,True])
    lost=inspect_signature(matrix,[0],np.array([0,1]),labels,True)
    assert lost['selected_opposite_indices']==[0]
    assert lost['full_opposite_indices']==[] and lost['filtering_lost_distinction']
    insufficient=inspect_signature(matrix,[0],np.array([0,0]),labels,True)
    assert insufficient['full_opposite_indices']==[0] and not insufficient['filtering_lost_distinction']


@pytest.mark.parametrize('method',['A','B'])
def test_no_id_conditions_keeps_relational_identity_paths_and_fits_multihop(method):
    learner=RelationalLogAblation(method=method,variant='no_id_conditions')
    learner.fit(multihop_graph(),training_events())
    assert learner.report['training']['fp']==learner.report['training']['fn']==0
    assert all(not identity_condition(a) for p in learner.partitions for a in p.features)
    assert any(a.side=='constraint' and a.path.endswith('.id') for r in learner.rules for a in r.atoms)


@pytest.mark.parametrize('method',['A','B'])
def test_alias_guard_preserves_train_and_only_narrows_unobserved_permissions(method):
    graph=multihop_graph();graph.schema['Document']['fields']['backupProject']=('Project','one')
    for node in graph.resources.values():node['backupProject']=node['project']
    graph.nodes['d4']={'id':'d4','__type__':'Document','project':'p1','backupProject':'p2'}
    graph.resources['d4']=graph.nodes['d4']
    base=RelationalLogLearner(method=method);variant=RelationalLogAblation(method=method,variant='alias_guard')
    base.fit(graph,training_events());variant.fit(graph,training_events())
    row=RowEvaluator(graph)
    assert any(t['added_alias'] is not None for t in variant.interventions)
    assert all(row.policy(e.permission,base.rules)==row.policy(e.permission,variant.rules) for e in training_events())
    base_allow={(u,r,'read') for u in graph.users for r in graph.resources if row.policy((u,r,'read'),base.rules)}
    variant_allow={(u,r,'read') for u in graph.users for r in graph.resources if row.policy((u,r,'read'),variant.rules)}
    assert variant_allow<base_allow


def test_no_id_variant_shares_dictionary_and_matrix_between_learners():
    learners=[RelationalLogAblation(method=m,variant='no_id_conditions') for m in ['A','B']]
    for learner in learners:learner.fit(multihop_graph(),training_events())
    assert [(p.dictionary_sha256,p.matrix_sha256) for p in learners[0].partitions]==[
        (p.dictionary_sha256,p.matrix_sha256) for p in learners[1].partitions]


def test_population_transfer_recompiles_only_public_exact_type_guards():
    import copy
    from src.research.model import Atom
    from src.research.dtrm_rules import canonical_rule
    from src.research.relational_log import type_guards
    from experiments.evaluate_relational_population_transfer import rebind_guards
    graph=multihop_graph();graph.schema['SpecialUser']={'parent':'User','fields':{}}
    graph.nodes['child']={'id':'child','__type__':'SpecialUser','teams':frozenset({'t1'}),'active':True}
    graph.users['child']=graph.nodes['child']
    relation=Atom('constraint','teams.projects.id','contains',other_path='project.id')
    rule=canonical_rule([*type_guards(graph,'User','Document'),relation],{'read'},'ORAL2')
    target=copy.deepcopy(graph)
    import json
    target.schema=json.loads(json.dumps(target.schema))
    target.nodes['new_user']={'id':'new_user','__type__':'User','teams':frozenset({'t1'}),'active':True}
    target.users['new_user']=target.nodes['new_user']
    row=RowEvaluator(target)
    assert not row.policy(('new_user','d1','read'),[rule])
    rebound=rebind_guards([rule],graph,target)
    assert row.policy(('new_user','d1','read'),rebound)
    assert not row.policy(('child','d1','read'),rebound)
    assert relation in rebound[0].atoms


def test_full_universe_metrics_include_tn_and_respect_domain():
    from experiments.evaluate_relational_population_transfer import semantic_metrics
    m=semantic_metrics(0b1011,0b1101,0b1111)
    assert (m['tp'],m['fp'],m['tn'],m['fn'])==(2,1,0,1)
    assert m['jaccard']==.5 and not m['exact_semantic_equivalence']
    subset=semantic_metrics(0b1011,0b1101,0b1001)
    assert subset['exact_semantic_equivalence'] and subset['universe']==2
