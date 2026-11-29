from copy import deepcopy
import pytest

from src.research.dtrm import DTRMMiner
from src.research.dtrm_features import generate_partition_features
from src.research.dtrm_rules import RuleProcessor,canonical_rule
from src.research.evaluate import Evaluator
from src.research.flow import ResearchFlow
from src.research.model import Atom,Catalogue,Label,Observation,Rule


def acl(e,permissions,now=0):
    return [Observation(p,Label.PERMIT,Label.PERMIT,now,e.catalogue.graph_version,'benchmark_acl') for p in permissions]


def simple_abac():
    return Catalogue({'a':{'uid':'a','dept':'A'},'b':{'uid':'b','dept':'B'}},
        {'x':{'rid':'x','dept':'A'},'y':{'rid':'y','dept':'B'}},('read','write'))


def graph():
    schema={'Person':{'fields':{'team':('Team','one')}},
            'Team':{'fields':{'parent':('Team','optional')}},
            'Document':{'fields':{'team':('Team','one')}}}
    nodes={'a':{'__type__':'Person','id':'a','team':'t1'},
           'b':{'__type__':'Person','id':'b','team':'t2'},
           't1':{'__type__':'Team','id':'t1','parent':'t2'},
           't2':{'__type__':'Team','id':'t2','parent':'t1'},
           'x':{'__type__':'Document','id':'x','team':'t2'},
           'y':{'__type__':'Document','id':'y','team':'t1'}}
    return Catalogue({k:nodes[k] for k in ['a','b']},{k:nodes[k] for k in ['x','y']},
                     ('read',),nodes,schema,'ORAL2')


def test_abac_full_acl_multi_action_relational_without_root_id():
    c=simple_abac();e=Evaluator(c);m=DTRMMiner(c,complete_acl=True)
    target=[('a','x','read'),('b','y','read'),('a','x','write'),('b','y','write')]
    m.fit(acl(e,target))
    assert e.policy(m.rules)==e.permission_bits(target)
    assert len(m.rules)==1 and m.rules[0].actions==frozenset({'read','write'})
    assert any(a.side=='constraint' for a in m.rules[0].atoms)
    assert not any(a.side!='constraint' and a.path in {'uid','rid'} for r in m.rules for a in r.atoms)


def test_unknown_logs_and_observed_block_are_not_negative_labels():
    c=simple_abac();m=DTRMMiner(c)
    m.fit([Observation(('a','x','read'),Label.PERMIT,Label.PERMIT,provenance='confirmed_log'),
           Observation(('b','y','read'),Label.DENY)])
    assert m.rules==() and m.stats['status']=='insufficient_supervision'
    assert m.stats['negative_labels']==0
    with pytest.raises(ValueError,match='future'):
        m.update([Observation(('a','x','read'),Label.PERMIT,Label.PERMIT,5,'0','confirmed_log')],now=4)


def test_graph_multiple_steps_cycle_and_revocation_matches_full_recompute():
    c=graph();e=Evaluator(c)
    target=[('a','x','read'),('b','y','read')]
    m=DTRMMiner(c,complete_acl=True,path_limit=3,constraint_extra_distance=1)
    m.fit(acl(e,target))
    assert e.policy(m.rules)==e.permission_bits(target)
    assert any('parent' in a.path for a in generate_partition_features(e,'Person','Document',constraint_extra_distance=1))
    c2=deepcopy(c);c2.graph_version='1';c2.nodes['t1']['parent']='t1'
    e2=Evaluator(c2);changed=[('a','y','read'),('b','y','read')]
    m.store.confirmed.clear();m.update(acl(e2,changed,1),c2,1,changed_fields=['parent'])
    recompute=DTRMMiner(c2,complete_acl=True,path_limit=3,constraint_extra_distance=1)
    recompute.fit(acl(e2,changed,1),1)
    assert m.evaluator.policy(m.rules)==e2.policy(recompute.rules)==e2.permission_bits(changed)
    assert m.stats['permission_sha256']==recompute.stats['permission_sha256']
    # Another identical update should reuse all unchanged partition trees.
    m.update([],now=2)
    assert m.stats['partition_rebuilds']==0 and m.stats['partition_cache_hits']>0


def test_negative_missing_abac_value_eliminated_with_exact_positive_semantics():
    c=Catalogue({'a':{'uid':'a','flag':'yes'},'b':{'uid':'b'}},
                {'x':{'rid':'x'}},('read',))
    e=Evaluator(c);target=e.permission_bits([('b','x','read')])
    raw=Rule((Atom('subject','flag','not_in',('yes',)),),frozenset({'read'}))
    p=RuleProcessor(e,target,e.all_bits&~target)
    rules=p.eliminate_negatives([raw],[Atom('subject','flag','in',('yes',))])
    assert e.policy(rules)==target
    assert not any(a.op.startswith('not_') for r in rules for a in r.atoms)


def test_partial_single_class_keeps_previous_policy_after_expiration():
    c=simple_abac();e=Evaluator(c);m=DTRMMiner(c,complete_acl=True)
    target=[('a','x','read'),('b','y','read')];m.fit(acl(e,target));old=m.rules
    m.complete_acl=False;m.store.confirmed.clear();m.update(acl(e,[target[0]],1),now=1)
    assert m.rules==old and m.stats['status']=='insufficient_supervision'


def test_unknown_backend_and_legacy_cap_are_rejected():
    with pytest.raises(ValueError,match='unknown'):ResearchFlow(simple_abac(),backend='typo')
    with pytest.raises(ValueError,match='ablation'):ResearchFlow(simple_abac(),backend='dtrm',legacy_cap=True)


def test_typed_feature_dictionary_never_mixes_boolean_with_string_constant():
    c=Catalogue({'a':{'uid':'a','v':True},'b':{'uid':'b','v':'True'}},
                {'x':{'rid':'x','v':True}},('read',))
    features=generate_partition_features(Evaluator(c))
    vals=[a.value[0] for a in features if a.side=='subject' and a.path=='v']
    assert any(type(v) is bool for v in vals) and any(type(v) is str for v in vals)


def test_inherited_root_partition_does_not_grant_to_untrained_descendant():
    nodes={'p':{'__type__':'Person','id':'p'},'n':{'__type__':'Nurse','id':'n'},
           'd':{'__type__':'Document','id':'d'}}
    c=Catalogue({k:nodes[k] for k in ['p','n']},{'d':nodes['d']},('read',),nodes,
        {'Person':{'fields':{}},'Nurse':{'parent':'Person','fields':{}},'Document':{'fields':{}}},'ORAL2')
    e=Evaluator(c);m=DTRMMiner(c,complete_acl=True);target=[('p','d','read')]
    m.fit(acl(e,target))
    assert e.policy(m.rules)==e.permission_bits(target)


def test_many_reference_membership_is_a_real_graph_constraint():
    c=graph();c.schema['Person']['fields']['team']=('Team','many')
    c.nodes['a']['team']=frozenset({'t1'});c.nodes['b']['team']=frozenset({'t2'})
    e=Evaluator(c);m=DTRMMiner(c,complete_acl=True);target=[('a','y','read'),('b','x','read')]
    m.fit(acl(e,target))
    assert e.policy(m.rules)==e.permission_bits(target)
    assert any(a.side=='constraint' and a.op=='contains' for r in m.rules for a in r.atoms)


def test_flow_insufficient_supervision_retains_reviewed_rules():
    c=simple_abac();e=Evaluator(c);flow=ResearchFlow(c,backend='dtrm',complete_acl=True)
    flow.fit(acl(e,[('a','x','read')]))
    learned=flow.miner.rules
    flow.deployed=() # candidate was never approved
    flow.miner.complete_acl=False;flow.miner.store.confirmed.clear()
    flow.update([],now=1)
    assert flow.miner.rules==() and learned


def test_in_place_graph_version_change_rebuilds_new_constant_dictionary():
    c=simple_abac();e=Evaluator(c);target=[('a','x','read'),('b','y','read')]
    m=DTRMMiner(c,complete_acl=True);m.fit(acl(e,target))
    c.users['a']['dept']='new';c.resources['x']['dept']='new';c.graph_version='1'
    m.store.confirmed.clear();m.update(acl(Evaluator(c),target,1),c,1)
    assert any(a.value==('new',) for a in m.feature_partitions[('','')])
    assert m.evaluator.policy(m.rules)==Evaluator(c).permission_bits(target)


def test_large_bitsets_use_binary_cache_fingerprints():
    # More than 4300 decimal digits: repr(int) would fail under Python's default
    # guard even though a modest bitset and two constant trees fit in memory.
    c=Catalogue({f'u{i}':{'uid':f'u{i}'} for i in range(150)},
                {f'r{i}':{'rid':f'r{i}'} for i in range(150)},('read',))
    m=DTRMMiner(c,complete_acl=True);m.fit([])
    assert m.rules==() and len(m.stats['permission_sha256'])==64


def test_merge_consolidates_same_path_set_tests_without_losing_permits():
    c=Catalogue({'a':{'uid':'a','tags':frozenset({'A','B'})},
                 'b':{'uid':'b','tags':frozenset({'A','C'})},
                 'c':{'uid':'c','tags':frozenset({'B','C'})}},
                {'x':{'rid':'x'}},('read',))
    e=Evaluator(c)
    a=Rule((Atom('subject','tags','contains_all',('A',)),
            Atom('subject','tags','contains_all',('B',))),frozenset({'read'}))
    b=Rule((Atom('subject','tags','contains_all',('A',)),
            Atom('subject','tags','contains_all',('C',))),frozenset({'read'}))
    positive=e.policy([a,b]);p=RuleProcessor(e,positive,e.all_bits&~positive)
    result=p.optimize([a,b])
    assert e.policy(result)==positive
    assert result== (canonical_rule([Atom('subject','tags','contains_all',('A',))],{'read'},'ABAC'),)


def test_same_path_scalar_conditions_intersect_instead_of_overwriting():
    c=simple_abac();e=Evaluator(c)
    original=Rule((Atom('subject','dept','in',('A','B')),
                   Atom('subject','dept','in',('B','C'))),frozenset({'read'}))
    normalized=canonical_rule(original.atoms,original.actions,original.language)
    assert normalized.atoms==(Atom('subject','dept','in',('B',)),)
    assert e.rule(original)==e.rule(normalized)


def test_bitset_matrix_preserves_byte_order_and_sparse_row_selection():
    import numpy as np
    from src.research.dtrm import binary_matrix,binary_vector
    size=22500;columns=[(1<<0)|(1<<8)|(1<<22499),(1<<7)|(1<<9)]
    rows=np.array([22499,9,8,7,0])
    assert binary_matrix(columns,rows,size).tolist()==[[1,0],[0,1],[1,0],[0,1],[1,0]]
    assert int(binary_vector(columns[0],size).sum())==3


def test_constant_deny_partition_is_cached_and_can_become_permit():
    c=simple_abac();m=DTRMMiner(c,complete_acl=True);m.fit([])
    assert m.stats['constant_deny_partitions']==2
    assert m.stats['matrix_preparation_seconds']==0 and not m.feature_partitions
    m.update([],now=1)
    assert m.stats['partition_cache_hits']==2 and m.stats['partition_rebuilds']==0
    target=[('a','x','read')]
    m.update(acl(m.evaluator,target,2),now=2)
    assert m.evaluator.policy(m.rules)==m.evaluator.permission_bits(target)
    assert m.stats['constant_deny_partitions']==1


def test_first_optional_reference_value_rebuilds_previously_absent_features():
    c=graph();c.schema['Person']['fields']['team']=('Team','optional')
    c.nodes['a']['team']=None;c.nodes['b']['team']=None
    e=Evaluator(c);target=[('a','x','read'),('b','x','read')]
    m=DTRMMiner(c,complete_acl=True);m.fit(acl(e,target))
    assert not any(a.side=='subject' and a.path=='team.parent.id' for a in m.feature_partitions[('Person','Document')])
    changed=deepcopy(c);changed.graph_version='1';changed.nodes['a']['team']='t1'
    m.update(acl(Evaluator(changed),target,1),changed,1,changed_fields=['team'])
    assert any(a.side=='subject' and a.path=='team.parent.id' for a in m.feature_partitions[('Person','Document')])
    fresh=DTRMMiner(changed,complete_acl=True);fresh.fit(acl(Evaluator(changed),target,1),1)
    assert m.stats['permission_sha256']==fresh.stats['permission_sha256']


def test_new_flat_attribute_is_a_schema_change_for_incremental_cache():
    c=simple_abac();target=[('a','x','read')];m=DTRMMiner(c,complete_acl=True)
    m.fit(acl(m.evaluator,target));changed=deepcopy(c);changed.graph_version='1'
    changed.users['a']['flag']='yes'
    m.update(acl(Evaluator(changed),target,1),changed,1,changed_fields=['flag'])
    assert m.stats['full_rebuild_reason']=='domain_or_schema_changed'
    assert any(a.path=='flag' for a in m.feature_partitions[('','')])


def test_global_inheritance_simplification_removes_only_safe_clamps():
    from src.research.dtrm_rules import simplify_inherited_policy
    nodes={'p':{'__type__':'Person','id':'p'},'n':{'__type__':'Nurse','id':'n','badge':True},
           'd':{'__type__':'Document','id':'d'}}
    c=Catalogue({k:nodes[k] for k in ['p','n']},{'d':nodes['d']},('read',),nodes,
        {'Person':{'fields':{}},'Nurse':{'parent':'Person','fields':{'badge':('Boolean','one')}},
         'Document':{'fields':{}}},'ORAL2')
    e=Evaluator(c)
    parent=canonical_rule([Atom('subject','__type__','isa',('Person',)),
        Atom('resource','__type__','isa',('Document',)),Atom('subject','id','in',('p',))],{'read'},'ORAL2')
    all_allowed,stats=simplify_inherited_policy([parent],e,e.all_bits,0)
    assert e.policy(all_allowed)==e.all_bits and stats['removed_root_id_conditions']==1
    only_parent=e.permission_bits([('p','d','read')])
    retained,_=simplify_inherited_policy([parent],e,only_parent,e.all_bits&~only_parent)
    assert e.policy(retained)==only_parent and any(a.path=='id' for r in retained for a in r.atoms)
    child=canonical_rule([Atom('subject','__type__','isa',('Nurse',)),
        Atom('resource','__type__','isa',('Document',)),Atom('subject','badge','in',(True,))],{'read'},'ORAL2')
    child_result,_=simplify_inherited_policy([child],e,e.policy([child]),0)
    assert any(a.op=='isa' and a.value==('Nurse',) for r in child_result for a in r.atoms)
