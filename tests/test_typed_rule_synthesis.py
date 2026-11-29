"""Meaningful motif, ambiguity, failure, and supervision tests for TRS."""
import pytest
from src.research.typed_rule_synthesis import TypedRuleSynthesizer, select_disagreement
from src.research.model import Catalogue, Atom, Label
from src.research.relational_log import RowEvaluator
from src.research.log_adapter import LogEvent
from src.research.evaluate import Evaluator
from src.research.baselines import author_permissions
from src.research.reporting import oral_catalogue_text, oral_rules_text
from tests.test_relational_log_ab import multihop_graph, training_events, event


def alias_graph():
    schema={'Tenant':{'fields':{}}, 'User':{'fields':{'tenant':('Tenant','one'), 'managed':('Tenant','many'), 'active':('Boolean','one')}},
            'Document':{'fields':{'owner':('Tenant','one')}}}
    nodes={t:dict(id=t,__type__='Tenant') for t in ['t1','t2','t3']}
    for u,t,managed in [('u1','t1',{'t1'}),('u2','t2',{'t2'}),('u3','t3',{'t1'})]:
        nodes[u]=dict(id=u,__type__='User',tenant=t,managed=frozenset(managed),active=u!='u3')
    for j in range(1,4):nodes[f'd{j}']=dict(id=f'd{j}',__type__='Document',owner=f't{j}')
    return Catalogue({k:v for k,v in nodes.items() if v['__type__']=='User'},
        {k:v for k,v in nodes.items() if v['__type__']=='Document'},('read',),nodes,schema,'ORAL2')


def test_tenant_and_membership_aliases_retained_and_query_distinguishes():
    graph=alias_graph();m=TypedRuleSynthesizer();m.fit(graph,[event('u1','d1'),event('u1','d2',False),event('u2','d2'),event('u2','d1',False)])
    atoms={a for h in m.hypotheses for r in h for a in r.atoms}
    assert Atom('constraint','tenant.id','eq',other_path='owner.id') in atoms
    assert Atom('constraint','managed.id','contains',other_path='owner.id') in atoms
    e=RowEvaluator(graph)
    assert len({e.policy(('u3','d1','read'),h) for h in m.hypotheses})==2
    requests,report=select_disagreement(graph,m.hypotheses,[('u3',f'd{i}','read') for i in range(1,4)],set(),seed=7,size=2)
    assert report['disagreement_selected']>=1
    assert ('u3','d1','read') in requests or ('u3','d3','read') in requests
    # A real oracle label removes a disagreeing structural hypothesis.
    old={tuple(r.key for r in h) for h in m.hypotheses if e.policy(('u3','d1','read'),h)}
    m.fit(graph,[event('u1','d1'),event('u1','d2',False),event('u2','d2'),event('u2','d1',False),event('u3','d1',False)])
    assert old.isdisjoint({tuple(r.key for r in h) for h in m.hypotheses})


def test_two_hop_delegation_and_boolean_negation_transfer(tmp_path):
    graph=multihop_graph();graph.nodes['u1peer']['active']=False
    rows=[event('u1peer','d1'),event('u1peer','d2',False),event('u1','d1',False),event('u2','d2',False),event('u3','d3',False)]
    m=TypedRuleSynthesizer();m.fit(graph,rows)
    assert m.report['training']['fp']==m.report['training']['fn']==0
    assert any(a.side=='constraint' and a.path=='teams.projects.id' for r in m.rules for a in r.atoms)
    assert any(a.path=='active' for r in m.rules for a in r.atoms)
    assert all(a.side=='constraint' or a.path.split('.')[-1]!='id' for r in m.rules for a in r.atoms)
    # Changed graph, not merely renamed IDs: add another disabled delegated user.
    graph.nodes['u2peer']['active']=False
    assert RowEvaluator(graph).policy(('u2peer','d2','read'),m.rules)
    source=tmp_path/'learned.oral';source.write_text(oral_catalogue_text(graph)+oral_rules_text(m.rules))
    permissions,_=author_permissions(source,'ORAL2',tmp_path/'native',timeout=30)
    e=Evaluator(graph);assert e.policy(m.rules)==e.permission_bits(permissions)


def test_no_distinguishable_pool_is_reported_and_random_exploration_continues():
    g=alias_graph();m=TypedRuleSynthesizer();m.fit(g,[event('u1','d1'),event('u1','d2',False),event('u2','d2'),event('u2','d1',False)])
    pool=[('u1','d1','read'),('u1','d2','read'),('u2','d2','read'),('u2','d1','read')]
    requests,report=select_disagreement(g,m.hypotheses,pool,set(),seed=5,size=2)
    assert report['unresolved_in_screen'] and report['disagreement_selected']==0
    assert len(requests)==len(set(requests))==2


def test_unknown_is_never_a_negative_and_impossible_labels_are_explicit():
    g=multihop_graph();unknown=LogEvent(('u1','d3','read'),0,'0','0',Label.DENY,Label.UNKNOWN,'unconfirmed')
    m=TypedRuleSynthesizer();m.fit(g,training_events()+[unknown]);assert m.report['training_requests']==6
    # Symmetric users with no usable distinguishing primitive/relation.
    m.fit(g,[event('u1','d1'),event('u1peer','d1',False)])
    assert m.report['status']=='incomplete' and m.report['training']['fn']==1
    assert m.report['training']['fp']==0
    with pytest.raises(TypeError):m.fit(g,training_events(),truth=123)


def test_search_cap_is_visible_and_empty_negative_semantics_match():
    g=multihop_graph();m=TypedRuleSynthesizer(max_expansions=1);m.fit(g,training_events())
    assert m.report['search_truncated_partitions']==1
    g.nodes['u3']['teams']=frozenset()
    atom=Atom('constraint','teams.projects.id','not_contains',other_path='project.id')
    row=RowEvaluator(g);e=Evaluator(g)
    for i in range(e.n):
        p=e.permission(i);pair=e.ui[p[0]]*len(e.resources)+e.ri[p[1]]
        assert row.atom(p,atom)==bool(e.atom_pairs(atom)&(1<<pair))


def test_idfree_controls_receive_same_raw_dictionary():
    from src.research.typed_rule_synthesis import TypedFeatureCache, TypedABCache
    from src.research.relational_log import RelationalLogLearner
    g=alias_graph();rows=[event('u1','d1'),event('u1','d2',False)]
    cache=TypedFeatureCache(g);trs=TypedRuleSynthesizer(cache=cache);trs.fit(g,rows)
    control=RelationalLogLearner(method='A',feature_cache=TypedABCache(cache));control.fit(g,rows)
    assert tuple(control.partitions[0].raw_features)==cache.features[('User','Document')]
    assert not any(a.side!='constraint' and a.path.split('.')[-1]=='id' for a in control.partitions[0].raw_features)
