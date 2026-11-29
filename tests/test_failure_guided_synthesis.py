import itertools
import pytest
from src.research.failure_guided_synthesis import TypedFailureSynthesizer
from src.research.typed_rule_synthesis import TypedRuleSynthesizer
from src.research.model import Catalogue,Label,Atom
from src.research.log_adapter import LogEvent
from src.research.relational_log import RowEvaluator
from src.research.evaluate import Evaluator
from src.research.baselines import author_permissions
from src.research.reporting import oral_catalogue_text,oral_rules_text
from tests.test_typed_rule_synthesis import alias_graph
from tests.test_relational_log_ab import event,multihop_graph,training_events


def test_four_boolean_guards_require_failure_guided_completion_and_match_native(tmp_path):
    schema={k:{'fields':{'private':('Boolean','one'),'registered':('Boolean','one')}} for k in ['User','Document']}
    nodes={}
    for kind,prefix in [('User','u'),('Document','d')]:
        for i,(p,r) in enumerate(itertools.product([False,True],repeat=2)):
            nodes[prefix+str(i)]=dict(id=prefix+str(i),__type__=kind,private=p,registered=r)
    g=Catalogue({i:n for i,n in nodes.items() if n['__type__']=='User'},{i:n for i,n in nodes.items() if n['__type__']=='Document'},('read',),nodes,schema,'ORAL2')
    rows=[event(s,r,s=='u3' and r=='d3') for s in g.users for r in g.resources]
    shallow=TypedRuleSynthesizer();shallow.fit(g,rows);assert shallow.report['training']['fn']==1
    m=TypedFailureSynthesizer();m.fit(g,rows)
    assert m.report['training']['fp']==m.report['training']['fn']==0
    assert len([a for a in m.rules[0].atoms if a.op!='isa'])==4
    assert m.report['partitions'][0]['enumeration']['targeted_expansions']>0
    source=tmp_path/'four_guards.oral';source.write_text(oral_catalogue_text(g)+oral_rules_text(m.rules))
    native,_=author_permissions(source,'ORAL2',tmp_path/'native',timeout=30)
    e=Evaluator(g);assert e.policy(m.rules)==e.permission_bits(native)


def test_structural_aliases_and_multihop_remain_supported():
    g=alias_graph();m=TypedFailureSynthesizer();m.fit(g,[event('u1','d1'),event('u1','d2',False),event('u2','d2'),event('u2','d1',False)])
    predicates={a for h in m.hypotheses for r in h for a in r.atoms}
    assert Atom('constraint','tenant.id','eq',other_path='owner.id') in predicates
    assert Atom('constraint','managed.id','contains',other_path='owner.id') in predicates
    g=multihop_graph();m.fit(g,training_events());assert RowEvaluator(g).policy(('u1peer','d1','read'),m.rules)
    assert m.report['training']['fp']==m.report['training']['fn']==0


def test_collision_cannot_be_fixed_by_more_literals_and_unknown_is_excluded():
    g=multihop_graph();m=TypedFailureSynthesizer();m.fit(g,[event('u1','d1'),event('u1peer','d1',False)])
    assert m.report['status']=='incomplete' and m.report['training']['fn']==1
    assert m.report['partitions'][0]['enumeration']['grammar_collision_positive_rows']==1
    unknown=LogEvent(('u1','d3','read'),0,'0','0',Label.DENY,Label.UNKNOWN,'unconfirmed')
    m.fit(g,training_events()+[unknown]);assert m.report['training_requests']==6
    with pytest.raises(TypeError):m.fit(g,training_events(),truth=1)


def test_search_budget_and_all_hypothesis_negative_consistency():
    g=multihop_graph();m=TypedFailureSynthesizer(max_expansions=1);m.fit(g,training_events())
    assert m.report['search_truncated_partitions']>=1
    m=TypedFailureSynthesizer();rows=training_events();m.fit(g,rows);e=RowEvaluator(g)
    assert all(not e.policy(o.permission,h) for h in m.hypotheses for o in rows if o.confirmed_label==Label.DENY)
