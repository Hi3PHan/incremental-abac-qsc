from tests.test_relational_log_ab import multihop_graph
from src.research.dtrm_rules import canonical_rule
from src.research.evaluate import Evaluator,positions
from src.research.model import Atom
from src.research.relational_log import type_guards
from src.research.relational_populations import namespace_catalogue,namespace_rules,merge_catalogues


def test_typed_namespace_preserves_primitives_relations_and_authorization():
    graph=multihop_graph();graph.schema['User']['fields']['name']=('String','one')
    graph.users['u1']['name']='p1' # primitive equals an object ID, but must remain unchanged
    graph.users['u1']['teams']=frozenset()
    rule=canonical_rule([*type_guards(graph,'User','Document'),
        Atom('constraint','teams.projects.id','not_contains',other_path='project.id')],{'read'},'ORAL2')
    target,mapping=namespace_catalogue(graph,'population_a');rules=namespace_rules([rule],graph,mapping)
    assert target.users[mapping['u1']]['name']=='p1'
    assert target.users[mapping['u1']]['teams']==frozenset()
    source_e=Evaluator(graph);target_e=Evaluator(target)
    permissions=[(mapping[s],mapping[r],a) for i in positions(source_e.policy([rule])) for s,r,a in [source_e.permission(i)]]
    assert target_e.permission_bits(permissions)==target_e.policy(rules)
    other,_=namespace_catalogue(graph,'population_b');merged=merge_catalogues([target,other])
    assert len(merged.users)==2*len(graph.users)
    assert not set(target.nodes)&set(other.nodes)
