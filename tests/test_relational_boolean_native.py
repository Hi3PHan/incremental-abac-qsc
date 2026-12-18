from tests.test_relational_log_ab import multihop_graph
from src.research.baselines import author_permissions
from src.research.dtrm_rules import canonical_rule
from src.research.evaluate import Evaluator
from src.research.model import Atom
from src.research.relational_log import type_guards
from src.research.reporting import oral_catalogue_text,oral_rules_text


def test_boolean_set_conjunction_retains_singletons_wsc_and_native_semantics(tmp_path):
    graph=multihop_graph()
    graph.schema['Project']['fields']['enabled']=('Boolean','one')
    for i in range(1,4):graph.nodes[f'p{i}']['enabled']=i!=2
    # At least one reachable true and false: only u1/u1peer meet both tests.
    graph.nodes['t1']['projects']=frozenset({'p1','p2'})
    # The released Java parser represents a known-empty reference as null.
    graph.nodes['t3']['projects']=None
    rule=canonical_rule([*type_guards(graph,'User','Document'),
        Atom('subject','teams.projects.enabled','contains_all',(True,)),
        Atom('subject','teams.projects.enabled','contains_all',(False,))],{'read'},'ORAL2')
    booleans=[a for a in rule.atoms if a.op=='contains_all']
    assert len(booleans)==2 and all(len(a.value)==1 for a in booleans)
    assert rule.wsc==1+2*(3+1)
    source=tmp_path/'boolean_conjunction.oral';source.write_text(oral_catalogue_text(graph)+oral_rules_text([rule]))
    native,_=author_permissions(source,'ORAL2',tmp_path/'java',timeout=30)
    evaluator=Evaluator(graph)
    assert evaluator.policy([rule])==evaluator.permission_bits(native)
    assert evaluator.policy([rule]).bit_count()==6
