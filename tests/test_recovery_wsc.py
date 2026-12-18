import itertools
import json
import numpy as np
import pytest
from src.research.model import Atom
from src.research.dtrm_rules import canonical_rule
from src.research.relational_log import type_guards,RowEvaluator
from src.research.recovery_wsc import optimal_cover,greedy_cover,union,complexity,witness_candidates,exhaustive_candidates
from src.research.semantic_codes import enrich_catalogue,categorical_mapping,constructor_vocabulary,RecoveryCache
from src.research.relational_populations import namespace_catalogue
from src.research.reporting import oral_catalogue_text,oral_rules_text
from src.research.baselines import author_permissions
from src.research.evaluate import Evaluator
from tests.test_relational_log_ab import multihop_graph,event


@pytest.mark.parametrize('budget',[3,6,10,None])
def test_global_cover_matches_bruteforce_with_shared_action_bodies(budget):
    guards=(Atom('subject','__type__','isa',('User',)),Atom('resource','__type__','isa',('Document',)))
    a=Atom('subject','active','in',(True,));b=Atom('resource','project.id','in',('p1',))
    candidates=[(canonical_rule([*guards,a],{'read'},'ORAL2'),0b011),
                (canonical_rule([*guards,a],{'write'},'ORAL2'),0b100),
                (canonical_rule([*guards,b],{'read'},'ORAL2'),0b010)]
    best=(0,0)
    from src.research.negative_pattern_mining import merge_rules
    for choices in itertools.product([0,1],repeat=3):
        selected=[c for c,x in zip(candidates,choices) if x];rules=merge_rules([r for r,_ in selected]);wsc=complexity(rules)['wsc']
        if budget is None or wsc<=budget:best=max(best,(union(selected).bit_count(),-wsc))
    rules,receipt=optimal_cover(candidates,budget,seconds=10)
    assert receipt['optimal'] and (receipt['covered_positive'],-complexity(rules)['wsc'])==best
    json.dumps(receipt)


def test_semantic_mapping_refuses_policy_and_enrichment_matches_native(tmp_path):
    g=multihop_graph();g.schema['Position']={'parent':'','fields':{}}
    g.schema['User']['fields']['position']=('Position','optional')
    for node in g.users.values(): node['position']=None
    g.nodes['Director']={'id':'Director','__type__':'Position'}
    g.nodes['Officer']={'id':'Officer','__type__':'Position'}
    g.nodes['u1']['position']='Director';g.nodes['u2']['position']='Officer'
    renamed,mapping=namespace_catalogue(g,'p')
    metadata={mapping['Director']:{'type':'Position','name':'Director','code':'sc_Position_Director'},
              mapping['Officer']:{'type':'Position','name':'Officer','code':'sc_Position_Officer'}}
    enriched=enrich_catalogue(renamed,metadata);cache=RecoveryCache(enriched)
    atoms,e,x=cache.part(('User','Document'))
    a=Atom('subject','position.semanticCode.id','in',('sc_Position_Director',))
    assert a in atoms
    rule=canonical_rule([*type_guards(enriched,'User','Document'),a],{'read'},'ORAL2')
    path=tmp_path/'semantic.oral';path.write_text(oral_catalogue_text(enriched)+oral_rules_text([rule]))
    permissions,_=author_permissions(path,'ORAL2',tmp_path/'native',timeout=30)
    evaluator=Evaluator(enriched);assert evaluator.policy([rule])==evaluator.permission_bits(permissions)
    assert complexity([rule])['identity_instance_conditions']==0
    with pytest.raises(ValueError):categorical_mapping('rule(User;;;;;)', 'p','e-doc',[])
    # Both arbitrary namespace changes and insertion-order changes preserve codes.
    second,rename=namespace_catalogue(renamed,'new')
    second=enrich_catalogue(second,{rename[i]:m for i,m in metadata.items()})
    second.nodes=dict(reversed(list(second.nodes.items())))
    assert {a.key for a in RecoveryCache(second).part(('User','Document'))[0]}=={a.key for a in atoms}
    for s in enriched.users:
        for r in enriched.resources:
            assert RowEvaluator(enriched).policy((s,r,'read'),[rule])==RowEvaluator(second).policy((rename[s],rename[r],'read'),[rule])


def test_witness_completion_matches_small_exhaustive_grammar():
    atoms=(Atom('subject','a','in',(True,)),Atom('resource','b','in',(True,)))
    x=np.array([[0,0],[0,1],[1,0],[1,1]],dtype=np.uint8);y=np.array([0,0,0,1],dtype=np.uint8)
    guards=(Atom('subject','__type__','isa',('User',)),Atom('resource','__type__','isa',('Document',)))
    short,_=witness_candidates(atoms,x,y,guards,'read',x,max_body=1)
    complete,receipt=witness_candidates(atoms,x,y,guards,'read',x,max_body=2)
    exact=exhaustive_candidates(atoms,x,y,guards,'read',2)
    assert not short and union(complete)==union(exact)==8
    assert receipt['depth_failures']==0 and not receipt['truncated']


def test_greedy_unbounded_covers_candidate_union_and_budget_is_merged_wsc():
    r=canonical_rule([Atom('subject','__type__','isa',('User',)),Atom('resource','__type__','isa',('Document',))],{'read'},'ORAL2')
    rules,report=greedy_cover([(r,1)],0);assert not rules
    rules,report=greedy_cover([(r,1)],None);assert report['covered_positive']==1 and complexity(rules)['wsc']==1


def test_constructor_metadata_ignores_policy_constants_and_numbered_ids():
    source='class EDocumentCaseStudyGenerator { String[] positionList = {"Director", "Secretary"}; x.id = "office" + i; } class GrantProposalCaseStudyGenerator {}'
    vocabulary=constructor_vocabulary(source,'e-doc')
    objects='object(Position; id=Director)\nobject(Position; id=Secretary)\nobject(Office; id=office0)\nobject(Employee; id=DirectorPerson)'
    mapping=categorical_mapping(objects,'p','e-doc',vocabulary)
    assert {x['name'] for x in mapping.values()}=={'Director','Secretary'}


def test_timeout_fallback_is_feasible_not_certified(monkeypatch):
    from types import SimpleNamespace
    import src.research.recovery_wsc as module
    monkeypatch.setattr(module,'milp',lambda *a,**k:SimpleNamespace(status=1,message='time limit',x=None,mip_gap=None))
    r=canonical_rule([Atom('subject','__type__','isa',('User',)),Atom('resource','__type__','isa',('Document',))],{'read'},'ORAL2')
    rules,receipt=optimal_cover([(r,3)],1)
    assert rules and receipt['covered_positive']==2 and receipt['status']=='feasible'
    assert not receipt['coverage_optimal'] and not receipt['optimal']


def test_metadata_encoding_does_not_consume_business_relation_hop():
    g=multihop_graph();g.schema['Position']={'parent':'','fields':{}}
    g.schema['Project']['fields']['position']=('Position','one')
    g.nodes['Director']={'id':'Director','__type__':'Position'}
    for node in g.nodes.values():
        if node['__type__']=='Project':node['position']='Director'
    enriched=enrich_catalogue(g,{'Director':{'type':'Position','name':'Director','code':'sc_Position_Director'}})
    atoms=RecoveryCache(enriched).part(('User','Document'))[0]
    assert Atom('subject','teams.projects.position.semanticCode.id','contains_all',('sc_Position_Director',)) in atoms


def test_cached_greedy_preserves_original_choices_with_action_sharing():
    from src.research.negative_pattern_mining import merge_rules
    import random
    rng=random.Random(1010)
    guards=(Atom('subject','__type__','isa',('User',)),Atom('resource','__type__','isa',('Document',)))
    for _ in range(30):
        candidates=[(canonical_rule([*guards,Atom('subject',f'f{j%3}','in',(True,))],{rng.choice(['read','write'])},'ORAL2'),rng.randrange(1,256)) for j in range(12)]
        for budget in [4,8,None]:
            chosen=[];covered=0
            while True:
                best=None;old_cost=sum(r.wsc for r in merge_rules(chosen))
                for rule,support in candidates:
                    gain=(support&~covered).bit_count();cost=sum(r.wsc for r in merge_rules([*chosen,rule]))
                    if not gain or (budget is not None and cost>budget):continue
                    rank=((cost-old_cost)/gain,cost,rule.key)
                    if best is None or rank<best[0]:best=(rank,rule,support)
                if best is None:break
                chosen.append(best[1]);covered|=best[2]
            assert greedy_cover(candidates,budget)[0]==merge_rules(chosen)


def test_second_phase_timeout_keeps_compact_feasible_cover(monkeypatch):
    from types import SimpleNamespace
    import src.research.recovery_wsc as module
    guards=(Atom('subject','__type__','isa',('User',)),Atom('resource','__type__','isa',('Document',)))
    cheap=canonical_rule(guards,{'read'},'ORAL2')
    costly=canonical_rule([*guards,Atom('subject','active','in',(True,))],{'read'},'ORAL2')
    results=iter([SimpleNamespace(status=0,message='optimal coverage',x=np.ones(5),mip_gap=0),
                  SimpleNamespace(status=1,message='time limit',x=None,mip_gap=None)])
    monkeypatch.setattr(module,'milp',lambda *a,**k:next(results))
    rules,receipt=optimal_cover([(cheap,3),(costly,3)],None)
    assert rules==(cheap,) and receipt['covered_positive']==2
    assert receipt['coverage_optimal'] and not receipt['wsc_optimal'] and not receipt['optimal']


def test_oral_wsc_counts_values_both_relation_paths_negation_and_actions():
    guards=(Atom('subject','__type__','isa',('User',)),Atom('resource','__type__','isa',('Document',)))
    rule=canonical_rule([*guards,
        Atom('subject','position.semanticCode.id','in',('director','secretary')),
        Atom('constraint','teams.projects.id','not_contains',other_path='project.id')],
        {'read','write'},'ORAL2')
    # Two actions; unary path 3 + two values; relation paths 3+2 + negation 1.
    assert rule.wsc==2+(3+2)+(3+2+1)==13
    assert complexity([rule])['max_path_length']==3
