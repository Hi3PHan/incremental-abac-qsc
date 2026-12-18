import json
import pytest

from src.research.negative_pattern_mining import (NegativePatternMiner, GraphPatternCache,
    SignedPolicy, graph_paths, select_challenges)
from src.research.model import Catalogue, Atom, Label
from src.research.log_adapter import LogEvent
from src.research.evaluate import Evaluator, positions
from src.research.relational_log import RowEvaluator, RelationalLogLearner
from src.research.dtrm_rules import canonical_rule
from src.research.baselines import author_permissions
from src.research.reporting import oral_catalogue_text, oral_rules_text
from tests.test_relational_log_ab import multihop_graph, event, training_events
from src.research.relational_populations import namespace_catalogue
from experiments.evaluate_relational_population_transfer import rebind_guards


def exception_graph():
    schema = {'User': {'fields': {'group': ('Group','one'), 'blocked': ('Document','many')}},
              'Document': {'fields': {'group': ('Group','one')}}, 'Group': {'fields': {}}}
    nodes = {i: dict(id=i, __type__='Group') for i in ['g1','g2']}
    for i in range(1,5): nodes[f'd{i}'] = dict(id=f'd{i}', __type__='Document', group='g1' if i<3 else 'g2')
    nodes['u1'] = dict(id='u1', __type__='User', group='g1', blocked=frozenset({'d2'}))
    nodes['u2'] = dict(id='u2', __type__='User', group='g2', blocked=frozenset({'d4'}))
    return Catalogue({i:n for i,n in nodes.items() if n['__type__']=='User'},
        {i:n for i,n in nodes.items() if n['__type__']=='Document'}, ('read',), nodes, schema, 'ORAL2')


def test_exception_mining_recovers_cases_outside_one_literal_permit_grammar():
    g = exception_graph(); rows = [event(s,r,r in {'d1' if s=='u1' else 'd3'}) for s in g.users for r in g.resources]
    plain = NegativePatternMiner(allow_deny=False, max_body=1); plain.fit(g, rows)
    signed = NegativePatternMiner(max_body=1); signed.fit(g, rows)
    assert plain.report['training']['fn'] == 2
    assert signed.report['training']['fn'] == signed.report['training']['fp'] == 0
    assert len(signed.policy.permit) == len(signed.policy.deny) == 1
    assert signed.policy.decision(RowEvaluator(g), ('u1','d1','read'))
    assert not signed.policy.decision(RowEvaluator(g), ('u1','d2','read'))


def test_native_components_subtraction_and_json_roundtrip(tmp_path):
    g = exception_graph(); guards = [Atom('subject','__type__','isa',('User',)), Atom('resource','__type__','isa',('Document',))]
    p = canonical_rule([*guards, Atom('constraint','group.id','eq',other_path='group.id')], {'read'}, 'ORAL2')
    d = canonical_rule([*guards, Atom('constraint','blocked.id','contains',other_path='id')], {'read'}, 'ORAL2')
    policy = SignedPolicy((p,), (d,)); e = Evaluator(g); bits = []
    for name, rules in [('permit',policy.permit), ('deny',policy.deny)]:
        path = tmp_path/(name+'.oral'); path.write_text(oral_catalogue_text(g)+oral_rules_text(rules))
        permissions, _ = author_permissions(path,'ORAL2',tmp_path/name,timeout=30)
        bits.append(e.permission_bits(permissions))
    assert bits[0] & ~bits[1] & e.all_bits == policy.bits(e)
    row = RowEvaluator(g)
    assert all(policy.decision(row,e.permission(i)) == bool(policy.bits(e)&(1<<i)) for i in range(e.n))
    assert SignedPolicy.from_document(json.loads(json.dumps(policy.document()))) == policy
    invalid = policy.document(); invalid['combining']='permit_overrides'
    with pytest.raises(ValueError): SignedPolicy.from_document(invalid)


def test_multihop_unknown_and_same_information_controls(tmp_path):
    g = multihop_graph(); cache = GraphPatternCache(g)
    unknown = LogEvent(('u1','d3','read'),0,'0','0',Label.DENY,Label.UNKNOWN,'unconfirmed')
    m = NegativePatternMiner(cache=cache); m.fit(g,training_events()+[unknown]); m.export(tmp_path)
    assert m.report['training_requests']==6 and m.report['unlogged_labels_created']==0
    assert m.policy.decision(RowEvaluator(g),('u1peer','d1','read'))
    assert any(a.path=='teams.projects.id' for r in m.policy.permit for a in r.atoms)
    assert all(a.side=='constraint' or a.op=='isa' or a.path.split('.')[-1]!='id' for r in (*m.policy.permit,*m.policy.deny) for a in r.atoms)
    a=RelationalLogLearner(method='A',feature_cache=cache); b=RelationalLogLearner(method='B',feature_cache=cache)
    a.fit(g,training_events()); b.fit(g,training_events())
    assert [p.raw_features for p in a.partitions]==[p.raw_features for p in b.partitions]
    assert all((p.raw_matrix==q.raw_matrix).all() for p,q in zip(a.partitions,b.partitions))


def test_collision_is_explicit_and_no_truth_argument():
    g=multihop_graph(); m=NegativePatternMiner(); m.fit(g,[event('u1','d1'),event('u1peer','d1',False)])
    assert m.report['training']['fn']==m.report['collision_positive_rows']==1
    with pytest.raises(TypeError): m.fit(g,training_events(),truth=1)


def test_repeated_loop_paths_and_alternatives_are_enumerated():
    g=multihop_graph();g.schema['Team']['fields']['parent']=('Team','optional')
    paths=graph_paths(g,'User',3)
    assert 'teams.parent.projects.id' in paths
    assert 'teams.parent.parent.id' in paths


def test_query_unique_used_exclusion_budget_and_no_label_input():
    g=multihop_graph();m=NegativePatternMiner();m.fit(g,training_events())
    e=Evaluator(g);pool=[e.permission(i) for i in range(e.n)];used={pool[0]}
    selected,report=select_challenges(g,m.policy,pool,used,[],seed=11,size=10)
    assert len(selected)==len(set(selected))==10 and not set(selected)&used
    assert sum(report[k] for k in ['random','grant_challenge','underobserved','fallback'])==10
    assert selected==select_challenges(g,m.policy,pool,used,[],seed=11,size=10)[0]


def test_expansion_limit_and_empty_policy_precision():
    g=multihop_graph();m=NegativePatternMiner(max_expansions=1);m.fit(g,training_events())
    assert m.report['search_truncated_partitions']>0
    m=NegativePatternMiner();m.fit(g,[event('u1','d1',False)])
    assert m.report['training']['precision'] is None and not m.policy.permit


def test_signed_transfer_rebinds_both_effects_using_public_target_only():
    source=exception_graph();m=NegativePatternMiner(max_body=1)
    m.fit(source,[event(s,r,r in {'d1' if s=='u1' else 'd3'}) for s in source.users for r in source.resources])
    target,mapping=namespace_catalogue(source,'fresh')
    policy=SignedPolicy(rebind_guards(m.policy.permit,source,target),rebind_guards(m.policy.deny,source,target))
    row=RowEvaluator(target)
    assert policy.decision(row,(mapping['u1'],mapping['d1'],'read'))
    assert not policy.decision(row,(mapping['u1'],mapping['d2'],'read'))
