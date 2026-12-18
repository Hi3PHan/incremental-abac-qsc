from copy import deepcopy
import pytest

from experiments.run_rebac_graph_pilot import labels
from src.research.dtrm_shared import (DTRMSharedMiner, SharedFeatureIndex,
    audit_schema_preservation, shared_atom, typed_templates)
from src.research.evaluate import Evaluator
from src.research.io import rule_from_json, rule_json
from src.research.model import Catalogue, Rule


def graph():
    schema = {'User': {'fields': {'teams': ('Team', 'many'), 'senior': ('Boolean', 'one')}},
              'Team': {'fields': {'controls': ('Record', 'many'), 'audits': ('Record', 'many')}},
              'Record': {'fields': {'active': ('Boolean', 'one')}},
              'Other': {'fields': {'controls': ('Unrelated', 'many')}},
              'Unrelated': {'fields': {}}}
    nodes = {
        'good': dict(id='good', __type__='User', teams=frozenset({'t3'}), senior=True),
        'bad': dict(id='bad', __type__='User', teams=frozenset({'t1', 't2'}), senior=True),
        't1': dict(id='t1', __type__='Team', controls=frozenset({'r'}), audits=frozenset()),
        't2': dict(id='t2', __type__='Team', controls=frozenset(), audits=frozenset({'r'})),
        't3': dict(id='t3', __type__='Team', controls=frozenset({'r'}), audits=frozenset({'r'})),
        'r': dict(id='r', __type__='Record', active=True)}
    return Catalogue({i: nodes[i] for i in ['good', 'bad']}, {'r': nodes['r']}, ('read', 'write'), nodes, schema, 'ORAL2')


@pytest.mark.parametrize('schema', [False, True])
def test_tree_discovers_shared_feature_and_generalizes_to_new_roots(schema):
    c = graph(); e = Evaluator(c)
    truth = e.permission_bits([('good', 'r', a) for a in e.actions])
    miner = DTRMSharedMiner(c, schema=schema, complete_acl=True)
    miner.fit(labels(e, truth, e.all_bits & ~truth))
    assert e.policy(miner.rules) == truth
    assert any(a.op == 'shared3' for r in miner.rules for a in r.atoms)
    assert all(r.language == 'ORAL2_SHARED3' for r in miner.rules)
    future = deepcopy(c)
    future.nodes['new'] = dict(id='new', __type__='User', senior=True, teams=frozenset({'newteam'}))
    future.nodes['newteam'] = dict(id='newteam', __type__='Team', controls=frozenset({'r'}), audits=frozenset({'r'}))
    future.users['new'] = future.nodes['new']
    fe = Evaluator(future)
    assert fe.policy(miner.rules) == fe.permission_bits([(s, 'r', a) for s in ['good', 'new'] for a in fe.actions])
    assert tuple(rule_from_json(rule_json(r)) for r in miner.rules) == miner.rules


def test_schema_preserves_reference_features_and_exact_metadata_factors():
    c = graph()
    result = audit_schema_preservation(c)
    assert result['reference_coverage_identical']
    assert result['metadata_boolean_factorization_exact']
    assert result['full_shared_candidates'] > result['reference_shared_candidates']
    patterns = typed_templates(c, 'User', 'Record')
    assert ('ref:teams', 'ref:audits', 'ref:controls') in patterns
    assert ('ref:teams', 'ref:controls', 'ref:controls') not in patterns
    assert all(all(l.lstrip('-').startswith('ref:') for l in labels) for labels in patterns)


@pytest.mark.parametrize('schema', [False, True])
def test_shared_index_last_witness_deletion_and_addition_equal_recompute(schema):
    c = graph(); index = SharedFeatureIndex(c, schema=schema)
    for value in [frozenset(), frozenset({'r'})]:
        changed = deepcopy(c)
        changed.nodes['t3']['audits'] = value
        changed.graph_version = repr(value)
        index.update(changed)
        full = SharedFeatureIndex(changed, schema=schema)
        assert index.coverage == full.coverage
        c = changed


def test_evaluator_invalidates_positive_and_negative_shared_cache():
    c = graph(); e = Evaluator(c)
    atom = shared_atom(('ref:teams', 'ref:audits', 'ref:controls'))
    from src.research.model import Atom
    negative = Atom(atom.side, atom.path, 'not_shared3', atom.value)
    assert e.atom_pairs(atom).bit_count() == 1
    assert e.atom_pairs(negative).bit_count() == 1
    changed = deepcopy(c); changed.nodes['t3']['audits'] = frozenset()
    e.invalidate(changed, ['audits'])
    assert e.atom_pairs(atom) == 0
    assert e.atom_pairs(negative) == e.pair_all
    rule = Rule((atom,), frozenset({'read'}), 'ORAL2_SHARED3')
    assert rule.wsc == 4


def test_inheritance_and_inverse_templates_preserve_actual_columns():
    c = graph()
    c.schema['SpecialUser'] = {'parent': 'User', 'fields': {}}
    c.nodes['good']['__type__'] = 'SpecialUser'
    # A reference defined on Record supplies an inverse outgoing witness edge.
    c.schema['Record']['fields']['auditingTeam'] = ('Team', 'one')
    c.nodes['r']['auditingTeam'] = 't3'
    result = audit_schema_preservation(c)
    assert result['status'] == 'passed'
    assert ('ref:teams', '-ref:auditingTeam', 'ref:controls') in typed_templates(c, 'SpecialUser', 'Record')


def test_schema_radius_avoids_scope_rebuild_on_reference_edit():
    c = graph()
    c.nodes['isolated'] = dict(id='isolated', __type__='User', senior=False, teams=frozenset())
    c.users['isolated'] = c.nodes['isolated']
    unpruned = SharedFeatureIndex(c, schema=False)
    pruned = SharedFeatureIndex(c, schema=True)
    changed = deepcopy(c); changed.nodes['t3']['audits'] = frozenset()
    unpruned.update(changed); pruned.update(changed)
    assert unpruned.sources_rebuilt == 3
    assert pruned.sources_rebuilt == 1
    assert pruned.coverage == SharedFeatureIndex(changed, schema=True).coverage


def test_combined_budget_is_explicit():
    with pytest.raises(RuntimeError, match='budget'):
        DTRMSharedMiner(graph(), complete_acl=True, max_features=1).fit([])


def test_resource_type_change_regenerates_inverse_schema_templates():
    c = graph()
    c.schema['SpecialRecord'] = {'parent': 'Record', 'fields': {'ownerTeam': ('Team', 'one')}}
    index = SharedFeatureIndex(c, schema=True)
    changed = deepcopy(c)
    changed.nodes['r']['__type__'] = 'SpecialRecord'
    changed.nodes['r']['ownerTeam'] = 't3'
    index.update(changed)
    assert index.coverage == SharedFeatureIndex(changed, schema=True).coverage
    assert ('ref:teams', '-ref:ownerTeam', 'ref:controls') in index.coverage
