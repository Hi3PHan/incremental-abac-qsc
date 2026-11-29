from copy import deepcopy
from types import SimpleNamespace

from experiments.run_rebac_graph_pilot import graph_roundtrip, hide_entities, labels, predict, summarize
from src.research.evaluate import Evaluator
from src.research.graph import PatternIndex
from src.research.graph_path_pilot import (GraphPathMiner, GraphRule, SharedPatternIndex,
                                         endpoints, shared_endpoints)
from src.research.model import Catalogue, Label, Observation
from src.incremental.path_scenarios import generate_graph


def catalogue():
    schema = {
        'User': {'fields': {'teams': ('Team', 'many')}},
        'Team': {'fields': {'controls': ('Record', 'many'), 'audits': ('Record', 'many')}},
        'Record': {'fields': {}}}
    nodes = {
        's': {'id': 's', '__type__': 'User', 'teams': frozenset({'t1', 't2'})},
        't1': {'id': 't1', '__type__': 'Team', 'controls': frozenset({'r'}), 'audits': frozenset()},
        't2': {'id': 't2', '__type__': 'Team', 'controls': frozenset(), 'audits': frozenset({'r'})},
        'r': {'id': 'r', '__type__': 'Record'}}
    return Catalogue({'s': nodes['s']}, {'r': nodes['r']}, ('read',), nodes, schema, 'ORAL2')


def test_shared_witness_does_not_merge_two_independent_paths():
    edges = {('s', 'member', 't1'), ('s', 'member', 't2'),
             ('t1', 'controls', 'r'), ('t2', 'audits', 'r')}
    adjacency = PatternIndex.adjacency_for(edges)
    assert endpoints(adjacency, 's', ('member', 'controls')) == {'r'}
    assert endpoints(adjacency, 's', ('member', 'audits')) == {'r'}
    assert shared_endpoints(adjacency, 's', ('member', 'controls', 'audits')) == set()
    adjacency = PatternIndex.adjacency_for(edges | {('t1', 'audits', 'r')})
    assert shared_endpoints(adjacency, 's', ('member', 'controls', 'audits')) == {'r'}


def test_inverse_cycle_and_alias_semantics():
    adjacency = PatternIndex.adjacency_for({('t', 'member', 's'), ('t', 'controls', 'r'),
                                           ('r', 'auditor', 't'), ('s', 'loop', 's')})
    assert shared_endpoints(adjacency, 's', ('-member', 'controls', '-auditor')) == {'r'}
    assert endpoints(adjacency, 's', ('loop', '-member', 'controls')) == {'r'}
    alias = PatternIndex.adjacency_for({('s', 'member', 's'), ('s', 'controls', 'r'), ('s', 'audits', 'r')})
    assert shared_endpoints(alias, 's', ('member', 'controls', 'audits')) == {'r'}


def test_incremental_new_pattern_last_and_remaining_witness():
    c = catalogue()
    index = SharedPatternIndex(c, shared=True)
    key = ('shared3', ('ref:teams', 'ref:audits', 'ref:controls'))
    assert key not in index.coverage
    for remove_all in [False, True]:
        changed = deepcopy(c)
        changed.nodes['t1']['audits'] = frozenset({'r'})
        changed.nodes['t2']['controls'] = frozenset({'r'})
        index.update(changed)
        assert index.coverage[key] == 1
        changed.nodes['t1']['audits'] = frozenset()
        if remove_all:
            changed.nodes['t2']['controls'] = frozenset()
        index.update(changed)
        rebuilt = SharedPatternIndex(changed, shared=True)
        assert index.coverage == rebuilt.coverage
        assert index.coverage.get(key, 0) == (0 if remove_all else 1)


def test_unknown_labels_never_supply_negative_evidence():
    c = catalogue()
    miner = GraphPathMiner(c, shared=True)
    miner.fit([Observation(('s', 'r', 'read'), Label.DENY)])
    assert miner.stats['confirmed_positive_count'] == 0
    assert miner.stats['confirmed_negative_count'] == 0
    assert miner.stats['unknown_count'] == 1
    assert not miner.rules


def test_miner_finds_shared_witness_that_independent_paths_cannot_separate():
    c = catalogue()
    c.nodes['good'] = dict(id='good', __type__='User', teams=frozenset({'t3'}))
    c.nodes['t3'] = dict(id='t3', __type__='Team', controls=frozenset({'r'}), audits=frozenset({'r'}))
    c.users['good'] = c.nodes['good']
    e = Evaluator(c)
    positive = 1 << e.index(('good', 'r', 'read'))
    evidence = labels(e, positive, e.all_bits & ~positive)
    path = GraphPathMiner(c, shared=False)
    joined = GraphPathMiner(c, shared=True)
    path.fit(evidence)
    joined.fit(evidence)
    assert path.predict(c) != positive
    assert joined.predict(c) == positive
    assert any(feature[0] == 'shared3' for r in joined.rules for feature in r.features)


def test_frozen_shared_rule_only_changes_truth_after_graph_update():
    c = catalogue()
    miner = GraphPathMiner(c, shared=True)
    rule = GraphRule((('shared3', ('ref:teams', 'ref:audits', 'ref:controls')),), ('read',))
    miner.rules = (rule,)
    assert predict(miner, c) == 0
    changed = deepcopy(c)
    changed.nodes['t1']['audits'] = frozenset({'r'})
    assert predict(miner, changed) == 1
    assert miner.rules == (rule,)
    assert ('shared3', ('ref:teams', 'ref:audits', 'ref:controls')) not in miner.index.coverage


def test_inductive_split_removes_role_aliases_and_incident_edges():
    c = catalogue()
    c.nodes['s2'] = dict(id='s2', __type__='User', teams=frozenset({'t1'}))
    c.users['s2'] = c.nodes['s2']
    c.resources['s'] = c.nodes['s']  # same object has both request roles
    train, hs, hr = hide_entities(c, 101, .5, 'both_new')
    hidden = hs | hr
    assert hidden.isdisjoint(train.nodes)
    assert hidden.isdisjoint(train.users) and hidden.isdisjoint(train.resources)
    for node in train.nodes.values():
        for field, (target, _) in train.fields(node['__type__']).items():
            if target in train.schema:
                value = node.get(field)
                assert not (set(value) & hidden) if isinstance(value, frozenset) else value not in hidden


def test_labels_distinguish_confirmed_permits_denies_and_unknown():
    e = Evaluator(catalogue())
    assert labels(e, 0, 0) == []
    assert labels(e, 1, 0)[0].confirmed_label == Label.PERMIT
    assert labels(e, 0, 1)[0].confirmed_label == Label.DENY


def test_miner_status_does_not_replace_execution_status():
    miner = SimpleNamespace(stats={'status': 'insufficient_supervision', 'feature_count': 3}, rules=())
    result = dict(status='completed', **summarize(miner))
    assert result['status'] == 'completed'
    assert result['miner_status'] == 'insufficient_supervision'
    assert result['candidate_count'] is None  # unknown counter must not become zero


def test_graph_roundtrip_retains_null_vs_known_empty_set():
    c = catalogue()
    c.nodes['t1']['audits'] = None
    rebuilt, sidecar = graph_roundtrip(c)
    assert ('t1', 'audits') in sidecar
    assert rebuilt.nodes == c.nodes
    assert rebuilt.nodes['t1']['audits'] is None
    assert rebuilt.nodes['t2']['controls'] == frozenset()


def test_original_three_graphs_remain_regression_only():
    for domain in ('project_teams', 'clinical_records', 'department_chain'):
        graph = generate_graph(domain, 101)
        assert graph is not None
