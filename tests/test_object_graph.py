from dataclasses import replace

import pytest

from src.abac_parser import Constraint
from src.incremental.models import AuthorizationDecisionRecord, AuthorizationRequest, Decision
from src.incremental.object_graph import ObjectGraph, PathConfig, Reference, path_constraints, restricted_acl_greedy
from src.incremental.path_scenarios import DOMAINS, generate_graph, pipeline_config, prepare_scenario
from src.incremental.pipeline import IncrementalExperiment
from src.incremental.policy import PolicyRule, policy_semantics, rule_semantics
from src.incremental.relational import RelationalConfig, RelationalMiner


def tiny():
    return ObjectGraph({'User': {'references': {'team': Reference('Team')}},
                        'Team': {'references': {'projects': Reference('Project', True), 'parent': Reference('Team')}},
                        'Project': {}, 'Document': {'references': {'project': Reference('Project')}}}, {
        'u1': {'type': 'User', 'fields': {'team': 't1'}},
        'u2': {'type': 'User', 'fields': {'team': 't2'}},
        't1': {'type': 'Team', 'fields': {'projects': ['p1'], 'parent': 't2'}},
        't2': {'type': 'Team', 'fields': {'projects': [], 'parent': 't1'}},
        'p1': {'type': 'Project', 'fields': {}},
        'r1': {'type': 'Document', 'fields': {'project': 'p1'}},
    })


def test_shortest_slack_total_length_and_cycle_bounds():
    graph = tiny()
    shortest = graph.paths('User', PathConfig(4, 0, 5))
    assert {p.key for p in shortest} == {'path:$self', 'path:team', 'path:team.projects'}
    extra = graph.paths('User', PathConfig(3, 1, 5))
    assert 'path:team.parent.projects' in {p.key for p in extra}
    assert all(len(p.fields) <= 3 for p in extra)
    triple = ('path:team.projects', 'contains', 'path:project')
    assert triple in path_constraints(graph, 'User', 'Document', PathConfig(2, 0, 3))
    assert triple not in path_constraints(graph, 'User', 'Document', PathConfig(2, 0, 2))
    assert triple not in path_constraints(graph, 'User', 'Document', PathConfig(1, 0, 3))


def test_validation_roundtrip_empty_unknown_and_immutability():
    graph = tiny()
    path = graph.describe_path('User', ('team', 'projects'))
    assert graph.resolve('u1', path) == frozenset({'p1'})
    assert graph.resolve('u2', path) == frozenset()
    raw = graph.to_dict()
    raw['nodes']['t2']['fields'].pop('projects')
    unknown = ObjectGraph.from_dict(raw)
    assert unknown.resolve('u2', path) is None
    assert ObjectGraph.from_dict(graph.to_dict()).to_dict() == graph.to_dict()
    with pytest.raises(TypeError):
        graph.nodes['u1']['fields']['team'] = 't2'
    raw['nodes']['u1']['fields']['team'] = 'p1'
    with pytest.raises(ValueError, match='mistyped'):
        ObjectGraph.from_dict(raw)
    with pytest.raises(ValueError):
        graph.resolve('u1', replace(path, many=False))


@pytest.mark.parametrize('domain', DOMAINS)
def test_graph_and_materialized_semantics_agree_for_all_atomic_paths(domain):
    graph, base, targets = generate_graph(domain, 11)
    users = graph.project('User', graph.paths('User'))
    objects = graph.project('Document', graph.paths('Document'))
    rules = [*base, *targets]
    for i, triple in enumerate(path_constraints(graph, 'User', 'Document')):
        rules.append(PolicyRule(str(i), (), (), frozenset({'read'}), (Constraint(*triple),)))
    for rule in rules:
        assert rule_semantics(rule, users, objects) == graph.semantics(rule, 'User', 'Document')
    assert graph.semantics(targets[0], 'User', 'Document')
    assert graph.semantics(targets[1], 'User', 'Document')


def test_allowlist_blocks_deep_paths_without_changing_catalog():
    graph, _, scenario = prepare_scenario('department_chain', 11)
    direct = RelationalMiner(scenario.users, scenario.objects, pipeline_config(graph, 'direct').relational)
    path = RelationalMiner(scenario.users, scenario.objects, pipeline_config(graph, 'path_l3').relational)
    key = ('path:department.division.organization', 'eq', 'path:organization')
    assert key not in {(r.u_attr, r.op, r.r_attr) for r in direct.relation_universe}
    assert key in {(r.u_attr, r.op, r.r_attr) for r in path.relation_universe}
    assert all(k.lower() in pipeline_config(graph, 'direct').candidate.excluded_subject_attributes
               for k in scenario.users[next(iter(scenario.users))] if k.startswith('path:'))


def test_graph_primitive_guards_distinguish_boolean_and_numeric_values():
    graph = ObjectGraph({'User': {'attributes': ['active']}, 'Document': {'attributes': ['level']}}, {
        'boolean': {'type': 'User', 'fields': {'active': True}},
        'integer': {'type': 'User', 'fields': {'active': 1}},
        'boolean_doc': {'type': 'Document', 'fields': {'level': False}},
        'integer_doc': {'type': 'Document', 'fields': {'level': 0}},
    })
    rule = PolicyRule('typed', (('active', frozenset({True})),),
                      (('level', frozenset({0})),), frozenset({'read'}))
    users = graph.project('User', graph.paths('User'))
    objects = graph.project('Document', graph.paths('Document'))
    expected = {('boolean', 'integer_doc', 'read')}
    assert graph.semantics(rule, 'User', 'Document') == rule_semantics(rule, users, objects) == expected


def test_path_wsc_counts_edges_and_preserves_old_cost():
    a = PolicyRule('a', (), (), frozenset({'read'}), (Constraint('team', 'eq', 'team'),))
    b = replace(a, constraints=(Constraint('path:team.projects', 'contains', 'path:project'),))
    assert a.complexity == 2
    assert b.complexity == 4


def test_superset_empty_set_not_pruned_by_disjoint_domains():
    users, objects = {'u': {'a': frozenset({'x'})}}, {'r': {'b': frozenset()}}
    miner = RelationalMiner(users, objects, RelationalConfig(operators=('superset',), min_permission_support=1,
        min_subjects=1, min_objects=1, min_batches=1, min_witness_values=1, max_static_conditions=0))
    request = AuthorizationRequest('r1', 0, 0, 'u', 'r', 'read', users['u'], objects['r'])
    candidates = miner.update_batch([AuthorizationDecisionRecord(request, Decision.DENY, 0)], current_rules=[], policy_version=0)
    assert len(candidates) == 1
    assert rule_semantics(candidates[0].rule, users, objects) == {('u', 'r', 'read')}


def test_restricted_greedy_learns_path_and_rejects_negative_pair():
    graph = tiny()
    acl = {('u1', 'r1', 'read')}
    rules, stats = restricted_acl_greedy(graph, 'User', 'Document', acl, ['read'], PathConfig(2, 0, 3))
    assert set().union(*(graph.semantics(r, 'User', 'Document') for r in rules)) == acl
    # A path is a valid candidate even if this tiny ACL ties with an ID rule.
    assert stats['valid_candidates'] > len(acl)


def test_pipeline_paths_incremental_recompute_and_fixed_tape():
    results, tapes = [], []
    for method in ['path_l3', 'path_recompute']:
        graph, _, scenario = prepare_scenario('project_teams', 11, requests=80)
        tapes.append(scenario.tape)
        result = IncrementalExperiment(scenario, pipeline_config(graph, method)).run()
        results.append(result)
        for batch in result.batches:
            assert batch.policy_precision == 1
            assert batch.reviewed + batch.review_skipped <= 10
        expected = set().union(*(graph.semantics(r, 'User', 'Document') for r in result.current_rules))
        assert expected == policy_semantics(result.current_rules, scenario.users, scenario.objects)
    assert tapes[0] == tapes[1]
    def trajectory(result):
        return [(e['batch_id'], e['canonical_signature'], e['rank'], e['review_decision']) for e in result.candidate_events]
    assert trajectory(results[0]) == trajectory(results[1])
