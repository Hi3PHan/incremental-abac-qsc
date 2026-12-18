"""Reproducible synthetic graph cases and an explicit immutable request tape."""

from __future__ import annotations

import random

from src.abac_parser import Constraint
from .evolution import EvolutionConfig, EvolutionScenario, PolicyChange
from .models import AuthorizationDecisionRecord, AuthorizationRequest
from .object_graph import ObjectGraph, PathConfig, Reference, path_constraints
from .policy import PolicyRule, evaluate_policy


DOMAINS = ('project_teams', 'clinical_records', 'department_chain')


def generate_graph(domain, seed, scale=1):
    if domain not in DOMAINS or scale < 1:
        raise ValueError('Unknown domain or invalid scale')
    rng, nodes = random.Random(seed), {}
    users = [f'u{i:03}' for i in range(16 * scale)]
    docs = [f'd{i:03}' for i in range(24 * scale)]
    count = 4 * scale

    def node(i, node_type, **fields):
        nodes[i] = {'type': node_type, 'fields': fields}

    schema = {'User': {'attributes': ['role'], 'references': {}},
              'Document': {'attributes': ['kind'], 'references': {'owner': Reference('User')}}}
    if domain == 'project_teams':
        schema.update({'Team': {'references': {'projects': Reference('Project', True)}}, 'Project': {}})
        schema['User']['references']['teams'] = Reference('Team', True)
        schema['Document']['references']['project'] = Reference('Project')
        projects, teams = [f'p{i}' for i in range(count)], [f't{i}' for i in range(count * 2)]
        for p in projects:
            node(p, 'Project')
        for i, t in enumerate(teams):
            node(t, 'Team', projects=sorted(set([projects[i % count], rng.choice(projects)])))
        for i, u in enumerate(users):
            node(u, 'User', role='staff' if i % 4 else 'visitor', teams=[rng.choice(teams)])
        for i, d in enumerate(docs):
            node(d, 'Document', kind='public' if i % 4 == 0 else 'report',
                 owner=users[i % len(users)], project=projects[rng.randrange(count)])
        target = Constraint('path:teams.projects', 'contains', 'path:project')
    elif domain == 'clinical_records':
        schema.update({'Team': {'references': {'patients': Reference('Patient', True)}},
                       'Patient': {}, 'Record': {'references': {'patient': Reference('Patient')}}})
        schema['User']['references']['teams'] = Reference('Team', True)
        schema['Document']['references']['record'] = Reference('Record')
        patients, teams = [f'p{i}' for i in range(count * 2)], [f't{i}' for i in range(count)]
        for p in patients:
            node(p, 'Patient')
        for i, t in enumerate(teams):
            node(t, 'Team', patients=sorted(set([patients[2*i], patients[2*i+1], rng.choice(patients)])))
        for i, u in enumerate(users):
            node(u, 'User', role='staff' if i % 4 else 'visitor', teams=[rng.choice(teams)])
        for i, d in enumerate(docs):
            record = f'rec{i}'
            node(record, 'Record', patient=rng.choice(patients))
            node(d, 'Document', kind='public' if i % 4 == 0 else 'report', owner=users[i % len(users)], record=record)
        target = Constraint('path:teams.patients', 'contains', 'path:record.patient')
    else:
        schema.update({'Department': {'references': {'division': Reference('Division')}},
                       'Division': {'references': {'organization': Reference('Organization')}}, 'Organization': {}})
        schema['User']['references']['department'] = Reference('Department')
        schema['Document']['references']['organization'] = Reference('Organization')
        orgs, divs, depts = [f'o{i}' for i in range(count)], [f'v{i}' for i in range(count * 2)], [f'dep{i}' for i in range(count * 3)]
        for o in orgs:
            node(o, 'Organization')
        order = orgs[:]
        rng.shuffle(order)
        for i, v in enumerate(divs):
            node(v, 'Division', organization=order[i % count])
        for d in depts:
            node(d, 'Department', division=rng.choice(divs))
        for i, u in enumerate(users):
            node(u, 'User', role='staff' if i % 4 else 'visitor', department=rng.choice(depts))
        for i, d in enumerate(docs):
            node(d, 'Document', kind='public' if i % 4 == 0 else 'report', owner=users[i % len(users)], organization=rng.choice(orgs))
        target = Constraint('path:department.division.organization', 'eq', 'path:organization')
    graph = ObjectGraph(schema, nodes)
    base = PolicyRule('public', (), (('kind', frozenset({'public'})),), frozenset({'read'}))
    ownership = PolicyRule('ownership', (), (), frozenset({'write'}),
                           (Constraint('path:$self', 'eq', 'path:owner'),), 'ground_truth')
    multi = PolicyRule('multi_hop', (('role', frozenset({'staff'})),), (('kind', frozenset({'report'})),),
                      frozenset({'read'}), (target,), 'ground_truth')
    return graph, [base], [ownership, multi]


class ReplayScenario(EvolutionScenario):
    def __init__(self, users, objects, base_rules, changes, config, tape):
        super().__init__(users, objects, base_rules, changes, config)
        self.tape = tuple(tuple(tuple(p) for p in batch) for batch in tape)
        if len(self.tape) != config.total_batches:
            raise ValueError('Tape length does not match scenario')

    def generate_batch(self, batch_id, current_rules, policy_version, semantic_cache=None):
        records = []
        # No hidden ground-truth label is attached to learner observations.
        for offset, (u, r, a) in enumerate(self.tape[batch_id]):
            decision, matched = evaluate_policy(current_rules, self.users[u], self.objects[r], a)
            request = AuthorizationRequest(f'b{batch_id:03}-r{offset:05}', batch_id, batch_id*1000000+offset,
                                           u, r, a, self.users[u], self.objects[r], {'source': 'graph-replay'})
            records.append(AuthorizationDecisionRecord(request, decision, policy_version, matched))
        return records


def prepare_scenario(domain, seed, *, scale=1, requests=120, no_change=False):
    graph, base, targets = generate_graph(domain, seed, scale)
    config = PathConfig()
    users = graph.project('User', graph.paths('User', config))
    objects = graph.project('Document', graph.paths('Document', config))
    changes = [] if no_change else [PolicyChange(2, targets[0]), PolicyChange(4, targets[1])]
    evolution = EvolutionConfig(seed=seed, total_batches=8, requests_per_batch=requests, fixed_request_tape=True)
    source = EvolutionScenario(users, objects, base, changes, evolution)
    # Sampling may use truth inside the experimental generator. Only the tape,
    # observed current decisions and confirmed feedback reach the miner.
    tape = [[r.request.permission for r in source.generate_batch(b, source.initial_policy(), 0)] for b in range(8)]
    scenario = ReplayScenario(users, objects, base, changes, evolution, tape)
    return graph, targets, scenario


def pipeline_config(graph, method, *, top_k=10):
    from .candidates import CandidateConfig
    from .pipeline import PipelineConfig
    from .relational import RelationalConfig
    from .triage import TriageConfig
    methods = {'static', 'direct', 'path_l2', 'path_l3', 'path_no_feedback', 'path_recompute'}
    if method not in methods:
        raise ValueError(f'Unknown method: {method}')
    all_paths = PathConfig()
    left = frozenset(p.key.lower() for p in graph.paths('User', all_paths)) | {'uid', 'id'}
    right = frozenset(p.key.lower() for p in graph.paths('Document', all_paths)) | {'rid', 'id'}
    length = 1 if method in {'static', 'direct'} else 2 if method == 'path_l2' else 3
    bounds = PathConfig(length, 1, 4)
    feedback = method != 'path_no_feedback'
    return PipelineConfig(
        candidate=CandidateConfig(scoring_mode='ewm_ahp', excluded_subject_attributes=left, excluded_object_attributes=right),
        triage=TriageConfig(excluded_subject_attributes=left, excluded_object_attributes=right),
        relational=RelationalConfig(enabled=method != 'static',
            operators=('eq', 'contains', 'elem_of', 'superset'),
            allowed_relations=path_constraints(graph, 'User', 'Document', bounds),
            excluded_static_subject_attributes=left, excluded_static_object_attributes=right,
            update_strategy='recompute' if method == 'path_recompute' else 'incremental'),
        review_top_k=top_k, counterexample_feedback=feedback, feedback_ttl_batches=2,
        reuse_within_batch=feedback, semantic_union_compaction=True,
    )
