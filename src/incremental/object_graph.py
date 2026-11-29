"""Typed, immutable object graphs and bounded ORAL-style reference paths.

Reference paths are discovered from the class model, never from target rules.
Materialized attributes are execution caches; rules retain navigable path names.
This subset has no inheritance, inverse edges or conditions on non-root fields.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
from itertools import combinations, product
from types import MappingProxyType

from src.abac_parser import Constraint
from .policy import PolicyRule, rule_semantics


@dataclass(frozen=True)
class Reference:
    target: str
    many: bool = False


@dataclass(frozen=True, order=True)
class ReferencePath:
    root: str
    fields: tuple[str, ...]
    target: str
    many: bool

    @property
    def key(self):
        return 'path:' + ('.'.join(self.fields) if self.fields else '$self')


@dataclass(frozen=True)
class PathConfig:
    max_path_length: int = 3  # reference edges per side; self is length zero
    extra_distance: int = 1  # shortest distance + this slack, per target type
    max_total_length: int = 4

    def __post_init__(self):
        if self.max_path_length < 0 or self.extra_distance < 0 or self.max_total_length < 0:
            raise ValueError('Path bounds must be nonnegative')


class ObjectGraph:
    def __init__(self, schema: dict, nodes: dict):
        """Schema: type -> {references: name -> Reference, attributes: names}.

        Nodes: id -> {type: str, fields: dict}. Missing/None reference means
        unknown. An explicitly empty many reference means known empty.
        """
        classes = {}
        for name, spec in schema.items():
            refs = dict(spec.get('references', {}))
            attrs = frozenset(spec.get('attributes', ()))
            if attrs & refs.keys():
                raise ValueError('Attribute and reference names overlap')
            if any('.' in f or ':' in f or f == '$self' for f in (*refs, *attrs)):
                raise ValueError('Field names contain a reserved path delimiter')
            for ref in refs.values():
                if not isinstance(ref, Reference) or ref.target not in schema:
                    raise ValueError('Unknown reference target type')
            classes[name] = MappingProxyType({'references': MappingProxyType(refs), 'attributes': attrs})
        frozen = {}
        for node_id, raw in nodes.items():
            if not isinstance(node_id, str) or raw['type'] not in classes:
                raise ValueError('Invalid node ID or type')
            spec = classes[raw['type']]
            fields = dict(raw.get('fields', {}))
            if fields.keys() - (spec['references'].keys() | spec['attributes']):
                raise ValueError(f'Undeclared fields on {node_id}')
            for field, value in fields.items():
                ref = spec['references'].get(field)
                if value is None:
                    continue
                if ref:
                    if ref.many:
                        if not isinstance(value, (list, tuple, set, frozenset)):
                            raise ValueError(f'{node_id}.{field} requires a collection')
                        fields[field] = frozenset(value)
                    elif not isinstance(value, str):
                        raise ValueError(f'{node_id}.{field} requires one object ID')
                    ids = fields[field] if ref.many else [value]
                    for target in ids:
                        if target not in nodes or nodes[target]['type'] != ref.target:
                            raise ValueError(f'Dangling or mistyped reference {node_id}.{field}')
                elif not isinstance(value, (str, int, float, bool)):
                    raise ValueError('This graph subset uses scalar primitive attributes')
            frozen[node_id] = MappingProxyType({'type': raw['type'], 'fields': MappingProxyType(fields)})
        self.schema = MappingProxyType(classes)
        self.nodes = MappingProxyType(frozen)

    def to_dict(self):
        return {
            'schema': {t: {'attributes': sorted(s['attributes']), 'references': {
                f: {'target': r.target, 'many': r.many} for f, r in sorted(s['references'].items())
            }} for t, s in sorted(self.schema.items())},
            'nodes': {i: {'type': n['type'], 'fields': {
                k: sorted(v) if isinstance(v, frozenset) else v for k, v in sorted(n['fields'].items())
            }} for i, n in sorted(self.nodes.items())},
        }

    @classmethod
    def from_dict(cls, raw):
        schema = {t: {'attributes': s['attributes'], 'references': {
            f: Reference(**r) for f, r in s['references'].items()
        }} for t, s in raw['schema'].items()}
        return cls(schema, raw['nodes'])

    def describe_path(self, root, fields):
        current, many = root, False
        for field in fields:
            if field not in self.schema[current]['references']:
                raise ValueError(f'Invalid reference path from {root}: {fields}')
            ref = self.schema[current]['references'][field]
            current, many = ref.target, many or ref.many
        return ReferencePath(root, tuple(fields), current, many)

    def paths(self, root, config=PathConfig()):
        distances, queue = {root: 0}, deque([root])
        while queue:
            kind = queue.popleft()
            for ref in self.schema[kind]['references'].values():
                if ref.target not in distances:
                    distances[ref.target] = distances[kind] + 1
                    queue.append(ref.target)
        result = []
        queue = deque([ReferencePath(root, (), root, False)])
        while queue:
            path = queue.popleft()
            if len(path.fields) <= distances[path.target] + config.extra_distance:
                result.append(path)
            if len(path.fields) == config.max_path_length:
                continue
            for field, ref in sorted(self.schema[path.target]['references'].items()):
                queue.append(ReferencePath(root, (*path.fields, field), ref.target, path.many or ref.many))
        return tuple(sorted(result))

    def resolve(self, node_id, path: ReferencePath):
        if self.nodes[node_id]['type'] != path.root:
            raise ValueError('Path root type mismatch')
        # Validate rather than trust a caller-supplied multiplicity/type.
        if self.describe_path(path.root, path.fields) != path:
            raise ValueError('Path metadata mismatch')
        current = {node_id}
        for field in path.fields:
            following = set()
            for item in current:
                node = self.nodes[item]
                value = node['fields'].get(field)
                if value is None:
                    return None  # conservative unknown through a missing branch
                ref = self.schema[node['type']]['references'][field]
                following.update(value if ref.many else [value])
            current = following
        if path.many:
            return frozenset(current)
        return next(iter(current)) if current else None

    def project(self, root, paths):
        result = {}
        for node_id, node in sorted(self.nodes.items()):
            if node['type'] == root:
                attrs = {f: node['fields'].get(f) for f in sorted(self.schema[root]['attributes'])}
                attrs.update({p.key: self.resolve(node_id, p) for p in paths})
                result[node_id] = attrs
        return result

    def value(self, node_id, name):
        if not name.startswith('path:'):
            return self.nodes[node_id]['fields'].get(name)
        raw = name.removeprefix('path:')
        fields = () if raw == '$self' else tuple(raw.split('.'))
        return self.resolve(node_id, self.describe_path(self.nodes[node_id]['type'], fields))

    def semantics(self, rule, subject_type, resource_type):
        """Independent graph evaluator, without materialized feature values."""
        def condition_matches(actual, allowed):
            # Python equates True with 1. Primitive guards must preserve the
            # same scalar types as policy evaluation, including path sets.
            values = actual if isinstance(actual, frozenset) else (actual,)
            return any(type(value) is type(expected) and value == expected
                       for value in values for expected in allowed)

        users = [i for i, n in self.nodes.items() if n['type'] == subject_type]
        objects = [i for i, n in self.nodes.items() if n['type'] == resource_type]
        result = set()
        for u, r in product(users, objects):
            if any(not condition_matches(self.value(u, f), allowed) for f, allowed in rule.subject_conditions):
                continue
            if any(not condition_matches(self.value(r, f), allowed) for f, allowed in rule.object_conditions):
                continue
            matched = True
            for c in rule.constraints:
                left, right = self.value(u, c.u_attr), self.value(r, c.r_attr)
                if left is None or right is None:
                    matched = False
                    break
                if c.op == 'eq':
                    ok = not isinstance(left, frozenset) and not isinstance(right, frozenset) and type(left) is type(right) and left == right
                elif c.op == 'contains':
                    ok = isinstance(left, frozenset) and not isinstance(right, frozenset) and right in left
                elif c.op == 'elem_of':
                    ok = not isinstance(left, frozenset) and isinstance(right, frozenset) and left in right
                elif c.op == 'superset':
                    ok = isinstance(left, frozenset) and isinstance(right, frozenset) and left >= right
                else:
                    raise ValueError(f'Unsupported graph operator {c.op}')
                if not ok:
                    matched = False
                    break
            if matched:
                result.update((u, r, a) for a in rule.actions)
        return result


def path_constraints(graph, subject_type, resource_type, config=PathConfig()):
    """ORAL candidateConstraint schema step (truth filtering follows in miner)."""
    result = []
    for left, right in product(graph.paths(subject_type, config), graph.paths(resource_type, config)):
        if left.target != right.target or len(left.fields) + len(right.fields) > config.max_total_length:
            continue
        op = 'superset' if left.many and right.many else 'contains' if left.many else 'elem_of' if right.many else 'eq'
        result.append((left.key, op, right.key))
    return tuple(sorted(result))


def restricted_acl_greedy(graph, subject_type, resource_type, acl, actions, config=PathConfig()):
    """Seed-driven greedy reference with full ACL; NOT full SACMAT'17 replay.

    Enumerate up to two true path constraints and two root scalar guards per
    permit seed. Generalize its ID rule by retaining only an ACL-valid pattern;
    use explicit ID fallback if the restricted language cannot cover a tuple.
    Then greedily cover ACL by marginal coverage / path-aware WSC. No inheritance
    merging or multi-valued static conditions is reproduced here.
    """
    all_paths = PathConfig(max(config.max_path_length, 1), config.extra_distance, config.max_total_length)
    users = graph.project(subject_type, graph.paths(subject_type, all_paths))
    objects = graph.project(resource_type, graph.paths(resource_type, all_paths))
    triples = path_constraints(graph, subject_type, resource_type, config)
    semantics = {}
    for left, op, right in triples:
        rule = PolicyRule('atom', (), (), frozenset(actions), (Constraint(left, op, right),))
        semantics[left, op, right] = rule_semantics(rule, users, objects)
    candidates = {}
    examined = set()
    for u, r, a in sorted(acl):
        true = [c for c in triples if (u, r, a) in semantics[c]]
        guards = [('s', f, v) for f, v in users[u].items() if not f.startswith('path:') and v is not None]
        guards += [('r', f, v) for f, v in objects[r].items() if not f.startswith('path:') and v is not None]
        for n in range(min(2, len(true)) + 1):
            for rel in combinations(true, n):
                for k in range(min(2, len(guards)) + 1):
                    for chosen in combinations(guards, k):
                        rule = PolicyRule('greedy', tuple((f, frozenset({v})) for side, f, v in chosen if side == 's'),
                                          tuple((f, frozenset({v})) for side, f, v in chosen if side == 'r'),
                                          frozenset({a}), tuple(Constraint(*c) for c in rel), 'accepted')
                        if rule.canonical_key in examined:
                            continue
                        examined.add(rule.canonical_key)
                        covered = rule_semantics(rule, users, objects)
                        if covered and covered <= acl:
                            candidates[rule.canonical_key] = (rule, covered)
        fallback = PolicyRule('id-fallback', (('path:$self', frozenset({u})),),
                              (('path:$self', frozenset({r})),), frozenset({a}), source='accepted')
        candidates[fallback.canonical_key] = (fallback, {(u, r, a)})
    uncovered, selected = set(acl), []
    while uncovered:
        rule, covered = min(candidates.values(), key=lambda pair: (
            -len(pair[1] & uncovered) / max(1, pair[0].complexity), pair[0].complexity, repr(pair[0].canonical_key)))
        if not covered & uncovered:
            raise AssertionError('ACL fallback failed to cover a seed')
        selected.append(replace(rule, rule_id=f'greedy:{len(selected)}'))
        uncovered -= covered
    return selected, {'examined': len(examined), 'valid_candidates': len(candidates),
                      'id_fallback_rules': sum(any(f == 'path:$self' for f, _ in r.subject_conditions) for r in selected)}
