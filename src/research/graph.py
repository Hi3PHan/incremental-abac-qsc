"""Bounded relational walks, including inverses, with source dependency invalidation."""
from __future__ import annotations

from collections import defaultdict
from .model import Catalogue


def system_edges(catalogue: Catalogue):
    """Schema-only ORAL-to-graph derivative; no authorization-labelled edges.

    Real references keep their field labels. Type, literal and scope edges let
    the path language represent unary conditions. This is a declared derivative,
    not the unavailable original Iyer graph artifact.
    """
    edges = set()
    scope = '@scope'
    for identity, node in catalogue.nodes.items():
        edges.add((identity, 'scope', scope))
        for kind in catalogue.ancestors(node['__type__']):
            edges.add((identity, 'type:' + kind, scope))
        # Fieldless objects are the schema's literal/enumeration objects. Do not
        # manufacture root-identity features for every user and resource.
        if not catalogue.fields(node['__type__']):
            edges.add((identity, 'id:' + identity, scope))
        for field, (target, _) in catalogue.fields(node['__type__']).items():
            value = node.get(field)
            if value is None:
                continue
            label = 'ref:' + field
            if target in catalogue.schema:
                for other in value if isinstance(value, frozenset) else (value,):
                    edges.add((identity, label, other))
            else:
                for item in value if isinstance(value, frozenset) else (value,):
                    edges.add((identity, f'value:{field}:{item!r}', scope))
    return frozenset(edges)


class PatternBudgetExceeded(RuntimeError):
    pass


class PatternIndex:
    def __init__(self, evaluator, max_length=4, max_patterns=50000):
        if not 1 <= max_length <= 8:
            raise ValueError('path length must be between 1 and 8')
        self.evaluator = evaluator
        self.max_length = max_length
        self.max_patterns = max_patterns
        self.edges = frozenset()
        self.adjacency = {}
        self.by_source = {}
        self.coverage = {}
        self.last_sources_rebuilt = 0
        self.domain = (evaluator.users, evaluator.resources)
        self.update(system_edges(evaluator.catalogue), force=True)

    @staticmethod
    def adjacency_for(edges):
        adjacency = defaultdict(lambda: defaultdict(set))
        for left, label, right in edges:
            adjacency[left][label].add(right)
            adjacency[right]['-' + label].add(left)
        return {k: dict(v) for k, v in adjacency.items()}

    def source_patterns(self, source):
        states = {(): {source}}
        result = {}
        for depth in range(self.max_length):
            next_states = {}
            for pattern, endpoints in states.items():
                by_label = defaultdict(set)
                for endpoint in endpoints:
                    for label, targets in self.adjacency.get(endpoint, {}).items():
                        by_label[label].update(targets)
                for label, targets in by_label.items():
                    new = pattern + (label,)
                    # Final-depth states are never expanded again. Streaming
                    # them preserves all bounded walks without storing dead ends.
                    if depth + 1 < self.max_length:
                        next_states[new] = targets
                    coverage = 0
                    for endpoint in targets:
                        if endpoint in self.evaluator.ri:
                            coverage |= 1 << self.evaluator.ri[endpoint]
                    if coverage:
                        result[new] = coverage
            if len(next_states) > self.max_patterns:
                raise PatternBudgetExceeded(f'pattern-state budget {self.max_patterns} exceeded at length {depth + 1}')
            states = next_states
        return result

    def update(self, edges, force=False):
        domain = (self.evaluator.users, self.evaluator.resources)
        if domain != self.domain:
            force = True
            self.by_source.clear()
            self.domain = domain
        old_adj = self.adjacency
        changed = self.edges.symmetric_difference(edges)
        self.edges = frozenset(edges)
        self.adjacency = self.adjacency_for(edges)
        if force:
            affected = set(self.evaluator.users)
        else:
            frontier = {v for e in changed for v in (e[0], e[2])}
            seen = set(frontier)
            # An edge can influence only sources within the configured walk bound.
            for _ in range(self.max_length - 1):
                frontier = {n for v in frontier for adj in (old_adj, self.adjacency)
                            for targets in adj.get(v, {}).values() for n in targets} - seen
                seen.update(frontier)
            affected = set(self.evaluator.users) & seen
        for source in sorted(affected):
            self.by_source[source] = self.source_patterns(source)
        self.coverage = {}
        nr = len(self.evaluator.resources)
        for source, patterns in self.by_source.items():
            shift = self.evaluator.ui[source] * nr
            for pattern, coverage in patterns.items():
                self.coverage[pattern] = self.coverage.get(pattern, 0) | (coverage << shift)
        if len(self.coverage) > self.max_patterns:
            raise PatternBudgetExceeded(f'coverage budget {self.max_patterns} exceeded')
        self.last_sources_rebuilt = len(affected)
        self.evaluator.pattern_index = self
        self.evaluator.rule_cache.clear()
