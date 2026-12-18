"""Bounded path/CQ pilot. Not an implementation of the authors' Iyer miner.

Shared features have body edge(s,l1,t)&edge(t,l2,r)&edge(t,l3,r).
Different variables may alias (homomorphism); t must be the same witness.
Rules are frozen before held-out prediction. No policy or test labels enter here.
"""
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from time import perf_counter

from .evaluate import Evaluator, positions
from .graph import PatternIndex, PatternBudgetExceeded, system_edges
from .miners import EvidenceStore


def endpoints(adjacency, source, labels):
    current = {source}
    for label in labels:
        current = {v for u in current for v in adjacency.get(u, {}).get(label, ())}
    return current


def shared_endpoints(adjacency, source, labels):
    first, second, third = labels
    return {r for t in adjacency.get(source, {}).get(first, ())
            for r in adjacency.get(t, {}).get(second, ())
            if r in adjacency.get(t, {}).get(third, ())}


def feature_pairs(evaluator, adjacency, feature):
    kind, labels = feature
    result = 0
    for source in evaluator.users:
        targets = (endpoints(adjacency, source, labels) if kind == 'path'
                   else shared_endpoints(adjacency, source, labels))
        offset = evaluator.ui[source] * len(evaluator.resources)
        for target in targets:
            if target in evaluator.ri:
                result |= 1 << (offset + evaluator.ri[target])
    return result


class SharedPatternIndex:
    """Exact per-source path and shared-witness coverage; schema-derived graph."""
    def __init__(self, catalogue, *, shared=False, max_length=3, max_candidates=20000):
        self.evaluator = Evaluator(catalogue)
        self.paths = PatternIndex(self.evaluator, max_length, max_candidates)
        self.shared = shared
        self.max_candidates = max_candidates
        self.shared_by_source = {}
        self._update_shared(set(self.evaluator.users))

    def source_shared(self, source):
        result = {}
        for first, witnesses in self.paths.adjacency.get(source, {}).items():
            for witness in witnesses:
                targets = {}
                for label, values in self.paths.adjacency.get(witness, {}).items():
                    bits = sum(1 << self.evaluator.ri[v] for v in values if v in self.evaluator.ri)
                    if bits:
                        targets[label] = bits
                for second, third in combinations(sorted(targets), 2):
                    bits = targets[second] & targets[third]
                    if bits:
                        key = ('shared3', (first, second, third))
                        result[key] = result.get(key, 0) | bits
                if len(result) > self.max_candidates:
                    raise PatternBudgetExceeded('shared-witness per-source candidate budget exceeded')
        return result

    def _update_shared(self, affected):
        if self.shared:
            for source in sorted(affected):
                self.shared_by_source[source] = self.source_shared(source)
        self.coverage = {('path', labels): bits for labels, bits in self.paths.coverage.items()}
        nr = len(self.evaluator.resources)
        for source, features in self.shared_by_source.items():
            shift = self.evaluator.ui[source] * nr
            for key, bits in features.items():
                self.coverage[key] = self.coverage.get(key, 0) | (bits << shift)
                if len(self.coverage) > self.max_candidates:
                    raise PatternBudgetExceeded('combined candidate budget exceeded')

    def update(self, catalogue):
        old_adj = self.paths.adjacency
        new_edges = system_edges(catalogue)
        changed = self.paths.edges ^ new_edges
        self.evaluator = Evaluator(catalogue)
        domain_changed = self.paths.domain != (self.evaluator.users, self.evaluator.resources)
        if domain_changed:
            affected = set(self.evaluator.users)
            self.shared_by_source.clear()
        else:
            new_adj = PatternIndex.adjacency_for(new_edges)
            seen = {v for edge in changed for v in (edge[0], edge[2])}
            frontier = set(seen)
            for _ in range(max(self.paths.max_length, 3) - 1):
                frontier = {n for v in frontier for adj in (old_adj, new_adj)
                            for values in adj.get(v, {}).values() for n in values} - seen
                seen.update(frontier)
            affected = seen & set(self.evaluator.users)
        self.paths.evaluator = self.evaluator
        self.paths.update(new_edges)
        self._update_shared(affected)
        self.sources_rebuilt = len(affected)


@dataclass(frozen=True)
class GraphRule:
    features: tuple
    actions: tuple

    @property
    def wsc(self):
        return len(self.actions) + sum(len(labels) for _, labels in self.features)


class GraphPathMiner:
    """Greedy feature conjunction, optionally with the three-atom CQ fragment.

    Only confirmed labels constrain mining. No ID fallback. Explicit unrecovered
    evidence is preferable to claiming full recovery via memorisation.
    """
    def __init__(self, catalogue, *, shared=False, max_length=3, max_candidates=20000,
                 max_conjuncts=6):
        start = perf_counter()
        self.index = SharedPatternIndex(catalogue, shared=shared, max_length=max_length,
                                        max_candidates=max_candidates)
        self.evaluator = self.index.evaluator
        self.store = EvidenceStore()
        self.rules = ()
        self.max_conjuncts = max_conjuncts
        self.stats = {'index_build_seconds': perf_counter() - start}

    def fit(self, observations):
        self.store = EvidenceStore()
        self.store.update(observations, 0)
        return self._mine()

    def update(self, observations, catalogue, now=1):
        start = perf_counter()
        self.index.update(catalogue)
        self.evaluator = self.index.evaluator
        self.store.expire(now, catalogue.graph_version)
        self.store.update(observations, now)
        self.stats['index_update_seconds'] = perf_counter() - start
        self.stats['sources_rebuilt'] = self.index.sources_rebuilt
        return self._mine()

    def _mine(self):
        start = perf_counter()
        e = self.evaluator
        positive, negative = self.store.bits(e, complete_acl=False)
        pool = sorted(self.index.coverage.items())
        rules = []
        for action in e.actions:
            remaining = e.project_action(positive, action)
            denies = e.project_action(negative, action)
            while remaining:
                seed = next(positions(remaining))
                available = [(key, bits) for key, bits in pool if bits & (1 << seed)]
                selected, covered = [], e.pair_all
                while (covered & denies) or not selected:
                    candidates = []
                    for key, bits in available:
                        if key in selected:
                            continue
                        trial = covered & bits
                        if trial == covered and selected:
                            continue
                        p, n = (trial & remaining).bit_count(), (trial & denies).bit_count()
                        if p:
                            candidates.append(((n / (p + n), -p / len(key[1]), len(key[1]), key), key, trial))
                    if not candidates or len(selected) == self.max_conjuncts:
                        break
                    _, key, covered = min(candidates)
                    selected.append(key)
                if not selected or covered & denies:
                    # This seed is unrepresentable within this candidate/bound set.
                    remaining &= ~(1 << seed)
                    continue
                rules.append(GraphRule(tuple(sorted(selected)), (action,)))
                remaining &= ~covered
        merged = defaultdict(set)
        for rule in rules:
            merged[rule.features].update(rule.actions)
        self.rules = tuple(GraphRule(features, tuple(sorted(actions)))
                           for features, actions in sorted(merged.items()))
        predicted = self.predict(e.catalogue)
        self.stats.update(mining_seconds=perf_counter() - start,
                          candidate_count=len(pool), path_candidates=len(self.index.paths.coverage),
                          shared_candidates=sum(k[0] == 'shared3' for k in self.index.coverage),
                          confirmed_positive_count=positive.bit_count(),
                          confirmed_negative_count=negative.bit_count(),
                          unknown_count=e.n - (positive | negative).bit_count(),
                          unrecovered_training_permissions=(positive & ~predicted).bit_count())
        return self.rules

    def predict(self, catalogue):
        """Evaluate only frozen rule features; no candidate discovery or refit."""
        e = Evaluator(catalogue)
        adj = PatternIndex.adjacency_for(system_edges(catalogue))
        used = {key for rule in self.rules for key in rule.features}
        coverage = {key: feature_pairs(e, adj, key) for key in used}
        result = 0
        for rule in self.rules:
            bits = e.pair_all
            for key in rule.features:
                bits &= coverage[key]
            result |= e.expand_pairs(bits) & e.action_bits(rule.actions)
        return result
