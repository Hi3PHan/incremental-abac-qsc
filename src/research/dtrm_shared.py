"""Experimental DTRM Boolean shared-witness extension, never native ORAL2.

No authorization labels enter generation. Schema mode replaces scope/type/literal
joins by unary guards and enumerates only type-compatible reference triples.
"""
from collections import defaultdict
import ast
from itertools import combinations
from time import perf_counter

from .dtrm import DTRMMiner
from .evaluate import Evaluator
from .graph import PatternIndex, PatternBudgetExceeded, system_edges
from .model import Atom


def shared_atom(labels):
    return Atom('constraint', '@shared3', 'shared3', tuple(labels))


def reference_transitions(c):
    transitions = defaultdict(set)
    kinds = sorted(c.schema)
    for left in kinds:
        for field, (declared, _) in c.fields(left).items():
            if declared not in c.schema:
                continue
            for right in kinds:
                if declared in c.ancestors(right):
                    transitions[left, right].add('ref:' + field)
                    transitions[right, left].add('-ref:' + field)
    return transitions


def typed_templates(c, subject_type, resource_type):
    transitions = reference_transitions(c)
    result = set()
    for witness in sorted(c.schema):
        first = transitions[subject_type, witness]
        following = sorted(transitions[witness, resource_type])
        for label in first:
            for second, third in combinations(following, 2):
                result.add((label, second, third))
    return result


def metadata_guards(c, st, rt):
    """Independent unary factors of every non-reference shared scope join.

    Type/scope are constant in an exact type partition. Existing native unary
    generation covers each literal edge; fieldless root IDs need explicit guards.
    These public-ID guards remain visible in exported policy/complexity metrics.
    """
    result = []
    for side, kind, entities in [('subject', st, c.users), ('resource', rt, c.resources)]:
        if not c.fields(kind):
            result.extend(Atom(side, 'id', 'in', (identity,)) for identity, node in sorted(entities.items())
                          if node['__type__'] == kind)
    return result


def metadata_factors(c, st, rt, labels):
    """Diagnostic decomposition only; never used to read permission labels."""
    atoms = []
    for side, kind, label, inverse in [('subject', st, labels[0], False),
                                       ('resource', rt, labels[1], True),
                                       ('resource', rt, labels[2], True)]:
        if label.startswith('-') != inverse:
            raise ValueError('non-reference shared pattern is not a scope join')
        label = label[1:] if inverse else label
        if label == 'scope':
            continue
        if label.startswith('type:'):
            atoms.append(Atom(side, '__type__', 'isa', (label[5:],)))
        elif label.startswith('id:'):
            atoms.append(Atom(side, 'id', 'in', (label[3:],)))
        elif label.startswith('value:'):
            field, value = label[6:].split(':', 1)
            spec = c.fields(kind)[field]
            op = 'contains_all' if spec[1] == 'many' else 'in'
            atoms.append(Atom(side, field, op, (ast.literal_eval(value),)))
        else:
            raise ValueError('undecomposed metadata relation: ' + label)
    return atoms


def audit_schema_preservation(c, max_candidates=20000):
    """Exact reference-column preservation + Boolean scope-factor preservation."""
    full = SharedFeatureIndex(c, schema=False, max_candidates=max_candidates)
    typed = SharedFeatureIndex(c, schema=True, max_candidates=max_candidates)
    references = {k: v for k, v in full.coverage.items()
                  if all(l.lstrip('-').startswith('ref:') for l in k)}
    if references != typed.coverage:
        raise ValueError('schema pruning changed shared-reference coverage')
    e = full.evaluator
    partitions = DTRMMiner(c)._partitions()
    verified = 0
    for (st, rt) in sorted({(s, r) for s, r, _ in partitions}):
        domain = next(v for (s, r, _), v in partitions.items() if (s, r) == (st, rt))
        native = DTRMMiner(c)._generate_features(e, st, rt)
        available = {a.key for a in native + metadata_guards(c, st, rt)}
        for labels, bits in full.coverage.items():
            if labels in references or not bits & domain:
                continue
            conjunction = domain
            for atom in metadata_factors(c, st, rt, labels):
                coverage = e.atom_pairs(atom) & domain
                if coverage not in {0, domain} and atom.key not in available:
                    raise ValueError('metadata guard unavailable in native/guard dictionary')
                conjunction &= coverage
            if conjunction != bits & domain:
                raise ValueError('metadata decomposition changed coverage')
            verified += 1
    return dict(status='passed', full_shared_candidates=len(full.coverage),
                reference_shared_candidates=len(references),
                metadata_shared_candidates=len(full.coverage) - len(references),
                nonempty_partition_metadata_columns_verified=verified,
                reference_coverage_identical=True, metadata_boolean_factorization_exact=True,
                limitation='Boolean function space preserved; CART chooses individual guards instead of a fused metadata column, so learned trees can differ.')


class SharedFeatureIndex:
    def __init__(self, catalogue, *, schema=False, max_candidates=20000):
        self.schema = schema
        self.max_candidates = max_candidates
        self.by_source = {}
        self.edges = frozenset()
        self.domain = None
        self.sources_rebuilt = 0
        self.update(catalogue)

    def _source_features(self, source):
        e = self.evaluator
        result = {}
        if self.schema:
            templates = self.templates[e.catalogue.users[source]['__type__']]
            for first, second, third in templates:
                bits = 0
                for witness in self.adjacency.get(source, {}).get(first, ()):
                    outgoing = self.adjacency.get(witness, {})
                    targets = outgoing.get(second, set()) & outgoing.get(third, set())
                    for resource in targets:
                        if resource in e.ri:
                            bits |= 1 << e.ri[resource]
                if bits:
                    result[first, second, third] = bits
        else:
            for first, witnesses in self.adjacency.get(source, {}).items():
                for witness in witnesses:
                    targets = {}
                    for label, values in self.adjacency.get(witness, {}).items():
                        bits = sum(1 << e.ri[r] for r in values if r in e.ri)
                        if bits:
                            targets[label] = bits
                    for second, third in combinations(sorted(targets), 2):
                        bits = targets[second] & targets[third]
                        if bits:
                            key = first, second, third
                            result[key] = result.get(key, 0) | bits
        if len(result) > self.max_candidates:
            raise PatternBudgetExceeded('explicit shared per-source feature budget exceeded')
        return result

    def update(self, c):
        e = Evaluator(c)
        edges = system_edges(c)
        if self.schema:
            edges = frozenset(edge for edge in edges if edge[1].startswith('ref:'))
        adjacency = PatternIndex.adjacency_for(edges)
        domain = (e.users, e.resources, repr(c.schema),
                  tuple((i, n['__type__']) for i, n in sorted(c.users.items())),
                  tuple((i, n['__type__']) for i, n in sorted(c.resources.items())))
        if domain != self.domain:
            affected = set(e.users)
            self.by_source.clear()
            self.templates = {}
            if self.schema:
                resource_types = {n['__type__'] for n in c.resources.values()}
                for st in {n['__type__'] for n in c.users.values()}:
                    self.templates[st] = set().union(*(typed_templates(c, st, rt) for rt in resource_types))
        else:
            changed = self.edges ^ edges
            seen = {v for edge in changed for v in (edge[0], edge[2])}
            frontier = set(seen)
            # The shared fragment has radius two. A changed edge can affect a
            # source at most one hop from an endpoint. Unpruned arm deliberately
            # retains the prior conservative radius as the dependency baseline.
            for _ in range(1 if self.schema else 2):
                frontier = {n for v in frontier for adj in (self.adjacency, adjacency)
                            for targets in adj.get(v, {}).values() for n in targets} - seen
                seen.update(frontier)
            affected = seen & set(e.users)
        self.evaluator = e
        self.adjacency = adjacency
        self.edges = edges
        self.domain = domain
        for source in sorted(affected):
            self.by_source[source] = self._source_features(source)
        self.coverage = {}
        for source, features in self.by_source.items():
            offset = e.ui[source] * len(e.resources)
            for labels, bits in features.items():
                self.coverage[labels] = self.coverage.get(labels, 0) | bits << offset
                if len(self.coverage) > self.max_candidates:
                    raise PatternBudgetExceeded('explicit shared global feature budget exceeded')
        self.sources_rebuilt = len(affected)


class DTRMSharedMiner(DTRMMiner):
    implementation = 'dtrm_shared3_experimental_boolean_extension'

    def __init__(self, catalogue, *, schema=False, **kwargs):
        if catalogue.language != 'ORAL2':
            raise ValueError('shared extension requires ORAL2 object model')
        self.schema_pruning = schema
        self.shared_index = None
        self.dictionary_counts = {}
        super().__init__(catalogue, **kwargs)

    def _rule_language(self):
        return 'ORAL2_SHARED3'

    def _generate_features(self, e, st, rt, domain=None):
        native = super()._generate_features(e, st, rt, domain)
        if domain is None:
            raise ValueError('shared feature generation requires an explicit type partition')
        joined = [shared_atom(labels) for labels, bits in sorted(self.shared_index.coverage.items()) if bits & domain]
        guards = metadata_guards(e.catalogue, st, rt) if self.schema_pruning else []
        features = sorted(set(native + joined + guards), key=lambda a: a.key)
        if len(features) > self.max_features:
            raise RuntimeError(f'explicit combined DTRM feature budget {self.max_features} exceeded: {len(features)}')
        self.dictionary_counts[st, rt] = dict(native=len(native), shared=len(joined),
                                             guard_additions=len(set(guards) - set(native)), total=len(features))
        return features

    def _feature_dependencies(self, c, st, rt):
        native = set(super()._feature_dependencies(c, st, rt))
        if self.schema_pruning:
            for labels in typed_templates(c, st, rt):
                native.update(label.lstrip('-')[4:] for label in labels)
        else:
            native.update(name for kind in c.schema for name in c.fields(kind))
        return frozenset(native)

    def _mine(self):
        start = perf_counter()
        if self.shared_index is None:
            self.shared_index = SharedFeatureIndex(self.evaluator.catalogue, schema=self.schema_pruning,
                                                  max_candidates=self.max_features)
        else:
            self.shared_index.update(self.evaluator.catalogue)
        for labels, bits in self.shared_index.coverage.items():
            self.evaluator.atom_cache[shared_atom(labels).key] = bits
        index_seconds = perf_counter() - start
        rules = super()._mine()
        self.stats.update(shared_index_seconds=index_seconds,
            shared_index_sources_rebuilt=self.shared_index.sources_rebuilt,
            shared_global_candidates=len(self.shared_index.coverage),
            shared_reference_candidates=sum(all(l.lstrip('-').startswith('ref:') for l in k)
                                            for k in self.shared_index.coverage),
            schema_pruning=self.schema_pruning,
            feature_dictionary_counts={repr(k): v for k, v in self.dictionary_counts.items()},
            rule_grammar='ORAL2_SHARED3', native_author_export_supported=False)
        return rules
