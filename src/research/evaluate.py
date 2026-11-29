"""Independent semantic evaluator with bit sets and an explicit request universe."""
from __future__ import annotations

from collections import defaultdict
from functools import reduce
import operator
import numpy as np
from .model import Atom, Catalogue, Rule


def typed_equal(left, right):
    return type(left) is type(right) and left == right


def predicate(op, left, right):
    if left is None or right is None:
        return False
    if op.startswith('not_'):
        return not predicate(op[4:], left, right)
    lc, rc = isinstance(left, frozenset), isinstance(right, frozenset)
    if op == 'eq':
        return typed_equal(left, right)
    if op == 'neq':
        return not typed_equal(left, right)
    if op == 'contains':
        return lc and not rc and any(typed_equal(v, right) for v in left)
    if op == 'elem_of':
        return not lc and rc and any(typed_equal(left, v) for v in right)
    if op == 'superset':
        return lc and rc and left.issuperset(right)
    if op == 'subset':
        return lc and rc and left.issubset(right)
    if op in {'geq', 'leq'}:
        if type(left) not in {int, float} or type(right) not in {int, float}:
            raise ValueError("numeric comparison requires explicit numeric typing")
        return left >= right if op == 'geq' else left <= right
    raise ValueError(f"unknown relational operator {op}")


def condition(atom, actual, catalogue):
    if catalogue.language=='ABAC' and catalogue.abac_empty_set_compat and atom.op=='superset_any' and atom.value==(frozenset(),):
        # A genuine empty constant in an author's in-memory rule is universal,
        # including missing attributes; source {{}} is a distinct "" token.
        return True
    if actual is None or (catalogue.language == 'ORAL2' and actual == frozenset()):
        return catalogue.language == 'ORAL2' and atom.op.startswith('not_')
    if atom.op.startswith('not_'):
        return not condition(Atom(atom.side, atom.path, atom.op[4:], atom.value), actual, catalogue)
    # Xu's released flat parser stores {} as the singleton empty-string token.
    # Keep raw/canonical sets intact and emulate this dialect only at evaluation.
    if catalogue.language == 'ABAC' and catalogue.abac_empty_set_compat:
        actual = frozenset({''}) if actual == frozenset() else actual
    if atom.op == 'isa':
        return atom.value[0] in catalogue.ancestors(actual)
    if atom.op in {'in', 'overlaps'}:
        if isinstance(actual, frozenset):
            return atom.op == 'overlaps' and any(typed_equal(v, a) for v in actual for a in atom.value)
        return any(typed_equal(actual, value) for value in atom.value)
    if atom.op == 'contains_all':
        return isinstance(actual, frozenset) and all(any(typed_equal(v, a) for a in actual) for v in atom.value)
    if atom.op == 'superset_any':
        return isinstance(actual, frozenset) and any(actual.issuperset(v) for v in atom.value)
    raise ValueError(f"unknown condition operator {atom.op}")


def encode(mask):
    return int.from_bytes(np.packbits(np.asarray(mask, dtype=bool).reshape(-1), bitorder='little').tobytes(), 'little')


def positions(bits):
    if bits < 0:
        raise ValueError('position mask must be nonnegative')
    if not bits:
        return
    # Keep next(positions(mask)) cheap, but avoid quadratic big-int copies when
    # enumerating a dense ACL/complement. Order remains increasing, so seeded
    # sampling receives exactly the same sequence as the previous implementation.
    low = bits & -bits
    yield low.bit_length() - 1
    remaining = bits ^ low
    for offset, byte in enumerate(remaining.to_bytes((remaining.bit_length() + 7) // 8, 'little')):
        while byte:
            low_byte = byte & -byte
            yield offset * 8 + low_byte.bit_length() - 1
            byte ^= low_byte


class Evaluator:
    def __init__(self, catalogue: Catalogue):
        self.catalogue = catalogue
        self._shared_adjacency = None
        self.users = tuple(sorted(catalogue.users)); self.resources = tuple(sorted(catalogue.resources))
        self.actions = tuple(catalogue.actions)
        self.ui = {v: i for i, v in enumerate(self.users)}
        self.ri = {v: i for i, v in enumerate(self.resources)}
        self.ai = {v: i for i, v in enumerate(self.actions)}
        self.n = len(self.users) * len(self.resources) * len(self.actions)
        self.all_bits = (1 << self.n) - 1
        self.pair_n = len(self.users) * len(self.resources)
        self.pair_all = (1 << self.pair_n) - 1
        self.atom_cache = {}
        self.value_cache = {}
        self.rule_cache = {}
        self.pattern_index = None
        self.action_cache = {}
        self.invalidations = 0

    def index(self, permission):
        u, r, a = permission
        return (self.ui[u] * len(self.resources) + self.ri[r]) * len(self.actions) + self.ai[a]

    def permission(self, index):
        pair, a = divmod(index, len(self.actions))
        u, r = divmod(pair, len(self.resources))
        return self.users[u], self.resources[r], self.actions[a]

    def permission_bits(self, permissions):
        packed = bytearray((self.n + 7) // 8)
        for permission in permissions:
            index = self.index(permission)
            packed[index // 8] |= 1 << (index % 8)
        return int.from_bytes(packed, 'little')

    def action_bits(self, actions):
        key = tuple(sorted(actions))
        if key in self.action_cache:
            return self.action_cache[key]
        mask = np.zeros((self.pair_n, len(self.actions)), dtype=bool)
        for action in actions:
            mask[:, self.ai[action]] = True
        self.action_cache[key] = encode(mask)
        return self.action_cache[key]

    def project_action(self, bits, action):
        raw = bits.to_bytes((self.n + 7) // 8, 'little')
        full = np.unpackbits(np.frombuffer(raw, dtype=np.uint8), bitorder='little')[:self.n]
        return encode(full.reshape(self.pair_n, len(self.actions))[:, self.ai[action]])

    def expand_pairs(self, bits):
        raw = bits.to_bytes((self.pair_n + 7) // 8, 'little')
        pairs = np.unpackbits(np.frombuffer(raw, dtype=np.uint8), bitorder='little')[:self.pair_n]
        return encode(np.repeat(pairs, len(self.actions)))

    def values(self, side, path):
        key = side, path
        if key not in self.value_cache:
            identities = self.users if side == 'subject' else self.resources
            self.value_cache[key] = [self.catalogue.resolve(side, identity, path) for identity in identities]
        return self.value_cache[key]

    def atom_pairs(self, atom):
        if atom.key in self.atom_cache:
            return self.atom_cache[atom.key]
        if atom.op.removeprefix('not_') == 'shared3':
            from .graph import PatternIndex, system_edges
            from .graph_path_pilot import feature_pairs
            if len(atom.value) != 3 or atom.side != 'constraint':
                raise ValueError('shared3 requires exactly three labels and constraint side')
            adjacency = getattr(self, '_shared_adjacency', None)
            if adjacency is None:
                adjacency = self._shared_adjacency = PatternIndex.adjacency_for(system_edges(self.catalogue))
            result = feature_pairs(self, adjacency, ('shared3', atom.value))
            if atom.op.startswith('not_'):
                result = self.pair_all & ~result
            self.atom_cache[atom.key] = result
            return result
        if atom.side == 'constraint':
            left = self.values('subject', atom.path); right = self.values('resource', atom.other_path)
            # Group equal values to avoid repeating expensive set operations for every pair.
            lg, rg = defaultdict(list), defaultdict(list)
            for i, value in enumerate(left): lg[(type(value).__name__, value)].append(i)
            for i, value in enumerate(right): rg[(type(value).__name__, value)].append(i)
            mask = np.zeros((len(left), len(right)), dtype=bool)
            for (_, lv), li in lg.items():
                for (_, rv), ri in rg.items():
                    if self.catalogue.language == 'ABAC' and self.catalogue.abac_empty_set_compat:
                        if atom.op == 'eq' and (isinstance(lv,frozenset) or isinstance(rv,frozenset)):
                            continue # native EQUALS accepts only single-valued attributes
                        lv = frozenset({''}) if lv == frozenset() else lv
                        rv = frozenset({''}) if rv == frozenset() else rv
                    # Empty ORAL paths do not satisfy positive constraints.
                    # Its explicit negation does satisfy known-empty paths.
                    if self.catalogue.language == 'ORAL2' and (lv is None or rv is None or lv == frozenset() or rv == frozenset()):
                        if atom.op.startswith('not_'):
                            mask[np.ix_(li, ri)] = True
                        continue
                    if predicate(atom.op, lv, rv):
                        mask[np.ix_(li, ri)] = True
        else:
            actuals = self.values(atom.side, atom.path)
            selected = np.array([condition(atom, a, self.catalogue) for a in actuals], dtype=bool)
            mask = (np.repeat(selected, len(self.resources)) if atom.side == 'subject'
                    else np.tile(selected, len(self.users)))
        result = encode(mask)
        self.atom_cache[atom.key] = result
        return result

    def rule_pairs(self, rule):
        bits = self.pair_all
        for atom in rule.atoms:
            bits &= self.atom_pairs(atom)
        if rule.patterns:
            if self.pattern_index is None:
                raise ValueError("path policy requires a pattern index")
            for pattern in rule.patterns:
                bits &= self.pattern_index.coverage.get(pattern, 0)
        return bits

    def rule(self, rule: Rule):
        if rule.key not in self.rule_cache:
            self.rule_cache[rule.key] = self.expand_pairs(self.rule_pairs(rule)) & self.action_bits(rule.actions)
        return self.rule_cache[rule.key]

    def policy(self, rules):
        return reduce(operator.or_, (self.rule(rule) for rule in rules), 0)

    def invalidate(self, catalogue: Catalogue, changed_fields=()):
        fresh = Evaluator(catalogue)
        if self.users != fresh.users or self.resources != fresh.resources or self.actions != fresh.actions:
            self.__dict__.update(fresh.__dict__)
            self.invalidations += 1
            return
        changes = set(changed_fields)
        # Resolve paths against the new snapshot, including paths through affected references.
        affected = {key for key in self.value_cache if not changes or set(key[1].split('.')) & changes}
        fresh.value_cache = {k: v for k, v in self.value_cache.items() if k not in affected}
        fresh.atom_cache = {k: v for k, v in self.atom_cache.items()
                            if k[2].removeprefix('not_') != 'shared3' and (('subject', k[1]) not in affected and ('resource', k[4]) not in affected
                                if k[0] == 'constraint' else (k[0], k[1]) not in affected)}
        fresh.invalidations = self.invalidations + len(affected)
        self.__dict__.update(fresh.__dict__)


def metrics(predicted, truth, *, domain=None):
    if domain is not None:
        predicted &= domain; truth &= domain
    tp = (predicted & truth).bit_count()
    fp = (predicted & ~truth).bit_count(); fn = (truth & ~predicted).bit_count()
    precision = tp / (tp + fp) if tp + fp else (1.0 if not truth else 0.0)
    recall = tp / (tp + fn) if tp + fn else 1.0
    return dict(tp=tp, fp=fp, fn=fn, precision=precision, recall=recall,
                f1=2 * precision * recall / (precision + recall) if precision + recall else 0.0,
                jaccard=tp / (tp + fp + fn) if tp + fp + fn else 1.0)
