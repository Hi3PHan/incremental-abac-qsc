"""Karimi et al. (2022), §§3.3–5.2. The miner only accepts observed log data."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations

import numpy as np


@dataclass(frozen=True)
class Rule:
    action: str
    filters: frozenset[tuple[int, int, bool]] = frozenset()
    relations: frozenset[tuple[int, int, bool]] = frozenset()

    @property
    def key(self):
        return self.action, tuple(sorted(self.filters)), tuple(sorted(self.relations))

    @property
    def wsc(self):
        return len(self.filters) + len(self.relations)


@dataclass(frozen=True)
class Parameters:
    k_min: int = 10
    k_max: int = 20
    initialization: str = 'cao'
    seed: int = 0
    max_iter: int = 100
    positive_attribute: float = .25
    negative_attribute: float = .25
    positive_relation: float = .25
    negative_relation: float = .25
    similarity: float = .5


def simple_matching(rows, mode):
    """Huang's categorical dissimilarity (one unit per differing feature)."""
    return np.count_nonzero(rows != mode, axis=-1)


def categorical_data(rows):
    unique, inverse, weights = np.unique(rows, axis=0, return_inverse=True, return_counts=True)
    variable = unique.min(axis=0) != unique.max(axis=0)
    return unique[:, variable], inverse, weights


class KModes:
    def __init__(self, rows, weights):
        self.rows, self.weights = rows, weights
        self.distance = np.zeros((len(rows), len(rows)), dtype=np.int32)
        encoded = []
        self.categories = []
        for column in rows.T:
            self.distance += column[:, None] != column[None, :]
            categories, codes = np.unique(column, return_inverse=True)
            self.categories.append(categories)
            encoded.append(codes)
        self.offsets = np.cumsum([0] + [len(c) for c in self.categories[:-1]])
        self.encoded = np.array(encoded).T + self.offsets
        self.bin_count = sum(map(len, self.categories))
        self.bin_index = np.arange(self.bin_count)
        self.bin_column = np.repeat(np.arange(len(self.categories)), [len(c) for c in self.categories])
        self.frequency = self.count_values(np.arange(len(rows)))

    def count_values(self, members):
        return np.bincount(self.encoded[members].ravel(),
                           weights=np.repeat(self.weights[members], self.rows.shape[1]),
                           minlength=self.bin_count)

    def initial_modes(self, k, initialization, seed):
        # §§4.2, 4.3.2, 5.2: Cao chooses dense and distant observed centers.
        available = np.ones(len(self.rows), dtype=bool)
        centers = []
        if initialization == 'cao':
            density = self.frequency[self.encoded].mean(axis=1) / self.weights.sum()
            distance = np.ones(len(self.rows))
            for _ in range(k):
                center = int(np.argmax(np.where(available, density * distance, -1)))
                centers.append(center)
                available[center] = False
                distance = (self.distance[center] if len(centers) == 1
                            else np.minimum(distance, self.distance[center]))
        elif initialization == 'huang':
            rng = np.random.default_rng(seed)
            frequencies = np.split(self.frequency, self.offsets[1:])
            for _ in range(k):
                mode = [rng.choice(values, p=f / f.sum()) for values, f in zip(self.categories, frequencies)]
                center = int(np.argmin(np.where(available, simple_matching(self.rows, mode), np.inf)))
                centers.append(center)
                available[center] = False
        else:
            raise ValueError(f'Unknown K-modes initializer {initialization!r}')
        return self.rows[centers]

    def fit(self, k, parameters):
        modes = self.initial_modes(k, parameters.initialization, parameters.seed)
        previous = None
        for _ in range(parameters.max_iter):
            distances = np.stack([simple_matching(self.rows, mode) for mode in modes], axis=1)
            labels = distances.argmin(axis=1)
            sizes = np.bincount(labels, minlength=k)
            residuals = distances[np.arange(len(labels)), labels]
            for empty in np.flatnonzero(sizes == 0):
                donor = int(np.argmax(np.where(sizes[labels] > 1, residuals, -1)))
                sizes[labels[donor]] -= 1
                sizes[empty] += 1
                labels[donor] = empty
            if np.array_equal(previous, labels):
                break
            previous = labels
            for cluster in range(k):
                counts = self.count_values(np.flatnonzero(labels == cluster))
                maxima = np.maximum.reduceat(counts, self.offsets)
                winners = np.where(counts == maxima[self.bin_column], self.bin_index, self.bin_count)
                first = np.minimum.reduceat(winners, self.offsets)
                modes[cluster] = [values[i - offset] for values, i, offset
                                  in zip(self.categories, first, self.offsets)]
        return labels

    def silhouette(self, labels, k):
        """Exact record-weighted silhouette using the same matching dissimilarity."""
        membership = (labels[:, None] == np.arange(k)) * self.weights[:, None]
        sizes = membership.sum(axis=0)
        sums = self.distance @ membership
        row = np.arange(len(labels))
        own_size = sizes[labels]
        within = sums[row, labels] / np.maximum(1, own_size - 1)
        other = sums / sizes
        other[row, labels] = np.inf
        between = other.min(axis=1)
        scale = np.maximum(within, between)
        scores = np.divide(between - within, scale, out=np.zeros_like(scale),
                           where=(scale > 0) & (own_size > 1))
        return float(np.average(scores, weights=self.weights))


def cluster_rows(rows, parameters):
    # §5.2: highest silhouette on [10, 20]; use the feasible edge on small logs.
    unique, inverse, weights = categorical_data(rows)
    upper = min(parameters.k_max, len(unique), len(rows) - 1)
    if upper < parameters.k_min:
        return inverse, len(unique), None
    model = KModes(unique, weights)
    best_score = -np.inf
    for k in range(parameters.k_min, upper + 1):
        labels = np.arange(k) if k == len(unique) else model.fit(k, parameters)
        score = model.silhouette(labels, k)
        if score > best_score:
            best_labels, best_k, best_score = labels, k, score
    return best_labels[inverse], best_k, best_score


def bits(flags):
    return int.from_bytes(np.packbits(flags, bitorder='little').tobytes(), 'little')


def relation_matches(left, right):
    return (left == right) & (left != 0) & (right != 0)


def match_predicates(filters, relations, column, hit):
    """Apply native K-LOG predicates to aligned or broadcast catalogue rows."""
    for i, value, positive in filters:
        hit &= (column(i) == value) == positive
    for i, j, positive in relations:
        left, right = column(i), column(j)
        hit &= (relation_matches(left, right) == positive) & (left != 0) & (right != 0)
    return hit


class OperationLog:
    def __init__(self, rows, relation_pairs, parameters):
        self.rows = rows
        self.parameters = parameters
        self.attribute_counts = [Counter(map(int, column)) for column in rows.T]
        self.relation_pairs = tuple(relation_pairs)
        self.relation_hits = np.array([relation_matches(rows[:, i], rows[:, j])
                                       for i, j in self.relation_pairs], dtype=bool)
        self.relation_counts = self.relation_hits.sum(axis=1) if self.relation_pairs else ()

    def extract(self, action, indices):
        if not len(indices):
            return (), None
        labels, k, silhouette = cluster_rows(self.rows[indices], self.parameters)
        rules = {self.extract_rule(action, indices[labels == c]) for c in range(k)}
        return tuple(sorted(rules, key=lambda r: r.key)), dict(k=k, silhouette=silhouette, rows=len(indices))

    def extract_rule(self, action, indices):
        # §4.4, Algorithms 1–2: strict frequency differences vs the access log.
        n, base = len(indices), len(self.rows)
        scale = n * base
        filters, relations = set(), set()
        for i, (column, counts) in enumerate(zip(self.rows[indices].T, self.attribute_counts)):
            cluster = Counter(map(int, column))
            for value, count in counts.items():
                delta = cluster[value] * base - count * n
                if delta > scale * self.parameters.positive_attribute:
                    filters.add((i, value, True))
                if -delta > scale * self.parameters.negative_attribute:
                    filters.add((i, value, False))
        if self.relation_pairs:
            differences = self.relation_hits[:, indices].sum(axis=1) * base - self.relation_counts * n
            for (i, j), delta in zip(self.relation_pairs, differences):
                if delta > scale * self.parameters.positive_relation:
                    relations.add((i, j, True))
                if -delta > scale * self.parameters.negative_relation:
                    relations.add((i, j, False))
        return Rule(action, frozenset(filters), frozenset(relations))


def similarity(left, right):
    # §4.5.1: one Jaccard over typed predicates and the operation.
    shared_action = left.action == right.action
    return (len(left.filters & right.filters) + len(left.relations & right.relations) + shared_action) / (
        len(left.filters | right.filters) + len(left.relations | right.relations) + 2 - shared_action)


class TrainingLog:
    def __init__(self, positives, negatives, positive_actions, negative_actions, relation_pairs, parameters):
        self.parameters = parameters
        self.rows = np.concatenate((positives, negatives))
        self.actions = np.asarray((*positive_actions, *negative_actions))
        self.positive_count, self.negative_count = len(positives), len(negatives)
        self.positive_mask = (1 << self.positive_count) - 1
        self.coverage = {}
        self.action_hit = {a: self.actions == a for a in sorted(set(positive_actions))}
        self.operations = {a: (np.flatnonzero(hit), OperationLog(self.rows[hit], relation_pairs, parameters))
                           for a, hit in self.action_hit.items()}
        # §3.3, Definition 17: one fully specified rule per distinct permitted tuple.
        self.wsc_max = max(1, sum(len(np.unique(self.rows[indices[indices < self.positive_count]], axis=0))
                                  for indices, _ in self.operations.values()) * self.rows.shape[1])

    def cover(self, rule):
        if rule not in self.coverage:
            hit = match_predicates(rule.filters, rule.relations, lambda i: self.rows[:, i],
                                   self.action_hit[rule.action].copy())
            self.coverage[rule] = bits(hit)
        return self.coverage[rule]

    def policy_cover(self, rules):
        covered = 0
        for rule in rules:
            covered |= self.cover(rule)
        return covered

    def quality(self, rules):
        # §3.3: relative precision/recall F-score and equally weighted DWSC.
        coverage = self.policy_cover(rules)
        tp_rate = (coverage & self.positive_mask).bit_count() / max(1, self.positive_count)
        fp_rate = (coverage >> self.positive_count).bit_count() / max(1, self.negative_count)
        if not tp_rate:
            return 0.
        precision = tp_rate / (tp_rate + fp_rate)
        f_score = 2 * precision * tp_rate / (precision + tp_rate)
        reduction = max(0., (self.wsc_max - sum(r.wsc for r in rules) + 1) / self.wsc_max)
        return 2 * f_score * reduction / (f_score + reduction)

    def extract(self, mask, phase, audit):
        rules = set()
        for action, (indices, log) in self.operations.items():
            local = np.flatnonzero([bool(mask >> int(i) & 1) for i in indices])
            patterns, stats = log.extract(action, local)
            rules.update(patterns)
            if stats is not None:
                audit['clustering'].append(dict(phase=phase, action=action, **stats))
        return rules

    def prune(self, policy):
        # §4.5.1, Algorithm 3: use the current policy as the quality baseline.
        current = self.quality(policy)
        while True:
            for left, right in combinations(sorted(policy, key=lambda r: r.key), 2):
                if similarity(left, right) <= self.parameters.similarity:
                    continue
                ql, qr = self.quality(policy - {left}), self.quality(policy - {right})
                if max(ql, qr) >= current:
                    removed, current = (left, ql) if ql >= qr else (right, qr)
                    policy = policy - {removed}
                    break
            else:
                return policy

    def refine(self, policy, patterns, *, false_positives):
        # §4.5.2, Algorithm 4: intersect filters for FN, append filters for FP.
        for pattern in sorted(patterns, key=lambda r: r.key):
            similar = {r for r in policy if r.action == pattern.action
                       and similarity(r, pattern) > self.parameters.similarity}
            if false_positives:
                replacement = {Rule(r.action, r.filters | pattern.filters, r.relations | pattern.relations)
                               for r in similar}
            elif similar:
                replacement = {Rule(r.action, r.filters & pattern.filters, r.relations & pattern.relations)
                               for r in similar}
            else:
                replacement = {pattern}
            policy = (policy - similar) | replacement
        return policy


def mine(positives, negatives, positive_actions, negative_actions, relation_pairs, parameters):
    """Return (singleton policy quality, rule) pairs in descending miner order."""
    if len(positives) != len(positive_actions) or len(negatives) != len(negative_actions):
        raise ValueError('Log rows and operations must align')
    audit = dict(clustering=[], extracted=0, pruned=0, refinement=[])
    if not len(positives):
        return [], audit
    log = TrainingLog(positives, negatives, positive_actions, negative_actions, relation_pairs, parameters)
    initial = log.extract(log.positive_mask, 'permit', audit)
    policy = log.prune(initial)
    audit.update(extracted=len(initial), pruned=len(initial) - len(policy))
    quality = log.quality(policy)
    while True:
        fn = log.positive_mask & ~log.policy_cover(policy)
        proposed = log.refine(policy, log.extract(fn, 'fn', audit), false_positives=False)
        fp = log.policy_cover(proposed) & ~log.positive_mask
        proposed = log.refine(proposed, log.extract(fp, 'fp', audit), false_positives=True)
        proposed = log.prune(proposed)
        candidate_quality = log.quality(proposed)
        audit['refinement'].append(dict(fn=fn.bit_count(), fp=fp.bit_count(), quality=candidate_quality,
                                        accepted=candidate_quality > quality))
        if candidate_quality <= quality:
            break
        policy, quality = proposed, candidate_quality
    ranked = sorted(((log.quality({rule}), rule) for rule in policy), key=lambda x: (-x[0], x[1].key))
    audit['quality'] = quality
    return ranked, audit
