"""Bounded graph-pattern mining with explicit deny-overrides exceptions.

Project adaptation inspired by Demirkiran/Masoumzadeh (CODASPY 2025), not a
reproduction: typed ORAL joins and primitive conditions replace edge sequences.
Only confirmed log labels are used. Unlogged requests stay UNKNOWN.
"""
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from time import perf_counter
import random

import numpy as np

from .model import Atom, Label
from .dtrm_rules import canonical_rule
from .dtrm_features import feature_cost
from .evaluate import Evaluator, encode
from .io import rule_json, rule_from_json
from .log_adapter import scoped_observations
from .relational_log import RowEvaluator, negate, type_guards
from .generalization_protocol import metrics
from .reporting import oral_rules_text


DEFAULTS = dict(reference_hops=3, primitive_length=3, join_length=7,
                max_features=20000, max_body=3, max_expansions=100000,
                max_candidates=6000, mixed_min_purity=.5)


def graph_paths(catalogue, root, hops):
    """All bounded schema walks, including alternative paths and repeated loops."""
    result = {}; states = [(root, '', False)]
    for depth in range(hops + 1):
        following = []
        for kind, prefix, many in states:
            result[prefix+'id'] = (kind, many, True)
            for field, (target, multiplicity) in sorted(catalogue.fields(kind).items()):
                path = prefix+field; multiple = many or multiplicity == 'many'
                if target in catalogue.schema:
                    if depth < hops: following.append((target, path+'.', multiple))
                else:
                    result[path] = (target, multiple, False)
        states = following
    return result


def graph_patterns(catalogue, subject_type, resource_type, config):
    specs = {side: graph_paths(catalogue, kind, config['reference_hops'])
             for side, kind in [('subject', subject_type), ('resource', resource_type)]}
    atoms = []
    for side, kind in [('subject', subject_type), ('resource', resource_type)]:
        entities = catalogue.users if side == 'subject' else catalogue.resources
        roots = [i for i, n in sorted(entities.items()) if n['__type__'] == kind]
        for path, (terminal, many, reference) in specs[side].items():
            if reference or len(path.split('.')) > config['primitive_length']: continue
            # Boolean constants follow the schema even when a value is absent.
            values = {False, True} if terminal == 'Boolean' else set()
            if terminal != 'Boolean':
                for identity in roots:
                    value = catalogue.resolve(side, identity, path)
                    values.update(value if isinstance(value, frozenset) else [] if value is None else [value])
            atoms.extend(Atom(side, path, 'contains_all' if many else 'in', (v,))
                         for v in sorted(values, key=repr))
    for left, (lt, lm, lr) in specs['subject'].items():
        if not lr: continue
        for right, (rt, rm, rr) in specs['resource'].items():
            if not rr or len(left.split('.'))+len(right.split('.')) > config['join_length']: continue
            if not set(catalogue.ancestors(lt)) & set(catalogue.ancestors(rt)): continue
            ops = ['eq', 'superset', 'subset'] if lm and rm else ['contains'] if lm else ['elem_of'] if rm else ['eq']
            atoms.extend(Atom('constraint', left, op, other_path=right) for op in ops)
    atoms = tuple(sorted(set(atoms), key=lambda a: a.key))
    if len(atoms) > config['max_features']: raise ValueError('public pattern dictionary exceeded bound')
    return atoms


class GraphPatternCache:
    def __init__(self, catalogue, config=None):
        self.catalogue = catalogue; self.config = dict(DEFAULTS, **(config or {}))
        self.features = {}; self.values = {}; self.row = RowEvaluator(catalogue)

    def matrix(self, key, observations):
        pair = key[:2]
        if pair not in self.features:
            self.features[pair] = graph_patterns(self.catalogue, *pair, self.config)
            self.values[pair] = {}
        atoms = self.features[pair]; cache = self.values[pair]
        for o in observations:
            request = o.permission[:2]
            if request not in cache:
                cache[request] = np.fromiter((self.row.atom(o.permission, a) for a in atoms),
                                            dtype=np.uint8, count=len(atoms))
        return atoms, np.vstack([cache[o.permission[:2]] for o in observations]) if atoms else np.empty((len(observations), 0), dtype=np.uint8)

    def columns(self, catalogue, key, observations, feature_mode, path_limit, constraint_limit, max_features):
        # A/B call this after copying the catalogue; both copies must be identical.
        if catalogue.schema != self.catalogue.schema: raise ValueError('schema changed')
        atoms, matrix = self.matrix(key, observations)
        return atoms, [matrix[:, j] for j in range(len(atoms))]


@dataclass(frozen=True)
class SignedPolicy:
    permit: tuple = ()
    deny: tuple = ()

    @property
    def wsc(self): return sum(r.wsc for r in (*self.permit, *self.deny))

    def bits(self, evaluator):
        return evaluator.policy(self.permit) & ~evaluator.policy(self.deny) & evaluator.all_bits

    def decision(self, row, request):
        return row.policy(request, self.permit) and not row.policy(request, self.deny)

    def document(self):
        return dict(format='negative-pattern-rebac-v1', combining='deny_overrides', default='DENY',
                    permit=[rule_json(r) for r in self.permit], deny=[rule_json(r) for r in self.deny])

    @classmethod
    def from_document(cls, doc):
        if doc['format'] != 'negative-pattern-rebac-v1' or doc['combining'] != 'deny_overrides' or doc['default'] != 'DENY':
            raise ValueError('unsupported signed policy semantics')
        return cls(tuple(rule_from_json(r) for r in doc['permit']), tuple(rule_from_json(r) for r in doc['deny']))


def candidate_catalogue(atoms, matrix, labels, guards, action, config):
    """Vertical support intersections; expand mixed patterns in breadth order.

    Cheapest representative per observed support is an explicit search bias.
    We retain the full raw dictionary for controls/collision diagnostics.
    """
    domain = (1 << len(labels))-1; positive = encode(labels); negative = domain ^ positive
    vectors = {}
    for j, atom in enumerate(atoms):
        mask = encode(matrix[:, j])
        for a, m in [(atom, mask), (negate(atom), domain ^ mask)]:
            if m in {0, domain}: continue
            if m not in vectors or (feature_cost(a, 'ORAL2'), a.key) < (feature_cost(vectors[m], 'ORAL2'), vectors[m].key): vectors[m] = a
    literals = sorted(((a, m) for m, a in vectors.items()), key=lambda x: (feature_cost(x[0], 'ORAL2'), x[0].key))
    catalogue = {}; expansions = 0; truncated = False
    def add(body, mask):
        rule = canonical_rule([*guards, *body], {action}, 'ORAL2')
        if mask not in catalogue or (rule.wsc, rule.key) < (catalogue[mask][0].wsc, catalogue[mask][0].key): catalogue[mask] = (rule, mask)
    if not negative and positive: add((), domain)
    frontier = [((), domain, 0)]
    for depth in range(1, config['max_body']+1):
        following = []
        for body, mask, start in frontier:
            for j in range(start, len(literals)):
                if expansions >= config['max_expansions'] or len(catalogue) >= config['max_candidates']:
                    truncated = True; break
                atom, support = literals[j]; expansions += 1; narrowed = mask & support
                if not narrowed or narrowed == mask: continue
                new_body = (*body, atom); add(new_body, narrowed)
                if narrowed & positive and narrowed & negative and depth < config['max_body']:
                    following.append((new_body, narrowed, j+1))
            if truncated: break
        if truncated: break
        frontier = following
        if not frontier: break
    groups = defaultdict(lambda: [0, 0])
    for i, label in enumerate(labels): groups[np.packbits(matrix[i], bitorder='little').tobytes()][int(label)] += 1
    collision = sum(p for n, p in groups.values() if n)
    dictionary_hash = hashlib.sha256(repr(tuple(a.key for a in atoms)).encode()).hexdigest()
    matrix_hash = hashlib.sha256(matrix.tobytes()+labels.tobytes()).hexdigest()
    return list(catalogue.values()), dict(expansions=expansions, truncated=truncated,
        candidates=len(catalogue), literal_support_representatives=len(literals),
        search_alias_policy='cheapest structural representative per observed support; not a version space',
        dictionary_sha256=dictionary_hash, matrix_sha256=matrix_hash,
        collision_positive_rows=collision, raw_features=len(atoms))


def greedy_exception_cover(candidates, positive, negative, allow_deny, min_purity):
    """Select a PERMIT and a pure-DENY cover of its confirmed contradictions.

    DENY candidates cannot cover any observed PERMIT in the partition. The
    objective is new positive support per incremental permit+exception WSC.
    No optimum or out-of-population precision guarantee is claimed.
    """
    deny_candidates = [(r, m) for r, m in candidates if m & negative and not m & positive]
    deny_union = 0
    for _, m in deny_candidates: deny_union |= m
    permit_candidates = []
    for r, m in candidates:
        p = m & positive; n = m & negative
        if not p: continue
        if n and (not allow_deny or n & ~deny_union or p.bit_count()/m.bit_count() < min_purity): continue
        permit_candidates.append((r, m))
    chosen_p = []; chosen_d = {}; covered_p = covered_d = 0; trace = []
    memo = {}
    def exceptions(required):
        if required in memo: return memo[required]
        left = required; result = []
        while left:
            best = min(((r.wsc/(m & left).bit_count(), r.wsc, r.key, r, m) for r, m in deny_candidates if m & left), default=None)
            if best is None: return None
            _, _, _, rule, support = best; result.append((rule, support)); left &= ~support
        memo[required] = result
        return result
    while True:
        best = None
        for rule, mask in permit_candidates:
            gain = (mask & positive & ~covered_p).bit_count()
            if not gain: continue
            required = mask & negative & ~covered_d
            extra = exceptions(required)
            if extra is None: continue
            cost = rule.wsc+sum(r.wsc for r, _ in extra)
            rank = (cost/gain, required.bit_count(), cost, rule.key)
            if best is None or rank < best[0]: best = (rank, rule, mask, extra)
        if best is None: break
        _, rule, mask, extra = best; chosen_p.append(rule); covered_p |= mask & positive
        for d, support in extra: chosen_d[d.key] = d; covered_d |= support
        trace.append(dict(positive_gain=(mask & positive).bit_count(), exceptions=len(extra), permit_wsc=rule.wsc))
    return chosen_p, list(chosen_d.values()), dict(uncovered_positive_rows=(positive & ~covered_p).bit_count(), cover_trace=trace)


def merge_rules(rules):
    merged = {}
    for rule in rules: merged.setdefault(rule.atoms, set()).update(rule.actions)
    return tuple(sorted((canonical_rule(a, acts, 'ORAL2') for a, acts in merged.items()), key=lambda r: r.key))


class NegativePatternMiner:
    def __init__(self, *, allow_deny=True, cache=None, **config):
        self.config = dict(DEFAULTS, **config)
        if set(self.config) != set(DEFAULTS): raise ValueError('unknown pattern mining option')
        if any(v <= 0 for v in self.config.values()) or self.config['mixed_min_purity'] > 1: raise ValueError('invalid bound')
        self.allow_deny = allow_deny; self.cache = cache; self.policy = SignedPolicy(); self.report = {}

    def fit(self, catalogue, events, *, catalogues=None):
        started = perf_counter(); self.catalogue = catalogue
        observations, scope = scoped_observations(events, catalogue, as_of=0, valid_from=0, policy_epoch='0')
        rows = [o for o in observations if o.confirmed_label != Label.UNKNOWN]
        groups = defaultdict(list)
        for o in rows:
            s, r, action = o.permission
            groups[(catalogue.users[s]['__type__'], catalogue.resources[r]['__type__'], action)].append(o)
        self.cache = self.cache or GraphPatternCache(catalogue, self.config)
        permits = []; denies = []; reports = []; mined = {} if catalogues is None else catalogues
        for key, items in sorted(groups.items()):
            labels = np.array([o.confirmed_label == Label.PERMIT for o in items], dtype=np.uint8)
            atoms, matrix = self.cache.matrix(key, items)
            if key not in mined:
                mined[key] = candidate_catalogue(atoms, matrix, labels, type_guards(catalogue, *key[:2]), key[2], self.config)
            candidates, info = mined[key]; positive = encode(labels); negative = ((1 << len(labels))-1) ^ positive
            p, d, cover = greedy_exception_cover(candidates, positive, negative, self.allow_deny, self.config['mixed_min_purity'])
            permits.extend(p); denies.extend(d); reports.append(dict(info, **cover, partition=key, rows=len(items), permits=int(labels.sum())))
        self.policy = SignedPolicy(merge_rules(permits), merge_rules(denies)); row = self.cache.row
        y = [o.confirmed_label == Label.PERMIT for o in rows]
        predicted = [self.policy.decision(row, o.permission) for o in rows]
        train = metrics(encode(predicted), encode(y), (1 << len(rows))-1)
        if train['fp']: raise ValueError('signed policy contradicted confirmed DENY')
        self.report = dict(implementation='bounded_graph_negative_pattern_mining_v1', allow_deny=self.allow_deny,
            config=self.config, scope=scope, training=train, training_requests=len(rows),
            status='incomplete' if train['fn'] else 'completed' if rows else 'insufficient_evidence',
            partitions=reports, permit_rules=len(self.policy.permit), deny_rules=len(self.policy.deny),
            rules=len(self.policy.permit)+len(self.policy.deny), wsc=self.policy.wsc,
            unlogged_labels_created=0, reference_policy_used=False, complete_acl_used=False,
            identity_constants_allowed=False, semantic_anchors_added=False,
            search_truncated_partitions=sum(r['truncated'] for r in reports),
            collision_positive_rows=sum(r['collision_positive_rows'] for r in reports), total_seconds=perf_counter()-started)
        return self.policy

    def export(self, folder):
        folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
        (folder/'policy.json').write_text(json.dumps(self.policy.document(), indent=2)+'\n')
        (folder/'permit.oral').write_text(oral_rules_text(self.policy.permit))
        (folder/'deny.oral').write_text(oral_rules_text(self.policy.deny))
        (folder/'report.json').write_text(json.dumps(self.report, indent=2)+'\n')
        restored = SignedPolicy.from_document(json.loads((folder/'policy.json').read_text()))
        if restored != self.policy: raise ValueError('signed policy export changed structure')


def select_challenges(catalogue, policy, pool, used, observations, *, seed, size=50, screen_size=8192):
    """50% predicted grants, 30% underobserved partitions, 20% random.

    Pools and predictions have no target/oracle labels. Screening is finite;
    missing categories fall back to random, recorded explicitly.
    """
    rng = random.Random(seed); row = RowEvaluator(catalogue)
    remaining = [tuple(r) for r in pool if tuple(r) not in used]
    screen = rng.sample(remaining, min(screen_size, len(remaining))); rng.shuffle(screen)
    known = defaultdict(int)
    def partition(r): return catalogue.users[r[0]]['__type__'], catalogue.resources[r[1]]['__type__'], r[2]
    for o in observations:
        if o.confirmed_label != Label.UNKNOWN: known[partition(o.permission)] += 1
    selected = rng.sample(remaining, min(len(remaining), round(.2*size))); chosen = set(selected)
    counts = dict(random=len(selected), grant_challenge=0, underobserved=0, fallback=0)
    grants = [r for r in screen if r not in chosen and policy.decision(row, r)]
    for r in grants[:round(.5*size)]: selected.append(r); chosen.add(r); counts['grant_challenge'] += 1
    exploration = sorted((r for r in screen if r not in chosen), key=lambda r: known[partition(r)])
    for r in exploration[:round(.3*size)]: selected.append(r); chosen.add(r); counts['underobserved'] += 1
    fallback = rng.sample([r for r in remaining if r not in chosen], min(size-len(selected), len(remaining)-len(selected)))
    selected.extend(fallback); counts['fallback'] = len(fallback)
    return selected, dict(counts, screened=len(screen), predicted_grants_in_screen=len(grants), remaining=len(remaining))
