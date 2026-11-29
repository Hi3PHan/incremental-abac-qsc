"""Paper-labelled mining backends. EWM-AHP is intentionally outside this module."""
from __future__ import annotations

from collections import defaultdict
from itertools import product
from time import perf_counter
from .evaluate import Evaluator, positions
from .graph import PatternIndex, system_edges
from .model import Atom, Label, Observation, Proposal, Rule


class EvidenceStore:
    def __init__(self,review_ttl=2):
        self.confirmed = {}
        self.observed = {}
        self.review_ttl=review_ttl

    def update(self, observations, now):
        for observation in observations:
            if observation.timestamp > now:
                raise ValueError('future evidence cannot be consumed')
            old = self.observed.get(observation.permission)
            if not old or old.timestamp <= observation.timestamp:
                self.observed[observation.permission] = observation
            if observation.confirmed_label != Label.UNKNOWN:
                if observation.provenance in {'simulated_reviewer','confirmed_review'} and observation.timestamp+self.review_ttl<=now:
                    continue
                previous = self.confirmed.get(observation.permission)
                if not previous or previous.timestamp <= observation.timestamp:
                    self.confirmed[observation.permission] = observation

    def bits(self, evaluator, complete_acl=False):
        positive = evaluator.permission_bits(o.permission for o in self.confirmed.values()
                                             if o.confirmed_label == Label.PERMIT and o.graph_version==evaluator.catalogue.graph_version)
        negative = (evaluator.all_bits & ~positive if complete_acl else
                    evaluator.permission_bits(o.permission for o in self.confirmed.values()
                                              if o.confirmed_label == Label.DENY and o.graph_version==evaluator.catalogue.graph_version))
        return positive, negative

    def expire(self, now, version, ttl=2):
        self.review_ttl=ttl
        self.confirmed = {p:o for p,o in self.confirmed.items()
                          if o.graph_version == version and
                          (o.provenance not in {'simulated_reviewer','confirmed_review'} or o.timestamp + ttl > now)}


def paths(catalogue, side, limit=3):
    roots = catalogue.users if side == 'subject' else catalogue.resources
    if catalogue.language == 'ABAC':
        return sorted({name for attrs in roots.values() for name in attrs})
    out = {'id', '__type__'}
    states = {(n['__type__'], '') for n in roots.values()}
    for depth in range(limit):
        following = set()
        for kind, prefix in states:
            out.add(prefix + 'id')
            for field, (target, _) in catalogue.fields(kind).items():
                path = prefix + field
                if target in catalogue.schema:
                    if depth + 1 < limit:
                        following.add((target, path + '.'))
                else:
                    out.add(path)
        states = following
    return sorted(out)


class BottomUpMiner:
    """Project extension inspired by Xu/ORAL seed-generalize-merge.

    This is not labelled as the authors' original implementation. Those run
    through isolated baseline adapters. No target rule reaches this backend.
    """
    implementation = 'project_extension_xu_oral_inspired'

    def __init__(self, catalogue, *, complete_acl=False, path_limit=3,
                 constraint_limit=6, legacy_cap=False, max_features=20000):
        self.evaluator = Evaluator(catalogue)
        self.store = EvidenceStore()
        self.complete_acl = complete_acl
        self.path_limit = path_limit
        self.constraint_limit = constraint_limit
        self.legacy_cap = legacy_cap
        self.max_features = max_features
        self.features = []
        self.rules = ()
        self.stats = {}
        self._catalogue_features_ready = False

    def generate_features(self):
        e = self.evaluator; c = e.catalogue
        all_paths = {side: paths(c, side, self.path_limit) for side in ('subject', 'resource')}
        atoms = []
        for side, ps in all_paths.items():
            for path in ps:
                vals = e.values(side, path)
                if path == '__type__':
                    kinds = {k for v in vals for k in c.ancestors(v)}
                    atoms.extend(Atom(side, path, 'isa', (v,)) for v in sorted(kinds))
                    continue
                if path in {'uid', 'rid', 'id'}:
                    continue  # identity constants are an explicit last-resort fallback
                unique = sorted({v for v in vals if v is not None}, key=repr)
                if any(isinstance(v, frozenset) for v in unique):
                    values = sorted({i for v in unique if isinstance(v, frozenset) for i in v}, key=repr)
                    atoms.extend(Atom(side, path, 'contains_all', (v,)) for v in values)
                else:
                    atoms.extend(Atom(side, path, 'in', (v,)) for v in unique)
        for left, right in product(all_paths['subject'], all_paths['resource']):
            if '__type__' in {left, right}:
                continue
            if c.language == 'ORAL2' and len(left.split('.')) + len(right.split('.')) > self.constraint_limit:
                continue
            lv = next((v for v in e.values('subject', left) if v is not None), None)
            rv = next((v for v in e.values('resource', right) if v is not None), None)
            if lv is None or rv is None:
                continue
            ls, rs = isinstance(lv, frozenset), isinstance(rv, frozenset)
            ops = (['eq', 'superset', 'subset'] if c.language == 'ORAL2' else ['superset', 'subset']) if ls and rs else ['contains'] if ls else ['elem_of'] if rs else ['eq']
            for op in ops:
                atom = Atom('constraint', left, op, other_path=right)
                if e.atom_pairs(atom):
                    atoms.append(atom)
        if len(atoms) > self.max_features:
            raise RuntimeError(f'explicit feature budget {self.max_features} exceeded: {len(atoms)}')
        self.features = sorted({a.key: a for a in atoms}.values(), key=lambda a: a.key)
        self._catalogue_features_ready = True

    def fit(self, observations, now=0):
        self.store = EvidenceStore(self.store.review_ttl)
        self.store.update(observations, now)
        return self._mine()

    def update(self, observations, catalogue=None, now=0, changed_fields=()):
        start = perf_counter()
        if catalogue is not None:
            self.evaluator.invalidate(catalogue, changed_fields)
            self._catalogue_features_ready = False
        self.store.update(observations, now)
        update_seconds = perf_counter() - start
        result = self._mine()
        self.stats['index_update_seconds'] = update_seconds
        return result

    def _mine(self):
        start = perf_counter()
        if not self._catalogue_features_ready:
            self.generate_features()
        e = self.evaluator
        positive, negative = self.store.bits(e, self.complete_acl)
        # Build the pair index once; action-specific training labels stay separate.
        pool = [(atom, e.atom_pairs(atom)) for atom in self.features]
        remaining = positive
        positive_pairs = {a: e.project_action(positive, a) for a in e.actions}
        negative_pairs = {a: e.project_action(negative, a) for a in e.actions}
        mined = []
        select_start = perf_counter()
        feature_seconds = select_start - start
        while remaining:
            seed = next(positions(remaining)); permission = e.permission(seed)
            pair_seed = seed // len(e.actions)
            action_bits = e.action_bits((permission[2],))
            ppairs, npairs = positive_pairs[permission[2]], negative_pairs[permission[2]]
            remaining_pairs = e.project_action(remaining, permission[2])
            available = [(a, bits) for a, bits in pool if bits & (1 << pair_seed)]
            # Singleton identity predicates make unexpressible targets visible as
            # identity-dependent output, rather than deleting them from evaluation.
            for side, path, value in [('subject', 'uid' if e.catalogue.language == 'ABAC' else 'id', permission[0]),
                                      ('resource', 'rid' if e.catalogue.language == 'ABAC' else 'id', permission[1])]:
                a = Atom(side, path, 'in', (value,)); available.append((a, e.atom_pairs(a)))
            selected = []
            if e.catalogue.language == 'ORAL2':
                selected.extend([Atom('subject','__type__','isa',(e.catalogue.users[permission[0]]['__type__'],)),
                                 Atom('resource','__type__','isa',(e.catalogue.resources[permission[1]]['__type__'],))])
            for side, required in [('subject', e.catalogue.required_subject), ('resource', e.catalogue.required_resource)]:
                for path in sorted(required):
                    value = e.catalogue.resolve(side, permission[0] if side == 'subject' else permission[1], path)
                    if value is not None:
                        selected.append(Atom(side, path, 'contains_all' if isinstance(value, frozenset) else 'in',
                                             tuple(sorted(value, key=repr)) if isinstance(value, frozenset) else (value,)))
            pairs = e.pair_all
            for atom in selected: pairs &= e.atom_pairs(atom)
            coverage = action_bits
            while (pairs & npairs) or not selected:
                candidates = []
                for atom, atom_pairs in available:
                    if atom in selected:
                        continue
                    if self.legacy_cap:
                        count = sum((a.side == 'constraint') == (atom.side == 'constraint') for a in selected if a.op != 'isa')
                        if count >= 2 and atom.op != 'isa':
                            continue
                    candidate_pairs = pairs & atom_pairs
                    if candidate_pairs == pairs and selected:
                        continue
                    p = (candidate_pairs & ppairs).bit_count(); n = (candidate_pairs & npairs).bit_count()
                    identity = atom.path in {'uid', 'rid', 'id'} and atom.side != 'constraint'
                    rule = Rule(tuple(selected + [atom]), frozenset({permission[2]}), e.catalogue.language)
                    # Known labels determine purity. Unobserved expansion is a
                    # complexity/risk signal, never an invented DENY label.
                    score = (p / (p + n) if p + n else 0, -int(identity),
                             (candidate_pairs & remaining_pairs).bit_count() / max(1, rule.wsc),
                             -candidate_pairs.bit_count(), -rule.wsc)
                    candidates.append((score, atom, candidate_pairs))
                if not candidates:
                    break
                best = min(candidates, key=lambda x: (tuple(-v for v in x[0]), x[1].key))
                _, atom, pairs = best
                selected.append(atom)
            coverage = e.expand_pairs(pairs) & action_bits
            if coverage & negative:
                remaining &= ~(1 << seed)
                continue
            # Preserve required author attributes and simplify redundant conjuncts.
            for atom in list(reversed(selected)):
                required = e.catalogue.required_subject if atom.side == 'subject' else e.catalogue.required_resource
                if atom.path in required or atom.op == 'isa':
                    continue
                trial = [a for a in selected if a != atom]
                if not trial:
                    continue
                rule = Rule(tuple(sorted(trial, key=lambda a: a.key)), frozenset({permission[2]}), e.catalogue.language)
                bits = e.rule(rule)
                if not (bits & negative) and (bits & positive).bit_count() / max(1, rule.wsc) >= (coverage & positive).bit_count() / max(1, Rule(tuple(selected), rule.actions, rule.language).wsc):
                    selected, coverage = trial, bits
            mined.append(Rule(tuple(sorted(selected, key=lambda a: a.key)), frozenset({permission[2]}), e.catalogue.language))
            remaining &= ~coverage
        # Identical conditions across actions are merged without changing semantics.
        merged = {}
        for rule in mined:
            key = rule.atoms
            merged.setdefault(key, set()).update(rule.actions)
        self.rules = tuple(sorted((Rule(atoms, frozenset(actions), e.catalogue.language)
                                   for atoms, actions in merged.items()), key=lambda r: r.key))
        predicted = e.policy(self.rules)
        self.stats = dict(feature_seconds=feature_seconds, mining_seconds=perf_counter() - select_start,
                          feature_count=len(pool), unrecovered_training_permissions=(positive & ~predicted).bit_count(),
                          implementation=self.implementation+('_cap_2_2_ablation' if self.legacy_cap else ''),
                          constraint_cap=2 if self.legacy_cap else None,static_cap=2 if self.legacy_cap else None)
        return self.rules

    def propose(self, deployed):
        old = {r.key: r for r in deployed}; new = {r.key: r for r in self.rules}
        removed = [r for k, r in old.items() if k not in new]
        added = [r for k, r in new.items() if k not in old]
        proposals = []
        for rule in added:
            match = next((r for r in removed if r.actions == rule.actions), None)
            if match:
                proposals.append(Proposal('replace', rule, match)); removed.remove(match)
            else:
                proposals.append(Proposal('add', rule))
        proposals.extend(Proposal('remove', previous=r) for r in removed)
        return proposals


class IyerPatternMiner(BottomUpMiner):
    implementation = 'reimplementation_iyer2019_authorization_algorithm'

    def __init__(self, catalogue, *, max_length=4, complete_acl=False, max_patterns=50000):
        self.evaluator = Evaluator(catalogue)
        self.store = EvidenceStore(); self.rules = (); self.stats = {}
        self.complete_acl = complete_acl
        start = perf_counter()
        self.index = PatternIndex(self.evaluator, max_length, max_patterns)
        self.preparation_seconds = perf_counter() - start

    def update(self, observations, catalogue=None, now=0, changed_fields=()):
        start = perf_counter()
        if catalogue is not None:
            self.evaluator.invalidate(catalogue, changed_fields)
            self.index.evaluator = self.evaluator
            self.index.update(system_edges(catalogue))
        self.store.update(observations, now)
        update_seconds = perf_counter() - start
        rules = self._mine()
        self.stats['index_update_seconds'] = update_seconds
        return rules

    def _mine(self):
        start = perf_counter(); e = self.evaluator
        positive, negative = self.store.bits(e, self.complete_acl)
        mined = []; unrecovered = 0; stalled_actions = []
        for action in e.actions:
            action_mask = e.action_bits((action,))
            p = e.project_action(positive, action); n = e.project_action(negative, action)
            patterns = sorted(self.index.coverage.items())
            patterns = [(pattern, bits) for pattern, bits in patterns if bits & p]
            while p:
                current_p, current_n = p, n
                selected = []; covered = e.pair_all
                while current_n:
                    candidates = []
                    for pattern, bits in patterns:
                        pp = (bits & current_p).bit_count(); nn = (bits & current_n).bit_count()
                        if not pp:
                            continue
                        # Literal Algorithm 1 ordering, including MAXIMAL path size.
                        candidates.append(((pp / (pp + nn), len(pattern), pp + nn), pattern, bits))
                    if not candidates:
                        break
                    _, pattern, bits = min(candidates, key=lambda x: (tuple(-v for v in x[0]), x[1]))
                    # Algorithm 1 does not remove selected/no-op patterns from R.
                    # Preserve its exact ordering; if it selects the same pattern
                    # again, the sublog cannot change and the literal loop would
                    # never terminate. Record that limitation instead of picking
                    # a lower-ranked pattern and claiming a faithful result.
                    if pattern in selected:
                        stalled_actions.append(dict(action=action, reason='repeated_best_pattern',
                                                    pattern=list(pattern), remaining_permits=current_p.bit_count(),
                                                    remaining_denies=current_n.bit_count()))
                        break
                    selected.append(pattern); covered &= bits
                    current_p &= bits; current_n &= bits
                if current_n or not current_p:
                    unrecovered += p.bit_count(); break
                mined.append(Rule((), frozenset({action}), 'PATH', tuple(sorted(selected))))
                p &= ~covered
        self.rules = tuple(mined)
        self.stats = dict(mining_seconds=perf_counter() - start,
                          graph_index_preparation_seconds=self.preparation_seconds,
                          pattern_count=len(self.index.coverage),
                          sources_rebuilt=self.index.last_sources_rebuilt,
                          unrecovered_training_permissions=unrecovered, implementation=self.implementation,
                          stalled_actions=stalled_actions,
                          graph_translation='schema_only_derivative')
        return self.rules
