"""Run one external K-LOG cell through the pinned flow-noise-stress worker."""
import argparse
import gzip
import hashlib
import importlib.util
import json
import signal
import sys
import time
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from functools import partial
from itertools import combinations
from pathlib import Path
from unittest.mock import patch

import numpy as np

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
sys.path.insert(1, str(BASE.parent))
import klog_whole as klog

_spec = importlib.util.spec_from_file_location('fns_worker', BASE.parents[1] / 'flow-noise-stress/worker.py')
fns = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fns)
from src.incremental import scope_pool
from src.incremental.models import Decision
from src.incremental import policy as policy_module, replay as replay_module

EXCLUDED = {'id', 'uid', 'rid'}
NATIVE_PROFILE = fns.profile_config
NATIVE_TAPE = fns.build_tape
NATIVE_OBSERVE = fns.observe
NATIVE_SEMANTICS = fns.semantics_factory
NATIVE_AUDIT = fns.audit_run
HANDLE = '__klog_native__'
RULE_COUNTS = ('raw', 'native_evaluated', 'conversion_dropped', 'empty_new_allow', 'demand_rejected',
               'cardinality_rejected', 'graph_rejected', 'cap_dropped', 'pool')


def miner_order(pool, *args, **kwargs):
    return list(pool)


@contextmanager
def observe_static(engine):
    # The pinned observer installs its own AHP rank hook when entered.
    with NATIVE_OBSERVE(engine):
        fns.pipeline_module.rank_candidates = miner_order
        yield


def values(value):
    if value is None:
        return ()
    if isinstance(value, (list, set, frozenset, tuple)):
        return tuple(sorted(str(x) for x in value))
    return (str(value),)


@dataclass(frozen=True)
class Feature:
    side: str
    name: str
    domain: tuple[str, ...]
    indicator: str | None = None


class Encoder:
    def __init__(self, users, objects):
        catalogues = {'s': users, 'o': objects}
        schema = defaultdict(set)
        multi = set()
        for side, entities in catalogues.items():
            for attrs in entities.values():
                for name, value in attrs.items():
                    if name.lower() in EXCLUDED:
                        continue
                    if isinstance(value, (list, set, frozenset, tuple)):
                        multi.add((side, name))
                    schema[side, name].update(values(value))
        domains = {k: tuple(sorted(v)) for k, v in sorted(schema.items())}
        codes = {v: i for i, v in enumerate(sorted(set().union(*schema.values())), 3)}
        self.features = []
        self.ids, self.offsets, self.columns = {}, {}, {}
        for side, entities in catalogues.items():
            self.offsets[side] = len(self.features)
            self.ids[side] = {identity: i for i, identity in enumerate(entities)}
            # Same incidence encoding as the template, with no fixed-width cap.
            predicates = [(name, v) for (s, name), domain in domains.items() if s == side for v in domain]
            bit_index = {predicate: i for i, predicate in enumerate(predicates)}
            masks = [sum(1 << bit_index[name, v] for name, actual in attrs.items()
                         if name.lower() not in EXCLUDED for v in set(values(actual))) for attrs in entities.values()]
            hits = {(name, v): np.array([bool(m >> i & 1) for m in masks]) for (name, v), i in bit_index.items()}
            columns = []
            for (s, name), domain in domains.items():
                if s != side:
                    continue
                if (side, name) in multi:
                    known = np.array([attrs.get(name) is not None for attrs in entities.values()])
                    for v in domain:
                        self.features.append(Feature(side, name, domain, v))
                        columns.append(np.where(known, 1 + hits[name, v], 0))
                else:
                    self.features.append(Feature(side, name, domain))
                    column = np.zeros(len(entities), dtype=np.int32)
                    for v in domain:
                        column[hits[name, v]] = codes[v]
                    columns.append(column)
            self.columns[side] = (np.stack(columns, axis=1) if columns
                                  else np.empty((len(entities), 0), dtype=np.int32))

        # §2.1 Definition 5: only compare features from attributes with a shared range.
        compatible = defaultdict(list)
        for i, f in enumerate(self.features):
            if f.domain:
                compatible[f.domain, f.indicator].append(i)
        self.relations = tuple(sorted(pair for group in compatible.values() for pair in combinations(group, 2)))

    def rows(self, permissions):
        users, objects = ([self.ids['s'][u] for u, _, _ in permissions],
                          [self.ids['o'][o] for _, o, _ in permissions])
        return np.concatenate((self.columns['s'][users], self.columns['o'][objects]), axis=1)

    def column(self, i):
        side = self.features[i].side
        return self.columns[side][:, i - self.offsets[side]]

    def native_cover(self, rule):
        """Evaluate the full catalogue, factoring out one-side predicates."""
        rows, cross = {}, []
        for i, j, positive in rule.relations:
            if self.features[i].side != self.features[j].side:
                cross.append((i, j, positive))
        for side in ('s', 'o'):
            filters = [p for p in rule.filters if self.features[p[0]].side == side]
            relations = [p for p in rule.relations
                         if self.features[p[0]].side == self.features[p[1]].side == side]
            rows[side] = np.flatnonzero(klog.match_predicates(
                filters, relations, self.column, np.ones(len(self.ids[side]), dtype=bool)))

        def column(i):
            side = self.features[i].side
            values = self.column(i)[rows[side]]
            return values[:, None] if side == 's' else values[None, :]

        subjects, objects = map(tuple, (self.ids['s'], self.ids['o']))
        if not cross:
            return {(subjects[u], objects[o], rule.action) for u in rows['s'] for o in rows['o']}
        hit = klog.match_predicates((), cross, column, np.ones((len(rows['s']), len(rows['o'])), dtype=bool))
        us, os = np.nonzero(hit)
        return {(subjects[rows['s'][u]], objects[rows['o'][o]], rule.action) for u, o in zip(us, os)}

    def recompute_cover(self, rule):
        """Readback over aligned Cartesian rows, independent of scope factoring."""
        subjects, objects = map(tuple, (self.ids['s'], self.ids['o']))
        cover = set()
        width = len(objects)
        for start in range(0, len(subjects) * width, 16384):
            us, os = np.divmod(np.arange(start, min(start + 16384, len(subjects) * width)), width)

            def column(i):
                return self.column(i)[us if self.features[i].side == 's' else os]

            hit = klog.match_predicates(rule.filters, rule.relations, column, np.ones(len(us), dtype=bool))
            cover.update((subjects[u], objects[o], rule.action) for u, o in zip(us[hit], os[hit]))
        return cover


def native_handle(rule):
    syntax = json.dumps(rule.key, separators=(',', ':'))
    identity = 'klog:' + hashlib.sha256(syntax.encode()).hexdigest()
    # Review copies the conditions into the accepted policy rule.
    return fns.PolicyRule(identity, ((HANDLE, frozenset({syntax})),), (), frozenset({rule.action}),
                          source='external-klog')


def is_native(rule):
    return bool(rule.subject_conditions and rule.subject_conditions[0][0] == HANDLE)


def decode_native(rule):
    syntax, = rule.subject_conditions[0][1]
    action, filters, relations = json.loads(syntax)
    return klog.Rule(action, frozenset(map(tuple, filters)), frozenset(map(tuple, relations)))


def catalogue_authorization(permissions, users, objects):
    subjects = {id(attrs): u for u, attrs in users.items()}
    resources = {id(attrs): o for o, attrs in objects.items()}

    def evaluate(rules, subject, resource, action):
        permission = (subjects[id(subject)], resources[id(resource)], action)
        matched = tuple(r.rule_id for r in rules
                        if (permission in permissions[r.canonical_key] if is_native(r)
                            else policy_module.rule_matches(r, subject, resource, action)))
        return (Decision.PERMIT if matched else Decision.DENY), matched

    return evaluate


class NativeCache(fns.SemanticCache):
    def __init__(self, permissions, maxsize=512):
        super().__init__(maxsize)
        self.permissions = permissions

    def rule(self, rule, users, objects, entity_version=0):
        if is_native(rule):
            return self.permissions[rule.canonical_key]
        return super().rule(rule, users, objects, entity_version)


def digest(permissions):
    return hashlib.sha256(json.dumps(sorted(permissions), separators=(',', ':')).encode()).hexdigest()


class Generation:
    def __init__(self, parameters, cap, progress):
        self.parameters, self.cap, self.progress = parameters, cap, progress
        self.denied = {}
        self.log = []
        self.encoder = None
        self.catalogue = None
        self.permissions = {}

    def pool(self, biclique_index, graph_store, users, objects, current_rules, active_demand_records,
             current_batch, config, semantic_cache=None, diagnostics=None, *, promoted_records=(),
             mode='m0', risk_limit=1., trace=False, costs=None, allow_single_subject_multi_object=False):
        self.progress.update(stage='mining', batch=current_batch)
        if self.encoder is None:
            self.encoder = Encoder(users, objects)
            self.catalogue = users, objects
        cache = semantic_cache
        before = cache.policy(current_rules, users, objects)
        promoted, active = list(promoted_records), list(active_demand_records)
        pos = {r.request.permission for r in promoted}
        active_permissions = {r.request.permission for r in active}
        promoted_ids = {r.request.request_id for r in promoted}
        assert all(r.decision is Decision.DENY and r.request.batch_id <= current_batch for r in promoted)
        assert all(self.denied[r.request.request_id] == (r.request.batch_id, r.request.permission) for r in promoted)
        assert all(batch <= current_batch for batch, _ in self.denied.values())
        assert {r.request.request_id for r in active} <= promoted_ids
        neg = {p for _, p in self.denied.values()} - pos - before
        assert not (pos & neg or neg & before)
        positive, negative = sorted(pos), sorted(neg)
        ranked, mining = klog.mine(self.encoder.rows(positive), self.encoder.rows(negative),
                                 tuple(a for _, _, a in positive), tuple(a for _, _, a in negative),
                                 self.encoder.relations, self.parameters)

        self.progress['stage'] = 'candidate adapter'
        counters = Counter({name: 0 for name in RULE_COUNTS})
        counters['raw'] = len(ranked)
        candidates, ordering = [], []
        for quality, mined in ranked:
            cover = self.encoder.native_cover(mined)
            counters['native_evaluated'] += 1
            new = cover - before
            if not new:
                counters['empty_new_allow'] += 1
                continue
            if not (new & active_permissions):
                counters['demand_rejected'] += 1
                continue
            evidence = pos & cover
            subjects = {u for u, _, _ in evidence}
            resources = {o for _, o, _ in evidence}
            if not (len(subjects) >= 2 or (allow_single_subject_multi_object and len(subjects) == 1
                                           and len(resources) >= 2)):
                counters['cardinality_rejected'] += 1
                continue
            rule = native_handle(mined)
            registered = rule.canonical_key in self.permissions
            if registered:
                assert self.permissions[rule.canonical_key] == cover
            else:
                self.permissions[rule.canonical_key] = cover
            exported = dict(rule=asdict(rule), evidence_permissions=sorted(evidence), new_allow_count=len(new),
                            expansion_risk=len(new - active_permissions) / len(new))
            exported['rule']['constraints'] = [asdict(c) for c in rule.constraints]
            try:
                candidate, _, _, _ = scope_pool.adapt(
                    exported, graph_store, users, objects, current_rules, promoted, active, current_batch, cache,
                    before, allow_single_subject_multi_object=allow_single_subject_multi_object)
            except AssertionError as exc:
                if str(exc) != 'Adapter graph evidence differs from promoted event IDs':
                    raise
                if not registered:
                    del self.permissions[rule.canonical_key]
                counters['graph_rejected'] += 1
                continue
            if len(candidates) == self.cap:
                if not registered:
                    del self.permissions[rule.canonical_key]
                counters['cap_dropped'] += 1
                continue
            candidate.wsc = float(mined.wsc)
            candidate.complexity = min(1., mined.wsc / 10.)
            candidates.append(candidate)
            ordering.append(dict(candidate_id=candidate.candidate_id, training_quality=quality, native_wsc=mined.wsc))
        counters['pool'] = len(candidates)
        assert counters['raw'] == counters['native_evaluated'] == sum(counters[k] for k in RULE_COUNTS[2:])
        self.log.append(dict(batch=current_batch, **counters, input=dict(positives=len(pos), negatives=len(neg),
            seen_deny_events=len(self.denied), promoted_events=len(promoted_ids),
            positive_sha256=digest(pos), negative_sha256=digest(neg)), miner=mining, order=ordering))
        if diagnostics is not None:
            diagnostics.update(external_generator='Karimi et al. K-LOG', external_counters=dict(counters))
        self.progress['stage'] = 'review / evaluation'
        return candidates


def audit_generation(out, generation, arm):
    with gzip.open(out / 'operational_trace.json.gz', 'rt') as f:
        frames = json.load(f)
    with gzip.open(out / 'evaluation_reference.json.gz', 'rt') as f:
        catalogue = json.load(f)
    snapshots = json.loads((out / 'batch_policies.json').read_text())
    users, objects = catalogue['users'], catalogue['objects']
    live_users, live_objects = generation.catalogue
    semantics = NATIVE_SEMANTICS(users, objects)
    before = semantics(catalogue['initial_policy'])
    cache = NativeCache(generation.permissions)
    encoder = Encoder(users, objects)
    verified, counts = {}, []
    seen_denied, promoted = {}, set()
    assert len(frames) == len(generation.log) == len(snapshots) == 8
    for frame, batch_log, deployed in zip(frames, generation.log, snapshots):
        batch = frame['batch_id']
        assert batch == batch_log['batch']
        for r in frame['records']:
            assert r['batch'] == batch
            permission = tuple(r['permission'])
            assert (r['decision'] == Decision.PERMIT.value) == (permission in before)
            if r['decision'] == Decision.DENY.value:
                seen_denied[r['id']] = permission
        promoted.update(frame['promoted'])
        assert promoted <= seen_denied.keys()
        pos = {seen_denied[r] for r in promoted}
        neg = set(seen_denied.values()) - pos - before
        assert batch_log['input'] == dict(positives=len(pos), negatives=len(neg),
            seen_deny_events=len(seen_denied), promoted_events=len(promoted),
            positive_sha256=digest(pos), negative_sha256=digest(neg))
        order = [r['candidate_id'] for r in batch_log['order']]
        shortlist = [r['candidate_id'] for r in frame['candidates']]
        assert sorted(order) == sorted(shortlist), f'Candidate set mismatch at batch {batch}'
        quality = [r['training_quality'] for r in batch_log['order']]
        assert all(a >= b for a, b in zip(quality, quality[1:]))
        if arm == 'KLOG-S':
            assert order == shortlist, f'Static K-LOG shortlist mismatch at batch {batch}'
            expected = [i for i in order[:10] if frame['outcomes'].get(i) != 'risk_filtered']
            assert expected == frame['review_order'], f'Static K-LOG order mismatch at batch {batch}'
        assert len(frame['review_order']) <= 10
        candidates = {r['candidate_id']: fns.rule(r['rule']) for r in frame['candidates']}
        approved = [i for i in frame['review_order'] if frame['outcomes'][i] == 'approved']
        counts.append(len(approved))
        for identity in approved:
            rule = candidates[identity]
            native = decode_native(rule)
            assert rule.canonical_key == native_handle(native).canonical_key
            recomputed = encoder.recompute_cover(native)
            assert recomputed == cache.rule(rule, live_users, live_objects), (batch, identity)
            verified[rule.canonical_key] = recomputed
            before |= recomputed
        deployed_rules = [fns.rule(r) for r in deployed]
        independent = semantics([r for r, rule in zip(deployed, deployed_rules) if not is_native(rule)])
        for rule in deployed_rules:
            if is_native(rule):
                independent.update(verified[rule.canonical_key])
        assert before == independent == cache.policy(deployed_rules, live_users, live_objects), batch
    leakage = dict(status='passed', batches=len(frames), inputs='reconstructed from operational trace and prior policy',
                   chronological=True, positives_promoted_only=True, negatives_seen_unpromoted_uncovered_only=True,
                   miner_receives='categorical rows, operation, class membership, public relation schema, fixed parameters',
                   truth_inputs=0, static_top_k_checked=arm == 'KLOG-S')
    native_audit = dict(status='passed', approved_rules_checked=sum(counts), approved_by_batch=counts,
                        policy_snapshots_checked=len(snapshots), operational_decisions_checked=sum(
                            len(frame['records']) for frame in frames))
    return leakage, native_audit


class CellTimeout(TimeoutError):
    pass


def timeout_handler(signum, frame):
    raise CellTimeout('Worker exceeded the fixed wall-time limit')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--spec', required=True)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    spec = json.loads(args.spec)
    assert spec['kind'] == 'full' and spec['scenario'] == 'clean'
    assert (spec['arm'], spec['method']) in (('KLOG-S', 'M0'), ('KLOG-Q', 'QSC'))
    lock_bytes = (BASE / 'study_lock.json').read_bytes()
    assert hashlib.sha256(lock_bytes).hexdigest() == spec['study_lock_sha256']
    lock = json.loads(lock_bytes)
    locked = lock['source']['own']
    for name in ('worker.py', 'klog_whole.py', 'design.json'):
        assert hashlib.sha256((BASE / name).read_bytes()).hexdigest() == locked[name], f'Worker refused unlocked source: {name}'
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    fns.write(out / 'spec.json', spec)
    design = json.loads((BASE / 'design.json').read_text())
    assert lock['design_version'] == design['version'] == spec['design_version']
    assert spec['seed'] in design['phases'][spec['kind']]['seeds']
    parameters = klog.Parameters(**design['miner_parameters'])
    progress = dict(stage='initializing engine', batch=None, request_sha256=None)
    generation = Generation(parameters, design['candidate_cap'], progress)
    new_cache = partial(NativeCache, generation.permissions)

    class Recording(fns.IncrementalExperiment):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.semantic_cache = new_cache()
            self.evaluation_semantic_cache = new_cache()
            self.reviewer_semantic_cache = new_cache()
            replay_module.evaluate_policy = catalogue_authorization(
                generation.permissions, self.scenario.users, self.scenario.objects)
            native = self.triage.process

            def process(records, **triage_args):
                for record in records:
                    assert record.decision is Decision.DENY
                    request = record.request
                    generation.denied[request.request_id] = (request.batch_id, request.permission)
                return native(records, **triage_args)

            self.triage.process = process

        def _active_demand_records(self):
            current = self._policy_semantics(self.current_rules)
            return [record for record in self.promoted_records.values() if record.request.permission not in current]

    def arm_profile(dataset, profile):
        config = NATIVE_PROFILE(dataset, profile)
        if spec['arm'] == 'KLOG-S':
            config.update(compress_rejection_reviews=False, review_selection_mode='ahp_global',
                          candidate_pool_mode='m0', q_single_subject_multi_object=False, budget_aware_review=False)
        return config

    def build_tape(*a, **kw):
        tape = NATIVE_TAPE(*a, **kw)
        progress['request_sha256'] = fns.tape_hash(tape)
        progress['stage'] = 'engine before candidate generation'
        return tape

    def semantics_factory(users, objects):
        ordinary = NATIVE_SEMANTICS(users, objects)
        cache = new_cache()

        def policy(records):
            decoded = [fns.rule(r) for r in records]
            permissions = ordinary([r for r, rule in zip(records, decoded) if not is_native(rule)])
            for rule in decoded:
                if is_native(rule):
                    permissions.update(cache.rule(rule, users, objects))
            return permissions

        return policy

    def audit_run(*args):
        # The pinned audit imports its own cache for independent reviewer readback.
        with patch.object(policy_module, 'SemanticCache', new_cache):
            return NATIVE_AUDIT(*args)

    fns.profile_config = arm_profile
    fns.build_tape = build_tape
    fns.IncrementalExperiment = Recording
    fns.SemanticCache = new_cache
    fns.semantics_factory = semantics_factory
    fns.audit_run = audit_run
    fns.pipeline_module.generate_pool = generation.pool
    # Keep the pinned feature adapter and give its parser the worker's existing constraint-aware loader.
    scope_pool.parse_rule = fns.rule
    if spec['arm'] == 'KLOG-S':
        fns.observe = observe_static

    limit = design['timeout_seconds_per_cell']
    start = time.perf_counter()
    signal.signal(signal.SIGALRM, timeout_handler)
    signal.setitimer(signal.ITIMER_REAL, limit)
    try:
        fns.run(spec, out)
        progress['stage'] = 'leakage and review audit'
        summary = json.loads((out / 'summary.json').read_text())
        assert summary['request_sha256'] == progress['request_sha256']
        leakage, native_audit = audit_generation(out, generation, spec['arm'])
        assert native_audit['approved_rules_checked'] == summary['metrics']['actual_approved']
        fns.write(out / 'external_generation.json', generation.log)
        fns.write(out / 'leakage_audit.json', leakage)
        fns.write(out / 'native_semantics_audit.json', native_audit)
        summary['wall_seconds'] = time.perf_counter() - start
        summary['artifact_hashes'] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                     for p in sorted(out.iterdir()) if p.is_file() and p.name != 'summary.json'}
        fns.write(out / 'summary.json', summary)
    except CellTimeout as exc:
        fns.write(out / 'external_generation.json', generation.log)
        fns.write(out / 'summary.json', dict(**spec, status='timeout', reason=str(exc), timeout_seconds=limit,
                  completed_generation_batches=len(generation.log), wall_seconds=time.perf_counter() - start,
                  **progress))
    except (AssertionError, ValueError, TypeError, RuntimeError, OSError, KeyError) as exc:
        fns.write(out / 'failure.json', dict(type=type(exc).__name__, reason=str(exc), **progress))
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


if __name__ == '__main__':
    main()
