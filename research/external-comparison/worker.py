"""Per-batch author Xu-Stoller miner with the pinned whole-NewAllow reviewer.

Native rules remain indivisible proposals. NativeCache is a lossless language
bridge, not a new learner: independently evaluated native semantics must equal
the author's Java evaluator for EVERY emitted rule before it can be reviewed.
"""
from pathlib import Path
from dataclasses import asdict
from collections import Counter
from copy import deepcopy
import argparse, gzip, hashlib, json, math, subprocess, sys, time

BASE = Path(__file__).resolve().parent
PROJECT = BASE.parents[1]
ROOT = PROJECT.parent
OUT = ROOT/'reviews/external-comparison-20261103'
sys.path[:0] = [str(PROJECT/'vendor/qsc_v1'), str(PROJECT/'src/qsc'),
                str(BASE.parent/'flow-end-to-end')]
from contract import verify_runtime, profile_config, dataset_path
from src.incremental.evolution import EvolutionScenario, EvolutionConfig
from src.incremental.replay import build_tape, tape_hash
from src.incremental.policy import PolicyRule, SemanticCache
from src.incremental.models import Candidate, AuthorizationRequest, AuthorizationDecisionRecord, Decision
from src.incremental.triage import DeniedDecisionTriage, TriageConfig
from src.incremental.candidates import CandidateConfig, rank_candidates
from src.incremental.weighting import WeightCalibrator
from src.incremental.review import oracle_review
from semantics import semantics_factory


def serial(x):
    if isinstance(x, (set, frozenset)): return sorted(x)
    raise TypeError(type(x).__name__)


def write(path, value):
    path.write_text(json.dumps(value, indent=2, default=serial))


def gz(path, value):
    with gzip.GzipFile(filename=str(path), mode='wb', mtime=0) as f:
        f.write(json.dumps(value, sort_keys=True, default=serial).encode())


def native_semantics(rule, users, objects):
    """Independent evaluation of the author's complete flat ABAC language."""
    def matches(atoms, attrs):
        for a in atoms:
            v = attrs.get(a['path'])
            if v is None: return False
            if a['op'] == 'in':
                if isinstance(v, (set, frozenset, list)): raise ValueError('scalar/set mismatch')
                if v not in a['value']: return False
            elif a['op'] == 'superset_any':
                if not isinstance(v, (set, frozenset, list)): raise ValueError('set/scalar mismatch')
                if not any(set(v) >= set(term['set']) for term in a['value']): return False
            else: raise ValueError(a['op'])
        return True
    def related(a, u, o):
        x, y = u.get(a['path']), o.get(a['other_path'])
        if x is None or y is None: return False
        seq = lambda v: set(v) if isinstance(v, (set, frozenset, list)) else {v}
        if a['op'] == 'eq': return x == y
        if a['op'] == 'contains': return y in seq(x)
        if a['op'] == 'elem_of': return x in seq(y)
        if a['op'] == 'superset': return seq(x) >= seq(y)
        if a['op'] == 'subset': return seq(x) <= seq(y)
        raise ValueError(a['op'])
    ua = [a for a in rule['atoms'] if a['side'] == 'subject']
    ra = [a for a in rule['atoms'] if a['side'] == 'resource']
    rel = [a for a in rule['atoms'] if a['side'] == 'constraint']
    us = [(i, u) for i, u in users.items() if matches(ua, u)]
    obs = [(i, o) for i, o in objects.items() if matches(ra, o)]
    return {(i, j, a) for i, u in us for j, o in obs
            if all(related(c, u, o) for c in rel) for a in rule['actions']}


class NativeCache(SemanticCache):
    def __init__(self):
        super().__init__()
        self.native = {}

    def rule(self, rule, users, objects, entity_version=0):
        if rule.canonical_key in self.native:
            return self.native[rule.canonical_key]
        return super().rule(rule, users, objects, entity_version)


def catalogue_file(path, users, objects):
    import re
    token = re.compile(r'^[A-Za-z0-9_:.@/\-]+$')
    def safe(x):
        x = str(x)
        if not token.fullmatch(x): raise ValueError(f'Unsafe author token {x!r}')
        return x
    lines = []
    for kind, entities, idattr in [('userAttrib', users, 'uid'), ('resourceAttrib', objects, 'rid')]:
        for identity, attrs in sorted(entities.items()):
            values = []
            for k, v in sorted(attrs.items()):
                if k == idattr: continue
                if isinstance(v, (set, frozenset)):
                    v = '{'+' '.join(safe(x) for x in sorted(v))+'}'
                else: v = safe(v)
                values.append(safe(k)+'='+v)
            lines.append(kind+'('+safe(identity)+(', '+', '.join(values) if values else '')+')')
    path.write_text('\n'.join(lines)+'\n')


def mine(folder, catalogue, promoted, users, objects, cache, method):
    counts = Counter(r.request.permission for r in promoted.values())
    folder.mkdir()
    log = folder/'evidence.tsv'
    log.write_text(''.join(f'{u}\t{o}\t{a}\t{n}\n' for (u, o, a), n in sorted(counts.items())))
    if not counts:
        write(folder/'empty.json', dict(rules=0, reason='no promoted evidence'))
        return [], {}, 0.
    prefix = folder/'author'
    acl = method == 'XS-ACL-AHP'
    command = [str(PROJECT/'.research-runtime/java/jdk-17.0.16+8/bin/java'),
               '-Xmx2g', '-cp', str(OUT/('classes_acl' if acl else 'classes')),
               'BatchAclBridge' if acl else 'BatchLogBridge', str(catalogue), str(log), str(prefix)]
    with (folder/'java.log').open('w') as f:
        p = subprocess.run(command, stdout=f, stderr=subprocess.STDOUT, timeout=180)
    if p.returncode: raise RuntimeError(f'Author miner failed: {folder}')
    natives = json.loads(prefix.with_suffix('.native.json').read_text())
    exported = json.loads(prefix.with_suffix('.semantics.json').read_text())
    assert len(natives) == len(exported['rules'])
    result, metadata = [], {}
    for native, record in zip(natives, exported['rules']):
        # Canonical serialization affects ties only; the native language is preserved.
        native['atoms'] = sorted(native['atoms'], key=lambda a: json.dumps(a, sort_keys=True))
        syntax = json.dumps(native, sort_keys=True)
        identity = 'xs:'+hashlib.sha256(syntax.encode()).hexdigest()
        handle = PolicyRule(identity, (('__native_ABAC__', frozenset({syntax})),), (),
                            frozenset(native['actions']), source='external')
        cover = native_semantics(native, users, objects)
        author_cover = set(map(tuple, record['permissions']))
        assert cover == author_cover, ('Native semantic mismatch', folder, record['text'],
                                       len(cover-author_cover), len(author_cover-cover))
        if handle.canonical_key in cache.native: assert cache.native[handle.canonical_key] == cover
        cache.native[handle.canonical_key] = cover
        metadata[identity] = dict(native=native, text=record['text'], wsc=record['wsc'])
        result.append(handle)
    if acl:
        assert set().union(*(cache.rule(r,users,objects) for r in result)) == set(counts), 'ACL learner did not reconstruct its evidence relation'
    write(folder/'semantic_check.json', dict(passed=True, rules=len(result)))
    return result, metadata, exported['seconds']


def run(spec, out):
    verify_runtime()
    ds, seed, strategy, method = (spec[k] for k in ('dataset', 'seed', 'strategy', 'method'))
    assert method in ('XS-AHP', 'XS-ACL-AHP')
    cfg = profile_config(ds)
    scenario = EvolutionScenario.from_abac_file(dataset_path(ds),
        EvolutionConfig(total_batches=8, requests_per_batch=120, seed=seed),
        holdout_count=2, holdout_strategy=strategy, holdout_seed=seed+50000)
    tape = build_tape(scenario, 960)
    users, objects = scenario.users, scenario.objects
    sem = semantics_factory(users, objects)
    current_rules = scenario.initial_policy()
    initial = sem(json.loads(json.dumps([asdict(r) for r in current_rules], default=serial)))
    cache = NativeCache()
    triage = DeniedDecisionTriage(TriageConfig(**cfg['triage']))
    candidate_cfg = CandidateConfig(**cfg['candidate'])
    # Same calibration and ranking routine as the pinned engine.
    cc = candidate_cfg
    calibrator = WeightCalibrator(mode=cc.scoring_mode, pairwise_matrix=cc.ahp_pairwise_matrix,
        lam=cc.weight_lambda, criterion_types=('benefit',)*5, warmup_batches=cc.warmup_batches,
        recalibration_interval=cc.recalibration_interval, consistency_threshold=cc.ahp_consistency_threshold,
        on_inconsistent=cc.ahp_on_inconsistent)
    catalogue = out/'catalogue.abac'
    catalogue_file(catalogue, users, objects)
    write(out/'config.json', cfg)
    # The miner receives only catalogue.abac and cumulative evidence.tsv, never this tape.
    gz(out/'tape.json.gz', tape)
    promoted, archive, frames, snapshots, batch_metrics = {}, {}, [], [], []
    targets = []
    for change in scenario.changes:
        before = cache.policy(scenario.ground_truth_rules(change.batch_id-1), users, objects)
        delta = cache.rule(change.added_rule, users, objects)-before
        if delta: targets.append(dict(activation=change.batch_id, delta=delta))
    gz(out/'evaluation_reference.json.gz', dict(users=users,objects=objects,
        initial_policy=[asdict(r) for r in scenario.initial_policy()],
        ground_truth=[[asdict(r) for r in scenario.ground_truth_rules(b)] for b in range(8)]))
    started = time.perf_counter()
    for b in range(8):
        current = cache.policy(current_rules, users, objects)
        denied = []
        for item in tape[b*120:(b+1)*120]:
            u, o, a = item['subject'], item['object'], item['action']
            if (u, o, a) in current: continue
            # No ground-truth labels attached to learner-visible records.
            request = AuthorizationRequest(f"tape-{item['index']:08d}", b, item['index'], u, o, a,
                dict(users[u]), dict(objects[o]), {'source':'fixed-request-tape'})
            denied.append(AuthorizationDecisionRecord(request, Decision.DENY, b))
        emitted = triage.process(denied).promoted
        for record in emitted: promoted[record.request.request_id] = record
        active = [r for r in promoted.values() if r.request.permission not in current]
        requested = {r.request.permission for r in active}
        native_rules, native_info, seconds = mine(out/f'batch-{b}', catalogue, promoted, users, objects, cache, method)
        archive.update(native_info)
        candidates = []
        seen = set()
        for rule in native_rules:
            if rule.canonical_key in seen: continue
            seen.add(rule.canonical_key)
            new = cache.rule(rule, users, objects)-current
            if not new or not new & requested: continue
            evidence = [r.request for r in active if r.request.permission in new]
            subjects = frozenset(r.subject_id for r in evidence)
            resources = frozenset(r.object_id for r in evidence)
            batches = {r.batch_id for r in evidence}
            wsc = native_info[rule.rule_id]['wsc']
            risk = len(new-requested)/len(new)
            candidates.append(Candidate(rule.rule_id, rule, subjects, resources, support=len(evidence),
                batches_seen=len(batches), demand_coverage=len(new & requested)/max(1,len(requested)),
                stability=len(batches)/max(1,b-min(batches)+1),
                diversity=min(1., math.sqrt(len(subjects)*len(resources))/5.),
                expansion_risk=risk, reliability=1.-risk, wsc=wsc,
                complexity=min(1.,wsc/10.), new_allow_count=len(new)))
        candidates = rank_candidates(candidates, cc, calibrator=calibrator, current_batch=b)
        truth_rules = scenario.ground_truth_rules(b)
        truth = cache.policy(truth_rules, users, objects)
        independent_truth = sem(json.loads(json.dumps([asdict(r) for r in truth_rules], default=serial)))
        assert truth == independent_truth
        # EXACT pinned reviewer, budget-aware refresh, risk gate, sequential approval.
        review = oracle_review(candidates, current_rules, truth_rules, users, objects, 10,
            semantic_cache=cache, oracle_cache=cache, budget_aware=True, requested=requested,
            max_expansion_risk=cfg['max_expansion_risk'], efficient=True,
            rerank=lambda pool: rank_candidates(pool, cc, calibrator=deepcopy(calibrator), current_batch=b))
        after = cache.policy(current_rules, users, objects)
        # Independent replay of every reviewer decision and policy growth.
        replay = set(current)
        by_id = {c.candidate_id:c for c in candidates}
        for identity in review.review_order:
            new = cache.rule(by_id[identity].rule, users, objects)-replay
            valid = bool(new and new <= truth)
            assert (review.outcomes[identity]=='approved') == valid
            if valid: replay |= new
        assert replay == after and initial <= after and not after-truth
        assert review.reviewed <= 10 and len(review.nominal_order) <= 10
        snapshots.append(after)
        frame = dict(batch=b, promoted=[r.request.request_id for r in emitted],
            cumulative_evidence_ids=sorted(promoted), requested=sorted(requested),
            candidates=[dict(id=c.candidate_id,wsc=c.wsc,score=c.score) for c in candidates],
            review_order=review.review_order, nominal_order=review.nominal_order,
            outcomes=review.outcomes, proofs=review.rejection_proofs)
        frames.append(frame)
        batch_metrics.append(dict(batch=b, reviewed=review.reviewed, approved=len(review.approved),
            native_rules=len(native_rules), candidates=len(candidates), mining_seconds=seconds,
            false_permissions=len(after-truth)))
    final = snapshots[-1]
    union = set().union(*(t['delta'] for t in targets))
    for t in targets:
        t['first'] = next((b for b in range(t['activation'],8) if t['delta'] <= snapshots[b]), None)
    full = sum(t['first'] is not None for t in targets)/len(targets)
    feedback = sum(r['reviewed'] for r in batch_metrics)
    approved = sum(r['approved'] for r in batch_metrics)
    metrics = dict(full_recovery=full, permission_recovery=len(union & final)/len(union),
        actual_feedback=feedback, actual_approved=approved, review_precision=approved/feedback if feedback else 0.,
        final_false=0, max_false=0, final_precision=1., P0_preserved=True)
    write(out/'targets.json', targets)
    write(out/'batch_metrics.json', batch_metrics)
    gz(out/'native_rules.json.gz', archive)
    gz(out/'review_trace.json.gz', frames)
    gz(out/'policy_semantics.json.gz', [sorted(s) for s in snapshots])
    result = dict(**spec, status='completed', request_sha256=tape_hash(tape), metrics=metrics,
        engine_wall_seconds=time.perf_counter()-started, native_semantics_checked=True,
        reviewer_replay_checked=True)
    result['artifact_hashes'] = {p.relative_to(out).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(out.rglob('*')) if p.is_file()}
    write(out/'summary.json', result)
    print(json.dumps(dict(spec=spec,metrics=metrics)), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--spec', required=True)
    parser.add_argument('--output', required=True)
    a = parser.parse_args()
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=False)
    spec = json.loads(a.spec)
    write(out/'spec.json', spec)
    try: run(spec, out)
    except Exception as e:
        write(out/'failure.json', dict(type=type(e).__name__,reason=str(e)))
        raise
