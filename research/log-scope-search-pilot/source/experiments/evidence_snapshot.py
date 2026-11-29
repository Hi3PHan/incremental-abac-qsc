"""Observable evidence replays and fixed-policy historical generator comparison.

Discovery functions receive public P0/catalogues/requests and current policy.
Only evaluate_snapshots joins reference truth and activated target residuals.
Historical review feedback is replayed; no new reviewer query is made.
"""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from dataclasses import asdict, replace
import gzip
import json
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'experiments')]
from run_revision import Runner, serial, sha_file, write_csv, write_json
from run_recovery_study import stable_hash
from completion_analysis import evaluation_catalog, rule
from src.incremental import pipeline as pipeline_module
from src.incremental.candidates import generate_candidates
from src.incremental.completion import operational_candidate
from src.incremental.demand_graph import DemandGraphStore
from src.incremental.evidence import FrozenEvidenceAdmission, structural_snapshot
from src.incremental.local_biclique import LocalBicliqueMaintainer
from src.incremental.models import AuthorizationDecisionRecord, AuthorizationRequest, Decision
from src.incremental.pipeline import IncrementalExperiment
from src.incremental.policy import SemanticCache, evaluate_policy
from src.incremental.replay import ReplayScenario, tape_hash
from src.incremental.review import ReviewResult
from src.incremental.triage import DeniedDecisionTriage

DOMAINS = ['university', 'workforce', 'edocument']
PROFILES = ['M0', 'E']
STRATEGIES = ['tail', 'diverse', 'random']
DEV_SEEDS = list(range(31001, 31007))
CAPTURE = None
CURRENT = None


def stable(value):
    return stable_hash(value)


def gz(path):
    with gzip.open(path, 'rt') as handle:
        return json.load(handle)


def write_gz(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with gzip.GzipFile(filename=str(temporary), mode='wb', mtime=0) as handle:
        handle.write(json.dumps(value, sort_keys=True, default=serial).encode())
    temporary.replace(path)


def configuration(dataset, profile):
    # Lazy import avoids a driver -> snapshot -> driver import cycle.
    from run_evidence_core_pilot import config
    return config(dataset, profile)


def public_records(tape, batch, current, users, objects):
    """Build operational records without reading truth_permit or target data."""
    result = []
    for item in tape[batch * 120:(batch + 1) * 120]:
        subject, obj, action = item['subject'], item['object'], item['action']
        decision, matched = evaluate_policy(current, users[subject], objects[obj], action)
        request = AuthorizationRequest(
            request_id=f"tape-{item['index']:08d}", batch_id=batch, timestamp=item['index'],
            subject_id=subject, object_id=obj, action=action,
            subject_attributes=dict(users[subject]), object_attributes=dict(objects[obj]),
            context={'source': 'fixed-request-tape'})
        result.append(AuthorizationDecisionRecord(request, decision, batch, tuple(matched), None))
    return result


def public_record(record):
    return {key: value for key, value in asdict(record).items() if key != 'ground_truth_label'}


def cache_delta(before, after):
    return {key: after.get(key, 0) - before.get(key, 0) for key in
            ['hits', 'misses', 'evictions', 'transform_hits', 'transform_misses']}


class EvidenceReplay:
    """Evidence-only E state. It does not generate candidates or ask a reviewer."""
    def __init__(self, initial, users, objects, config):
        self.initial = deepcopy(initial)
        self.users, self.objects = users, objects
        self.config = config
        self.cache = SemanticCache()
        self.admission = FrozenEvidenceAdmission(self.initial, users, objects, semantic_cache=self.cache)
        self.triage = DeniedDecisionTriage(config.triage)
        self.graphs = DemandGraphStore()
        self.bicliques = LocalBicliqueMaintainer(config.biclique_min_support)
        self.promoted = {}

    def process(self, records, current, batch):
        started = time.perf_counter()
        decisions = self.admission.admission_decisions(
            records, initial_rules=self.initial, users=self.users, objects=self.objects, current_rules=current)
        result = self.triage.process(records, admission_decisions=decisions)
        for record in result.promoted:
            self.promoted[record.request.request_id] = record
        updates = self.graphs.upsert(result.promoted)
        self.bicliques.update(self.graphs.graphs, updates)
        active = []
        for record in self.promoted.values():
            q = record.request
            decision, _ = evaluate_policy(current, q.subject_attributes, q.object_attributes, q.action)
            if decision is Decision.DENY:
                active.append(record)
        return dict(records=records, admission_decisions=decisions,
                    admitted_ids=[r.request.request_id for r in records
                                  if decisions[r.request.request_id] is Decision.DENY],
                    promoted_ids=[r.request.request_id for r in result.promoted],
                    active=active, evidence_seconds=time.perf_counter() - started)


def observable_snapshot(snapshot):
    return dict(batch=snapshot['batch'], current_policy=[asdict(r) for r in snapshot['policy']],
                batch_records=[public_record(r) for r in snapshot['E']['current_records']],
                baseline_admission_decisions=snapshot['E']['admission_decisions'],
                profiles={profile: dict(structure=structural_snapshot(snapshot[profile]['graph'].graphs,
                                                                      snapshot[profile]['index']),
                    outstanding_records=[public_record(r) for r in snapshot[profile]['records']],
                    promoted_record_ids=snapshot[profile]['promoted_ids'],
                    admission_record_ids=snapshot[profile].get('admitted_ids')) for profile in PROFILES})


def recorded_reviewer(frames):
    def review(candidates, current_rules, *_unused_evaluation, **_unused_options):
        batch = CAPTURE[-1]['batch']
        frame = frames[batch]
        by_id = {c.candidate_id: c for c in candidates}
        assert set(frame['review_order']) <= by_id.keys(), ('Historical candidate missing', batch)
        approved, rejected = [], []
        for identity in frame['review_order']:
            candidate = by_id[identity]
            outcome = frame['outcomes'][identity]
            if outcome == 'approved':
                current_rules.append(replace(candidate.rule, rule_id='accepted:' + identity, source='accepted'))
                approved.append(candidate)
            else:
                assert outcome in {'over_granting', 'redundant_rejected'}
                rejected.append(candidate)
        return ReviewResult(len(frame['review_order']), tuple(approved), tuple(rejected),
                            dict(frame['outcomes']), tuple(frame['review_order']))
    return review


def capture_generator(*args, **kwargs):
    index, graph, users, objects, policy, records = args[:6]
    batch = kwargs['current_batch']
    safe_records = [replace(r, ground_truth_label=None) for r in records]
    baseline_cache = kwargs.get('semantic_cache')
    before = baseline_cache.info() if baseline_cache else {}
    started = time.perf_counter()
    baseline_pool = generate_candidates(*args, **kwargs)
    baseline_seconds = time.perf_counter() - started
    baseline_cost = dict(generator_seconds=baseline_seconds,
                         semantic_cache_delta=cache_delta(before, baseline_cache.info()) if baseline_cache else {})
    current_records = public_records(CURRENT['tape'], batch, policy, users, objects)
    replay = CURRENT['evidence']
    e_state = replay.process(current_records, policy, batch)
    e_cache = SemanticCache()
    e_diag = {}
    started = time.perf_counter()
    e_pool = generate_candidates(replay.bicliques.index, replay.graphs, users, objects,
        policy, e_state['active'], current_batch=batch, config=kwargs['config'],
        semantic_cache=e_cache, diagnostics=e_diag)
    e_seconds = time.perf_counter() - started
    CAPTURE.append(dict(batch=batch, policy=deepcopy(policy), users=users, objects=objects,
        M0=dict(graph=deepcopy(graph), index=deepcopy(index), records=deepcopy(safe_records),
                pool=deepcopy(baseline_pool), diagnostics=deepcopy(kwargs.get('diagnostics') or {}),
                promoted_ids=[r.request.request_id for r in CURRENT['experiment'].promoted_records.values()],
                cost=baseline_cost),
        E=dict(graph=deepcopy(replay.graphs), index=deepcopy(replay.bicliques.index),
               records=deepcopy(e_state['active']), pool=deepcopy(e_pool), diagnostics=deepcopy(e_diag),
               promoted_ids=sorted(replay.promoted), admitted_ids=e_state['admitted_ids'],
               current_promoted_ids=e_state['promoted_ids'], current_records=current_records,
               admission_decisions=e_state['admission_decisions'],
               cost=dict(generator_seconds=e_seconds, semantic_cache=e_cache.info(),
                         evidence_seconds=e_state['evidence_seconds'], admission_stats=replay.admission.stats()))))
    return baseline_pool


def evaluate_snapshots(snapshots, experiment, folder, dataset, seed, strategy):
    # This evaluator is the first place that joins truth and target identities.
    inputs = dict(users=experiment.scenario.users, objects=experiment.scenario.objects,
                  initial_policy=[asdict(r) for r in experiment.scenario.initial_policy()],
                  frames=[observable_snapshot(s) for s in snapshots])
    write_gz(folder / 'snapshot_input.json.gz', inputs)
    reference = dict(users=experiment.scenario.users, objects=experiment.scenario.objects,
        initial_policy=[asdict(r) for r in experiment.scenario.initial_policy()],
        ground_truth=[[asdict(r) for r in experiment.scenario.ground_truth_rules(batch)] for batch in range(8)],
        targets=[dict(target_id=t['target_id'], activation=t['injection_batch'], delta=sorted(t['semantics']))
                 for t in experiment.holdout_targets])
    write_gz(folder / 'evaluation_reference.json.gz', reference)
    rows, ledgers, exports, source_changes = [], [], [], []
    cache = SemanticCache()
    for snapshot in snapshots:
        batch = snapshot['batch']
        current = cache.policy(snapshot['policy'], snapshot['users'], snapshot['objects'])
        truth = cache.policy(experiment.scenario.ground_truth_rules(batch), snapshot['users'], snapshot['objects'])
        target = set().union(*(t['semantics'] for t in experiment.holdout_targets
                               if t['injection_batch'] <= batch)) if experiment.holdout_targets else set()
        residual = target - current
        covered, valid_pools = {}, {}
        for profile in PROFILES:
            item = snapshot[profile]
            valid, rights, semantic_keys = [], set(), set()
            requested = {r.request.permission for r in item['records']}
            for candidate in item['pool']:
                scope = cache.rule(candidate.rule, snapshot['users'], snapshot['objects'])
                new = scope - current
                semantic_keys.add(stable(sorted(scope)))
                risk = len(new - requested) / len(new) if new else 1.0
                if new and new <= truth and risk <= configuration(dataset, profile).max_expansion_risk:
                    rights.update(new & residual)
                    valid.append((candidate, new))
            covered[profile], valid_pools[profile] = rights, valid
            diag = item['diagnostics']
            assert diag.get('generalizations_attempted', 0) <= 128
            assert diag.get('partition_seed_proposals', 0) <= 128
            rows.append(dict(dataset=dataset, seed=seed, strategy=strategy, batch=batch, profile=profile,
                residual_permissions=len(residual), correct_pool_rights=len(rights),
                correct_pool_coverage=len(rights) / len(residual) if residual else None,
                candidate_count=len(item['pool']), unique_semantics=len(semantic_keys), valid_candidates=len(valid),
                structural_edges=sum(g.number_of_edges() for g in item['graph'].graphs.values()),
                source_bicliques=diag.get('source_bicliques', 0), partition_sources=diag.get('partition_sources', 0),
                grammar_rejected=diag.get('one_sided_rejected', 0) + diag.get('empty_conditions', 0),
                generalizations_attempted=diag.get('generalizations_attempted', 0),
                partition_proposals=diag.get('partition_seed_proposals', 0),
                generator_seconds=item['cost']['generator_seconds'],
                semantic_requests=sum(item['cost'].get('semantic_cache_delta', item['cost'].get('semantic_cache', {})).get(k, 0)
                                      for k in ['hits', 'misses'])))
        extra, lost = covered['E'] - covered['M0'], covered['M0'] - covered['E']
        witnesses = []
        for candidate, new in valid_pools['E']:
            added = extra & new
            if added:
                witnesses.append(dict(candidate_id=candidate.candidate_id, rule=asdict(candidate.rule),
                    extra_residual_permissions=sorted(added),
                    ancestry=snapshot['E']['diagnostics'].get('ancestry', {}).get(candidate.candidate_id)))
        ledgers.append(dict(dataset=dataset, seed=seed, strategy=strategy, batch=batch,
                            extra_residual_permissions=sorted(extra), lost_residual_permissions=sorted(lost), witnesses=witnesses))
        for row in rows[-2:]:
            row['E_exclusive_rights'] = len(extra)
            row['E_lost_rights'] = len(lost)
        def source_keys(profile):
            return {stable(source): source for source in snapshot[profile]['diagnostics'].get('source_trace', [])}
        m_sources, e_sources = source_keys('M0'), source_keys('E')
        m_ids = {c.candidate_id for c in snapshot['M0']['pool']}
        e_ids = {c.candidate_id for c in snapshot['E']['pool']}
        source_changes.append(dict(batch=batch,
            gained_sources=[e_sources[key] for key in sorted(e_sources.keys() - m_sources.keys())],
            lost_sources=[m_sources[key] for key in sorted(m_sources.keys() - e_sources.keys())],
            gained_candidate_ids=sorted(e_ids - m_ids), lost_candidate_ids=sorted(m_ids - e_ids)))
        exports.append(dict(batch=batch, profiles={profile: dict(
            candidates=[operational_candidate(c) for c in snapshot[profile]['pool']],
            generation=snapshot[profile]['diagnostics'], diagnostic_cost=snapshot[profile]['cost']) for profile in PROFILES}))
    write_csv(folder / 'snapshot_comparison.csv', rows)
    write_gz(folder / 'snapshot_pools.json.gz', exports)
    write_gz(folder / 'new_rights_ledger.json.gz', ledgers)
    write_gz(folder / 'source_changes.json.gz', source_changes)
    if dataset == 'edocument' and seed == 31001 and strategy == 'diverse':
        case = []
        for snapshot in snapshots:
            if snapshot['batch'] != 7:
                continue
            target_ids = {'candidate:4bca35412af4', 'candidate:297a74a07ecb'}
            case.append(dict(batch=7, requested_event='tape-00000910',
                actual_record=next((public_record(r) for r in snapshot['E']['current_records']
                                    if r.request.request_id == 'tape-00000910'), None),
                P0_decision=snapshot['E']['admission_decisions'].get('tape-00000910'),
                graph_edge_present=snapshot['E']['graph'].graph_for('send').has_edge('u::user130', 'r::doc36'),
                sources={profile: [source for source in snapshot[profile]['diagnostics'].get('source_trace', [])
                    if set(source['subjects']) == {'u::user130', 'u::user47'} and
                    set(source['objects']) == {'r::doc115', 'r::doc36', 'r::doc46'}] for profile in PROFILES},
                candidate_ids_present={profile: sorted(target_ids & {c.candidate_id for c in snapshot[profile]['pool']})
                                       for profile in PROFILES},
                scope='Both generator pools use the same M0 current policy; source/child survival is observed, not assumed'))
        write_json(folder / 'case910_generator.json', case)
    return dict(dataset=dataset, seed=seed, strategy=strategy, folder=str(folder), rows=rows,
                snapshots=len(snapshots), generator_cells=2 * len(snapshots),
                extra_right_occurrences=sum(len(item['extra_residual_permissions']) for item in ledgers),
                lost_right_occurrences=sum(len(item['lost_residual_permissions']) for item in ledgers),
                artifacts={path.name: sha_file(path) for path in folder.iterdir() if path.is_file()})


def historical_group(task):
    output, manifest, oldroot, oldrow = task
    global CAPTURE, CURRENT
    output, oldroot = Path(output), Path(oldroot)
    dataset, seed, strategy = oldrow['dataset'], oldrow['seed'], oldrow['strategy']
    folder = output / 'snapshots' / 'historical' / f'{dataset}_{seed}_{strategy}'
    summary_path = folder / 'summary.json'
    if summary_path.exists():
        saved = json.loads(summary_path.read_text())
        assert saved['source_sha256'] == manifest['source_sha256']
        assert all(sha_file(folder / name) == digest for name, digest in saved['artifacts'].items())
        saved['folder'] = str(folder.relative_to(output))
        return saved
    runner = Runner(output, manifest)
    source, tape, metadata = runner.source(dataset, seed, 960, 2, strategy)
    assert tape_hash(tape) == oldrow['request_sha256']
    assert metadata['dataset_sha256'] == oldrow['dataset_sha256']
    assert stable(metadata['changes']) == stable(oldrow['changes'])
    historical_folder = oldroot / oldrow['folder']
    frames = gz(historical_folder / 'operational_trace.json.gz')
    cfg = configuration(dataset, 'M0')
    previous_cfg = json.loads((historical_folder / 'config.json').read_text())
    current_cfg = asdict(cfg)
    current_cfg.pop('mining_evidence_mode')
    assert stable(current_cfg) == stable(previous_cfg), ('Historical config differs', dataset, seed, strategy)
    experiment = IncrementalExperiment(ReplayScenario(source, tape, 120), cfg)
    CAPTURE = []
    CURRENT = dict(tape=tape, evidence=EvidenceReplay(source.initial_policy(), source.users, source.objects,
                   configuration(dataset, 'E')), experiment=experiment)
    previous_generate, previous_review = pipeline_module.generate_candidates, pipeline_module.oracle_review
    pipeline_module.generate_candidates = capture_generator
    pipeline_module.oracle_review = recorded_reviewer(frames)
    try:
        result = experiment.run()
    finally:
        pipeline_module.generate_candidates, pipeline_module.oracle_review = previous_generate, previous_review
    assert len(CAPTURE) == 8
    assert stable([[asdict(r) for r in policy] for policy in result.policy_snapshots]) == stable(
        json.loads((historical_folder / 'batch_policies.json').read_text())), ('Historical policies differ', dataset, seed, strategy)
    for actual, expected in zip(experiment.completion_frames, frames):
        for key in ['active', 'promoted', 'graph_permissions', 'candidates', 'review_order', 'outcomes']:
            assert stable(actual[key]) == stable(expected[key]), ('Historical trace differs', dataset, seed, strategy, actual['batch_id'], key)
    for key in ['heldout_recovery_rate', 'target_coverage_micro', 'total_reviewed', 'total_approved', 'final_policy_wsc']:
        assert result.summary[key] == oldrow[key], ('Historical metric differs', dataset, seed, strategy, key)
    write_gz(folder / 'replay_operational_trace.json.gz', experiment.completion_frames)
    write_json(folder / 'replay_batch_policies.json', [[asdict(r) for r in policy]
                                                     for policy in result.policy_snapshots])
    write_json(folder / 'replay_audit.json', dict(status='passed', batch_policies_exact=True,
        operational_candidates_and_review_exact=True, feedback_replayed=sum(len(frame['review_order']) for frame in frames),
        new_feedback_queries=0, historical_summary_sha256=sha_file(historical_folder / 'summary.json'),
        historical_trace_sha256=sha_file(historical_folder / 'operational_trace.json.gz'),
        historical_folder=str(historical_folder), tape_path=str(oldroot / oldrow['tape_path']),
        request_sha256=oldrow['request_sha256'], dataset_sha256=oldrow['dataset_sha256']))
    evaluated = evaluate_snapshots(CAPTURE, experiment, folder, dataset, seed, strategy)
    evaluated.update(source_sha256=manifest['source_sha256'], replayed_feedback_only=True,
                     folder=str(folder.relative_to(output)))
    write_json(summary_path, evaluated)
    print('SNAPSHOT', dataset, seed, strategy, 'E-only rights', evaluated['extra_right_occurrences'],
          'M0-only rights', evaluated['lost_right_occurrences'], flush=True)
    CAPTURE, CURRENT = None, None
    return evaluated


def snapshot_summary(groups):
    rows = [row for group in groups for row in group['rows']]
    streams = defaultdict(list)
    for row in rows:
        if row['correct_pool_coverage'] is not None:
            streams[row['dataset'], row['seed'], row['strategy'], row['profile']].append(row['correct_pool_coverage'])
    seeds = defaultdict(list)
    for (dataset, seed, strategy, profile), values in streams.items():
        seeds[dataset, seed, profile].append(statistics.mean(values))
    seed_rows = [dict(dataset=dataset, seed=seed, profile=profile, correct_pool_coverage=statistics.mean(values))
                 for (dataset, seed, profile), values in sorted(seeds.items())]
    summary = []
    for dataset in DOMAINS:
        means = {profile: statistics.mean(row['correct_pool_coverage'] for row in seed_rows
                                         if row['dataset'] == dataset and row['profile'] == profile)
                 if any(row['dataset'] == dataset and row['profile'] == profile for row in seed_rows) else None
                 for profile in PROFILES}
        exclusive = sorted({group['seed'] for group in groups
                            if group['dataset'] == dataset and group['extra_right_occurrences'] > 0})
        summary.append(dict(dataset=dataset, exclusive_seeds=exclusive, means=means,
                            delta_E_M0=means['E'] - means['M0'] if means['E'] is not None else None,
                            extra_right_occurrences=sum(group['extra_right_occurrences'] for group in groups if group['dataset'] == dataset),
                            lost_right_occurrences=sum(group['lost_right_occurrences'] for group in groups if group['dataset'] == dataset)))
    edocument = next(row for row in summary if row['dataset'] == 'edocument')
    passed = len(edocument['exclusive_seeds']) >= 2 and edocument['delta_E_M0'] is not None and edocument['delta_E_M0'] > 1e-12
    return dict(status='passed' if passed else 'stopped_at_gate', gate_passed=passed,
                criterion='eDocument E-only valid residual rights in at least two historical seeds AND mean correct-pool E>M0',
                datasets=summary, snapshots=sum(group['snapshots'] for group in groups),
                generator_cells=sum(group['generator_cells'] for group in groups), seed_metrics=seed_rows,
                aggregation='Mean nonempty-residual batch within stream, mean strategy within seed, mean seed; exclusive counts are permission times snapshot occurrences')


def verify_evidence_invariance(output, manifest):
    output = Path(output)
    workspace = ROOT.parents[3]
    oldroot = workspace / 'reviews/log-completion-20261027'
    oldrows = json.loads((oldroot / 'dev_index.json').read_text())['rows']
    selected = [row for row in oldrows if row['method'] == 'M0' and row['seed'] in DEV_SEEDS]
    assert len(selected) == 54
    checks = []
    operational_differences = 0
    for row in sorted(selected, key=lambda r: (r['dataset'], r['seed'], r['strategy'])):
        folder = oldroot / row['folder']
        ref = gz(folder / 'evaluation_reference.json.gz')
        users, objects = evaluation_catalog(ref)
        initial = [rule(item) for item in ref['initial_policy']]
        tape = json.loads((oldroot / row['tape_path']).read_text())
        assert tape_hash(tape) == row['request_sha256']
        policies = json.loads((folder / 'batch_policies.json').read_text())
        lanes = [EvidenceReplay(initial, users, objects, configuration(row['dataset'], 'E')) for _ in range(2)]
        frames = []
        for batch in range(8):
            policy_a = initial if batch == 0 else [rule(item) for item in policies[batch - 1]]
            policy_b = initial
            records_a = public_records(tape, batch, policy_a, users, objects)
            records_b = public_records(tape, batch, policy_b, users, objects)
            operational_differences += sum(a.decision is not b.decision for a, b in zip(records_a, records_b))
            states = [lanes[0].process(records_a, policy_a, batch), lanes[1].process(records_b, policy_b, batch)]
            structures = [structural_snapshot(lane.graphs.graphs, lane.bicliques.index) for lane in lanes]
            assert stable(states[0]['admission_decisions']) == stable(states[1]['admission_decisions'])
            assert states[0]['promoted_ids'] == states[1]['promoted_ids']
            assert stable(structures[0]) == stable(structures[1])
            frames.append(dict(batch=batch, admission_sha256=stable(states[0]['admission_decisions']),
                promotion_sha256=stable(states[0]['promoted_ids']), structure_sha256=stable(structures[0]),
                admitted=len(states[0]['admitted_ids']), promoted=len(states[0]['promoted_ids'])))
        checks.append(dict(dataset=row['dataset'], seed=row['seed'], strategy=row['strategy'], batches=frames,
                           historical_trace_sha256=sha_file(folder / 'operational_trace.json.gz'), all_batches_exact=True))
    case = case910_invariance(workspace)
    write_json(output / 'case910_evidence.json', case)
    result = dict(status='passed', source_sha256=manifest['source_sha256'], streams=54, paired_batches=432,
        generator_calls=0, reviewer_calls=0, operational_decision_differences=operational_differences,
        trajectories='Historical learned M0 policy versus public frozen initial policy; same tape/P0/catalogue', checks=checks,
        case910='case910_evidence.json')
    write_json(output / 'evidence_invariance.json', result)
    return result


def case910_invariance(workspace):
    oldroot = workspace / 'reviews/log-completion-20261027'
    rows = json.loads((oldroot / 'dev_index.json').read_text())['rows']
    m0 = next(row for row in rows if (row['dataset'], row['seed'], row['strategy'], row['method']) == ('edocument', 31001, 'diverse', 'M0'))
    rroot = workspace / 'reviews/log-review-memory-pilot-20261028'
    rrows = json.loads((rroot / 'raw_dev_index.json').read_text())['rows']
    r = next(row for row in rrows if (row['dataset'], row['seed'], row['strategy'], row['method']) == ('edocument', 31001, 'diverse', 'R'))
    mfolder, rfolder = oldroot / m0['folder'], rroot / r['folder']
    ref = gz(mfolder / 'evaluation_reference.json.gz')
    users, objects = evaluation_catalog(ref)
    initial = [rule(item) for item in ref['initial_policy']]
    tape = json.loads((oldroot / m0['tape_path']).read_text())
    assert m0['request_sha256'] == r['request_sha256'] == tape_hash(tape)
    all_policies = [json.loads((folder / 'batch_policies.json').read_text()) for folder in [mfolder, rfolder]]
    lanes = [EvidenceReplay(initial, users, objects, configuration('edocument', 'E')) for _ in range(2)]
    result = []
    for batch in range(8):
        states, records, structures = [], [], []
        for lane, policies in zip(lanes, all_policies):
            current = initial if batch == 0 else [rule(item) for item in policies[batch - 1]]
            batch_records = public_records(tape, batch, current, users, objects)
            records.append(batch_records)
            states.append(lane.process(batch_records, current, batch))
            structures.append(structural_snapshot(lane.graphs.graphs, lane.bicliques.index))
        assert stable(states[0]['admission_decisions']) == stable(states[1]['admission_decisions'])
        assert states[0]['promoted_ids'] == states[1]['promoted_ids']
        assert stable(structures[0]) == stable(structures[1])
        result.append(dict(batch=batch, structure_sha256=stable(structures[0]), promotions=states[0]['promoted_ids']))
    case_records = [next(item for item in batch if item.request.request_id == 'tape-00000910') for batch in records]
    assert case_records[0].decision is Decision.DENY and case_records[1].decision is Decision.PERMIT
    assert states[0]['admission_decisions']['tape-00000910'] is Decision.DENY
    edge = ('u::user130', 'r::doc36')
    assert all(lane.graphs.graph_for('send').has_edge(*edge) for lane in lanes)
    return dict(status='passed', case='edocument/31001/diverse/tape-00000910',
        scope='Evidence-only replay under two already recorded policy trajectories; no R algorithm or reviewer run',
        request_decisions=dict(M0=case_records[0].decision, recorded_R=case_records[1].decision),
        P0_admission_decision=Decision.DENY, both_graphs_contain_edge=True,
        edge_metadata=[dict(lane.graphs.graph_for('send')[edge[0]][edge[1]]) for lane in lanes],
        batch_checks=result, initial_policy_sha256=stable(ref['initial_policy']), request_sha256=tape_hash(tape),
        historical_sources=dict(M0=str(mfolder), recorded_R=str(rfolder)))
