"""Isolated worker: pinned native src never shares imports with the main src."""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import gzip
import json
import os
from pathlib import Path
import sys

# The launcher removes Python import overrides and excludes cwd/user-site.
# Only our stdlib-only contract is loaded before selecting the pinned engine.
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from contract import (BLAS_THREADS, BUNDLE, NATIVE_SHA256, dataset_path, execution_files,
                      profile_config, sha_file, validate_spec, verify_runtime)


def serial(value):
    if isinstance(value, (set, frozenset)):
        return sorted(value)
    raise TypeError(type(value).__name__)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, default=serial), encoding='utf-8')


def write_gzip(path, value):
    with gzip.GzipFile(filename=str(path), mode='wb', mtime=0) as stream:
        stream.write(json.dumps(value, sort_keys=True, default=serial).encode())


def write_csv(path, rows):
    keys = sorted({k for r in rows for k in r})
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def run(args):
    if (os.environ.get('PYTHONHASHSEED') != '0' or sys.flags.hash_randomization != 0
            or not sys.flags.safe_path or not sys.flags.no_user_site):
        raise RuntimeError('QSC worker requires a fixed hash seed and isolated import paths')
    if any(os.environ.get(name) != '1' for name in BLAS_THREADS):
        raise RuntimeError('QSC worker requires single-threaded BLAS: set '
                           'OPENBLAS_NUM_THREADS, OMP_NUM_THREADS and MKL_NUM_THREADS to 1')
    validate_spec(args.dataset, args.seed, args.strategy, args.profile)
    manifest = verify_runtime()
    source = dataset_path(args.dataset)
    cfg = profile_config(args.dataset, args.profile)
    # These imports resolve only to the byte-preserved runtime bundle.
    sys.path.insert(0, str(BUNDLE))
    from src.incremental.candidates import CandidateConfig
    from src.incremental.evolution import EvolutionConfig, EvolutionScenario
    from src.incremental.pipeline import IncrementalExperiment, PipelineConfig
    from src.incremental.replay import ReplayScenario, build_tape, tape_hash
    from src.incremental.triage import TriageConfig
    from qsc_observation import observe
    from audit import audit_run
    import src.incremental.pipeline as native_pipeline

    if not Path(native_pipeline.__file__).resolve().is_relative_to(BUNDLE.resolve()):
        raise RuntimeError('Pinned QSC import isolation failed')
    config = PipelineConfig(**{**cfg, 'candidate': CandidateConfig(**cfg['candidate']),
                              'triage': TriageConfig(**cfg['triage'])})
    if asdict(config) != cfg:
        raise ValueError('Typed profile does not round-trip the pinned configuration')
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    spec = dict(dataset=args.dataset, seed=args.seed, strategy=args.strategy, profile=args.profile)
    started = datetime.now(timezone.utc).isoformat()
    inputs = dict(status='locked_before_generation', version='qsc-v1', spec=spec,
                  config=cfg, dataset_sha256=sha_file(source), execution_files=execution_files(),
                  native_source_sha256=NATIVE_SHA256, runtime_bundle_sha256=manifest['bundle_sha256'],
                  started_at_utc=started, hash_seed='0', safe_path=True, no_user_site=True,
                  scope='Synthetic benchmark; perfect simulated reviewer; additive policy')
    write_json(out / 'protocol.json', inputs)
    try:
        reference = EvolutionScenario.from_abac_file(
            source, EvolutionConfig(total_batches=8, requests_per_batch=120, seed=args.seed),
            holdout_count=2, holdout_strategy=args.strategy, holdout_seed=args.seed+50_000)
        tape = build_tape(reference, 960)
        reference.universe = []
        scenario = ReplayScenario(reference, tape, 120)
        engine = IncrementalExperiment(scenario, config)
        with observe(engine):
            result = engine.run()
        if result.summary['enumeration_truncated']:
            raise RuntimeError('Incomplete candidate enumeration')
        final = engine._policy_semantics(result.current_rules)
        targets = []
        for target in engine.holdout_targets:
            i, activation, delta = target['target_id'], target['injection_batch'], target['semantics']
            observations = [e for e in tape if e['index']//120 >= activation and e['truth_permit']
                            and (e['subject'], e['object'], e['action']) in delta]
            unique = {(e['subject'], e['object'], e['action']) for e in observations}
            first = engine.recovery.first_recovery_batch.get(i)
            targets.append(dict(
                target_id=i, rule_id=target['rule'].rule_id, activation=activation,
                delta_size=len(delta), full_rule_size=len(engine._rule_semantics(target['rule'])),
                partial_recovery=len(delta & final)/len(delta), residual_permissions=len(delta-final),
                observed_unique=len(unique), valid_events=len(observations), log_coverage=len(unique)/len(delta),
                event=int(first is not None), duration=(first if first is not None else 7)-activation,
                followup=7-activation,
                **{f'latency_{int(threshold*100)}': engine.recovery.first_coverage_batch.get((i, threshold))-activation
                   if (i, threshold) in engine.recovery.first_coverage_batch else None
                   for threshold in (.5, .9, 1.)}))
        audit = audit_run(engine, result, targets)
        write_json(out / 'audit.json', audit)
        write_json(out / 'config.json', cfg)
        write_json(out / 'requests.json', tape)
        write_json(out / 'batch_policies.json', [[asdict(r) for r in rs] for rs in result.policy_snapshots])
        write_json(out / 'final_policy.json', [asdict(r) for r in result.current_rules])
        write_json(out / 'review_sequence.json', engine.review_sequence_history)
        write_csv(out / 'targets.csv', targets)
        write_csv(out / 'batch_metrics.csv', [b.to_dict() for b in result.batches])
        write_gzip(out / 'operational_trace.json.gz', engine.completion_frames)
        write_gzip(out / 'ranking_trace.json.gz', engine.ranking_observations)
        evaluation = dict(users=scenario.users, objects=scenario.objects,
                          initial_policy=[asdict(r) for r in scenario.initial_policy()],
                          ground_truth=[[asdict(r) for r in scenario.ground_truth_rules(b)] for b in range(8)],
                          targets=[dict(target_id=t['target_id'], activation=t['injection_batch'],
                                        delta=sorted(t['semantics'])) for t in engine.holdout_targets])
        write_gzip(out / 'evaluation_reference.json.gz', evaluation)
        summary = dict(result.summary, **spec, status='completed', version='qsc-v1',
                       native_source_sha256=NATIVE_SHA256, request_sha256=tape_hash(tape),
                       observable_targets=len(targets), inferred_rejections=audit['inferred_rejections'],
                       nominal_positions=audit['nominal_positions'], actual_feedback=audit['actual_feedback'],
                       rmst_h3=sum(min(t['duration'],3) for t in targets)/len(targets) if targets else None,
                       review_precision=audit['actual_approved']/audit['actual_feedback'] if audit['actual_feedback'] else 0.,
                       output=str(out), scope=inputs['scope'], new_independent_confirmation_claim=False)
        write_json(out / 'summary.json', summary)
        receipt = dict(status='completed', version='qsc-v1', spec=spec,
                       started_at_utc=started, completed_at_utc=datetime.now(timezone.utc).isoformat(),
                       native_source_sha256=NATIVE_SHA256, runtime_bundle_sha256=manifest['bundle_sha256'],
                       dataset_sha256=sha_file(source), execution_files=inputs['execution_files'],
                       artifact_hashes={p.name:sha_file(p) for p in sorted(out.iterdir()) if p.is_file()})
        write_json(out / 'receipt.json', receipt)
    except Exception as exc:
        write_json(out / 'failure.json', dict(status='failed', error=type(exc).__name__, reason=str(exc)))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--seed', required=True, type=int)
    parser.add_argument('--strategy', required=True)
    parser.add_argument('--profile', required=True)
    parser.add_argument('--output', required=True)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
