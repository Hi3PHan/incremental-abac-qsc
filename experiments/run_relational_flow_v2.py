"""Paired end-to-end ablations with nonredundant targets and bounded feedback.

Run from the project root. Each completed run is saved immediately, including
candidate and holdout traces. Time includes instrumentation and evaluation;
it is not a production latency estimate.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform
import statistics
import subprocess
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.incremental.candidates import CandidateConfig
from src.incremental.evolution import EvolutionConfig, EvolutionScenario
from src.incremental.pipeline import IncrementalExperiment, PipelineConfig
from src.incremental.relational import RelationalConfig


METHODS = {
    'static': (False, 'incremental', 'score', False),
    'recompute': (True, 'recompute', 'score', False),
    'incremental': (True, 'incremental', 'score', False),
    'pareto': (True, 'incremental', 'pareto', False),
    'marginal': (True, 'incremental', 'marginal', False),
    'feedback_score': (True, 'incremental', 'score', True),
    'feedback_marginal': (True, 'incremental', 'marginal', True),
}


def dump_json(path, data):
    path.write_text(json.dumps(data, indent=2, default=lambda v: sorted(v) if isinstance(v, (set, frozenset)) else str(v)), encoding='utf-8')


def dump_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=sorted({k for row in rows for k in row}))
        writer.writeheader()
        writer.writerows(rows)


def write_report(output, rows):
    lines = [
        '# Relational flow v2 — paired experiments', '',
        'All methods share each scenario/request tape and the same Top-K review ceiling. '
        'Feedback arms additionally receive at most one confirmed invalid permission per unsafe review. '
        'Feedback is used only in subsequent batches and expires by a predeclared TTL.', '',
        'Recovery is measured on nonempty permission deltas. Oracle approval guarantees final policy safety '
        'on the current catalog; this does not establish safety on unseen entities. '
        'Feedback refinement filters an already enumerated bounded hypothesis space; no new predicate language is learned.', '',
        '| Dataset | Method | Runs | Full-target recovery | Permission recovery | Reviews | Repeat reviews | Approved/reviewed | Batch seconds | Selection seconds |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for dataset, method in sorted({(r['dataset'], r['method']) for r in rows if r['status'] == 'ok'}):
        group = [r for r in rows if r['dataset'] == dataset and r['method'] == method and r['status'] == 'ok']
        def avg(key):
            values = [r[key] for r in group if r.get(key) is not None]
            return f'{statistics.mean(values):.3f}' if values else 'N/A'
        lines.append(f"| {dataset} | {method} | {len(group)} | {avg('heldout_recovery_rate')} | {avg('permission_recovery_rate')} | {avg('total_reviewed')} | {avg('total_review_repeats')} | {avg('review_precision')} | {avg('batch_total_seconds')} | {avg('selection_seconds')} |")
    lines += ['', '## Limits', '',
        '- Timings include tracemalloc and global-reference/evaluation work. Batch totals include ranking and review; relational-only times do not.',
        '- Peak memory is newly traced allocation during a relational update, not process RSS or total retained state.',
        '- Recompute and incremental exact must follow the same policy trajectory to compare candidate equality. Different review methods intentionally diverge.',
        '- These are fixed-catalog synthetic policy-evolution experiments; no unseen-entity generalization claim is made.',
        '- Recovery uncertainty must be assessed across independent seeds/scenarios, not repeated requests within one run.',
    ]
    skipped = [r for r in rows if r['status'] != 'ok']
    if skipped:
        lines += ['', '## Skipped scenarios', '']
        lines += [f"- {r['dataset']}: {r['reason']}" for r in skipped]
    (output / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', nargs='+', default=[
        'datasets/relational/ownership-membership-tenant.abac',
        'datasets/abac-datasets/university.abac',
    ])
    parser.add_argument('--methods', nargs='+', choices=METHODS, default=list(METHODS))
    parser.add_argument('--seeds', nargs='+', type=int, default=[19, 73, 211, 503, 2027])
    parser.add_argument('--batches', type=int, default=8)
    parser.add_argument('--requests', type=int, default=120)
    parser.add_argument('--holdouts', type=int, default=2)
    parser.add_argument('--top-k', type=int, default=10)
    parser.add_argument('--feedback-ttl', type=int, default=2)
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/relational/flow_v2')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = vars(args).copy()
    manifest.update(python=platform.python_version(), methods_definition=METHODS,
                    fixed_request_tape=True, require_nonredundant_holdouts=True)
    manifest['git_head'] = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    manifest['git_status'] = subprocess.check_output(['git', 'status', '--short'], cwd=ROOT, text=True)
    files = [*sorted((ROOT / 'src').rglob('*.py')), Path(__file__).resolve()]
    manifest['source_sha256'] = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    manifest['dataset_sha256'] = {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in args.datasets}
    dump_json(args.output / 'manifest.json', manifest)
    rows = []
    for raw in args.datasets:
        dataset = ROOT / raw
        for seed in args.seeds:
            exact_reference = None
            for method in args.methods:
                enabled, strategy, order, feedback = METHODS[method]
                config = EvolutionConfig(total_batches=args.batches, requests_per_batch=args.requests,
                                         seed=seed, fixed_request_tape=True)
                try:
                    scenario = EvolutionScenario.from_abac_file(
                        dataset, config, holdout_count=args.holdouts, holdout_scope='relational',
                        holdout_strategy='diverse', holdout_seed=seed, require_nonredundant_holdouts=True,
                    )
                except ValueError as error:
                    rows.append(dict(dataset=dataset.stem, seed=seed, method=method, status='skipped', reason=str(error)))
                    print(f'SKIP {dataset.stem}: {error}', flush=True)
                    break
                pipeline = PipelineConfig(
                    candidate=CandidateConfig(scoring_mode='ewm_ahp'),
                    relational=RelationalConfig(enabled=enabled, mode='exact', update_strategy=strategy),
                    review_top_k=args.top_k, review_order=order, counterexample_feedback=feedback,
                    feedback_ttl_batches=args.feedback_ttl,
                )
                started = perf_counter()
                experiment = IncrementalExperiment(scenario, pipeline)
                result = experiment.run()
                wall = perf_counter() - started
                summary = result.summary
                if summary['effective_holdouts'] != args.holdouts:
                    raise AssertionError('Requested holdouts differ from observable targets')
                row = dict(dataset=dataset.stem, seed=seed, method=method, status='ok',
                           wall_seconds=wall, **{k: v for k, v in summary.items() if not isinstance(v, dict)})
                signature = [(e['batch_id'], e['canonical_signature'], e['rank'], e['review_decision']) for e in result.candidate_events]
                if method == 'recompute':
                    exact_reference = signature
                elif method == 'incremental' and exact_reference is not None:
                    row['same_candidates_and_reviews_as_recompute'] = signature == exact_reference
                    if signature != exact_reference:
                        raise AssertionError('Exact incremental and recompute trajectories differ')
                folder = args.output / dataset.stem / str(seed) / method
                folder.mkdir(parents=True, exist_ok=True)
                dump_json(folder / 'summary.json', summary)
                dump_json(folder / 'config.json', dict(evolution=asdict(config), pipeline=asdict(pipeline)))
                dump_json(folder / 'rules.json', [asdict(rule) for rule in result.current_rules])
                dump_json(folder / 'targets.json', [dict(injection_batch=t['injection_batch'], rule=asdict(t['rule']), permissions=len(t['semantics'])) for t in experiment.holdout_targets])
                dump_csv(folder / 'batches.csv', [b.to_dict() for b in result.batches])
                dump_csv(folder / 'candidates.csv', result.candidate_events)
                dump_csv(folder / 'holdouts.csv', result.holdout_trace)
                rows.append(row)
                dump_csv(args.output / 'summary.csv', rows)
                write_report(args.output, rows)
                print(f"{dataset.stem} seed={seed} {method}: recovery={summary['heldout_recovery_rate']} permissions={summary['permission_recovery_rate']} reviews={summary['total_reviewed']} repeats={summary['total_review_repeats']} wall={wall:.2f}s", flush=True)
    dump_csv(args.output / 'summary.csv', rows)
    write_report(args.output, rows)


if __name__ == '__main__':
    main()
