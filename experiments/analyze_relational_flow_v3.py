"""Summarize paired seed-level v3 effects; never treat requests as replicates."""

import argparse
import csv
from pathlib import Path
import random
import statistics


def interval(values):
    rng = random.Random(801)
    bootstrap = sorted(statistics.mean(rng.choices(values, k=len(values))) for _ in range(5000))
    return bootstrap[125], bootstrap[4874]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    with (args.directory / 'summary.csv').open() as stream:
        rows = [r for r in csv.DictReader(stream) if r['status'] == 'ok']
    lines = ['# Paired differences against v2 feedback + score', '',
             'Differences are method minus baseline, paired by dataset and seed. '
             '95% intervals use a seed-level percentile bootstrap (5,000 draws); '
             'with only five seeds they are descriptive and can understate uncertainty. '
             'All methods enable bounded feedback. Reuse skips within the same fixed Top-K without backfill; skipped candidates yield no new witnesses.', '',
             '| Dataset | Method | Metric | Paired runs | Mean difference | 95% interval |',
             '|---|---|---|---:|---:|---|']
    for dataset in sorted({r['dataset'] for r in rows}):
        baseline = {r['seed']: r for r in rows if r['dataset'] == dataset and r['method'] == 'v2'}
        for method in ['reuse', 'compact', 'v3']:
            group = [r for r in rows if r['dataset'] == dataset and r['method'] == method and r['seed'] in baseline]
            for metric in ['heldout_recovery_rate', 'permission_recovery_rate', 'total_reviewed', 'total_review_repeats', 'final_policy_wsc', 'batch_total_seconds']:
                differences = [float(r[metric]) - float(baseline[r['seed']][metric]) for r in group if r.get(metric) and baseline[r['seed']].get(metric)]
                if differences:
                    lo, hi = interval(differences)
                    lines.append(f'| {dataset} | {method} | {metric} | {len(differences)} | {statistics.mean(differences):.3f} | [{lo:.3f}, {hi:.3f}] |')
    (args.directory / 'paired_analysis.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
