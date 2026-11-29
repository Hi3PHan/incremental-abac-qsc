"""Summarize paired seed-level v2 effects; never treat requests as replicates."""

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
    lines = ['# Paired differences against incremental + score', '',
             'Differences are method minus baseline, paired by dataset and seed. '
             '95% intervals use a seed-level percentile bootstrap (5,000 draws); '
             'with only five seeds they are descriptive and can understate uncertainty. '
             'Feedback methods receive richer reviewer responses; their benefit cannot be attributed to ranking alone.', '',
             '| Dataset | Method | Metric | Paired runs | Mean difference | 95% interval |',
             '|---|---|---|---:|---:|---|']
    for dataset in sorted({r['dataset'] for r in rows}):
        baseline = {r['seed']: r for r in rows if r['dataset'] == dataset and r['method'] == 'incremental'}
        for method in ['pareto', 'marginal', 'feedback_score', 'feedback_marginal']:
            group = [r for r in rows if r['dataset'] == dataset and r['method'] == method and r['seed'] in baseline]
            for metric in ['heldout_recovery_rate', 'permission_recovery_rate', 'total_review_repeats', 'batch_total_seconds']:
                differences = [float(r[metric]) - float(baseline[r['seed']][metric]) for r in group if r.get(metric) and baseline[r['seed']].get(metric)]
                if differences:
                    lo, hi = interval(differences)
                    lines.append(f'| {dataset} | {method} | {metric} | {len(differences)} | {statistics.mean(differences):.3f} | [{lo:.3f}, {hi:.3f}] |')
    (args.directory / 'paired_analysis.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
