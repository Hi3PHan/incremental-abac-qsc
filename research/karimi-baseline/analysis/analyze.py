"""Analyze the preregistered K-LOG phases and their stored matched controls."""
import argparse
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from run_study import LOCK, OUT, lock, read, sha, tape_key, write

METRICS = dict(CTR='full_recovery', PR='permission_recovery', queries='actual_feedback',
               QAR='review_precision', OGP='final_false')
CONTRAST_METRICS = ('CTR', 'PR', 'queries')


def measures(row):
    result = {k: row['metrics'][m] for k, m in METRICS.items()}
    result['engine_wall_seconds'] = row['engine_wall_seconds']
    if 'wall_seconds' in row:
        result['wall_seconds'] = row['wall_seconds']
    return result


def seed_means(samples, strategies):
    nested = defaultdict(dict)
    for row, metrics in samples:
        seed = nested[row['seed']]
        assert row['strategy'] not in seed
        seed[row['strategy']] = metrics
    return {seed: {measure: statistics.mean(records[t][measure] for t in strategies)
                   for measure in records[strategies[0]]}
            for seed, records in sorted(nested.items()) if records.keys() == set(strategies)}


def interval(values, bootstrap):
    if not values:
        return dict(mean=None, ci_low=None, ci_high=None, positive=0, negative=0, tie=0)
    data = np.asarray(values, dtype=float)
    rng = np.random.default_rng(bootstrap['rng_seed'])
    draws = data[rng.integers(0, len(data), size=(bootstrap['resamples'], len(data)))].mean(axis=1)
    low, high = np.quantile(draws, bootstrap['ci'])
    tol = bootstrap['tie_tolerance']
    return dict(mean=float(data.mean()), ci_low=float(low), ci_high=float(high),
                positive=int((data > tol).sum()), negative=int((data < -tol).sum()), tie=int((abs(data) <= tol).sum()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', choices=('pilot-v2', 'full'), default='full')
    phase = parser.parse_args().phase
    design = lock(create=False)
    out = OUT / phase
    complete = read(out / 'execution_complete.json')
    external = read(out / 'external_index.json')['rows']
    stored = read(out / 'paired_baselines.json')['rows']
    assert complete['study_lock_sha256'] == sha(LOCK)
    assert len(external) == design['phases'][phase]['cells']
    refs = {(*tape_key(row), row['method']): row for row in stored}
    strategies, seeds = design['strategies'], design['phases'][phase]['seeds']
    tapes = {(dataset, seed, strategy) for dataset in design['datasets'] for seed in seeds for strategy in strategies}
    assert len(refs) == len(stored) and refs.keys() == {(*tape, arm) for tape in tapes for arm in design['paired_arms']}
    ext_keys = {(*tape_key(r), r['arm']) for r in external}
    assert len(ext_keys) == len(external) and ext_keys == {(*tape, arm) for tape in tapes for arm in design['arms']}
    for row in external:
        if row['status'] == 'completed':
            assert row['request_hash_checked']
        if row.get('request_hash_checked'):
            assert all(row['request_sha256'] == refs[*tape_key(row), arm]['request_sha256']
                       for arm in design['paired_arms'])
    summary, contrasts = [], []
    for dataset in design['datasets']:
        for arm in [*design['paired_arms'], *design['arms']]:
            rows = [r for r in stored + external if r['dataset'] == dataset and r.get('arm', r['method']) == arm]
            samples = [(r, measures(r)) for r in rows if r['status'] == 'completed']
            by_seed = seed_means(samples, strategies)
            means = {key: statistics.mean(m[key] for m in by_seed.values())
                     for key in next(iter(by_seed.values()), {})}
            summary.append(dict(dataset=dataset, arm=arm, completed=len(samples), expected=len(rows),
                                complete_seeds=list(by_seed), **means))
            if arm not in design['arms']:
                continue
            differences = []
            for row, metrics in samples:
                control = measures(refs[*tape_key(row), 'QSC'])
                differences.append((row, {key: control[key] - metrics[key] for key in CONTRAST_METRICS}))
            paired = seed_means(differences, strategies)
            for key in CONTRAST_METRICS:
                estimates = {seed: m[key] for seed, m in paired.items()}
                contrasts.append(dict(dataset=dataset, comparison=f'QSC minus {arm}', metric=key,
                                      paired_cells=len(paired) * len(strategies), paired_seeds=len(paired),
                                      seed_differences=estimates, **interval(list(estimates.values()), design['bootstrap'])))

    output = BASE / 'analysis' / f'{phase}_summary.json'
    incomplete = [row for row in external if row['status'] != 'completed']
    write(output, dict(phase=phase, design_version=design['version'], study_lock_sha256=sha(LOCK),
                       bootstrap=design['bootstrap'], aggregation=design['aggregation'], summary=summary,
                       paired_contrasts=contrasts, incomplete_cells=incomplete,
                       generation=complete['generation'], request_hashes_checked=complete['request_hashes_checked']))
    for row in contrasts:
        if row['mean'] is not None:
            print(f"{row['dataset']} {row['comparison']} {row['metric']} {row['mean']:.6f} "
                  f"[{row['ci_low']:.6f}, {row['ci_high']:.6f}] "
                  f"+{row['positive']} -{row['negative']} ={row['tie']}")
    print(f"ANALYSIS COMPLETE {phase}: {complete['completed']} completed, {complete['timeout']} timeouts, "
          f"{complete['failed']} failures, {complete['request_hashes_checked']} paired request hashes")


if __name__ == '__main__':
    main()
