"""Print matched-arm and stored RF-full comparisons with paired seed CIs."""
from pathlib import Path
import argparse
import statistics
import sys

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(HERE))
from run import read, sha, DECISION_KEYS, runtime
import importlib.util
_spec = importlib.util.spec_from_file_location('you_analyze', BASE / 'analyze.py')
_you = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_you)
interval, seed_means = _you.interval, _you.seed_means
from run_matched import OUT, BASE_OUT, ARMS, IDENTITY, matched_sources

DISPLAY = ['macro_f1', 'permit_f1', 'deny_f1', 'false_grants', 'false_denials',
           'delta_recall', 'over_grant', 'supervision_used']
HEADINGS = ['macro-F1', 'permit F1', 'deny F1', 'false grants', 'false denials',
            'Δh recall', 'over-grant', 'labels used / Q']
FLOWS = ARMS + ['RF-full', 'QSC']


def scale(metric):
    return 100 if metric in DECISION_KEYS and metric not in ['false_grants', 'false_denials'] or metric == 'delta_recall' else 1


def load_results(out, design):
    index = read(out / 'you_index.json')['rows']
    expected = {(d, s, t, f) for d in design['domains'] for s in design['seeds']
                for t in design['strategies'] for f in design['matched']['flows']}
    assert len(index) == len(expected) == 540
    assert {tuple(r[k] for k in IDENTITY) for r in index} == expected
    rows = []
    for item in index:
        path = Path(item['file'])
        assert path.resolve() == (out / 'streams' / f"{item['dataset']}_{item['seed']}_{item['strategy']}_{item['flow']}.json").resolve()
        assert sha(path) == item['sha256'], ('Matched result differs', path)
        row = read(path)
        assert all(item[k] == row[k] for k in IDENTITY)
        assert len(row['requests']) == 960 and len(row['batches']) == 8 and row['metrics']['n'] == 720
        assert [b['batch'] for b in row['batches']] == list(range(8))
        counts = row['budget']['per_batch']
        assert len(counts) == 8 and all(0 <= n <= 120 for n in counts)
        queries = sum(counts)
        assert queries == row['budget']['actual_feedback']
        if row['flow'] in ARMS:
            assert row['cost']['warmup_labels'] == 120
            assert row['cost']['revealed_labels'] == queries
            assert row['cost']['labels_used'] == row['cost']['supervision_used'] == 120 + queries
            updates = row['training']['updates']
            assert len(updates) == 8
            labels = 120
            for t, update in enumerate(updates):
                assert update['batch'] == t and update['m_t'] == counts[t]
                selected = update['selected_indices']
                assert len(selected) == len(set(selected)) == counts[t]
                assert all(type(i) is int and 0 <= i < 120 for i in selected)
                assert update['predicted_with_labels'] == labels
                labels += counts[t]
                assert update['labels_after'] == labels
                assert update['permit_labels'] + update['deny_labels'] == counts[t]
        else:
            assert row['cost']['labels_used'] is None
            assert row['cost']['reviewer_queries'] == row['cost']['supervision_used'] == queries
        rows.append(row)
    by_key = {tuple(r[k] for k in IDENTITY): r for r in rows}
    base_index = read(BASE_OUT / 'you_index.json')['rows']
    for item in base_index:
        if item['flow'] not in ['RF', 'QSC']:
            continue
        row = read(Path(item['file']))  # Hashes were checked by matched_sources first.
        key = tuple(item[k] for k in IDENTITY[:3])
        qsc = by_key[key + ('QSC',)]
        assert row['request_sha256'] == qsc['request_sha256']
        assert [(x['id'], x['truth']) for x in row['requests']] == [(x['id'], x['truth']) for x in qsc['requests']]
        if item['flow'] == 'QSC':
            assert row['metrics'] == qsc['metrics'] and row['requests'] == qsc['requests']
            assert row['final'] == qsc['final']
        else:
            assert row['cost']['labels_used'] == 1080
            rows.append({**row, 'flow': 'RF-full'})
    assert len(rows) == 648
    for d in design['domains']:
        for s in design['seeds']:
            for t in design['strategies']:
                key = (d, s, t)
                qsc = by_key[key + ('QSC',)]
                for arm in ARMS:
                    row = by_key[key + (arm,)]
                    assert row['budget'] == qsc['budget']
                    assert row['request_sha256'] == qsc['request_sha256']
                    assert [(x['id'], x['truth']) for x in row['requests']] == [(x['id'], x['truth']) for x in qsc['requests']]
                rf_random = by_key[key + ('RF-random',)]['training']['updates']
                sgd_random = by_key[key + ('SGD-random',)]['training']['updates']
                assert [u['selected_indices'] for u in rf_random] == [u['selected_indices'] for u in sgd_random]
    return rows


def render(rows, design):
    cells = seed_means(rows, design)
    lines = [
        'Means: three strategies within seed, then 12 seeds. Ratios in %; counts per stream.',
        'Decision metrics pool batches 2..7 (720 requests); final Δh/over-grant use the full grid.',
        'd = arm - QSC; brackets = paired seed bootstrap 95% CI (10000 resamples, RNG 42).',
        'labels used / Q: labels_used for classifiers (includes 120 automatic P0 warm-up labels);',
        'QSC shows reviewer_queries and has labels_used=NA. Counts do not equate human effort.',
        'RF-full is the existing RF result, reference only; it was not re-run.'
    ]
    for domain in design['domains']:
        lines.extend(['', domain, f"{'flow':18s} " + ' | '.join(HEADINGS)])
        for flow in FLOWS:
            values = [statistics.mean(cells[domain, flow, seed][m] for seed in design['seeds'])
                      for m in DISPLAY]
            label = flow + (' (reference)' if flow == 'RF-full' else '')
            lines.append(f'{label:22s} ' + ' | '.join(f'{v * scale(m):.2f}' for m, v in zip(DISPLAY, values)))
        for flow in ARMS + ['RF-full']:
            values = []
            for metric in DISPLAY:
                delta = [cells[domain, flow, seed][metric] - cells[domain, 'QSC', seed][metric]
                         for seed in design['seeds']]
                assert len(delta) == 12
                result, factor = interval(delta), scale(metric)
                values.append(f"{result['mean'] * factor:+.2f}[{result['ci_low'] * factor:+.2f},{result['ci_high'] * factor:+.2f}]")
            label = f'd {flow}-QSC' + (' (reference)' if flow == 'RF-full' else '')
            lines.append(label + ': ' + ' | '.join(f'{h}={v}' for h, v in zip(HEADINGS, values)))
        lines.append('Total labels used across 36 streams (not seed means):')
        for flow in FLOWS:
            subset = [r for r in rows if r['dataset'] == domain and r['flow'] == flow]
            assert len(subset) == 36
            if flow == 'QSC':
                total = sum(r['cost']['reviewer_queries'] for r in subset)
                lines.append(f'  QSC: labels_used=NA; reviewer_queries={total}; classifier warm-up=0')
            else:
                total = sum(r['cost']['labels_used'] for r in subset)
                warmup = 120 * len(subset)
                lines.append(f'  {flow}: labels_used={total}; P0 warm-up={warmup}; revealed truth={total - warmup}')
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=OUT)
    args = parser.parse_args()
    out = args.output.resolve()
    assert not out.is_relative_to(BASE_OUT.resolve()), 'Existing baseline output is read-only'
    design = read(HERE / 'design_matched.json')
    # Validate the historical lock and all base-result hashes before reading results.
    current = matched_sources(design)
    locked = read(out / 'study_lock.json')
    assert locked['source'] == current, 'Locked source differs; no relock permitted'
    assert locked['versions'] == runtime(design)
    assert read(out / 'design_matched.json') == design
    check = read(out / 'hash_check.json')
    assert check['passed'] == 108 and check['all_passed']
    timing = read(out / 'runtime.json')
    assert timing['status'] == 'completed' and timing['completed_streams'] == 108
    text = render(load_results(out, design), design)
    assert matched_sources(design) == current
    (out / 'analyze_stdout.txt').write_text(text)
    sys.stdout.write(text)


if __name__ == '__main__':
    main()
