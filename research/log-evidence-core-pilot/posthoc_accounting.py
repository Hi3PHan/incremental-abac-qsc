"""Read frozen exports only; no generation, feedback or quality reruns.

Graph/index JSON payload sizes are storage proxies, never process memory.
Target completion accounting is evaluation-only and cannot affect the engine.
"""
import argparse
import csv
import gzip
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_gz(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def payload_bytes(value):
    return len(json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode('utf-8'))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    inventory = json.loads((out / 'artifact_inventory.json').read_text())['files']

    def checked(path):
        assert sha(path) == inventory[str(path.relative_to(out))], path
        return path

    rows, groups = [], defaultdict(list)
    index = json.loads(checked(out / 'historical_snapshot_index.json').read_text())
    for group in sorted(index['groups'], key=lambda g: (g['dataset'], g['seed'], g['strategy'])):
        data = load_gz(checked(out / group['folder'] / 'snapshot_input.json.gz'))
        for profile in ['M0', 'E']:
            stream = []
            for frame in data['frames']:
                structure = frame['profiles'][profile]['structure']
                graph = payload_bytes(structure['graph'])
                bicliques = payload_bytes(structure['bicliques'])
                row = dict(dataset=group['dataset'], seed=group['seed'], strategy=group['strategy'],
                           batch=frame['batch'], profile=profile, graph_payload_bytes=graph,
                           biclique_payload_bytes=bicliques, combined_payload_bytes=graph + bicliques)
                rows.append(row)
                stream.append(row)
            groups[group['dataset'], profile].append(stream)
    assert len(rows) == 864
    with (out / 'snapshot_payload_sizes.csv').open('w') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summaries = []
    for (dataset, profile), streams in sorted(groups.items()):
        summary = dict(dataset=dataset, profile=profile, streams=len(streams))
        assert len(streams) == 18 and all(len(stream) == 8 for stream in streams)
        for field in ['graph_payload_bytes', 'biclique_payload_bytes', 'combined_payload_bytes']:
            summary['mean_stream_peak_' + field] = statistics.mean(max(r[field] for r in stream) for stream in streams)
            summary['cohort_max_' + field] = max(r[field] for stream in streams for r in stream)
        summaries.append(summary)
    write_json(out / 'snapshot_payload_size_summary.json', dict(
        scope='Canonical UTF-8 JSON graph/index payloads on common-Pt historical snapshots; not native dev RAM',
        excludes='Python object allocation, permission tuple ownership, triage/promoted records, admission IDs, caches and process memory',
        memory_was_measured=False, generator_calls=0, reviewer_calls=0, rows=summaries))

    native = json.loads(checked(out / 'raw_dev_index.json').read_text())['rows']
    assert len(native) == 108 and all(r['status'] == 'completed' for r in native)
    references = {}
    for row in native:
        if row['dataset'] == 'edocument' and row['method'] == 'M0':
            reference = load_gz(checked(out / row['folder'] / 'evaluation_reference.json.gz'))
            for target in reference['targets']:
                references[row['seed'], row['strategy'], target['target_id']] = len(target['delta'])
    buckets = defaultdict(lambda: dict(target_streams=0, recovered_permission_difference=0))
    with checked(out / 'dev_target_changes.csv').open() as handle:
        for row in csv.DictReader(handle):
            if row['dataset'] != 'edocument':
                continue
            size = references[int(row['seed']), row['strategy'], int(row['target_id'])]
            before, after = (int(row[f'{p}_full']) for p in ['M0', 'E'])
            label = 'newly_full' if after > before else 'lost_full' if after < before else 'unchanged_full_status'
            delta = (float(row['E_partial']) - float(row['M0_partial'])) * size
            assert math.isclose(delta, round(delta), abs_tol=1e-8)
            buckets[label]['target_streams'] += 1
            buckets[label]['recovered_permission_difference'] += round(delta)
    assert dict(buckets) == dict(
        newly_full=dict(target_streams=6, recovered_permission_difference=214),
        lost_full=dict(target_streams=2, recovered_permission_difference=-82),
        unchanged_full_status=dict(target_streams=28, recovered_permission_difference=-4619))
    write_json(out / 'dev_completion_accounting.json', dict(
        scope='Evaluation-only permission counts within target x stream, not independent business permissions',
        cells_completed=108, cells_excluded=0, edocument=buckets, net_permission_difference=-4487,
        source_sha256=json.loads((out / 'dev_protocol.json').read_text())['source_sha256'],
        generator_calls=0, reviewer_calls=0, helper_sha256=sha(Path(__file__))))
    print(json.dumps(summaries, indent=2))


if __name__ == '__main__':
    main()
