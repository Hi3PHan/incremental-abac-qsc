"""Dump the 108 main request streams with the pinned engine's own generator (no mining).

Each stream is built exactly as in src/qsc/worker.py and research/flow-noise-stress/worker.py:
EvolutionScenario.from_abac_file(catalogue, EvolutionConfig(total_batches=8, requests_per_batch=120,
seed=seed), holdout_count=2, holdout_strategy=strategy, holdout_seed=seed+50000), then
build_tape(reference, 960) from vendor/qsc_v1/src/incremental/replay.py.

Each file stores the tape exactly as build_tape returns it (a list of dicts with the fields
index, subject, object, action, truth_permit), serialised as json.dumps(tape, sort_keys=True,
separators=(",", ":")) and gzipped. The sha256 of the decompressed bytes is therefore the code's
own tape_hash(tape), the value the study summaries record as request_sha256.

Batches: request i belongs to batch i // 120 (8 batches of 120). The reference generator
(EvolutionScenario.generate_batch) stamps request i with timestamp = batch * 1,000,000 + (i mod 120);
the replay used by every flow (ReplayScenario) stamps it with timestamp = i. Neither field is
stored in the tape.

Run from the repository root:

    PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
        python -P -s -B datasets/request_streams/build_streams.py [--check] [--workers N]

Without --check it writes <domain>/<domain>_<seed>_<strategy>.json.gz and index.json next to this
file (refusing to overwrite). With --check it regenerates every stream and compares it, byte for
byte, with the stored files and index.json.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0, str(PROJECT / 'src/qsc'))
from contract import BUNDLE, dataset_path, sha_file, verify_runtime  # noqa: E402

DOMAINS = ('university', 'workforce', 'edocument')
SEEDS = tuple(range(31138, 31150))
STRATEGIES = ('tail', 'diverse', 'random')
BATCH = 120


def generate(cell):
    domain, seed, strategy = cell
    sys.path.insert(0, str(BUNDLE))
    from src.incremental.evolution import EvolutionConfig, EvolutionScenario
    from src.incremental.replay import build_tape, tape_hash
    import src.incremental.replay as replay
    assert Path(replay.__file__).resolve().is_relative_to(BUNDLE.resolve()), 'pinned engine not imported'
    reference = EvolutionScenario.from_abac_file(
        dataset_path(domain), EvolutionConfig(total_batches=8, requests_per_batch=BATCH, seed=seed),
        holdout_count=2, holdout_strategy=strategy, holdout_seed=seed + 50_000)
    tape = build_tape(reference, 960)
    digest = tape_hash(tape)
    payload = json.dumps(tape, sort_keys=True, separators=(',', ':')).encode()
    assert hashlib.sha256(payload).hexdigest() == digest
    changes = [dict(batch=c.batch_id, added_rule_id=c.added_rule.rule_id if c.added_rule else None,
                    removed_rule_key=c.removed_rule_key) for c in reference.changes]
    data = gzip.compress(payload, mtime=0)
    return cell, digest, len(tape), changes, data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    if os.environ.get('PYTHONHASHSEED') != '0':
        raise SystemExit('Set PYTHONHASHSEED=0 as the study runners do')
    manifest = verify_runtime()
    index_path = HERE / 'index.json'
    stored = json.loads(index_path.read_text()) if args.check else None
    if not args.check and index_path.exists():
        raise SystemExit(f'Refusing to overwrite {index_path}')
    cells = [(d, s, t) for d in DOMAINS for s in SEEDS for t in STRATEGIES]
    rows = []
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context('fork')) as pool:
        for (domain, seed, strategy), digest, n, changes, data in pool.map(generate, cells):
            name = f'{domain}/{domain}_{seed}_{strategy}.json.gz'
            path = HERE / name
            if args.check:
                if path.read_bytes() != data:
                    raise SystemExit(f'Stored stream differs from regenerated stream: {name}')
            else:
                if path.exists():
                    raise SystemExit(f'Refusing to overwrite {path}')
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
            rows.append(dict(domain=domain, seed=seed, strategy=strategy, file=name, requests=n,
                             request_sha256=digest, gzip_sha256=hashlib.sha256(data).hexdigest(),
                             holdout_seed=seed + 50_000, holdout_changes=changes))
    index = dict(generator='datasets/request_streams/build_streams.py', engine='vendor/qsc_v1',
                 runtime_bundle_sha256=manifest['bundle_sha256'],
                 catalogues_sha256={d: sha_file(dataset_path(d)) for d in DOMAINS},
                 batch_rule='batch = index // 120; 8 batches of 120 requests',
                 request_sha256_definition='src/incremental/replay.py tape_hash(tape) = sha256 of the decompressed '
                                           'file bytes, json.dumps(tape, sort_keys=True, separators=(",", ":"))',
                 streams=rows)
    if args.check:
        if stored != index:
            raise SystemExit('index.json differs from the regenerated streams')
        print(f'OK: {len(rows)} streams regenerate byte-for-byte')
    else:
        index_path.write_text(json.dumps(index, indent=2) + '\n')
        print(f'wrote {len(rows)} streams')


if __name__ == '__main__':
    main()
