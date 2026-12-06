"""Public QSC experiment API; frozen engine imports run in a separate process."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

from .contract import (BLAS_THREADS, NATIVE_SHA256, dataset_path, execution_files, profile_config,
                       read_json, checked_relative, sha_file, validate_spec, verify_runtime)


def run_experiment(*, dataset: str, seed: int, output: str | Path,
                   strategy: str = 'tail', profile: str = 'qsc',
                   timeout: float = 900) -> dict:
    """Run the fixed 960-event protocol, never overwrite a previous result.

    This API generates synthetic logs and uses a perfect simulated reviewer;
    it does not accept production access requests or grant real permissions.
    """
    validate_spec(dataset, seed, strategy, profile)
    if timeout <= 0:
        raise ValueError('timeout must be positive')
    verify_runtime()
    dataset_path(dataset)
    destination = Path(output).expanduser().resolve()
    if destination.exists():
        raise FileExistsError(f'Output already exists; choose a new directory: {destination}')
    # -I would ignore PYTHONHASHSEED. Remove Python environment overrides,
    # exclude cwd/user-site with -P/-s, and set the validated hash seed explicitly.
    env = {k: v for k, v in os.environ.items() if not k.startswith('PYTHON')}
    env.update(PYTHONHASHSEED='0', PYTHONDONTWRITEBYTECODE='1')
    env.update({name: '1' for name in BLAS_THREADS})
    worker = Path(__file__).with_name('worker.py')
    try:
        result = subprocess.run(
            [sys.executable, '-P', '-s', '-B', str(worker), '--dataset', dataset,
             '--seed', str(seed), '--strategy', strategy, '--profile', profile,
             '--output', str(destination)],
            env=env, text=True, capture_output=True, timeout=timeout, check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f'QSC run timed out; any incomplete output is retained: {destination}') from exc
    if result.returncode:
        detail = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(f'QSC worker failed; incomplete output retained at {destination}\n{detail}')
    verify_result(destination)
    return read_json(destination / 'summary.json')


def verify_result(output: str | Path) -> dict:
    """Verify receipt and output integrity; this is not a new semantic audit.

    The run's semantic audit is exported separately as audit.json. Hashes
    detect accidental changes; the receipt is not a cryptographic signature.
    """
    verify_runtime()
    root = Path(output).expanduser().resolve()
    receipt = read_json(root / 'receipt.json')
    if receipt.get('status') != 'completed' or receipt.get('version') != 'qsc-v1':
        raise ValueError('Result has no completed qsc-v1 receipt')
    if receipt.get('native_source_sha256') != NATIVE_SHA256:
        raise ValueError('Result native source version differs')
    if receipt.get('execution_files') != execution_files():
        raise ValueError('Result was produced by a different integration version')
    manifest = verify_runtime()
    if receipt.get('runtime_bundle_sha256') != manifest['bundle_sha256']:
        raise ValueError('Result runtime bundle version differs')
    hashes = receipt['artifact_hashes']
    actual = {p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()
              and p != root / 'receipt.json'}
    if actual != set(hashes):
        raise ValueError('Result artifact file set differs from its receipt')
    for name, expected in hashes.items():
        if sha_file(checked_relative(root, name)) != expected:
            raise ValueError(f'Result artifact checksum mismatch: {name}')
    spec = receipt['spec']
    validate_spec(spec['dataset'], spec['seed'], spec['strategy'], spec['profile'])
    config = read_json(root / 'config.json')
    if config != profile_config(spec['dataset'], spec['profile']):
        raise ValueError('Result config differs from the selected frozen profile')
    if receipt['dataset_sha256'] != sha_file(dataset_path(spec['dataset'])):
        raise ValueError('Result dataset checksum differs')
    audit = read_json(root / 'audit.json')
    summary = read_json(root / 'summary.json')
    if audit.get('status') != 'passed' or summary.get('status') != 'completed':
        raise ValueError('Result did not pass its run-time semantic checks')
    if any(summary.get(k) != v for k, v in spec.items()):
        raise ValueError('Summary and receipt experiment specifications differ')
    return {'status': 'passed', 'files': len(hashes), 'output': str(root),
            'semantic_audit': 'recorded in audit.json; not rerun by receipt verification'}
