"""Stdlib-only contract shared by the public API and isolated QSC worker."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
BUNDLE = PROJECT / 'vendor/qsc_v1'
REGISTRY = PROJECT / 'experiments/qsc_profiles_v1.json'
DATASETS = ('university', 'workforce', 'edocument')
STRATEGIES = ('tail', 'diverse', 'random')
PROFILES = ('qsc', 'baseline')
NATIVE_SHA256 = '0bdffd9eb82abc9ca804e4fd7c775a94c3d37fa1826b64f659e5fc699571ac1e'


def sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding='utf-8'))


def checked_relative(root: Path, name: str) -> Path:
    relative = Path(name)
    if relative.is_absolute() or '..' in relative.parts or name in ('', '.'):
        raise ValueError(f'Invalid artifact path: {name!r}')
    path = root / relative
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f'Artifact escapes its root: {name!r}')
    return path


def verify_runtime() -> dict:
    """Fail before importing the engine if a pinned source/config file changed."""
    manifest = read_json(BUNDLE / 'manifest.json')
    if manifest.get('origin_native_source_sha256') != NATIVE_SHA256:
        raise ValueError('Unsupported QSC native source version')
    files = manifest['files']
    bundle_hash = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    if bundle_hash != manifest['bundle_sha256']:
        raise ValueError('QSC bundle file registry is inconsistent')
    actual_files = {p.relative_to(BUNDLE).as_posix() for p in BUNDLE.rglob('*.py')}
    if actual_files != set(files):
        raise ValueError('QSC runtime file set differs from the pinned bundle')
    for name, expected in files.items():
        if sha_file(checked_relative(BUNDLE, name)) != expected:
            raise ValueError(f'QSC runtime checksum mismatch: {name}')
    if sha_file(REGISTRY) != manifest['profile_registry_sha256']:
        raise ValueError('QSC profile registry checksum mismatch')
    registry = read_json(REGISTRY)
    if registry.get('native_source_sha256') != NATIVE_SHA256:
        raise ValueError('QSC profile/native source versions differ')
    return manifest


def validate_spec(dataset: str, seed: int, strategy: str, profile: str) -> None:
    if dataset not in DATASETS:
        raise ValueError(f'dataset must be one of {DATASETS}')
    if type(seed) is not int or not 0 <= seed <= 2**31 - 1:
        raise ValueError('seed must be an integer between 0 and 2147483647')
    if strategy not in STRATEGIES:
        raise ValueError(f'strategy must be one of {STRATEGIES}')
    if profile not in PROFILES:
        raise ValueError(f'profile must be one of {PROFILES}')


def profile_config(dataset: str, profile: str = 'qsc') -> dict:
    validate_spec(dataset, 0, 'tail', profile)
    verify_runtime()
    config = deepcopy(read_json(REGISTRY)['profiles'][dataset])
    config['compress_rejection_reviews'] = profile == 'qsc'
    return config


def dataset_path(dataset: str) -> Path:
    validate_spec(dataset, 0, 'tail', 'qsc')
    path = PROJECT / 'datasets/abac-datasets' / f'{dataset}.abac'
    if sha_file(path) != read_json(REGISTRY)['datasets_sha256'][dataset]:
        raise ValueError(f'{dataset} differs from the validated fixed catalogue')
    return path


def execution_files() -> dict:
    paths = [*sorted((PROJECT / 'src/qsc').glob('*.py')),
             PROJECT / 'experiments/run_qsc.py', REGISTRY, BUNDLE / 'manifest.json']
    return {p.relative_to(PROJECT).as_posix(): sha_file(p) for p in paths}
