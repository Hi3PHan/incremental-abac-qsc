"""Run the You-style baseline (and the supervision-matched arms) with the p0 feature.

Usage (same pinned interpreter and flags as ../README.md):
  run_p0.py full    --output <dir> [--workers N]
  run_p0.py matched --output <dir> [--workers N]
The existing run.py and matched/run_matched.py are imported unchanged; only the Features
class, the lock and the source hashes are replaced.  See DESIGN.md.
"""
from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / 'matched'))
import numpy as np
from scipy import sparse
import run
import run_matched

MODE = sys.argv.pop(1)
assert MODE in ('full', 'matched')
STATE = {}
ORIG_SOURCES = run.sources
ORIG_MATCHED_SOURCES = run_matched.matched_sources
ORIG_VERIFY = run.verify_stream


def p0_own():
    names = ['run_p0.py', 'DESIGN.md', 'design_p0.json', 'design_matched_p0.json']
    return {n: run.sha(HERE / n) for n in names}


def full_sources():
    return dict(base=ORIG_SOURCES(), p0=p0_own())


def matched_sources(design):
    return dict(base=ORIG_MATCHED_SOURCES(design), p0=p0_own())


def verify_stream(spec, rows, design):
    ref, tape, check = ORIG_VERIFY(spec, rows, design)
    STATE['dataset'] = spec['dataset']
    STATE['p0'] = ref.initial_policy()
    return ref, tape, check


class P0Features(run.Features):
    def __init__(self, users, objects, ops, design):
        super().__init__(users, objects, ops, design)
        p0 = STATE['p0']
        grid = run.policy_grid(STATE['dataset'], tuple(p0))
        assert grid.shape == (self.size(),)
        pick = np.random.default_rng(0).choice(self.size(), size=500, replace=False)
        assert all(bool(grid[i]) == bool(run.permits(p0, users, objects, perm)) for i, perm in zip(pick, self.permissions(pick)))
        self.p0 = sparse.csr_matrix(grid.astype(np.float64).reshape(-1, 1))
        self.metadata['feature_columns'] += 1
        self.metadata['p0_feature'] = dict(p0_rules=len(p0), p0_permitted_grid_points=int(grid.sum()))

    def matrix(self, indices):
        a = np.asarray(indices, dtype=np.int64)
        return sparse.hstack([super().matrix(a), self.p0[a]], format='csr')


def lock_full(out, relock=False):
    assert not relock
    design = run.read(HERE / 'design_p0.json')
    versions = run.runtime(design)
    path = out / 'study_lock.json'
    current = full_sources()
    if path.exists():
        assert run.read(path)['source'] == current, 'Locked source differs'
    else:
        assert not out.exists() or not any(out.iterdir()), 'Use an empty output folder'
        run.write(path, dict(source=current, locked_at_utc=run.utc(), versions=versions, inputs_generated=False))
        run.write(out / 'design_p0.json', design)
    return design


def lock_matched(out):
    design = run.read(HERE / 'design_matched_p0.json')
    versions = run.runtime(design)
    path = out / 'study_lock.json'
    current = matched_sources(design)
    if path.exists():
        assert run.read(path)['source'] == current, 'Locked source differs'
    else:
        assert not out.exists() or not any(out.iterdir()), 'Use an empty output folder'
        run.write(path, dict(source=current, locked_at_utc=run.utc(), versions=versions, inputs_generated=False))
        run.write(out / 'design_matched_p0.json', design)
    return design


def sources_rekeyed():
    # The worktree reads the same index files (identical sha256) under a different absolute prefix;
    # re-key them to the prefix recorded in the original lock so the original lock check compares hashes.
    cur = ORIG_SOURCES()
    locked = run.read(run_matched.BASE_OUT / 'study_lock.json')['source']['indexes']
    byname = {Path(k).name: k for k in locked}
    cur['indexes'] = {byname[Path(k).name]: v for k, v in cur['indexes'].items()}
    return cur


run_matched.sources = sources_rekeyed
# Stored base results are read from the main checkout (read-only), where the old index paths point.
run_matched.BASE_OUT = Path('/home/hi3phan/Data/NCKH/policy-mining-ewm-ahp/research/you-style-baseline/output')
run.verify_stream = verify_stream
run_matched.verify_stream = verify_stream
run.Features = P0Features
run_matched.Features = P0Features
run.sources = full_sources
run_matched.matched_sources = matched_sources
run.lock = lock_full
run_matched.lock = lock_matched

if __name__ == '__main__':
    (run.main if MODE == 'full' else run_matched.main)()
