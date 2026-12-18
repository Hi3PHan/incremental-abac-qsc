"""Fidelity verification harness: K-LOG on Karimi et al. (2022) Table 5, Partial p1 (0.1%).

Evaluates rule extraction against the Table 5 benchmark targets with klog.py imported unchanged.
Run: .research-venv/bin/python -I run_fidelity.py [--seeds 91000-91029] [--out summary.json]
"""
import argparse, json, re, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import klog  # noqa: E402

ROOT = HERE.parents[3]
TARGET = dict(F=74.2, Qp=0.85, ACC=96.0, rules=7, WSC=29)
BAND = dict(F=2.0, Qp=0.02)
SEEDS = list(range(91000, 91030))
SIZES = (4, 4, 6, 6, 1, 4, 6, 12, 2)   # position, u.dept, crsTaken, crsTaught, isChair, type, crs, student, o.dept
OPS = ['readMyScores', 'addScore', 'readScore', 'changeScore', 'assignGrade', 'read', 'write', 'checkStatus', 'setStatus']
OP_COL = 9
TYPES = dict(application=1, gradebook=2, roster=3, transcript=4)
GRID = (0.20, 0.25, 0.30)
RELATIONS = ((2, 6), (3, 6), (2, 3), (1, 8))
ALPHA_ATTRS = 11  # |A| in Table 3, used by Definition 17


def universe(drop_uid_rules):
    """All atomic attribute combinations x operations; codes start at 1. Returns (columns int16, permit bool)."""
    grids = np.meshgrid(*[np.arange(1, n + 1) for n in SIZES], np.arange(len(OPS)), indexing='ij')
    cols = np.stack([g.ravel() for g in grids], axis=1).astype(np.int16)
    P, UD, CT, CG, CH, T, C, S, RD, op = cols.T
    o = lambda name: op == OPS.index(name)
    t = lambda name: T == TYPES[name]
    permit = np.zeros(len(cols), bool)
    permit |= o('readMyScores') & t('gradebook') & (CT == C)
    permit |= (o('addScore') | o('readScore')) & t('gradebook') & (CG == C)
    permit |= (o('changeScore') | o('assignGrade')) & (P == 3) & t('gradebook') & (CG == C)
    permit |= (o('read') | o('write')) & (UD == 3) & t('roster') & (T == TYPES['roster'])
    permit |= o('read') & (P == 3) & t('roster') & (CG == C)
    permit |= o('read') & (CH == 1) & t('transcript') & (UD == RD)
    permit |= o('read') & (UD == 3) & t('transcript')
    permit |= (o('read') | o('setStatus')) & (UD == 4) & t('application')
    if not drop_uid_rules:   # D1: uid = student relaxed to true
        permit |= o('read') & t('transcript')
        permit |= o('checkStatus') & t('application')
    return cols, permit


def hits(rules, cols, by_action):
    out = np.zeros(len(cols), bool)
    for rule in rules:
        base = (cols[:, OP_COL] == OPS.index(rule.action)) if by_action else np.ones(len(cols), bool)
        out |= klog.match_predicates(rule.filters, rule.relations, lambda i: cols[:, i], base)
    return out


def rates(granted, permit):
    positives, negatives = permit.sum(), (~permit).sum()
    tp = (granted & permit).sum() / positives
    fp = (granted & ~permit).sum() / negatives
    return float(tp), float(fp)


def score(rules, cols, permit, by_action):
    tp, fp = rates(hits(rules, cols, by_action), permit)
    precision = tp / (tp + fp) if tp else 0.
    f = 2 * precision * tp / (precision + tp) if tp else 0.
    wsc = sum(sum(1 for i, _, _ in r.filters if by_action or i != OP_COL) + len(r.relations) for r in rules)
    wsc_max = int(permit.sum()) * ALPHA_ATTRS
    dwsc = (wsc_max - wsc + 1) / wsc_max
    return dict(F=100 * f, Qp=2 * f * dwsc / (f + dwsc) if f else 0., ACC=100 * (tp + 1 - fp) / 2,
                TPr=tp, FPr=fp, rules=len(rules), WSC=wsc)


def parameters(ta, tr):
    return klog.Parameters(positive_attribute=ta, negative_attribute=ta, positive_relation=tr, negative_relation=tr)


def mine(pos, neg, ta, tr, by_action):
    if by_action:
        rows = lambda x: x[:, :OP_COL].astype(np.int16)
        acts = lambda x: [OPS[i] for i in x[:, OP_COL]]
    else:
        rows, acts = (lambda x: x), (lambda x: ['*'] * len(x))
    ranked, _ = klog.mine(rows(pos), rows(neg), acts(pos), acts(neg), RELATIONS, parameters(ta, tr))
    return [r for _, r in ranked]


def fold_ids(n, rng):
    ids = np.empty(n, int)
    ids[rng.permutation(n)] = np.arange(n) % 10
    return ids


def cv_thresholds(pos, neg, rng):
    fp_, fn_ = fold_ids(len(pos), rng), fold_ids(len(neg), rng)
    best = None
    for ta in GRID:
        for tr in GRID:
            accs = []
            for k in range(10):
                rules = mine(pos[fp_ != k], neg[fn_ != k], ta, tr, False)
                test = np.concatenate((pos[fp_ == k], neg[fn_ == k]))
                label = np.r_[np.ones((fp_ == k).sum(), bool), np.zeros((fn_ == k).sum(), bool)]
                tpr, fpr = rates(hits(rules, test, False), label)
                accs.append((tpr + 1 - fpr) / 2)
            mean = float(np.mean(accs))
            if best is None or mean > best[0] + 1e-12:
                best = (mean, ta, tr)
    return best[1], best[2], best[0]


U = {}


def init():
    for name, drop in (('U', False), ('Uminus', True)):
        U[name] = universe(drop)


def one_sample(seed):
    t0 = time.time()
    out = dict(seed=seed)
    for name in ('U', 'Uminus'):
        cols, permit = U[name]
        rng = np.random.default_rng(seed)
        pi, ni = np.flatnonzero(permit), np.flatnonzero(~permit)
        pos = cols[rng.choice(pi, round(.001 * len(pi)), replace=False)]
        neg = cols[rng.choice(ni, round(.001 * len(ni)), replace=False)]
        ta, tr, cv_acc = cv_thresholds(pos, neg, rng)
        key = 'P' if name == 'U' else 'S3'
        out[key] = dict(score(mine(pos, neg, ta, tr, False), cols, permit, False), tau_a=ta, tau_r=tr, cv_acc=cv_acc)
        if name == 'U':
            out['S2'] = score(mine(pos, neg, .25, .25, False), cols, permit, False)
            out['S1'] = score(mine(pos, neg, .25, .25, True), cols, permit, True)
            out['sample'] = dict(permits=len(pos), denies=len(neg))
    out['seconds'] = round(time.time() - t0, 1)
    return out


def check_seeds(seeds):
    registry = set(json.loads((ROOT / 'reviews/qsc-feedback-stress-20261102/seed_registry.json').read_text())['used_or_reserved_seeds'])
    clash = sorted(set(seeds) & registry)
    assert not clash and not any(31100 <= s < 31500 for s in seeds), f'Seeds already used: {clash}'


def bootstrap(values, rng):
    v = np.asarray(values)
    means = v[rng.integers(0, len(v), (10000, len(v)))].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def aggregate(rows, variant):
    rng = np.random.default_rng(42)
    result = {}
    for metric in ('F', 'Qp', 'ACC', 'rules', 'WSC'):
        v = np.array([r[variant][metric] for r in rows], float)
        result[metric] = dict(mean=float(v.mean()), sd=float(v.std(ddof=1)), median=float(np.median(v)),
                              min=float(v.min()), max=float(v.max()), ci95=bootstrap(v, rng))
    for metric in ('F', 'Qp'):
        lo, hi = TARGET[metric] - BAND[metric], TARGET[metric] + BAND[metric]
        v = np.array([r[variant][metric] for r in rows], float)
        result[metric]['share_in_band'] = float(((v >= lo) & (v <= hi)).mean())
    return result


def verdict(agg):
    inside, outside = [], []
    for m in ('F', 'Qp'):
        lo, hi = TARGET[m] - BAND[m], TARGET[m] + BAND[m]
        a = agg[m]
        inside.append(lo <= a['mean'] <= hi and a['ci95'][0] >= lo and a['ci95'][1] <= hi)
        outside.append(a['ci95'][1] < lo or a['ci95'][0] > hi)
    return 'PASS' if all(inside) else 'FAIL' if any(outside) else 'INCONCLUSIVE'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', default=f'{SEEDS[0]}-{SEEDS[-1]}')
    ap.add_argument('--out', default=str(HERE / 'summary.json'))
    ap.add_argument('--workers', type=int, default=15)
    args = ap.parse_args()
    a, b = map(int, args.seeds.split('-'))
    seeds = list(range(a, b + 1))
    check_seeds(seeds)
    t0 = time.time()
    with Pool(args.workers, initializer=init) as pool:
        rows = pool.map(one_sample, seeds, chunksize=1)
    init()
    sizes = {k: dict(L=int(len(v[0])), L_plus=int(v[1].sum()), L_minus=int((~v[1]).sum())) for k, v in U.items()}
    summary = dict(design='fidelity/DESIGN.md @ 27f0a04', target=TARGET, band=BAND, n_samples=len(rows), seeds=seeds,
                   universe=sizes, variants={v: aggregate(rows, v) for v in ('P', 'S1', 'S2', 'S3')},
                   verdict=verdict(aggregate(rows, 'P')) if len(rows) == len(SEEDS) else 'NOT-LOCKED-RUN',
                   wall_seconds=round(time.time() - t0, 1), per_sample=rows)
    Path(args.out).write_text(json.dumps(summary, indent=1))
    p = summary['variants']['P']
    print(summary['verdict'], 'F', round(p['F']['mean'], 2), 'Qp', round(p['Qp']['mean'], 3), 'wall', summary['wall_seconds'])


if __name__ == '__main__':
    main()
