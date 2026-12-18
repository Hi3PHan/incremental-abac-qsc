"""The 27 weighting configurations of the grid; each changes only triage/candidate weighting."""
from fractions import Fraction

TRIAGE = ('support', 'stability', 'diversity')
CANDIDATE = ('coverage', 'reliability', 'support', 'stability', 'diversity')
BASE = {'triage': (0.40, 0.30, 0.30), 'candidate': (0.35, 0.15, 0.10, 0.25, 0.15)}


def normalized(w):
    s = sum(w)
    return tuple(x / s for x in w)


def ratio_matrix(w):
    return [[a / b for b in w] for a in w]


def saaty(x):
    """Nearest value on Saaty's scale {1/9, ..., 1, ..., 9} (rounded in the >= 1 direction)."""
    if x >= 1:
        return float(min(9, max(1, round(x))))
    return 1.0 / min(9, max(1, round(1 / x)))


def saaty_matrix(w):
    n = len(w)
    m = [[1.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            m[i][j] = saaty(w[i] / w[j])
            m[j][i] = 1.0 / m[i][j]
    return m


def grid():
    out = {}
    for stage, names in (('candidate', CANDIDATE), ('triage', TRIAGE)):
        for j, name in enumerate(names):
            for f, tag in ((0.5, 'half'), (2.0, 'double')):
                w = list(BASE[stage]); w[j] *= f
                out[f'oat_{stage}_{name}_{tag}'] = {stage: dict(mode='ahp', weights=normalized(w))}
    for stage, names in (('candidate', CANDIDATE), ('triage', TRIAGE)):
        rest = 0.4 / (len(names) - 1)
        for j, name in enumerate(names):
            w = [rest] * len(names); w[j] = 0.6
            out[f'dominant_{stage}_{name}'] = {stage: dict(mode='ahp', weights=tuple(w))}
    out['ewm'] = {s: dict(mode='ewm') for s in ('triage', 'candidate')}
    out['critic_ahp'] = {s: dict(mode='critic_ahp') for s in ('triage', 'candidate')}
    out['saaty_rounded'] = {s: dict(mode='ahp', matrix=saaty_matrix(BASE[s])) for s in ('triage', 'candidate')}
    return out


def apply(cfg, spec):
    """Write one grid configuration into a profile config (in place)."""
    keymode = {'triage': 'weighting_mode', 'candidate': 'scoring_mode'}
    for stage, change in spec.items():
        part = cfg[stage]
        part[keymode[stage]] = change['mode']
        if 'weights' in change:
            part['ahp_pairwise_matrix'] = ratio_matrix(change['weights'])
        elif 'matrix' in change:
            part['ahp_pairwise_matrix'] = change['matrix']
    return cfg


if __name__ == '__main__':
    g = grid()
    print(len(g))
    for k, v in g.items():
        print(k, v)
