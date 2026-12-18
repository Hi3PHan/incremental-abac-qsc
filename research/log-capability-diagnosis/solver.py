"""Exact, evaluation-only maximum coverage with a feedback cardinality budget."""
from collections import Counter
import math
from time import perf_counter

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix


def union(sets):
    return set().union(*sets) if sets else set()


def greedy(sets, budget):
    selected, covered = [], set()
    while len(selected) < budget:
        available = [i for i in range(len(sets)) if i not in selected]
        if not available:
            break
        best = min(available, key=lambda i: (-len(sets[i] - covered), i))
        if not sets[best] - covered:
            break
        selected.append(best)
        covered.update(sets[best])
    return sorted(selected)


def maximum_coverage(sets, budget=10, incumbent=(), backend=None,
                     limits=(30., 180.), allow_shortcut=True):
    """Return a checked witness and conservative bounds, including on timeout.

    x_i are binary candidate choices. One continuous y per coverage signature
    has 0<=y<=1 and y<=sum(x_i); its objective weight is its permission count.
    With integral x, this compression preserves the maximum coverage exactly.
    """
    if budget < 0 or int(budget) != budget:
        raise ValueError('budget must be a nonnegative integer')
    sets = [frozenset(s) for s in sets]
    incumbent = sorted(set(incumbent))
    if len(incumbent) > budget or any(i < 0 or i >= len(sets) for i in incumbent):
        raise ValueError('invalid incumbent')
    universe = union(sets)
    signatures = Counter(tuple(i for i, s in enumerate(sets) if p in s) for p in sorted(universe))
    choices = [greedy(sets, budget), incumbent]
    selected = min(choices, key=lambda ids: (-len(union([sets[i] for i in ids])), ids))
    lower = len(union([sets[i] for i in selected]))
    upper = len(universe)
    result = dict(lower=lower, upper=upper, exact=False, selected_indices=selected,
                  union_count=upper, coverage_patterns=len(signatures), attempts=[],
                  model_seconds=0., solver_seconds=0., method=None)
    if not universe or budget == 0:
        result.update(lower=0, upper=0, exact=True, method='empty_or_zero_budget')
        return result
    if allow_shortcut and lower == upper:
        result.update(exact=True, method='feasible_witness_matches_union_upper_bound')
        return result
    started = perf_counter()
    patterns = sorted(signatures)
    n, m = len(sets), len(patterns)
    objective = np.zeros(n + m)
    integrality = np.zeros(n + m, dtype=np.uint8)
    integrality[:n] = 1
    matrix = lil_matrix((m + 1, n + m))
    matrix[0, :n] = 1
    for j, signature in enumerate(patterns):
        for i in signature:
            matrix[j + 1, i] = -1
        matrix[j + 1, n + j] = 1
        objective[n + j] = -signatures[signature]
    constraints = LinearConstraint(matrix.tocsc(), np.full(m + 1, -np.inf),
                                   np.array([budget] + [0.] * m))
    bounds = Bounds(np.zeros(n + m), np.ones(n + m))
    result['model_seconds'] = perf_counter() - started
    solve = backend or milp
    for limit in limits:
        started = perf_counter()
        answer = solve(objective, integrality=integrality, bounds=bounds,
                       constraints=constraints,
                       options={'time_limit': limit, 'mip_rel_gap': 0., 'presolve': True})
        elapsed = perf_counter() - started
        result['solver_seconds'] += elapsed
        status = int(answer.status)
        attempt = dict(status=status, message=str(answer.message), time_limit=limit,
                       elapsed_seconds=elapsed, dual_bound=None, incumbent_coverage=None)
        vector = getattr(answer, 'x', None)
        count = None
        if vector is not None:
            vector = np.asarray(vector)
            if vector.shape != (n + m,) or not np.isfinite(vector).all():
                raise RuntimeError('malformed solver incumbent')
            if np.max(np.abs(vector[:n] - np.rint(vector[:n]))) > 1e-5:
                raise RuntimeError('nonintegral solver incumbent')
            if np.min(vector[:n]) < -1e-5 or np.max(vector[:n]) > 1 + 1e-5:
                raise RuntimeError('out-of-range solver incumbent')
            ids = [i for i in range(n) if vector[i] > .5]
            if len(ids) > budget:
                raise RuntimeError('solver exceeded cardinality budget')
            count = len(union([sets[i] for i in ids]))
            attempt['incumbent_coverage'] = count
            if count > lower or count == lower and ids < selected:
                lower, selected = count, ids
        dual = getattr(answer, 'mip_dual_bound', None)
        if dual is not None and math.isfinite(float(dual)):
            attempt['dual_bound'] = float(dual)
            # Ceil, rather than round, preserves an upper bound under tolerance.
            upper = min(upper, math.ceil(-float(dual) + 1e-7))
        if status == 0:
            if count is None or not math.isclose(-float(answer.fun), count, abs_tol=1e-5):
                raise RuntimeError('optimal objective differs from reconstructed permissions')
            if count < lower:
                raise RuntimeError('optimal solver result worse than known feasible incumbent')
            lower = upper = count
            selected = ids
        if lower > upper:
            raise RuntimeError('solver bounds contradict feasible witness')
        result['attempts'].append(attempt)
        result.update(lower=lower, upper=upper, selected_indices=selected)
        if status == 0:
            result.update(exact=True, method='milp_optimal')
            return result
        if status != 1:
            raise RuntimeError(f'unexpected solver failure: {attempt}')
    result['method'] = 'unresolved_time_limit'
    return result
