"""Verbatim excerpt of abac_mining.py from github.com/koods1/semantic-abac-mining
(commit 82773963efc28093e3f7868fc5cb89fb6bf3f8ca, file sha256 b14c7615c40c853031ac29e111298c7a503f82d924b65b829306fd76e5635149),
Kumar, Sundaram, Sural, "Generation, Not Selection: LLM Proposals for Certified
Access-Control Policy Mining", 2026. MIT License, see LICENSE-kumar2026.

Only the non-LLM parts are kept: the encoder, the denial validity filter, dominance
pruning, the SG (Xu-Stoller-style seed-and-generalize) and FCA generators and the
greedy set-cover selector. Function bodies are unchanged; source line ranges:
  Encoder: lines 171-204
  covers: lines 207-209
  ProblemInstance: lines 216-232
  neg_cov_frac: lines 358-361
  validity_filter: lines 364-375
  _coverage_bits: lines 378-382
  prune_dominated: lines 385-403
  gen_sg: lines 410-443
  gen_fca: lines 450-495
  greedy_abac: lines 684-700
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from itertools import combinations
from typing import Iterable, Sequence

import numpy as np

class Encoder:
    """Maps (dimension, value) predicates to bit positions in an int64 mask.

    A <= 62 for both domains, so masks fit in a signed 64-bit integer and
    coverage tests vectorise: rule r covers request x iff (x & r) == r.
    """

    def __init__(self, schema: dict[str, list[str]]):
        self.schema = schema
        self.preds: list[tuple[str, str]] = [
            (dim, val) for dim, vals in schema.items() for val in vals
        ]
        if len(self.preds) >= 63:
            raise ValueError(f"A={len(self.preds)} too large for int64 masks")
        self.bit = {p: i for i, p in enumerate(self.preds)}

    @property
    def A(self) -> int:
        return len(self.preds)

    def mask_request(self, req: dict[str, str]) -> int:
        m = 0
        for dim, val in req.items():
            m |= 1 << self.bit[(dim, val)]
        return m

    def mask_rule(self, rule: dict[str, str]) -> int:
        return self.mask_request(rule)

    def rule_from_mask(self, m: int) -> dict[str, str]:
        return {dim: val for (dim, val) in self.preds if m >> self.bit[(dim, val)] & 1}

    def popcount(self, m: int) -> int:
        return int(m).bit_count()


def covers(rule_mask: int, req_masks: np.ndarray) -> np.ndarray:
    """Boolean coverage vector of one rule over an array of request masks."""
    return (req_masks & rule_mask) == rule_mask


@dataclass
class ProblemInstance:
    name: str
    schema: dict[str, list[str]]
    enc: Encoder
    gt_rules: list[int]              # ground-truth rule masks
    pos_train: np.ndarray            # int64 request masks
    neg_train: np.ndarray
    pos_test: np.ndarray
    neg_test: np.ndarray
    pos_train_reqs: list[dict[str, str]] = field(default_factory=list)
    neg_train_reqs: list[dict[str, str]] = field(default_factory=list)
    gt_support: list[int] = field(default_factory=list)   # positives per gt rule

    @property
    def s_star(self) -> int:
        return len(self.gt_rules)


def neg_cov_frac(rule_mask: int, neg: np.ndarray) -> float:
    if len(neg) == 0:
        return 0.0
    return float(covers(rule_mask, neg).mean())


def validity_filter(
    rules: Iterable[int], neg: np.ndarray, delta_max: float = 0.0
) -> tuple[list[int], int]:
    """Admit only rules whose coverage of the OBSERVED denials is <= delta_max.

    This is the step that makes Proposition 3 (generator-independent
    soundness) hold: nothing downstream can reintroduce a rule that covers an
    observed denial, whatever proposed it. Returns (admitted, n_rejected).
    """
    rules = list(rules)
    admitted = [r for r in rules if r != 0 and neg_cov_frac(r, neg) <= delta_max]
    return admitted, len(rules) - len(admitted)


def _coverage_bits(rule_mask: int, pos: np.ndarray) -> int:
    """Coverage of a rule over positives, packed as an int bitset (for subset
    tests during dominance pruning). Positive i occupies bit i."""
    cov = covers(rule_mask, pos)
    return int.from_bytes(np.packbits(cov, bitorder="little").tobytes(), "little")


def prune_dominated(rules: Sequence[int], pos: np.ndarray) -> list[int]:
    """Drop rules whose positive coverage is a subset of another rule's.

    Keeps the more general rule. Ties (identical coverage) keep the rule with
    fewer predicates, i.e. the more general conjunction.
    """
    uniq = sorted(set(rules))
    bits = {r: _coverage_bits(r, pos) for r in uniq}
    sizes = {r: int(r).bit_count() for r in uniq}
    order = sorted(uniq, key=lambda r: (-int(bits[r]).bit_count(), sizes[r]))
    kept: list[int] = []
    for r in order:
        br = bits[r]
        if br == 0:
            continue
        if any((br | bits[k]) == bits[k] for k in kept):
            continue          # dominated by something already kept
        kept.append(r)
    return kept


def gen_sg(inst: ProblemInstance, delta_max: float = 0.0) -> list[int]:
    """Bottom-up deletion from each positive's full conjunction.

    For each x in S+, start from b(x) and delete predicates one at a time in a
    fixed dimension order, accepting a deletion only while negative coverage
    stays <= delta_max; halt at the first dead end. Every emitted rule is a
    subset of a SINGLE request's predicates -- this is the anchoring of
    Proposition 1.
    """
    enc, neg = inst.enc, inst.neg_train
    dim_order = list(inst.schema.keys())
    bit_order = [
        enc.bit[(dim, val)]
        for dim in dim_order
        for val in inst.schema[dim]
    ]
    out: set[int] = set()
    for x in inst.pos_train.tolist():
        r = int(x)
        changed = True
        while changed:
            changed = False
            for b in bit_order:                     # fixed order
                if not (r >> b) & 1:
                    continue
                cand = r & ~(1 << b)
                if cand == 0:
                    continue
                if neg_cov_frac(cand, neg) <= delta_max:
                    r = cand
                    changed = True
                    break                           # restart the sweep
        out.add(r)
    return list(out)


def gen_fca(
    inst: ProblemInstance,
    sigma: float = 0.01,
    delta_max: float = 0.0,
    k: int = 3,
    max_groups: int = 200_000,
    seed: int = 0,
) -> list[int]:
    """Closures cl(G) = intersection of predicate sets, for 2 <= |G| <= k.

    Exhaustive enumeration is O(m^k A) -- infeasible for k=3 at m=2000
    (~1.3e9 triples) -- so groups are SAMPLED uniformly up to max_groups per
    size. Because only ~A distinct predicates exist, sampling recovers
    essentially all frequent closures; the cap is reported in the results.
    """
    pos = inst.pos_train
    m = len(pos)
    rng = random.Random(seed)
    min_support = max(1, int(sigma * m))

    closures: set[int] = set()
    for g in range(2, k + 1):
        n_exhaustive = 1
        for i in range(g):
            n_exhaustive = n_exhaustive * (m - i) // (i + 1)
        if n_exhaustive <= max_groups:
            groups: Iterable[tuple[int, ...]] = combinations(range(m), g)
        else:
            groups = (tuple(rng.sample(range(m), g)) for _ in range(max_groups))
        for grp in groups:
            c = int(pos[grp[0]])
            for j in grp[1:]:
                c &= int(pos[j])
                if c == 0:
                    break
            if c:
                closures.add(c)

    out = []
    for c in closures:
        if covers(c, pos).sum() < min_support:
            continue
        if neg_cov_frac(c, inst.neg_train) > delta_max:
            continue
        out.append(c)
    return out


def greedy_abac(pool: Sequence[int], pos: np.ndarray, max_rules: int = 20_000):
    """Classical greedy: repeatedly take the rule covering the most
    still-uncovered positives. Returns (selected_masks, marginal_gains)."""
    if not pool:
        return [], []
    cov = np.stack([covers(r, pos) for r in pool])       # (n_rules, n_pos)
    uncovered = np.ones(len(pos), dtype=bool)
    selected, gains = [], []
    while uncovered.any() and len(selected) < max_rules:
        g = (cov & uncovered).sum(axis=1)
        i = int(g.argmax())
        if g[i] == 0:
            break                                        # residual uncoverable
        selected.append(pool[i])
        gains.append(int(g[i]))
        uncovered &= ~cov[i]
    return selected, gains
