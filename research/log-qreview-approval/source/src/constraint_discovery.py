"""
Step D.5 — Relational Constraint Discovery
==========================================
Sau khi BGP extraction (Step D) tìm được nhóm (user, resource) permit, bước này
tự động suy diễn các **relational constraints** giải thích tại sao những cặp đó
được phép truy cập.

Ý tưởng
-------
Mỗi biclique đã là một "maximal group" các users và resources có cấu trúc truy cập
giống nhau. Với mỗi biclique, ta lấy tập permit pairs thực tế từ log và tìm
attribute relationships nào giải thích chúng.

Các operator được hỗ trợ (theo format ABAC-Lab):
    eq       : u.X  =  r.Y   (user scalar == resource scalar)
    contains : u.X  ]  r.Y   (user SET ∋ resource scalar)
    elem_of  : u.X  [  r.Y   (user scalar ∈ resource SET)
    superset : u.X  >  r.Y   (user SET ⊇ resource SET)
    geq      : u.X  >= r.Y   (user numeric >= resource numeric)   [NEW]
    leq      : u.X  <= r.Y   (user numeric <= resource numeric)   [NEW]

Luồng tích hợp
--------------
BGP (Step D) → AugmentedBGP (Step D.5) → Reliability Filter (Step E, dùng cả
static pattern + constraint để tính confidence) → Evaluation (Step F)

Dữ liệu đầu vào
---------------
- bgps         : List[BGP] từ bgp_extraction.py
- bicliques    : List[Biclique] từ biclique.py
- log_positive : list[dict]  — L+ rows (chứa uid, rid)
- raw_user_attrs: dict[uid, dict]  — raw attributes (frozenset-valued cho multi-valued)
- raw_res_attrs : dict[rid, dict]  — raw resource attributes
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from itertools import product
from typing import Dict, FrozenSet, List, Optional, Tuple

from .bgp_extraction import BGP
from .biclique import Biclique

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Data structures
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class RelConstraint:
    """A discovered relational (cross-attribute) constraint."""
    u_attr: str     # user attribute name (raw, e.g. 'uid', 'teams', 'department')
    op: str         # 'eq' | 'contains' | 'elem_of' | 'superset'
    r_attr: str     # resource attribute name (raw, e.g. 'student', 'treatingTeam')
    support: float  # fraction of permit pairs satisfying this constraint (0..1)
    n_pairs: int    # absolute count of satisfying pairs

    OP_SYMBOL = {
        'eq':       '=',
        'contains': ']',
        'elem_of':  '[',
        'superset': '>',
        'geq':      '>=',
        'leq':      '<=',
    }

    def __repr__(self) -> str:
        sym = self.OP_SYMBOL.get(self.op, self.op)
        return (f"u.{self.u_attr} {sym} r.{self.r_attr}  "
                f"[support={self.support:.0%}, n={self.n_pairs}]")


@dataclass
class BiCliqueConstraints:
    """Discovered constraints for a single biclique."""
    biclique_index: int
    constraints: List[RelConstraint] = field(default_factory=list)
    n_permit_pairs: int = 0          # number of permit pairs in this biclique


@dataclass
class AugmentedBGP:
    """
    A BGP enriched with per-biclique relational constraints.

    Replaces the raw BGP namedtuple in the pipeline after Step D.5.
    The static BGP pattern is preserved unchanged; constraints are supplementary.
    """
    bgp: BGP                                    # original static BGP (unchanged)
    biclique_constraints: List[BiCliqueConstraints]  # per-biclique constraints

    # ── Convenience accessors ─────────────────────────────────────────────────
    @property
    def p_u(self) -> dict:
        return self.bgp.p_u

    @property
    def p_r(self) -> dict:
        return self.bgp.p_r

    @property
    def users(self) -> FrozenSet[str]:
        return self.bgp.users

    @property
    def resources(self) -> FrozenSet[str]:
        return self.bgp.resources

    @property
    def biclique_indices(self) -> list:
        return self.bgp.biclique_indices

    def all_constraints(self) -> List[RelConstraint]:
        """Return all constraints across all bicliques, keeping the one with MAX support per key."""
        seen: dict[tuple, RelConstraint] = {}
        for bc in self.biclique_constraints:
            for c in bc.constraints:
                key = (c.u_attr, c.op, c.r_attr)
                if key not in seen or c.support > seen[key].support:
                    seen[key] = c
        return sorted(seen.values(), key=lambda c: -c.support)

    def best_constraints(self, min_support: float = 0.5) -> List[RelConstraint]:
        """Return constraints that appear in at least one biclique with support >= min_support."""
        return [c for c in self.all_constraints() if c.support >= min_support]


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def augment_bgps(
    bgps: List[BGP],
    bicliques: List[Biclique],
    log_positive: List[dict],
    raw_user_attrs: Dict[str, dict],
    raw_res_attrs: Dict[str, dict],
    subject_col: str = 'uid',
    resource_col: str = 'rid',
    min_support: float = 0.8,
    top_k: int = 5,
) -> List[AugmentedBGP]:
    """
    Augment each BGP with discovered relational constraints.

    Parameters
    ----------
    bgps            : list of BGPs from bgp_extraction.extract_bgps()
    bicliques       : list of Biclique from biclique.enumerate_bicliques()
    log_positive    : L+ log rows (each row is a dict with uid/rid keys)
    raw_user_attrs  : raw (non-binarized) user attribute dicts
    raw_res_attrs   : raw (non-binarized) resource attribute dicts
    subject_col     : column name for user ID in log rows
    resource_col    : column name for resource ID in log rows
    min_support     : minimum fraction of permit pairs a constraint must satisfy
    top_k           : max constraints to keep per biclique

    Returns
    -------
    List[AugmentedBGP] — same order as input bgps
    """
    if not raw_user_attrs or not raw_res_attrs:
        logger.info("Constraint discovery skipped (no raw attributes available)")
        return [AugmentedBGP(bgp=b, biclique_constraints=[]) for b in bgps]

    # Build permit pair index: {(uid, rid)} → quick lookup
    permit_set: FrozenSet[Tuple[str, str]] = frozenset(
        (str(row[subject_col]), str(row[resource_col]))
        for row in log_positive
    )

    augmented = []
    for bgp in bgps:
        bc_constraints = []

        for bc_idx in bgp.biclique_indices:
            bc = bicliques[bc_idx]

            # Collect permit pairs within this biclique
            pairs = [
                (uid, rid)
                for uid in bc.users
                for rid in bc.resources
                if (uid, rid) in permit_set
            ]

            if not pairs:
                bc_constraints.append(BiCliqueConstraints(
                    biclique_index=bc_idx, n_permit_pairs=0
                ))
                continue

            constraints = _discover_for_pairs(
                pairs, raw_user_attrs, raw_res_attrs,
                min_support=min_support, top_k=top_k,
            )
            bc_constraints.append(BiCliqueConstraints(
                biclique_index=bc_idx,
                constraints=constraints,
                n_permit_pairs=len(pairs),
            ))

        augmented.append(AugmentedBGP(bgp=bgp, biclique_constraints=bc_constraints))

    n_with_constraints = sum(
        1 for ab in augmented if any(bc.constraints for bc in ab.biclique_constraints)
    )
    logger.info(
        "Constraint discovery: %d/%d BGPs have at least one relational constraint",
        n_with_constraints, len(augmented),
    )
    return augmented


def compute_augmented_confidence(
    aug_bgp: AugmentedBGP,
    log_positive: List[dict],
    log_all: List[dict],
    raw_user_attrs: Dict[str, dict],
    raw_res_attrs: Dict[str, dict],
    subject_col: str = 'uid',
    resource_col: str = 'rid',
    alpha: float = 1.0,
    beta: float = 1.0,
    min_constraint_support: float = 0.8,
) -> float:
    """
    Compute Laplace-smoothed confidence using the augmented rule
    (static pattern + best relational constraints).

    The augmented rule matches a log row if:
      1. The static pattern (p_u, p_r) matches (as before), AND
      2. At least one best constraint is satisfied  (OR semantics for multiple constraints)
         OR no constraints exist (fallback to static-only).

    Returns
    -------
    float — smoothed confidence in [0, 1]
    """
    from .bgp_extraction import bgp_to_flat_pattern
    from .preprocessing import matches_pattern

    flat_pat = bgp_to_flat_pattern(aug_bgp.bgp)
    best_constraints = aug_bgp.best_constraints(min_constraint_support)

    def _row_matches(row: dict) -> bool:
        # 1. Static pattern must match
        if not matches_pattern(row, flat_pat, {}, {}, subject_col, resource_col):
            return False
        # 2. If constraints exist, at least one must be satisfied
        if best_constraints:
            uid = str(row.get(subject_col, ''))
            rid = str(row.get(resource_col, ''))
            u_raw = raw_user_attrs.get(uid, {})
            r_raw = raw_res_attrs.get(rid, {})
            return any(_constraint_holds(u_raw, r_raw, c) for c in best_constraints)
        return True

    n_pos   = sum(1 for row in log_positive if _row_matches(row))
    n_total = sum(1 for row in log_all      if _row_matches(row))
    return (n_pos + alpha) / (n_total + alpha + beta)


# ─────────────────────────────────────────────────────────────────────────────
# Core discovery algorithm
# ─────────────────────────────────────────────────────────────────────────────

def _discover_for_pairs(
    pairs: List[Tuple[str, str]],
    raw_user_attrs: Dict[str, dict],
    raw_res_attrs: Dict[str, dict],
    min_support: float,
    top_k: int,
) -> List[RelConstraint]:
    """
    Core constraint discovery for a set of permit (uid, rid) pairs.

    For each (u_attr, r_attr, operator) combination, count how many pairs
    satisfy the constraint.  Keep those with support >= min_support.
    """
    if not pairs:
        return []

    n = len(pairs)

    # Collect attribute names present across the pairs
    u_attrs_present: set[str] = set()
    r_attrs_present: set[str] = set()
    for uid, rid in pairs:
        u_attrs_present.update(raw_user_attrs.get(uid, {}).keys())
        r_attrs_present.update(raw_res_attrs.get(rid, {}).keys())

    # Skip uninformative internal keys
    _SKIP = {'uid', 'rid'}

    results: List[RelConstraint] = []

    for u_attr, r_attr in product(u_attrs_present, r_attrs_present):
        if u_attr in _SKIP and r_attr in _SKIP:
            continue

        for op in ('eq', 'contains', 'elem_of', 'superset', 'geq', 'leq'):
            count = sum(
                1 for uid, rid in pairs
                if _constraint_holds(
                    raw_user_attrs.get(uid, {}),
                    raw_res_attrs.get(rid, {}),
                    _make_constraint(u_attr, op, r_attr),
                )
            )
            support = count / n
            if support >= min_support:
                results.append(RelConstraint(
                    u_attr=u_attr,
                    op=op,
                    r_attr=r_attr,
                    support=support,
                    n_pairs=count,
                ))

    # Sort: highest support first, break ties by specificity (shorter attr names)
    results.sort(key=lambda c: (-c.support, c.u_attr, c.r_attr))

    # Deduplicate: keep one constraint per (u_attr, r_attr) pair
    seen: dict[tuple, RelConstraint] = {}
    for c in results:
        key = (c.u_attr, c.r_attr)
        if key not in seen:
            seen[key] = c     # first = highest support (already sorted)

    deduped = list(seen.values())
    return deduped[:top_k]


def _make_constraint(u_attr: str, op: str, r_attr: str):
    """Helper to create a RelConstraint stub (without support) for _constraint_holds."""
    return RelConstraint(u_attr=u_attr, op=op, r_attr=r_attr, support=0.0, n_pairs=0)


def _constraint_holds(
    u_raw: dict,
    r_raw: dict,
    c: RelConstraint,
) -> bool:
    """
    Test whether a single relational constraint holds for one (user, resource) pair.

    Works on raw (possibly frozenset-valued) attributes.
    """
    u_val = u_raw.get(c.u_attr)
    r_val = r_raw.get(c.r_attr)

    if u_val is None or r_val is None:
        return False

    if c.op == 'eq':
        # Both must be scalars and equal
        if isinstance(u_val, frozenset) or isinstance(r_val, frozenset):
            return False
        return u_val == r_val

    elif c.op == 'contains':
        # user SET ∋ resource scalar
        u_set = u_val if isinstance(u_val, frozenset) else frozenset({u_val})
        if isinstance(r_val, frozenset):
            return False   # r_val must be scalar
        return r_val in u_set

    elif c.op == 'elem_of':
        # user scalar ∈ resource SET
        r_set = r_val if isinstance(r_val, frozenset) else frozenset({r_val})
        if isinstance(u_val, frozenset):
            return False   # u_val must be scalar
        return u_val in r_set

    elif c.op == 'superset':
        # user SET ⊇ resource SET
        u_set = u_val if isinstance(u_val, frozenset) else frozenset({u_val})
        r_set = r_val if isinstance(r_val, frozenset) else frozenset({r_val})
        return u_set.issuperset(r_set)

    elif c.op == 'geq':
        # Numeric: u.X >= r.Y  (both must be convertible to number)
        try:
            return float(u_val) >= float(r_val)
        except (TypeError, ValueError):
            return False

    elif c.op == 'leq':
        # Numeric: u.X <= r.Y
        try:
            return float(u_val) <= float(r_val)
        except (TypeError, ValueError):
            return False

    return False


# ─────────────────────────────────────────────────────────────────────────────
# Formatting helpers
# ─────────────────────────────────────────────────────────────────────────────

def format_augmented_bgp(aug_bgp: AugmentedBGP, index: int,
                          min_support: float = 0.5) -> str:
    """Human-readable representation of an AugmentedBGP."""
    from .bgp_extraction import format_bgp
    lines = format_bgp(aug_bgp.bgp, index).splitlines()

    best = aug_bgp.best_constraints(min_support)
    if best:
        lines.append("  Relational constraints (discovered):")
        for c in best:
            lines.append(f"    {c}")
    else:
        lines.append("  Relational constraints: (none with support >= {:.0%})".format(min_support))

    return "\n".join(lines)


def make_row_matcher(
    rule,
    binarized_user_attrs: Dict[str, dict],
    binarized_res_attrs: Dict[str, dict],
    raw_user_attrs: Dict[str, dict],
    raw_res_attrs: Dict[str, dict],
    subject_col: str,
    resource_col: str,
    min_constraint_support: float = 0.5,
):
    """
    Create a row-level matcher for an AugmentedBGP (or plain BGP).

    Returns a callable  ``matcher(row: dict) -> bool``  that is True when
    ``row`` is covered by ``rule``.

    Match logic
    -----------
    1. The static pattern (p_u, p_r) must match using *binarized* attributes.
    2. If the rule has relational constraints (AugmentedBGP with best_constraints),
       at least one constraint must hold using *raw* attributes.
       (OR semantics: if *any* constraint is satisfied the row is covered.)

    Parameters
    ----------
    rule                    : BGP or AugmentedBGP
    binarized_user_attrs    : binarized user attrs (for static pattern check)
    binarized_res_attrs     : binarized resource attrs (for static pattern check)
    raw_user_attrs          : raw (frozenset-valued) user attrs (for constraint check)
    raw_res_attrs           : raw resource attrs (for constraint check)
    subject_col             : row key for user id
    resource_col            : row key for resource id
    min_constraint_support  : min support for constraints to be considered
    """
    from .bgp_extraction import bgp_to_flat_pattern
    from .preprocessing import matches_pattern

    if isinstance(rule, AugmentedBGP):
        flat_pat   = bgp_to_flat_pattern(rule.bgp)
        best_cons  = rule.best_constraints(min_constraint_support)
    else:
        flat_pat   = bgp_to_flat_pattern(rule)
        best_cons  = []

    def matcher(row: dict) -> bool:
        # Step 1 — static pattern check (uses binarized attrs)
        if not matches_pattern(row, flat_pat,
                               binarized_user_attrs, binarized_res_attrs,
                               subject_col, resource_col):
            return False
        # Step 2 — relational constraint check (uses raw attrs)
        if best_cons:
            uid   = str(row.get(subject_col, ""))
            rid   = str(row.get(resource_col, ""))
            u_raw = raw_user_attrs.get(uid, {})
            r_raw = raw_res_attrs.get(rid, {})
            return any(_constraint_holds(u_raw, r_raw, c) for c in best_cons)
        return True

    return matcher
