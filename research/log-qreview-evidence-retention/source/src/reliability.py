"""
Step E — Reliability Filter
============================
Filters candidate BGP rules by computing their *reliability* — the minimum
smoothed confidence across the rule itself and all its significant refinements.

Key concepts
------------
confidence_smoothed(rule, L+, L_all, α, β)
    = (|{x ∈ L+ : rule matches x}| + α)
      / (|{x ∈ L_all : rule matches x}| + α + β)

    Laplace (add-α/β) smoothing prevents overconfidence on tiny support sets.

reliability(rule, ...)
    = min(
        confidence_smoothed(rule),
        min over all "significant" refinements ref of confidence_smoothed(ref)
      )

    A refinement is "significant" if its support in L_all ≥ N_min.
    This ensures we only penalise a rule for refinements that are actually
    observable in the data (the fix discussed in the original planning session).

filter_rules(candidates, ..., K)
    → keep only rules with reliability ≥ K
"""

from __future__ import annotations

import itertools
import logging
from typing import Dict, Iterator, List

from .bgp_extraction import BGP, bgp_to_flat_pattern
from .preprocessing import count_matching

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Inverted-index for fast pattern matching
# ─────────────────────────────────────────────────────────────────────────────

class LogIndex:
    """
    Pre-built inverted index: (prefixed_key, value) -> frozenset of row indices.

    Replaces repeated linear scans over the log with set intersections,
    giving ~50-200x speedup when checking many patterns against the same log.

    Usage
    -----
    idx_all = LogIndex(log_all, user_attrs, res_attrs, subject_col, resource_col)
    idx_pos = LogIndex(log_positive, ...)
    n_total = idx_all.count(pattern)
    n_pos   = idx_pos.count(pattern)
    """

    def __init__(
        self,
        log_rows: list[dict],
        user_attrs: dict,
        res_attrs: dict,
        subject_col: str,
        resource_col: str,
    ) -> None:
        self._n = len(log_rows)
        self._all_indices: frozenset[int] = frozenset(range(self._n))

        # Build: (prefixed_key, val) -> set of indices
        self._idx: dict[tuple, set[int]] = {}

        for i, row in enumerate(log_rows):
            uid = str(row.get(subject_col, ""))
            rid = str(row.get(resource_col, ""))
            u_attrs = user_attrs.get(uid, {})
            r_attrs = res_attrs.get(rid, {})

            for attr, val in u_attrs.items():
                k = (f"u:{attr}", str(val))
                if k not in self._idx:
                    self._idx[k] = set()
                self._idx[k].add(i)

            for attr, val in r_attrs.items():
                k = (f"r:{attr}", str(val))
                if k not in self._idx:
                    self._idx[k] = set()
                self._idx[k].add(i)

    def count(self, pattern: dict) -> int:
        """Count log rows matching all conditions in pattern (set intersection)."""
        if not pattern:
            return self._n

        result: frozenset[int] | None = None
        for key, val in pattern.items():
            k = (key, str(val))
            candidates = self._idx.get(k, set())
            if result is None:
                result = frozenset(candidates)
            else:
                result = result & candidates
            if not result:
                return 0   # early exit

        return len(result) if result is not None else self._n




# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def filter_rules(
    candidate_rules: List[BGP],
    log_positive: List[dict],
    log_all: List[dict],
    user_attrs: Dict[str, dict],
    res_attrs: Dict[str, dict],
    subject_col: str,
    resource_col: str,
    K: float = 0.5,
    N_min: int = 5,
    alpha: float = 1.0,
    beta: float = 1.0,
    max_refinement_depth: int = 1,
) -> List[BGP]:
    """
    Apply the reliability filter to a list of candidate BGP rules.

    Builds a LogIndex once and reuses it for all pattern lookups,
    giving ~50-200x speedup over repeated linear log scans.
    """
    # Build inverted indices once — O(n_log × n_attrs)
    idx_all = LogIndex(log_all, user_attrs, res_attrs, subject_col, resource_col)
    idx_pos = LogIndex(log_positive, user_attrs, res_attrs, subject_col, resource_col)

    reliable = []
    for bgp in candidate_rules:
        rel = reliability(
            bgp=bgp,
            idx_pos=idx_pos,
            idx_all=idx_all,
            user_attrs=user_attrs,
            res_attrs=res_attrs,
            N_min=N_min,
            alpha=alpha,
            beta=beta,
            max_refinement_depth=max_refinement_depth,
        )
        if rel >= K:
            reliable.append(bgp)

    logger.info(
        "Reliability filter (K=%.2f, N_min=%d): %d -> %d rules",
        K, N_min, len(candidate_rules), len(reliable),
    )
    return reliable


def reliability(
    bgp: BGP,
    idx_pos: "LogIndex",
    idx_all: "LogIndex",
    user_attrs: Dict[str, dict],
    res_attrs: Dict[str, dict],
    N_min: int = 5,
    alpha: float = 1.0,
    beta: float = 1.0,
    max_refinement_depth: int = 1,
    # Legacy params kept for compute_reliability_report compatibility
    log_positive: List[dict] | None = None,
    log_all: List[dict] | None = None,
    subject_col: str = "uid",
    resource_col: str = "rid",
) -> float:
    """
    Compute the reliability of a single BGP rule using pre-built LogIndex.
    reliability = min(conf(rule), min conf(refinement) for significant refinements)
    """
    flat_pattern = bgp_to_flat_pattern(bgp)

    # Base confidence
    min_conf = confidence_smoothed_idx(flat_pattern, idx_pos, None, alpha, beta, idx_all=idx_all)

    # Check refinements
    for ref_pattern in generate_refinements(bgp, user_attrs, res_attrs, max_refinement_depth):
        n_total = idx_all.count(ref_pattern)
        if n_total < N_min:
            continue   # not enough data -> skip

        ref_conf = confidence_smoothed_idx(ref_pattern, idx_pos, n_total, alpha, beta)
        if ref_conf < min_conf:
            min_conf = ref_conf
            if min_conf == 0.0:  # early exit — cannot go lower
                break

    return min_conf


def confidence_smoothed_idx(
    pattern: Dict[str, str],
    idx_pos: "LogIndex",
    n_total: int | None,
    alpha: float = 1.0,
    beta: float = 1.0,
    idx_all: "LogIndex" | None = None,
) -> float:
    """Laplace-smoothed confidence using pre-built LogIndex (fast path)."""
    n_pos = idx_pos.count(pattern)
    if n_total is None:
        n_total = idx_all.count(pattern)
    return (n_pos + alpha) / (n_total + alpha + beta)


def confidence_smoothed(
    pattern: Dict[str, str],
    log_positive: List[dict],
    log_all: List[dict],
    user_attrs: Dict[str, dict],
    res_attrs: Dict[str, dict],
    subject_col: str,
    resource_col: str,
    alpha: float = 1.0,
    beta: float = 1.0,
) -> float:
    """Legacy confidence_smoothed using linear scan (kept for compute_reliability_report)."""
    n_pos   = count_matching(log_positive, pattern, user_attrs, res_attrs, subject_col, resource_col)
    n_total = count_matching(log_all,      pattern, user_attrs, res_attrs, subject_col, resource_col)
    return (n_pos + alpha) / (n_total + alpha + beta)


def generate_refinements(
    bgp: BGP,
    user_attrs: Dict[str, dict],
    res_attrs: Dict[str, dict],
    max_depth: int = 1,
    max_per_bgp: int = 200,
) -> Iterator[Dict[str, str]]:
    """
    Generate refinements of a BGP rule by adding extra attribute-value pairs.

    A refinement is a strict superset of the current pattern.  We enumerate
    attribute-value pairs from all users/resources covered by the BGP that are
    NOT already in p_u / p_r, and yield their combinations up to `max_depth`.

    Parameters
    ----------
    bgp         : the BGP to refine
    user_attrs  : attribute dict (user_id → attrs)
    res_attrs   : attribute dict (resource_id → attrs)
    max_depth   : max additional attribute-value pairs per refinement (1 = fastest)
    """
    flat_pattern = bgp_to_flat_pattern(bgp)

    # Collect additional attribute-value pairs from users covered
    extra_u: Dict[str, set] = {}
    for uid in bgp.users:
        for attr, val in user_attrs.get(uid, {}).items():
            key = f"u:{attr}"
            if key not in flat_pattern:
                extra_u.setdefault(key, set()).add(val)

    # Collect additional attribute-value pairs from resources covered
    extra_r: Dict[str, set] = {}
    for rid in bgp.resources:
        for attr, val in res_attrs.get(rid, {}).items():
            key = f"r:{attr}"
            if key not in flat_pattern:
                extra_r.setdefault(key, set()).add(val)

    # Combine into candidate extra pairs (key, value)
    # Sort by descending frequency (most shared attrs first — most informative refinements)
    extra_pairs: List[tuple] = []
    for key, vals in {**extra_u, **extra_r}.items():
        for v in vals:
            extra_pairs.append((key, v))
    extra_pairs.sort(key=lambda kv: -len({**extra_u, **extra_r}.get(kv[0], set())))

    # Yield refined patterns (add 1..max_depth extra pairs), cap total to max_per_bgp
    count = 0
    for depth in range(1, max_depth + 1):
        for combo in itertools.combinations(extra_pairs, depth):
            if count >= max_per_bgp:
                return
            refined = dict(flat_pattern)
            for key, val in combo:
                # If different values exist for same key, skip contradictory combos
                if key in refined and refined[key] != val:
                    break
                refined[key] = val
            else:
                yield refined
                count += 1



# ─────────────────────────────────────────────────────────────────────────────
# Per-rule reliability report (for debugging / inspection)
# ─────────────────────────────────────────────────────────────────────────────

def compute_reliability_report(
    bgp: BGP,
    log_positive: List[dict],
    log_all: List[dict],
    user_attrs: Dict[str, dict],
    res_attrs: Dict[str, dict],
    subject_col: str,
    resource_col: str,
    N_min: int = 5,
    alpha: float = 1.0,
    beta: float = 1.0,
    max_refinement_depth: int = 1,
) -> dict:
    """
    Return a detailed reliability breakdown for a single BGP rule.
    Useful for debugging which refinement lowered the reliability.
    """
    flat_pattern = bgp_to_flat_pattern(bgp)

    base_conf = confidence_smoothed(
        pattern=flat_pattern,
        log_positive=log_positive,
        log_all=log_all,
        user_attrs=user_attrs,
        res_attrs=res_attrs,
        subject_col=subject_col,
        resource_col=resource_col,
        alpha=alpha,
        beta=beta,
    )
    n_pos = count_matching(log_positive, flat_pattern, user_attrs, res_attrs, subject_col, resource_col)
    n_total = count_matching(log_all, flat_pattern, user_attrs, res_attrs, subject_col, resource_col)

    refinement_details = []
    min_conf = base_conf

    for ref_pattern in generate_refinements(bgp, user_attrs, res_attrs, max_depth=max_refinement_depth):
        n_ref_total = count_matching(log_all, ref_pattern, user_attrs, res_attrs, subject_col, resource_col)
        if n_ref_total < N_min:
            continue
        ref_conf = confidence_smoothed(
            pattern=ref_pattern,
            log_positive=log_positive,
            log_all=log_all,
            user_attrs=user_attrs,
            res_attrs=res_attrs,
            subject_col=subject_col,
            resource_col=resource_col,
            alpha=alpha,
            beta=beta,
        )
        refinement_details.append({
            "extra_pairs": {k: v for k, v in ref_pattern.items() if k not in flat_pattern},
            "support_total": n_ref_total,
            "confidence": round(ref_conf, 4),
        })
        if ref_conf < min_conf:
            min_conf = ref_conf

    return {
        "base_confidence": round(base_conf, 4),
        "support_positive": n_pos,
        "support_total": n_total,
        "reliability": round(min_conf, 4),
        "n_significant_refinements": len(refinement_details),
        "refinements": sorted(refinement_details, key=lambda x: x["confidence"]),
    }
