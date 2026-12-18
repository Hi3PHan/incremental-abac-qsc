"""
src/log_synthesizer.py
=======================
Generates synthetic access logs (L+, L-) from parsed `.abac` data.

Strategy
--------
1. For each (user, resource) pair (or a sampled subset for large datasets):
   - Evaluate every rule against the pair.
   - If ANY rule matches → L+ entry; record the first matching rule_id.
   - Otherwise         → candidate L- entry.
2. Subsample L- entries to `neg_ratio × |L+|` (default 2:1) to keep logs sparse.

Output
------
A dict with keys compatible with preprocessing.build_acg():
    log_positive : list[dict]  — rows with Decision=permit_value
    log_all      : list[dict]  — L+ + sampled L-

Additionally returns:
    binarized_user_attrs : dict[uid, dict[str, str]]   — for BGP mining
    binarized_res_attrs  : dict[rid, dict[str, str]]   — for BGP mining
    rules                : List[AbacRule]               — for ground-truth eval

Binarization
------------
Set-valued attrs like `teams={oncTeam1 oncTeam2}` are expanded to:
    teams_oncTeam1 = "True"
    teams_oncTeam2 = "True"
Single-valued attrs kept as-is.
This lets the existing BGP pipeline work without modification.
"""

from __future__ import annotations

import logging
import random
from typing import List

from .abac_parser import AbacRule, Constraint, StaticCond

logger = logging.getLogger(__name__)

PERMIT_VALUE = "Permit"
DENY_VALUE   = "Deny"


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def synthesize_log(
    users: dict,
    resources: dict,
    rules: List[AbacRule],
    sample_rate: float = 1.0,
    neg_ratio: float = 2.0,
    seed: int = 42,
) -> tuple[list, list, dict, dict]:
    """
    Generate a synthetic access log from the parsed .abac data.

    Parameters
    ----------
    users       : dict[uid, dict[attr, val|frozenset]]  — raw user attributes
    resources   : dict[rid, dict[attr, val|frozenset]]  — raw resource attributes
    rules       : List[AbacRule]  — parsed ground-truth rules
    sample_rate : fraction of (user × resource) pairs to enumerate (1.0 = all)
    neg_ratio   : L- entries = neg_ratio × |L+|
    seed        : random seed for reproducibility

    Returns
    -------
    log_positive        : list[dict]  — Permit rows
    log_all             : list[dict]  — Permit + sampled Deny rows
    binarized_user_attrs: dict[uid, dict[str, str]]
    binarized_res_attrs : dict[rid, dict[str, str]]
    """
    rng = random.Random(seed)

    uid_list = list(users.keys())
    rid_list = list(resources.keys())

    # Build full cross-product pairs (or sample)
    all_pairs = [(u, r) for u in uid_list for r in rid_list]
    if sample_rate < 1.0:
        n_sample = max(1, int(len(all_pairs) * sample_rate))
        all_pairs = rng.sample(all_pairs, n_sample)
        logger.info("Sampled %d / %d user×resource pairs (rate=%.1f%%)",
                    n_sample, len(uid_list) * len(rid_list), sample_rate * 100)
    else:
        logger.info("Enumerating all %d user×resource pairs", len(all_pairs))

    positives: list[dict] = []
    negatives: list[dict] = []

    for uid, rid in all_pairs:
        u_attrs = users[uid]
        r_attrs = resources[rid]

        matched_rule_id = None
        matched_actions: frozenset = frozenset()

        for rule in rules:
            if _rule_matches(u_attrs, r_attrs, rule):
                matched_rule_id = rule.rule_id
                matched_actions = rule.actions
                break   # first matching rule wins

        if matched_rule_id is not None:
            # One row per action in the matching rule's action set
            for action in sorted(matched_actions):
                positives.append({
                    "uid": uid,
                    "rid": rid,
                    "action": action,
                    "Decision": PERMIT_VALUE,
                    "rule_id": matched_rule_id,
                    "rule_comment": next(
                        (r.comment for r in rules if r.rule_id == matched_rule_id), ""
                    ),
                })
        else:
            negatives.append({
                "uid": uid,
                "rid": rid,
                "action": "unknown",
                "Decision": DENY_VALUE,
                "rule_id": -1,
                "rule_comment": "",
            })

    # Sample negatives
    n_neg_target = int(len(positives) * neg_ratio)
    if len(negatives) > n_neg_target:
        negatives = rng.sample(negatives, n_neg_target)

    log_positive = positives
    log_all = positives + negatives

    logger.info(
        "Log synthesized: L+=%d  L-=%d  total=%d",
        len(log_positive), len(negatives), len(log_all),
    )

    # Binarize attributes for BGP mining
    binarized_user_attrs = {uid: binarize(attrs) for uid, attrs in users.items()}
    binarized_res_attrs  = {rid: binarize(attrs) for rid, attrs in resources.items()}

    return log_positive, log_all, binarized_user_attrs, binarized_res_attrs


# ─────────────────────────────────────────────────────────────────────────────
# Rule evaluation
# ─────────────────────────────────────────────────────────────────────────────

def _rule_matches(u_attrs: dict, r_attrs: dict, rule: AbacRule) -> bool:
    """
    Evaluate all conditions and constraints of `rule` against a (user, resource) pair.
    Returns True iff ALL conditions are satisfied.
    """
    # 1. Static user conditions
    for cond in rule.sub_conds:
        u_val = u_attrs.get(cond.attr)
        if u_val is None:
            return False
        if not _val_in_set(u_val, cond.values):
            return False

    # 2. Static resource conditions
    for cond in rule.res_conds:
        r_val = r_attrs.get(cond.attr)
        if r_val is None:
            return False
        if not _val_in_set(r_val, cond.values):
            return False

    # 3. Cross-attribute constraints
    for c in rule.constraints:
        if not _constraint_satisfied(u_attrs, r_attrs, c):
            return False

    return True


def _val_in_set(val, value_set: frozenset) -> bool:
    """
    Check if val (scalar or frozenset) intersects with value_set.

    - Scalar: val ∈ value_set
    - frozenset: val ∩ value_set ≠ ∅  (at least one element in the literal set)
    """
    if isinstance(val, frozenset):
        return bool(val & value_set)
    return val in value_set


def _constraint_satisfied(u_attrs: dict, r_attrs: dict, c: Constraint) -> bool:
    """Evaluate one cross-attribute constraint."""
    u_val = u_attrs.get(c.u_attr)
    r_val = r_attrs.get(c.r_attr)

    if c.op == "eq":
        # user.u_attr == resource.r_attr  (scalar equality)
        return u_val == r_val

    elif c.op == "contains":
        # user SET ∋ resource scalar  (teams ] treatingTeam)
        if u_val is None:
            return False
        u_set = u_val if isinstance(u_val, frozenset) else frozenset({u_val})
        return r_val in u_set

    elif c.op == "elem_of":
        # user scalar ∈ resource SET  (department [ departments)
        if r_val is None:
            return False
        r_set = r_val if isinstance(r_val, frozenset) else frozenset({r_val})
        return u_val in r_set

    elif c.op == "superset":
        # user SET ⊇ resource SET  (specialties > topics)
        if u_val is None:
            return False
        u_set = u_val if isinstance(u_val, frozenset) else frozenset({u_val})
        if r_val is None:
            r_set = frozenset()
        else:
            r_set = r_val if isinstance(r_val, frozenset) else frozenset({r_val})
        return u_set.issuperset(r_set)

    elif c.op == "geq":
        # Numeric: user.u_attr >= resource.r_attr
        try:
            return float(u_val) >= float(r_val)
        except (TypeError, ValueError):
            return False

    elif c.op == "leq":
        # Numeric: user.u_attr <= resource.r_attr
        try:
            return float(u_val) <= float(r_val)
        except (TypeError, ValueError):
            return False

    logger.warning("Unknown constraint operator: %s", c.op)
    return False


# ─────────────────────────────────────────────────────────────────────────────
# Binarization
# ─────────────────────────────────────────────────────────────────────────────

def binarize(attrs: dict) -> dict:
    """
    Convert multi-valued set attributes to boolean flags.

    Input : {'teams': frozenset({'oncTeam1', 'oncTeam2'}), 'position': 'doctor'}
    Output: {'teams_oncTeam1': 'True', 'teams_oncTeam2': 'True', 'position': 'doctor'}

    This lets the existing BGP mining pipeline work with set-valued attributes
    without any modifications.
    """
    result: dict = {}
    for key, val in attrs.items():
        if isinstance(val, frozenset):
            for elem in sorted(val):   # sorted for determinism
                result[f"{key}_{elem}"] = "True"
        else:
            result[key] = str(val)
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Coverage check helpers (for evaluate.py)
# ─────────────────────────────────────────────────────────────────────────────

def get_rule_positive_ids(
    rule_id: int,
    log_positive: list[dict],
) -> set[tuple]:
    """
    Return the set of (uid, rid, action) tuples in L+ generated by rule_id.
    Used in per-rule recall computation.
    """
    return {
        (row["uid"], row["rid"], row["action"])
        for row in log_positive
        if row.get("rule_id") == rule_id
    }
