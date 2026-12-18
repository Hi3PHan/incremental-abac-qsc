"""
Step F — Evaluation
====================
Computes policy-mining quality metrics:

  coverage(rules, L+)
      Fraction of L+ entries matched by at least one rule.
      "How much of the observed permitted behaviour is explained?"

  resource_coverage(rules, all_resources)
      Fraction of known resources covered by at least one rule.

  precision(rules, L_all)
      Of all log entries matched by rules, what fraction are truly Permit?

  per_reason_recall(rules, L+)    [mNCat-specific]
      For each ground-truth policy group (identified by the 'Reason' column),
      what fraction of its L+ entries are explained?

Metrics are printed to stdout AND returned as a dict for programmatic use.
"""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

from .bgp_extraction import BGP, bgp_to_flat_pattern
from .preprocessing import matches_pattern

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def evaluate(
    rules: List[BGP],
    log_positive: List[dict],
    log_all: List[dict],
    user_attrs: Dict[str, dict],
    res_attrs: Dict[str, dict],
    subject_col: str,
    resource_col: str,
    decision_col: str,
    permit_value: str,
    reason_col: Optional[str] = None,
    abac_rules: Optional[list] = None,
    output_path: Optional[Path] = None,
    # Augmented evaluation (constraint-aware)
    augmented_rules: Optional[list] = None,   # List[AugmentedBGP] or None
    raw_user_attrs: Optional[Dict[str, dict]] = None,
    raw_res_attrs: Optional[Dict[str, dict]] = None,
    cd_min_support: float = 0.5,
) -> dict:
    """
    Run all evaluation metrics and return results as a dict.

    Parameters
    ----------
    rules           : filtered BGP rules (Step E output)
    log_positive    : L+ rows
    log_all         : all log rows
    user_attrs, res_attrs : binarized attribute dicts
    subject_col, resource_col, decision_col, permit_value : dataset schema
    reason_col      : optional label column for per-group recall (mNCat: 'Reason')
    abac_rules      : parsed AbacRule list from .abac datasets (for per-rule recall)
    output_path     : if given, save JSON report here
    augmented_rules : List[AugmentedBGP] — if provided, precision/coverage use
                      static pattern + relational constraints (more accurate)
    raw_user_attrs  : raw (non-binarized) user attrs for constraint evaluation
    raw_res_attrs   : raw resource attrs for constraint evaluation
    cd_min_support  : minimum constraint support to activate a constraint
    """
    # ── Build row matchers ────────────────────────────────────────────────────
    use_augmented = (
        augmented_rules is not None
        and raw_user_attrs
        and raw_res_attrs
    )

    if use_augmented:
        from .constraint_discovery import make_row_matcher
        matchers = [
            make_row_matcher(
                rule=ar,
                binarized_user_attrs=user_attrs,
                binarized_res_attrs=res_attrs,
                raw_user_attrs=raw_user_attrs,
                raw_res_attrs=raw_res_attrs,
                subject_col=subject_col,
                resource_col=resource_col,
                min_constraint_support=cd_min_support,
            )
            for ar in augmented_rules
        ]
    else:
        flat_patterns = [bgp_to_flat_pattern(bgp) for bgp in rules]
        matchers = [
            _make_static_matcher(fp, user_attrs, res_attrs, subject_col, resource_col)
            for fp in flat_patterns
        ]

    # -- Coverage (L+) --------------------------------------------------------
    cov = _coverage_m(matchers, log_positive)

    # -- Resource coverage (always uses flat patterns — resource-side only) ----
    all_resources = list({str(row[resource_col]) for row in log_all})
    flat_for_res = (
        [bgp_to_flat_pattern(ar.bgp) for ar in augmented_rules]
        if use_augmented
        else [bgp_to_flat_pattern(bgp) for bgp in rules]
    )
    res_cov = resource_coverage(flat_for_res, all_resources, res_attrs)

    # -- Precision ------------------------------------------------------------
    prec = _precision_m(matchers, log_all, decision_col, permit_value)

    # -- Per-reason recall (mNCat) --------------------------------------------
    per_reason: dict = {}
    if reason_col and log_positive and reason_col in log_positive[0]:
        per_reason = _per_reason_recall_m(matchers, log_positive, reason_col)

    # -- Per-rule recall (ABAC-Lab .abac datasets) ----------------------------
    per_abac_rule: dict = {}
    if abac_rules:
        per_abac_rule = _per_rule_recall_abac_m(matchers, log_positive, abac_rules)

    # -- Rule summary ---------------------------------------------------------
    rule_summaries = _rule_summaries(rules)

    results = {
        "n_rules": len(rules),
        "log_positive_size": len(log_positive),
        "log_all_size": len(log_all),
        "coverage": round(cov, 4),
        "resource_coverage": round(res_cov, 4),
        "precision": round(prec, 4),
        "augmented_evaluation": use_augmented,
        "per_reason_recall": {k: round(v, 4) for k, v in per_reason.items()},
        "per_abac_rule_recall": {k: round(v["recall"], 4) for k, v in per_abac_rule.items()},
        "rules": rule_summaries,
    }

    _print_results(results, per_abac_rule)

    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)

        class _SetEncoder(json.JSONEncoder):
            def default(self, obj):
                if isinstance(obj, (frozenset, set)):
                    return sorted(obj)
                return super().default(obj)

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False, cls=_SetEncoder)
        logger.info("Evaluation saved to %s", output_path)

    return results


# ─────────────────────────────────────────────────────────────────────────────
# Private matcher-based helpers (used by evaluate() above)
# ─────────────────────────────────────────────────────────────────────────────

def _make_static_matcher(flat_pat, user_attrs, res_attrs, subject_col, resource_col):
    """Return a closure (row -> bool) for a static flat pattern."""
    def matcher(row):
        return matches_pattern(row, flat_pat, user_attrs, res_attrs, subject_col, resource_col)
    return matcher


def _coverage_m(matchers, log_positive) -> float:
    """Fraction of L+ entries covered by >=1 matcher."""
    if not log_positive:
        return 0.0
    n = sum(1 for row in log_positive if any(m(row) for m in matchers))
    return n / len(log_positive)


def _precision_m(matchers, log_all, decision_col, permit_value) -> float:
    """Of all log entries matched by any rule, fraction that are truly Permit."""
    matched = [row for row in log_all if any(m(row) for m in matchers)]
    if not matched:
        return 0.0
    n_correct = sum(1 for row in matched if str(row.get(decision_col)) == permit_value)
    return n_correct / len(matched)


def _per_reason_recall_m(matchers, log_positive, reason_col) -> Dict[str, float]:
    """Recall per reason-group using matchers."""
    groups: Dict[str, List[dict]] = defaultdict(list)
    for row in log_positive:
        groups[str(row.get(reason_col, "unknown"))].append(row)
    return {
        reason: sum(1 for row in rows if any(m(row) for m in matchers)) / max(1, len(rows))
        for reason, rows in sorted(groups.items())
    }


def _per_rule_recall_abac_m(matchers, log_positive, abac_rules) -> Dict[str, dict]:
    """Per-ground-truth-rule recall using matchers."""
    groups: Dict[int, List[dict]] = defaultdict(list)
    for row in log_positive:
        rid_val = row.get("rule_id", -1)
        if rid_val != -1:
            groups[int(rid_val)].append(row)

    results: Dict[str, dict] = {}
    for rule in abac_rules:
        key = f"Rule#{rule.rule_id}: {rule.comment}" if rule.comment else f"Rule#{rule.rule_id}"
        rows = groups.get(rule.rule_id, [])
        n = len(rows)
        if n == 0:
            results[key] = {
                "recall": 0.0,
                "n_entries": 0,
                "rule_type": "relational" if rule.has_relational else "static",
                "note": "no L+ entries",
            }
            continue
        n_covered = sum(1 for row in rows if any(m(row) for m in matchers))
        results[key] = {
            "recall": round(n_covered / n, 4),
            "n_entries": n,
            "rule_type": "relational" if rule.has_relational else "static",
        }
    return results


# ─────────────────────────────────────────────────────────────────────────────
# Individual metric functions (public, backward-compatible)
# ─────────────────────────────────────────────────────────────────────────────

def coverage(
    flat_patterns: List[dict],
    log_positive: List[dict],
    user_attrs: Dict[str, dict],
    res_attrs: Dict[str, dict],
    subject_col: str,
    resource_col: str,
) -> float:
    """Fraction of L+ entries matched by ≥1 rule."""
    if not log_positive:
        return 0.0
    n_covered = sum(
        1 for row in log_positive
        if any(
            matches_pattern(row, pat, user_attrs, res_attrs, subject_col, resource_col)
            for pat in flat_patterns
        )
    )
    return n_covered / len(log_positive)


def resource_coverage(
    flat_patterns: List[dict],
    all_resources: List[str],
    res_attrs: Dict[str, dict],
) -> float:
    """Fraction of known resources covered by ≥1 rule (via r: pattern clauses)."""
    if not all_resources:
        return 0.0

    # Extract only the resource-side of each pattern
    res_patterns = []
    for pat in flat_patterns:
        r_pat = {k[2:]: v for k, v in pat.items() if k.startswith("r:")}
        if r_pat:
            res_patterns.append(r_pat)

    def _resource_matches(rid: str) -> bool:
        r_attrs = res_attrs.get(rid, {})
        return any(
            all(r_attrs.get(attr) == val for attr, val in r_pat.items())
            for r_pat in res_patterns
        )

    n_covered = sum(1 for rid in all_resources if _resource_matches(rid))
    return n_covered / len(all_resources)


def precision(
    flat_patterns: List[dict],
    log_all: List[dict],
    user_attrs: Dict[str, dict],
    res_attrs: Dict[str, dict],
    subject_col: str,
    resource_col: str,
    decision_col: str,
    permit_value: str,
) -> float:
    """
    Of all log entries matched by any rule, what fraction are truly Permit?
    """
    matched = [
        row for row in log_all
        if any(
            matches_pattern(row, pat, user_attrs, res_attrs, subject_col, resource_col)
            for pat in flat_patterns
        )
    ]
    if not matched:
        return 0.0
    n_correct = sum(1 for row in matched if str(row.get(decision_col)) == permit_value)
    return n_correct / len(matched)


def per_reason_recall(
    flat_patterns: List[dict],
    log_positive: List[dict],
    user_attrs: Dict[str, dict],
    res_attrs: Dict[str, dict],
    subject_col: str,
    resource_col: str,
    reason_col: str,
) -> Dict[str, float]:
    """
    For each distinct value of `reason_col` in L+, compute recall.
    (mNCat-specific: 'Reason' column = ground-truth policy name per row)
    """
    groups: Dict[str, List[dict]] = defaultdict(list)
    for row in log_positive:
        reason = str(row.get(reason_col, "unknown"))
        groups[reason].append(row)

    recall_by_reason: Dict[str, float] = {}
    for reason, rows in sorted(groups.items()):
        n = len(rows)
        n_covered = sum(
            1 for row in rows
            if any(
                matches_pattern(row, pat, user_attrs, res_attrs, subject_col, resource_col)
                for pat in flat_patterns
            )
        )
        recall_by_reason[reason] = n_covered / n if n > 0 else 0.0

    return recall_by_reason


def per_rule_recall_abac(
    flat_patterns: List[dict],
    log_positive: List[dict],
    user_attrs: Dict[str, dict],
    res_attrs: Dict[str, dict],
    subject_col: str,
    resource_col: str,
    abac_rules: list,
) -> Dict[str, dict]:
    """
    Per-rule recall for ABAC-Lab datasets.

    For each ground-truth AbacRule, computes:
        recall    = fraction of L+ rows generated by that rule that are covered
                    by at least one mined BGP rule
        n_entries = total L+ rows generated by that rule

    Also classifies each rule as 'static_only' or 'has_relational' to help
    interpret gaps: relational rules are expected to score lower because BGP
    patterns cannot express cross-attribute constraints.

    Returns dict keyed by 'Rule#{id}: {comment}' strings.
    """
    # Group L+ by rule_id
    groups: Dict[int, List[dict]] = defaultdict(list)
    for row in log_positive:
        rid_val = row.get("rule_id", -1)
        if rid_val != -1:
            groups[int(rid_val)].append(row)

    results: Dict[str, dict] = {}
    for rule in abac_rules:
        key = f"Rule#{rule.rule_id}: {rule.comment}" if rule.comment else f"Rule#{rule.rule_id}"
        rows = groups.get(rule.rule_id, [])
        n = len(rows)
        if n == 0:
            results[key] = {
                "recall": 0.0,
                "n_entries": 0,
                "rule_type": "relational" if rule.has_relational else "static",
                "note": "no L+ entries (rule may not match any pair)",
            }
            continue

        n_covered = sum(
            1 for row in rows
            if any(
                matches_pattern(row, pat, user_attrs, res_attrs, subject_col, resource_col)
                for pat in flat_patterns
            )
        )
        results[key] = {
            "recall": round(n_covered / n, 4) if n > 0 else 0.0,
            "n_entries": n,
            "rule_type": "relational" if rule.has_relational else "static",
        }

    return results


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _rule_summaries(rules: List[BGP]) -> list:
    summaries = []
    for i, bgp in enumerate(rules):
        summaries.append({
            "rule_id": i + 1,
            "n_bicliques": len(bgp.biclique_indices),
            "n_users": len(bgp.users),
            "n_resources": len(bgp.resources),
            "p_u": bgp.p_u,
            "p_r": bgp.p_r,
        })
    return summaries


def _print_results(results: dict, per_abac_rule: Optional[dict] = None) -> None:
    sep = "-" * 60
    print(f"\n{sep}")
    print("  BGP Policy Mining - Evaluation Report")
    print(sep)
    print(f"  Rules mined       : {results['n_rules']}")
    print(f"  L+ size           : {results['log_positive_size']}")
    print(f"  Coverage (L+)     : {results['coverage']:.1%}")
    print(f"  Resource coverage : {results['resource_coverage']:.1%}")
    print(f"  Precision         : {results['precision']:.1%}")
    if results.get("per_reason_recall"):
        print(f"\n  Per-policy recall (mNCat ground-truth labels):")
        for reason, rec in results["per_reason_recall"].items():
            filled = int(rec * 20)
            bar = "#" * filled + "." * (20 - filled)
            print(f"    [{bar}] {rec:.0%}  {reason}")
    if per_abac_rule:
        print(f"\n  Per-rule recall (ABAC-Lab ground-truth):")
        for rule_key, detail in per_abac_rule.items():
            rec  = detail["recall"]
            n    = detail["n_entries"]
            rtype = detail.get("rule_type", "?")
            filled = int(rec * 20)
            bar = "#" * filled + "." * (20 - filled)
            tag = " [relational]" if rtype == "relational" else ""
            print(f"    [{bar}] {rec:.0%}  (n={n}){tag}  {rule_key}")
    print(sep + "\n")


def write_rules_txt(
    rules: List[BGP],
    output_path: Path,
    dataset_name: str,
    action_filter: Optional[str],
    metrics: Optional[dict] = None,
) -> None:
    """
    Write mined rules in human-readable .txt format
    (matching the style of existing community_*_rules.txt files).
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(f"BGP Policy Mining Results\n")
        f.write(f"Dataset : {dataset_name}\n")
        f.write(f"Action  : {action_filter or 'all'}\n")
        f.write(f"Rules   : {len(rules)}\n")
        if metrics:
            f.write(f"Coverage (L+)     : {metrics.get('coverage', 0):.1%}\n")
            f.write(f"Resource coverage : {metrics.get('resource_coverage', 0):.1%}\n")
            f.write(f"Precision         : {metrics.get('precision', 0):.1%}\n")
        f.write("\n" + "=" * 70 + "\n\n")

        for i, bgp in enumerate(rules):
            f.write(f"Rule #{i + 1}\n")
            f.write(f"  Bicliques : {len(bgp.biclique_indices)}\n")
            f.write(f"  Users     : {len(bgp.users)}\n")
            f.write(f"  Resources : {len(bgp.resources)}\n")
            if bgp.p_u:
                f.write("  User pattern:\n")
                for k, v in sorted(bgp.p_u.items()):
                    f.write(f"    {k} = {v}\n")
            if bgp.p_r:
                f.write("  Resource pattern:\n")
                for k, v in sorted(bgp.p_r.items()):
                    f.write(f"    {k} = {v}\n")
            f.write("\n")

    logger.info("Rules written to %s", output_path)
