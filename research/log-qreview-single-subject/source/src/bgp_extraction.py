"""
Step D — BGP Extraction (DFS Bottom-up)
=========================================
Extracts Biclique Graph Patterns (BGPs) from G_κ.

A BGP is a group K of bicliques whose users share a common attribute pattern p_u
and whose resources share a common attribute pattern p_r, with:
    |K|          ≥ s    (minimum group size — enough bicliques)
    |p_u ∪ p_r|  ≥ l    (minimum total attribute-value pairs in the rule)

Algorithm (Section 4.1 of BGP paper)
-------------------------------------
For each biclique κ in G_κ:
  1. Compute attribute intersection for users(κ) → candidate p_u
  2. Compute attribute intersection for resources(κ) → candidate p_r
  3. DFS-expand along G_κ edges to gather all bicliques consistent with these patterns
  4. If group size ≥ s and pattern complexity ≥ l, record as BGP
  5. Memoize by frozenset(pattern) to avoid duplicate computation
"""

from __future__ import annotations

import logging
from collections import namedtuple
from typing import Dict, FrozenSet, List, Optional, Set, Tuple

import networkx as nx

from .biclique import Biclique

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Data structures
# ─────────────────────────────────────────────────────────────────────────────

BGP = namedtuple(
    "BGP",
    [
        "biclique_indices",   # List[int]  — indices into original biclique list
        "p_u",                # Dict[str, str]  — user pattern {"attr": "value", ...}
        "p_r",                # Dict[str, str]  — resource pattern
        "users",              # FrozenSet[str]  — union of all users in group
        "resources",          # FrozenSet[str]  — union of all resources in group
    ],
)


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def extract_bgps(
    G_kappa: nx.Graph,
    bicliques: List[Biclique],
    user_attrs: Dict[str, dict],
    res_attrs: Dict[str, dict],
    s: int = 2,
    l: int = 2,
) -> List[BGP]:
    """
    Extract all BGPs from G_κ.

    Parameters
    ----------
    G_kappa     : biclique overlap graph (Step C output)
    bicliques   : list of maximal bicliques (Step B output)
    user_attrs  : dict[user_id, attr_dict]
    res_attrs   : dict[resource_id, attr_dict]
    s           : minimum number of bicliques in a BGP group
    l           : minimum number of distinct attribute-value pairs in p_u ∪ p_r

    Returns
    -------
    List[BGP] — deduplicated, sorted by coverage (users × resources) descending
    """
    seen_patterns: Set[FrozenSet] = set()
    results: List[BGP] = []

    nodes_sorted = sorted(
        G_kappa.nodes,
        key=lambda n: G_kappa.nodes[n]["n_users"] * G_kappa.nodes[n]["n_resources"],
        reverse=True,
    )

    for kappa in nodes_sorted:
        bc = bicliques[kappa]

        # Compute attribute intersections for this biclique
        p_u = _intersect_user_attrs(bc.users, user_attrs)
        p_r = _intersect_res_attrs(bc.resources, res_attrs)

        # Skip if pattern complexity is already below threshold at single biclique
        if len(p_u) + len(p_r) == 0:
            continue

        pattern_key = _pattern_key(p_u, p_r)
        if pattern_key in seen_patterns:
            continue

        # DFS gather: find all bicliques in G_κ consistent with these patterns
        group_indices = _dfs_gather(
            G_kappa=G_kappa,
            bicliques=bicliques,
            start=kappa,
            p_u=p_u,
            p_r=p_r,
            user_attrs=user_attrs,
            res_attrs=res_attrs,
        )

        if len(group_indices) < s:
            seen_patterns.add(pattern_key)
            continue

        # Recompute shared pattern across the full group (may be stricter)
        all_users    = frozenset().union(*(bicliques[i].users     for i in group_indices))
        all_resources = frozenset().union(*(bicliques[i].resources for i in group_indices))
        final_p_u = _intersect_user_attrs(all_users, user_attrs)
        final_p_r = _intersect_res_attrs(all_resources, res_attrs)

        if len(final_p_u) + len(final_p_r) < l:
            seen_patterns.add(pattern_key)
            continue

        final_key = _pattern_key(final_p_u, final_p_r)
        if final_key in seen_patterns:
            continue

        bgp = BGP(
            biclique_indices=group_indices,
            p_u=final_p_u,
            p_r=final_p_r,
            users=all_users,
            resources=all_resources,
        )
        results.append(bgp)
        seen_patterns.add(pattern_key)
        seen_patterns.add(final_key)

    # Sort by coverage area (users × resources) descending
    results.sort(key=lambda b: len(b.users) * len(b.resources), reverse=True)
    logger.info("BGP extraction: %d patterns found (s=%d, l=%d)", len(results), s, l)
    return results


# ─────────────────────────────────────────────────────────────────────────────
# DFS gather
# ─────────────────────────────────────────────────────────────────────────────

def _dfs_gather(
    G_kappa: nx.Graph,
    bicliques: List[Biclique],
    start: int,
    p_u: Dict[str, str],
    p_r: Dict[str, str],
    user_attrs: Dict[str, dict],
    res_attrs: Dict[str, dict],
) -> List[int]:
    """
    DFS from `start` in G_κ, collecting all biclique indices whose
    users all satisfy p_u AND whose resources all satisfy p_r.
    """
    visited: Set[int] = set()
    stack = [start]
    group: List[int] = []

    while stack:
        node = stack.pop()
        if node in visited:
            continue
        visited.add(node)

        bc = bicliques[node]
        if _biclique_satisfies(bc, p_u, p_r, user_attrs, res_attrs):
            group.append(node)
            stack.extend(n for n in G_kappa.neighbors(node) if n not in visited)

    return group


def _biclique_satisfies(
    bc: Biclique,
    p_u: Dict[str, str],
    p_r: Dict[str, str],
    user_attrs: Dict[str, dict],
    res_attrs: Dict[str, dict],
) -> bool:
    """Return True if ALL users in bc satisfy p_u AND all resources satisfy p_r."""
    for uid in bc.users:
        attrs = user_attrs.get(uid, {})
        if not _entity_satisfies(attrs, p_u):
            return False
    for rid in bc.resources:
        attrs = res_attrs.get(rid, {})
        if not _entity_satisfies(attrs, p_r):
            return False
    return True


def _entity_satisfies(entity_attrs: dict, pattern: Dict[str, str]) -> bool:
    """Return True if the entity's attributes contain all key-value pairs in pattern."""
    for attr, val in pattern.items():
        if entity_attrs.get(attr) != val:
            return False
    return True


# ─────────────────────────────────────────────────────────────────────────────
# Attribute intersection helpers
# ─────────────────────────────────────────────────────────────────────────────

def _intersect_user_attrs(
    user_ids: FrozenSet[str],
    user_attrs: Dict[str, dict],
) -> Dict[str, str]:
    """
    Return the attribute-value pairs shared by ALL users.
    i.e., attr=val must be identical across every user in the set.
    """
    return _intersect_attrs(user_ids, user_attrs)


def _intersect_res_attrs(
    resource_ids: FrozenSet[str],
    res_attrs: Dict[str, dict],
) -> Dict[str, str]:
    return _intersect_attrs(resource_ids, res_attrs)


def _intersect_attrs(
    entity_ids: FrozenSet[str],
    attr_map: Dict[str, dict],
) -> Dict[str, str]:
    if not entity_ids:
        return {}

    ids = list(entity_ids)
    # Start with attributes of the first entity
    result = dict(attr_map.get(ids[0], {}))

    for eid in ids[1:]:
        e_attrs = attr_map.get(eid, {})
        # Keep only attrs where value matches across all entities
        keys_to_remove = [
            k for k, v in result.items()
            if e_attrs.get(k) != v
        ]
        for k in keys_to_remove:
            del result[k]

        if not result:
            break

    return result


# ─────────────────────────────────────────────────────────────────────────────
# Utilities
# ─────────────────────────────────────────────────────────────────────────────

def _pattern_key(p_u: Dict[str, str], p_r: Dict[str, str]) -> FrozenSet:
    """Hashable representation of a (p_u, p_r) pair for deduplication."""
    u_items = frozenset(("u:" + k, v) for k, v in p_u.items())
    r_items = frozenset(("r:" + k, v) for k, v in p_r.items())
    return u_items | r_items


def bgp_to_flat_pattern(bgp: BGP) -> Dict[str, str]:
    """
    Convert a BGP to the flat pattern format used by preprocessing.matches_pattern().

    Keys are prefixed:  "u:<attr>"  or  "r:<attr>"
    """
    pattern = {}
    for k, v in bgp.p_u.items():
        pattern[f"u:{k}"] = v
    for k, v in bgp.p_r.items():
        pattern[f"r:{k}"] = v
    return pattern


def format_bgp(bgp: BGP, index: int) -> str:
    """Human-readable representation of a BGP rule."""
    lines = [
        f"Rule #{index + 1}",
        f"  Bicliques in group : {len(bgp.biclique_indices)}",
        f"  Users covered      : {len(bgp.users)}",
        f"  Resources covered  : {len(bgp.resources)}",
        "  User pattern (p_u) :",
    ]
    if bgp.p_u:
        for k, v in sorted(bgp.p_u.items()):
            lines.append(f"    {k} = {v}")
    else:
        lines.append("    (no shared user attributes)")
    lines.append("  Resource pattern (p_r) :")
    if bgp.p_r:
        for k, v in sorted(bgp.p_r.items()):
            lines.append(f"    {k} = {v}")
    else:
        lines.append("    (no shared resource attributes)")
    return "\n".join(lines)
