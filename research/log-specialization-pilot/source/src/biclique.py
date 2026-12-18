"""
Step B — Maximal Biclique Enumeration
======================================
Uses Formal Concept Analysis (FCA) to enumerate all maximal bicliques of the
bipartite ACG.  In FCA terms:

    objects    = user IDs   (U-side of bipartite graph)
    properties = resource IDs (R-side of bipartite graph)
    incidence  = G has edge (user, resource)

Each *formal concept* (extent, intent) corresponds to exactly one maximal biclique:
    extent  → set of users
    intent  → set of resources

Strategy
--------
1. Try `fcapy` (faster, C-backed lattice).
2. Fall back to a pure-Python NextClosure implementation (always available).

Pruning
-------
Bicliques with |users| < min_support are discarded to prevent lattice explosion.
"""

from __future__ import annotations

import logging
from collections import namedtuple
from typing import FrozenSet, List

import networkx as nx

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Data structures
# ─────────────────────────────────────────────────────────────────────────────

Biclique = namedtuple("Biclique", ["users", "resources"])
# users    : frozenset[str]
# resources: frozenset[str]


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def enumerate_bicliques(
    G: nx.Graph,
    min_support: int = 2,
    diagnostics: dict | None = None,
) -> List[Biclique]:
    """
    Enumerate all maximal bicliques of bipartite graph G.

    Parameters
    ----------
    G           : bipartite nx.Graph (bipartite=0 → users, bipartite=1 → resources)
    min_support : discard bicliques with fewer than this many users

    Returns
    -------
    List[Biclique] — sorted by descending |users| × |resources| (largest first)
    """
    users     = frozenset(n for n, d in G.nodes(data=True) if d.get("bipartite") == 0)
    resources = frozenset(n for n, d in G.nodes(data=True) if d.get("bipartite") == 1)

    if not users or not resources:
        logger.warning("Empty user or resource set — no bicliques.")
        return []

    # Incidence matrix as a dict: user → frozenset of accessible resources
    incidence: dict[str, FrozenSet[str]] = {
        u: frozenset(G.neighbors(u)) for u in users
    }

    bicliques = _enumerate_next_closure(users, resources, incidence, diagnostics)

    # Pruning
    before = len(bicliques)
    bicliques = [b for b in bicliques if len(b.users) >= min_support]
    logger.info(
        "Biclique enumeration: %d total → %d after min_support=%d filter",
        before, len(bicliques), min_support,
    )

    # Sort largest bicliques first (most informative)
    bicliques.sort(key=lambda b: len(b.users) * len(b.resources), reverse=True)
    return bicliques


# ─────────────────────────────────────────────────────────────────────────────
# NextClosure (pure-Python FCA)
# ─────────────────────────────────────────────────────────────────────────────

def _enumerate_next_closure(
    users: FrozenSet[str],
    resources: FrozenSet[str],
    incidence: dict[str, FrozenSet[str]],
    diagnostics: dict | None = None,
) -> List[Biclique]:
    """
    Pure-Python NextClosure algorithm for formal concept enumeration.

    References
    ----------
    Ganter, B. (1987). "Algorithmen zur Formalen Begriffsanalyse."
    """
    # Sort resources for a deterministic lexico order
    res_list = sorted(resources)
    res_index = {r: i for i, r in enumerate(res_list)}
    n_res = len(res_list)

    def _closure_users(intent: frozenset) -> frozenset:
        """Users that have ALL resources in intent (extent of intent)."""
        if not intent:
            return users
        return frozenset(u for u in users if intent.issubset(incidence[u]))

    def _closure_resources(extent: frozenset) -> frozenset:
        """Resources accessible by ALL users in extent (intent of extent)."""
        if not extent:
            return resources
        first = True
        result = None
        for u in extent:
            if first:
                result = set(incidence[u])
                first = False
            else:
                result &= incidence[u]
        return frozenset(result) if result is not None else frozenset()

    def _concept_closure(intent: frozenset) -> frozenset:
        """Full closure: intent → extent → intent'."""
        return _closure_resources(_closure_users(intent))

    # NextClosure main loop
    concepts: list[tuple[frozenset, frozenset]] = []
    # Start with the empty intent
    current_intent = frozenset()
    current_extent = users  # all users share the empty set of resources

    # Record the first concept
    full_intent = _concept_closure(current_intent)
    full_extent = _closure_users(full_intent)
    concepts.append((full_extent, full_intent))

    max_concepts = 50_000   # safety cap to prevent infinite loop on huge lattices
    iterations = 0

    while True:
        if iterations >= max_concepts:
            if diagnostics is not None:
                diagnostics["truncated"] = True
            logger.warning(
                "Concept lattice cap reached (%d). "
                "Increase min_support or filter the dataset.",
                max_concepts,
            )
            break

        # Find next closure using lexico order on resources
        next_intent = _next_closure(full_intent, res_list, res_index, _concept_closure)
        if next_intent is None:
            break   # all concepts enumerated

        full_intent = next_intent
        full_extent = _closure_users(full_intent)
        concepts.append((full_extent, full_intent))
        iterations += 1

    logger.debug("NextClosure: %d concepts found in %d iterations", len(concepts), iterations)

    return [
        Biclique(users=frozenset(ext), resources=frozenset(intent))
        for ext, intent in concepts
        if ext and intent   # skip top/bottom concepts with empty side
    ]


def _next_closure(
    current: frozenset,
    res_list: list,
    res_index: dict,
    closure_fn,
) -> frozenset | None:
    """
    Compute the next intent in lexico order after `current`.

    Algorithm: iterate from the largest index downward, find the first position i
    where we can "flip" the bit from 0→1, then close.
    """
    n = len(res_list)
    for i in range(n - 1, -1, -1):
        r_i = res_list[i]
        if r_i in current:
            # Remove r_i from current (bit flip 1→0)
            current = current - {r_i}
        else:
            # Candidate: add r_i
            candidate = current | {r_i}
            closed = closure_fn(candidate)
            # Check if closed is "next" in lexico: all elements < i must be
            # the same as in candidate
            valid = True
            for j in range(i):
                r_j = res_list[j]
                if (r_j in closed) != (r_j in candidate):
                    valid = False
                    break
            if valid:
                return closed
    return None   # all concepts exhausted


# ─────────────────────────────────────────────────────────────────────────────
# fcapy integration (optional, faster for large contexts)
# ─────────────────────────────────────────────────────────────────────────────

def _try_fcapy(
    users: FrozenSet[str],
    resources: FrozenSet[str],
    incidence: dict[str, FrozenSet[str]],
) -> List[Biclique] | None:
    """
    Attempt biclique enumeration via fcapy.  Returns None if unavailable.
    """
    try:
        from fcapy.context import FormalContext  # type: ignore
        from fcapy.lattice import ConceptLattice  # type: ignore

        user_list = sorted(users)
        res_list  = sorted(resources)
        data = [[r in incidence[u] for r in res_list] for u in user_list]

        ctx = FormalContext(data, user_list, res_list)
        lattice = ConceptLattice.from_context(ctx)

        bicliques = []
        for concept in lattice:
            ext = frozenset(concept.extent_i)
            int_ = frozenset(concept.intent_i)
            if ext and int_:
                bicliques.append(Biclique(
                    users=frozenset(user_list[i] for i in ext),
                    resources=frozenset(res_list[i] for i in int_),
                ))
        logger.info("fcapy: %d concepts", len(bicliques))
        return bicliques
    except ImportError:
        return None
    except Exception as exc:
        logger.warning("fcapy failed (%s); using built-in NextClosure.", exc)
        return None
