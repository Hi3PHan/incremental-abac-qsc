"""
Step C — Biclique Graph Construction
======================================
Builds the "biclique graph" G_κ where:
  - each node  = one maximal biclique (index into the biclique list)
  - each edge  = two bicliques share ≥1 user  OR  ≥1 resource

This structure encodes structural overlap between bicliques and enables the
DFS-based BGP extraction in Step D.
"""

from __future__ import annotations

import itertools
import logging
from typing import List

import networkx as nx

from .biclique import Biclique

logger = logging.getLogger(__name__)


def build_biclique_graph(bicliques: List[Biclique]) -> nx.Graph:
    """
    Construct G_κ from a list of maximal bicliques.

    Parameters
    ----------
    bicliques : List[Biclique]  — output of biclique.enumerate_bicliques()

    Returns
    -------
    G_kappa : nx.Graph
        Nodes  — integer indices 0..N-1 (each representing one biclique)
        Edges  — exist when two bicliques share ≥1 user or ≥1 resource
        Node attributes: 'biclique' (the Biclique namedtuple itself)
    """
    N = len(bicliques)
    G_kappa = nx.Graph()

    # Add all biclique nodes
    for i, bc in enumerate(bicliques):
        G_kappa.add_node(
            i,
            biclique=bc,
            n_users=len(bc.users),
            n_resources=len(bc.resources),
        )

    # Add edges for overlapping bicliques
    edge_count = 0
    for i, j in itertools.combinations(range(N), 2):
        bc_i = bicliques[i]
        bc_j = bicliques[j]
        if bc_i.users & bc_j.users or bc_i.resources & bc_j.resources:
            G_kappa.add_edge(i, j)
            edge_count += 1

    logger.info(
        "G_κ built — nodes=%d  edges=%d  density=%.3f",
        N,
        edge_count,
        edge_count / max(1, N * (N - 1) / 2),
    )
    return G_kappa


def get_connected_components_summary(G_kappa: nx.Graph) -> dict:
    """
    Return a summary of connected components in G_κ.
    Useful for understanding how many separate policy clusters exist.
    """
    components = list(nx.connected_components(G_kappa))
    sizes = sorted([len(c) for c in components], reverse=True)
    return {
        "n_components": len(components),
        "largest": sizes[0] if sizes else 0,
        "size_distribution": sizes[:20],  # top 20
    }
