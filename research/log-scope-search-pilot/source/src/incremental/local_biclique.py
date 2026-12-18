"""Anchored insertion updates, with exact per-action refresh after deletions."""

from __future__ import annotations

from collections import defaultdict
from time import perf_counter
from typing import Iterable

import networkx as nx

from src.biclique import Biclique, enumerate_bicliques
from .demand_graph import EdgeUpdate


def _is_subsumed(left: Biclique, right: Biclique) -> bool:
    return left.users.issubset(right.users) and left.resources.issubset(right.resources)


class LocalBicliqueMaintainer:
    def __init__(self, min_support: int = 2) -> None:
        self.min_support = min_support
        self.index: dict[str, set[Biclique]] = defaultdict(set)
        self.last_update_seconds = 0.0
        self.last_deletion_seconds = 0.0
        self.last_deletion_rebuilds = 0
        # Total locally enumerated anchored bicliques, including repeats. This
        # is accumulated work for RQ3; the index size is only retained state.
        self.cumulative_bicliques_generated = 0
        self.diagnostics = {"truncated": False}

    def update(
        self,
        graphs: dict[str, nx.Graph],
        updates: Iterable[EdgeUpdate],
        deleted_actions: Iterable[str] = (),
    ) -> dict[str, set[Biclique]]:
        started = perf_counter()
        refreshed = set(deleted_actions)
        self.last_deletion_rebuilds = len(refreshed)
        for action in sorted(refreshed):
            found = set(enumerate_bicliques(graphs[action], min_support=self.min_support, diagnostics=self.diagnostics))
            self.index[action] = found
            self.cumulative_bicliques_generated += len(found)
        self.last_deletion_seconds = perf_counter() - started if refreshed else 0.0
        regions: dict[tuple[str, frozenset[str]], list[EdgeUpdate]] = defaultdict(list)
        for update in (item for item in updates if item.is_new and item.action not in refreshed):
            graph = graphs[update.action]
            subject_neighbors = set(graph.neighbors(update.subject_node))
            object_neighbors = set(graph.neighbors(update.object_node))
            local_nodes = frozenset(subject_neighbors | object_neighbors)
            regions[(update.action, local_nodes)].append(update)

        for (action, local_nodes), region_updates in regions.items():
            graph = graphs[action]
            # Ensure the two endpoints of each new edge are always included in
            # the subgraph, even when they have no other neighbors yet.
            anchored_nodes = local_nodes | frozenset(
                node
                for update in region_updates
                for node in (update.subject_node, update.object_node)
            )
            local_graph = graph.subgraph(anchored_nodes).copy()
            local_bicliques = enumerate_bicliques(
                local_graph, min_support=self.min_support, diagnostics=self.diagnostics
            )
            anchored = [
                biclique for biclique in local_bicliques
                if any(
                    update.subject_node in biclique.users
                    and update.object_node in biclique.resources
                    for update in region_updates
                )
            ]
            self.cumulative_bicliques_generated += len(anchored)
            for new_biclique in anchored:
                obsolete = {
                    old for old in self.index[action]
                    if old != new_biclique and _is_subsumed(old, new_biclique)
                }
                self.index[action].difference_update(obsolete)
                self.index[action].add(new_biclique)
        self.last_update_seconds = perf_counter() - started
        return self.index

    def global_recompute(
        self,
        graphs: dict[str, nx.Graph],
    ) -> tuple[dict[str, set[Biclique]], float]:
        started = perf_counter()
        result = {
            action: set(enumerate_bicliques(graph, min_support=self.min_support, diagnostics=self.diagnostics))
            for action, graph in graphs.items()
        }
        return result, perf_counter() - started

    def equivalence(self, global_index: dict[str, set[Biclique]]) -> dict[str, float]:
        actions = set(self.index) | set(global_index)
        result: dict[str, float] = {}
        for action in actions:
            expected = global_index.get(action, set())
            actual = self.index.get(action, set())
            result[action] = 1.0 if not expected else len(actual & expected) / len(expected)
        return result
