"""Per-action denied-demand graph with edge evidence metadata."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import networkx as nx

from .models import AuthorizationDecisionRecord


@dataclass(frozen=True)
class EdgeUpdate:
    action: str
    subject_node: str
    object_node: str
    is_new: bool


class DemandGraphStore:
    def __init__(self) -> None:
        self.graphs: dict[str, nx.Graph] = {}

    @staticmethod
    def subject_node(subject_id: str) -> str:
        return f"u::{subject_id}"

    @staticmethod
    def object_node(object_id: str) -> str:
        return f"r::{object_id}"

    @staticmethod
    def subject_id(node: str) -> str:
        return node.removeprefix("u::")

    @staticmethod
    def object_id(node: str) -> str:
        return node.removeprefix("r::")

    def graph_for(self, action: str) -> nx.Graph:
        return self.graphs.setdefault(action, nx.Graph(action=action))

    def upsert(
        self,
        records: Iterable[AuthorizationDecisionRecord],
    ) -> list[EdgeUpdate]:
        updates: list[EdgeUpdate] = []
        for record in records:
            request = record.request
            graph = self.graph_for(request.action)
            subject = self.subject_node(request.subject_id)
            obj = self.object_node(request.object_id)
            graph.add_node(subject, bipartite=0, entity_id=request.subject_id)
            graph.add_node(obj, bipartite=1, entity_id=request.object_id)
            is_new = not graph.has_edge(subject, obj)
            if is_new:
                graph.add_edge(
                    subject,
                    obj,
                    count=1,
                    first_batch=request.batch_id,
                    last_batch=request.batch_id,
                    batches={request.batch_id},
                    request_ids={request.request_id},
                )
            else:
                data = graph[subject][obj]
                data["count"] += 1
                data["last_batch"] = request.batch_id
                data["batches"].add(request.batch_id)
                data["request_ids"].add(request.request_id)
            updates.append(EdgeUpdate(request.action, subject, obj, is_new))
        return updates

    def evidence(self, action: str, subject_node: str, object_node: str) -> dict:
        return self.graph_for(action)[subject_node][object_node]

    def prune_covered(self, permissions: set[tuple[str, str, str]]) -> dict[str, int]:
        """Remove edges permitted by the deployed policy, without reading truth."""
        removed = {}
        for action, graph in self.graphs.items():
            edges = []
            for left, right in graph.edges:
                subject, obj = (left, right) if graph.nodes[left]["bipartite"] == 0 else (right, left)
                if (self.subject_id(subject), self.object_id(obj), action) in permissions:
                    edges.append((left, right))
            if edges:
                graph.remove_edges_from(edges)
                graph.remove_nodes_from(list(nx.isolates(graph)))
                removed[action] = len(edges)
        return removed
