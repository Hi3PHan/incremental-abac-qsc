"""Benchmark local versus global maximal-biclique maintenance by graph size."""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path
import sys
import tracemalloc

import networkx as nx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.incremental.demand_graph import EdgeUpdate
from src.incremental.local_biclique import LocalBicliqueMaintainer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", default="20,40,80")
    parser.add_argument("--seeds", default="7,42,99")
    parser.add_argument("--batches", type=int, default=3)
    parser.add_argument("--delta-edges", type=int, default=2)
    parser.add_argument("--density", type=float, default=0.02)
    parser.add_argument("--output", default=str(ROOT / "outputs" / "incremental" / "scalability.csv"))
    return parser.parse_args()


def build_graph(size: int, density: float, rng: random.Random) -> nx.Graph:
    graph = nx.Graph(action="read")
    users = [f"u::{index}" for index in range(size)]
    objects = [f"r::{index}" for index in range(size)]
    graph.add_nodes_from(users, bipartite=0)
    graph.add_nodes_from(objects, bipartite=1)
    for user in users:
        for obj in rng.sample(objects, k=min(2, size)):
            graph.add_edge(user, obj)
    for user in users:
        for obj in objects:
            if not graph.has_edge(user, obj) and rng.random() < density:
                graph.add_edge(user, obj)
    return graph


def add_delta(graph: nx.Graph, count: int, rng: random.Random) -> list[EdgeUpdate]:
    users = [node for node, data in graph.nodes(data=True) if data["bipartite"] == 0]
    objects = [node for node, data in graph.nodes(data=True) if data["bipartite"] == 1]
    non_edges = [(user, obj) for user in users for obj in objects if not graph.has_edge(user, obj)]
    selected = rng.sample(non_edges, k=min(count, len(non_edges)))
    updates: list[EdgeUpdate] = []
    for user, obj in selected:
        graph.add_edge(user, obj)
        updates.append(EdgeUpdate("read", user, obj, True))
    return updates


def benchmark(size: int, seed: int, args: argparse.Namespace) -> list[dict]:
    rng = random.Random(seed)
    graph = build_graph(size, args.density, rng)
    maintainer = LocalBicliqueMaintainer(min_support=2)
    initial, _ = maintainer.global_recompute({"read": graph})
    maintainer.index["read"] = set(initial["read"])
    rows: list[dict] = []

    for batch in range(args.batches):
        updates = add_delta(graph, args.delta_edges, rng)
        tracemalloc.start()
        maintainer.update({"read": graph}, updates)
        _, local_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        tracemalloc.start()
        expected, global_seconds = maintainer.global_recompute({"read": graph})
        _, global_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        actual = maintainer.index["read"]
        global_set = expected["read"]
        recall = len(actual & global_set) / len(global_set) if global_set else 1.0
        rows.append({
            "size": size,
            "seed": seed,
            "batch": batch,
            "nodes": graph.number_of_nodes(),
            "edges": graph.number_of_edges(),
            "delta_edges": len(updates),
            "local_bicliques": len(actual),
            "global_bicliques": len(global_set),
            "biclique_recall": recall,
            "exact_match": actual == global_set,
            "local_seconds": maintainer.last_update_seconds,
            "global_seconds": global_seconds,
            "speedup": global_seconds / maintainer.last_update_seconds if maintainer.last_update_seconds else 0.0,
            "local_peak_bytes": local_peak,
            "global_peak_bytes": global_peak,
        })
    return rows


def main() -> None:
    args = parse_args()
    sizes = [int(value) for value in args.sizes.split(",")]
    seeds = [int(value) for value in args.seeds.split(",")]
    rows = [row for size in sizes for seed in seeds for row in benchmark(size, seed, args)]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Scalability results written to: {output}")


if __name__ == "__main__":
    main()
