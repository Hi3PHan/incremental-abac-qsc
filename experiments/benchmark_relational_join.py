"""Benchmark dense relational semantics without silently truncating output."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys
from time import perf_counter
import tracemalloc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.abac_parser import Constraint
from src.incremental.policy import PolicyRule, rule_semantics
from src.incremental.semantic_index import SemanticIndex


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", type=int, default=[100, 250, 500])
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs" / "relational" / "dense_join.csv",
    )
    return parser.parse_args()


def dataset(size: int, case: str):
    users = {}
    objects = {}
    for index in range(size):
        if case == "dense_tenant":
            tenant = "shared"
            region = "shared"
            members = frozenset({"shared"})
        elif case == "skewed":
            tenant = "hot" if index < int(size * 0.9) else f"cold-{index % 5}"
            region = f"r-{index % 2}"
            members = frozenset({tenant, "hot"})
        elif case == "large_membership":
            tenant = f"t-{index % 10}"
            region = "shared"
            members = frozenset(f"t-{item}" for item in range(10))
        else:  # two_dense
            tenant = "shared"
            region = "shared"
            members = frozenset({"shared"})
        users[f"u{index}"] = {
            "tenant": tenant,
            "region": region,
            "memberships": members,
        }
        objects[f"o{index}"] = {
            "tenant": tenant,
            "region": region,
        }
    if case == "large_membership":
        constraints = (Constraint("memberships", "contains", "tenant"),)
    elif case == "two_dense":
        constraints = (
            Constraint("tenant", "eq", "tenant"),
            Constraint("region", "eq", "region"),
        )
    else:
        constraints = (Constraint("tenant", "eq", "tenant"),)
    rule = PolicyRule(
        rule_id=case,
        subject_conditions=(),
        object_conditions=(),
        actions=frozenset({"read"}),
        constraints=constraints,
    )
    return users, objects, rule


def measured(callable_):
    tracemalloc.start()
    started = perf_counter()
    result = callable_()
    seconds = perf_counter() - started
    _current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return result, seconds, peak


def run_case(size: int, case: str) -> dict:
    users, objects, rule = dataset(size, case)
    explicit, enumeration_seconds, enumeration_peak = measured(
        lambda: rule_semantics(rule, users, objects)
    )
    index, index_seconds, index_peak = measured(lambda: SemanticIndex(users, objects))
    (bitmap, stats), join_bitmap_seconds, join_bitmap_peak = measured(
        lambda: index.rule(rule)
    )
    materialized, materialization_seconds, materialization_peak = measured(
        bitmap.to_set
    )
    if explicit != materialized:
        raise AssertionError("indexed and enumeration semantics differ")
    universe = size * size
    return {
        "case": case,
        "subjects": size,
        "objects": size,
        "result_count": len(bitmap),
        "density": len(bitmap) / universe if universe else 0.0,
        "index_seconds": index_seconds,
        "enumeration_tuple_seconds": enumeration_seconds,
        "join_bitmap_seconds": join_bitmap_seconds,
        "join_tuple_seconds": join_bitmap_seconds + materialization_seconds,
        "materialization_seconds": materialization_seconds,
        "index_peak_bytes": index_peak,
        "enumeration_tuple_peak_bytes": enumeration_peak,
        "join_bitmap_peak_bytes": join_bitmap_peak,
        "materialization_peak_bytes": materialization_peak,
        "bitmap_estimated_bytes": stats.result_bytes,
    }


def main() -> None:
    args = parse_args()
    rows = [
        run_case(size, case)
        for case in ("dense_tenant", "skewed", "large_membership", "two_dense")
        for size in args.sizes
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
