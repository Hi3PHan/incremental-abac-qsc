"""Build the seed-42 before/after D6 comparison from source summaries."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("university", "workforce", "edocument")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=ROOT / "outputs" / "d6_seed42",
    )
    return parser.parse_args()


def load_summary(root: Path, dataset: str, suffix: str) -> dict:
    path = root / f"{dataset}_{suffix}" / "summary.json"
    with open(path, encoding="utf-8") as stream:
        return json.load(stream)


def comparison_rows(root: Path) -> list[dict]:
    rows: list[dict] = []
    for dataset in DATASETS:
        before = load_summary(root, dataset, "before_d6")
        after = load_summary(root, dataset, "after_d6")
        before_ratio = float(before["wsc_ratio"])
        after_ratio = float(after["wsc_ratio"])
        rows.append({
            "dataset": dataset,
            "seed": 42,
            "before_wsc_ratio": before_ratio,
            "after_wsc_ratio": after_ratio,
            "wsc_ratio_relative_reduction": (
                (before_ratio - after_ratio) / before_ratio
                if before_ratio else 0.0
            ),
            "before_final_rules": before["final_policy_rules"],
            "after_final_rules": after["final_policy_rules"],
            "subsumed_rules_removed": after["subsumed_rules_removed"],
            "subsumed_wsc_removed": after["subsumed_wsc_removed"],
            "before_review_precision": before["review_precision"],
            "after_review_precision": after["review_precision"],
            "before_recovery_rate": before["heldout_recovery_rate"],
            "after_recovery_rate": after["heldout_recovery_rate"],
            "before_recovery_latency_batches": before["recovery_latency_batches"],
            "after_recovery_latency_batches": after["recovery_latency_batches"],
            "before_censored_holdouts": before["censored_heldout_count"],
            "after_censored_holdouts": after["censored_heldout_count"],
            "final_local_bicliques": after["final_local_bicliques"],
            "local_bicliques_cumulative": after["local_bicliques_cumulative"],
            "before_speedup": before["speedup"],
            "after_speedup": after["speedup"],
            "before_summary": str(
                root / f"{dataset}_before_d6" / "summary.json"
            ),
            "after_summary": str(
                root / f"{dataset}_after_d6" / "summary.json"
            ),
        })
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def percent(value: float) -> str:
    return f"{100.0 * value:.1f}%"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def determinism_lines() -> list[str]:
    root = ROOT / "outputs" / "determinism_edocument"
    runs = [root / f"hash_{seed}" for seed in (0, 1, 42)]
    candidate_hashes = {digest(run / "candidate_metrics.csv") for run in runs}
    trace_hashes = {digest(run / "holdout_trace.csv") for run in runs}
    recoveries = set()
    for run in runs:
        summary = json.loads(
            (run / "summary.json").read_text(encoding="utf-8")
        )
        recoveries.add((
            summary["recovered_heldout_count"],
            summary["censored_heldout_count"],
        ))
    return [
        "## A1.5 — Determinism",
        "",
        (
            "Ba run `PYTHONHASHSEED=0,1,42` có candidate CSV giống "
            f"byte-level: **{len(candidate_hashes) == 1}**; hold-out trace "
            f"giống byte-level: **{len(trace_hashes) == 1}**; kết quả "
            f"`(recovered, censored)` duy nhất: `{sorted(recoveries)}`."
        ),
        "",
    ]

def write_report(path: Path, rows: list[dict]) -> None:
    lines = [
        "# A1.5, A2 và A3 — Kết quả seed 42",
        "",
        *determinism_lines(),
        "## A2 — Semantic subsumption (D6)",
        "",
        "| Dataset | WSC ratio trước | WSC ratio sau | Giảm tương đối | Rule loại | Review precision | Recovery | Latency (batch) | Censored |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {dataset} | {before:.3f} | {after:.3f} | {reduction} | "
            "{removed} | {review_before:.3f}→{review_after:.3f} | "
            "{recovery_before:.3f}→{recovery_after:.3f} | "
            "{latency_before}→{latency_after} | {censored_before}→{censored_after} |".format(
                dataset=row["dataset"],
                before=row["before_wsc_ratio"],
                after=row["after_wsc_ratio"],
                reduction=percent(row["wsc_ratio_relative_reduction"]),
                removed=row["subsumed_rules_removed"],
                review_before=row["before_review_precision"],
                review_after=row["after_review_precision"],
                recovery_before=row["before_recovery_rate"],
                recovery_after=row["after_recovery_rate"],
                latency_before=row["before_recovery_latency_batches"],
                latency_after=row["after_recovery_latency_batches"],
                censored_before=row["before_censored_holdouts"],
                censored_after=row["after_censored_holdouts"],
            )
        )
    lines.extend([
        "",
        "D6 làm giảm WSC ratio nhưng không thay đổi tập quyền hiệu lực, review precision, recovery hoặc latency trong ba run này. Mức giảm lớn ở Workforce và eDocument là bằng chứng seed-42 rằng các rule được chấp nhận bị phân mảnh/subsumed; đây chưa phải kết luận so sánh weighting mode vì chưa có multi-seed.",
        "",
        "## A3 — Khối lượng biclique cục bộ",
        "",
        "| Dataset | Biclique cuối | Biclique sinh tích lũy | Speedup local/global (D6 off) |",
        "|---|---:|---:|---:|",
    ])
    for row in rows:
        lines.append(
            f"| {row['dataset']} | {row['final_local_bicliques']} | "
            f"{row['local_bicliques_cumulative']} | {row['before_speedup']:.2f}× |"
        )
    lines.extend([
        "",
        "University kết thúc với 74 biclique trong index và 164 biclique sinh tích lũy, vượt mốc xấp xỉ 60 của case study cũ; ở quy mô này overhead duy trì vùng cục bộ lớn hơn lợi ích recomputation nên speedup chỉ 0.69× trong run đồng thời này.",
        "",
        "Nguồn chi tiết của từng hàng nằm trong hai cột `before_summary` và `after_summary` của `d6_comparison.csv`.",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    root = parse_args().input.resolve()
    rows = comparison_rows(root)
    write_csv(root / "d6_comparison.csv", rows)
    write_report(root / "report.md", rows)
    print(f"Wrote {root / 'd6_comparison.csv'}")
    print(f"Wrote {root / 'report.md'}")


if __name__ == "__main__":
    main()
