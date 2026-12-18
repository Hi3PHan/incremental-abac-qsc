"""Acquire public author artifacts without changing existing benchmark inputs."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import re
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://www3.cs.stonybrook.edu/~stoller/software/"
ARTIFACTS = {
    "abac_xu2015": "ABAC-Mining.zip",
    "abac_xu2014_logs": "ABACMiningFromLogs.zip",
    "rebac_data": "ReBAC-Policies-for-DTRM-and_DTRMU.zip",
    "dtrm": "Decision-Tree-ReBAC-Miner.zip",
    "fssea": "FS-SEA-1.1.zip",
    "oral_greedy": "ReBAC-Miner-1.1.zip",
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--artifacts", nargs="*", default=list(ARTIFACTS))
    args = ap.parse_args()
    archive_dir = ROOT / ".research-runtime/archives"
    archive_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = ROOT / "datasets/benchmark_sources/research_registry.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {
        "version": 1, "artifacts": {}, "datasets": []}
    datasets = {e["id"]: e for e in manifest["datasets"]}
    for key in args.artifacts:
        name = ARTIFACTS[key]
        url = BASE + name
        try:
            archive = archive_dir / name
            if not archive.exists():
                cached = Path("/tmp/relational_benchmark_sources") / name
                if cached.exists():
                    data = cached.read_bytes()
                else:
                    with urllib.request.urlopen(url, timeout=120) as response:
                        data = response.read(150_000_001)
                    if len(data) > 150_000_000:
                        raise ValueError("artifact exceeds the declared 150 MB acquisition limit")
                zipfile.ZipFile(io.BytesIO(data)).testzip()
                archive.write_bytes(data)
            data = archive.read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            z = zipfile.ZipFile(io.BytesIO(data))
            destination = ROOT / ("datasets/benchmark_sources/stoller_rebac" if key == "rebac_data"
                                  else f"vendor/research/{key}")
            for info in z.infolist():
                p = Path(info.filename)
                if p.is_absolute() or ".." in p.parts:
                    raise ValueError("unsafe archive member")
                if info.is_dir() or "__MACOSX" in p.parts or p.name == ".DS_Store":
                    continue
                target = destination / p
                raw = z.read(info)
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists() and target.read_bytes() != raw:
                    raise ValueError(f"refusing to overwrite modified author artifact: {target}")
                target.write_bytes(raw)
                if key == "rebac_data" and "/DTRM/" in info.filename and p.suffix == ".abac_txt":
                    family, size, replica = p.stem.rsplit("_", 2)
                    group = "rebac_iyer_comparison" if "Iyers" in info.filename else "rebac_oral_full"
                    identity = f"{group}_{p.stem}"
                    datasets[identity] = dict(id=identity, family=family, group=group,
                        size_parameter=int(size), source_replica=int(replica),
                        path=str(target.relative_to(ROOT)), sha256=hashlib.sha256(raw).hexdigest(),
                        source=url, archive_member=info.filename, archive_sha256=digest,
                        language="ORAL2", population_is_author_supplied=True)
            manifest["artifacts"][key] = dict(status="acquired", url=url, sha256=digest,
                bytes=len(data), path=str(destination.relative_to(ROOT)),
                retrieved_at=datetime.now(timezone.utc).isoformat())
            print(key, "acquired", len(data), flush=True)
        except Exception as exc:
            manifest["artifacts"][key] = dict(status="unavailable", url=url,
                error=f"{type(exc).__name__}: {exc}")
            print(key, "unavailable", str(exc), flush=True)
        manifest["datasets"] = sorted(datasets.values(), key=lambda e: e["id"])
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
