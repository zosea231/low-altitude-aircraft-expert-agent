from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "data" / "deliverables_sha256.json"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def collect_deliverable_paths(root: Path = ROOT) -> list[Path]:
    targets: list[Path] = []
    patterns = [
        "src/lowalt_qa/*.py",
        "scripts/*.py",
        "tests/*.py",
        "docs/kb_expansion_manifest.md",
        "models/bge-m3/sparse_linear.pt",
        "data/processed/knowledge_base.jsonl",
        "data/curated/expansion_registry.json",
        "data/ingest_health_audit.json",
        "data/evaluation/*.jsonl",
        "out/evaluation/**/summary.json",
        "out/evaluation/live_regression_4cases.jsonl",
        "out/evaluation/live_regression_report.json",
        "out/evaluation/synthetic_judge_sanity_report.json",
        "out/evaluation/synthetic_judge_sanity_rule_only.json",
    ]
    seen: set[Path] = set()
    for pat in patterns:
        for p in sorted(root.glob(pat)):
            if p.is_file() and p not in seen:
                seen.add(p)
                targets.append(p)
    targets.sort(key=lambda p: p.relative_to(root).as_posix())
    return targets


def main() -> int:
    paths = collect_deliverable_paths(ROOT)
    records: dict[str, dict[str, Any]] = {}
    for p in paths:
        rel = p.relative_to(ROOT).as_posix()
        st = p.stat()
        records[rel] = {
            "sha256": _sha256_file(p),
            "bytes": int(st.st_size),
            "mtime_utc": datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat(timespec="seconds"),
        }

    payload = {
        "schema_version": "v2.1-deliverables-freeze",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "project_root": str(ROOT),
        "file_count": len(records),
        "files": records,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Froze {len(records)} deliverable SHA-256 checksums -> {OUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
