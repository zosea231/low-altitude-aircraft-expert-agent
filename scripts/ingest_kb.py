from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lowalt_qa.config import Settings
from lowalt_qa.ingest import build_curated_knowledge_base, save_knowledge_base, validate_knowledge_base
from lowalt_qa.retriever import build_lancedb_index
from lowalt_qa.schemas import load_knowledge


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build lossless v2.0 multi-source knowledge base and single-instance FP16 BGE-M3 LanceDB index"
    )
    parser.add_argument("--skip-index", action="store_true", help="Only build and validate JSONL corpus")
    parser.add_argument("--index-only", action="store_true", help="Only build LanceDB index from existing JSONL")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    settings = Settings.from_env()

    if not args.index_only:
        print(">>> [1/3] Curating lossless v2.0 heterogeneous corpus across 11 directories...")
        entries, manifests, stats = build_curated_knowledge_base(ROOT)
        print(json.dumps(stats, ensure_ascii=False, indent=2))

        print(">>> [2/3] Validating Gate 2 corpus integrity, PUA cleanliness, 6 disciplines & T1~T5 schema...")
        validation = validate_knowledge_base(entries)
        save_knowledge_base(entries, manifests, settings.knowledge_path, settings.source_manifest_path)
        print(
            f"Saved {validation['total']} validated entries "
            f"(zh_ratio={validation['zh_ratio']:.1%}, formula_cards={validation['formula_cards']}) "
            f"to {settings.knowledge_path}"
        )
    else:
        entries = load_knowledge(settings.knowledge_path)
        validation = validate_knowledge_base(entries)
        print(f"Loaded {validation['total']} validated entries from {settings.knowledge_path}")

    if not args.skip_index:
        print(">>> [3/3] Encoding with singleton FP16 BGE-M3 (max_length=1024, Dense+Sparse) & indexing into LanceDB...")
        indexed = build_lancedb_index(entries, settings, batch_size=args.batch_size)
        print(f"Successfully indexed {indexed} chunks into LanceDB table '{settings.lancedb_table}' at {settings.lancedb_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
