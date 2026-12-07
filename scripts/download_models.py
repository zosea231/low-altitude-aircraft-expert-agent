from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from huggingface_hub import snapshot_download

from lowalt_qa.config import Settings


def main() -> int:
    default_gen_dir = Path(
        os.getenv(
            "LOWALT_LLM_MODEL_DIR",
            Path.home() / ".cache" / "lowalt-qa" / "models" / "qwen3-8b-gguf",
        )
    )
    parser = argparse.ArgumentParser(description="Download BGE-M3 embedding/rerank weights and Qwen3-8B GGUF")
    parser.add_argument("--only", choices=("all", "embedding", "generation"), default="all")
    parser.add_argument("--generation-path", type=Path, default=default_gen_dir)
    args = parser.parse_args()

    settings = Settings.from_env()
    if args.only in {"all", "embedding"}:
        snapshot_download(
            repo_id="BAAI/bge-m3",
            local_dir=str(settings.bge_model_path),
            allow_patterns=[
                "*.json", "*.txt", "*.model", "pytorch_model.bin", "colbert_linear.pt", "sparse_linear.pt",
            ],
        )
        print(f"BGE-M3 weights ready at {settings.bge_model_path}")

    if args.only in {"all", "generation"}:
        snapshot_download(
            repo_id="bartowski/Qwen_Qwen3-8B-GGUF",
            local_dir=str(args.generation_path),
            allow_patterns=["Qwen_Qwen3-8B-Q4_K_M.gguf"],
        )
        print(f"Qwen3-8B Q4_K_M GGUF ready at {args.generation_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
