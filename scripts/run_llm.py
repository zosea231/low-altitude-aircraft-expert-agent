from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lowalt_qa.config import Settings
from lowalt_qa.llm import DualBackendLLMClient


def find_local_runtime(cache_root: Path) -> tuple[str, Path] | None:
    """Prefer official CUDA llama-server; fall back cleanly to cached KoboldCpp CUDA runtime."""
    env_llama = os.getenv("LOWALT_LLAMA_SERVER_PATH", "").strip()
    if env_llama and Path(env_llama).is_file():
        return "llama-server", Path(env_llama)

    for candidate in (
        cache_root / "runtime" / "llama-cpp-cuda" / "llama-server.exe",
        cache_root / "runtime" / "llama-cpp-cuda" / "build" / "bin" / "llama-server.exe",
    ):
        if candidate.is_file():
            return "llama-server", candidate

    which_llama = shutil.which("llama-server")
    if which_llama:
        return "llama-server", Path(which_llama)

    env_kobold = os.getenv("LOWALT_KOBOLDCPP_PATH", "").strip()
    if env_kobold and Path(env_kobold).is_file():
        return "koboldcpp", Path(env_kobold)

    kobold_cached = cache_root / "runtime" / "koboldcpp-oldpc-v1.124.2.exe"
    if kobold_cached.is_file():
        return "koboldcpp", kobold_cached

    return None


def build_runtime_command(
    kind: str,
    binary: Path,
    model_path: Path,
    *,
    context_size: int = 16384,
    gpu_layers: int = 99,
    host: str = "127.0.0.1",
    port: int = 8080,
) -> list[str]:
    if kind == "llama-server":
        return [
            str(binary),
            "-m", str(model_path),
            "-ngl", str(gpu_layers),
            "-c", str(context_size),
            "-np", "1",
            "-ctk", "q8_0",
            "-ctv", "q8_0",
            "--host", host,
            "--port", str(port),
            "--jinja",
            "--reasoning-format", "deepseek",
            "--flash-attn",
        ]
    return [
        str(binary),
        "--model", str(model_path),
        "--usecuda",
        "--gpulayers", str(gpu_layers),
        "--contextsize", str(context_size),
        "--quantkv", "q8_0",
        "--flashattention",
        "--host", host,
        "--port", str(port),
        "--jinja",
        "--jinjathink", "default",
    ]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Start the local 16k-context Q8_0 KV CUDA Qwen3-8B OpenAI-compatible server or verify DeepSeek API"
    )
    parser.add_argument("--context-size", type=int, default=16384)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--gpu-layers", type=int, default=99)
    parser.add_argument("--check-deepseek", action="store_true", help="Verify DeepSeek API connectivity and exit")
    args = parser.parse_args()

    if args.check_deepseek:
        settings = Settings.from_env().with_provider("deepseek")
        client = DualBackendLLMClient(settings)
        ok = client.is_available("deepseek")
        print(
            f"DeepSeek API status: {'CONNECTED' if ok else 'UNAVAILABLE'} "
            f"({settings.deepseek_base_url}, model={settings.deepseek_model})"
        )
        return 0 if ok else 1

    cache_root = Path.home() / ".cache" / "lowalt-qa"
    model_path = Path(
        os.getenv(
            "LOWALT_LLM_MODEL_PATH",
            str(cache_root / "models" / "qwen3-8b-gguf" / "Qwen_Qwen3-8B-Q4_K_M.gguf"),
        )
    ).expanduser()
    if not model_path.is_file():
        print(f"ERROR: Local GGUF model not found: {model_path}", file=sys.stderr)
        print("Run: python scripts/download_models.py --only generation", file=sys.stderr)
        return 2

    found = find_local_runtime(cache_root)
    if found is None:
        print("ERROR: Neither llama-server nor koboldcpp runtime was found.", file=sys.stderr)
        return 2

    kind, binary = found
    torch_lib = Path(sys.executable).parent / "Lib" / "site-packages" / "torch" / "lib"
    env = os.environ.copy()
    if torch_lib.is_dir():
        env["PATH"] = str(torch_lib) + os.pathsep + env.get("PATH", "")

    command = build_runtime_command(
        kind,
        binary,
        model_path,
        context_size=args.context_size,
        gpu_layers=args.gpu_layers,
        host=args.host,
        port=args.port,
    )
    print(
        f"Starting {kind} ({binary.name}) on http://{args.host}:{args.port}/v1 "
        f"with context={args.context_size} quantkv=q8_0 jinjathink=default..."
    )
    return subprocess.call(command, env=env)


if __name__ == "__main__":
    raise SystemExit(main())
