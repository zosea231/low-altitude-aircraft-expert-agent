from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ProviderName = Literal["local", "deepseek"]
JudgeProviderChoice = Literal["local", "deepseek", "rule_only"]
JudgeTrustTier = Literal[
    "TRUSTED_HETEROGENEOUS_JUDGE",
    "DETERMINISTIC_RULE_ONLY_GATE",
    "UNTRUSTED_LOCAL_SELF_JUDGE_PENDING_EXTERNAL_KEY",
]

DEEPSEEK_DEFAULT_BASE_URL = "https://api.deepseek.com/v1"
DEEPSEEK_DEFAULT_MODEL = "deepseek-chat"
LOCAL_DEFAULT_BASE_URL = "http://127.0.0.1:8080/v1"
LOCAL_DEFAULT_MODEL = "Qwen3-8B"

_PLACEHOLDER_KEYS = frozenset({
    "",
    "none",
    "null",
    "local",
    "your-api-key",
    "sk-your-api-key",
    "sk-您的真实deepseek密钥",
    "sk-您的真实DeepSeek密钥",
})


def is_valid_external_api_key(raw_key: str | None) -> bool:
    """Check whether an external API key is genuinely configured without echoing it."""
    if not raw_key:
        return False
    cleaned = raw_key.strip()
    if not cleaned or cleaned in _PLACEHOLDER_KEYS or cleaned.lower() in _PLACEHOLDER_KEYS:
        return False
    if cleaned.lower().startswith(("your-", "placeholder", "sk-your", "sk-xxxx")):
        return False
    return len(cleaned) >= 12


def _load_dotenv_if_present(dotenv_path: Path, *, override: bool = False) -> None:
    """Load KEY=VALUE pairs into os.environ using stdlib only, never logging secret values."""
    if not dotenv_path.is_file():
        return
    for raw_line in dotenv_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        key, val = line.split("=", 1)
        key = key.strip()
        if not key:
            continue
        # Strip inline comment only when unquoted
        if val and val[0] not in {"'", '"'} and " #" in val:
            val = val.split(" #", 1)[0]
        val = val.strip().strip("'").strip('"')
        if override or key not in os.environ:
            os.environ[key] = val


def _normalize_provider(value: str | None, default: ProviderName = "local") -> ProviderName:
    cleaned = (value or "").strip().lower()
    if cleaned in {"local", "deepseek"}:
        return cleaned  # type: ignore[return-value]
    return default


@dataclass(frozen=True)
class EndpointConfig:
    provider: ProviderName
    base_url: str
    model: str
    api_key: str = field(repr=False)
    timeout: float = 180.0

    @property
    def is_configured(self) -> bool:
        if self.provider == "deepseek":
            return is_valid_external_api_key(self.api_key)
        return bool(self.base_url)


@dataclass(frozen=True)
class Settings:
    knowledge_path: Path
    source_manifest_path: Path
    expansion_registry_path: Path
    formula_cards_path: Path
    health_audit_path: Path
    lancedb_path: Path
    lancedb_table: str
    bge_model_path: Path
    benchmark_path: Path
    blind_benchmark_path: Path
    perturbed_benchmark_path: Path
    calibration_path: Path
    human_blind_review_path: Path
    eval_output_dir: Path

    llm_provider: ProviderName
    local_base_url: str
    local_model: str
    local_api_key: str = field(repr=False)

    deepseek_base_url: str
    deepseek_model: str
    deepseek_api_key: str = field(repr=False)

    judge_provider: ProviderName
    judge_provider_explicit: str
    judge_model_override: str
    judge_api_key: str = field(repr=False)

    llm_timeout: float
    evidence_top_k: int
    recall_pool_k: int
    rerank_pool_k: int
    coverage_score_threshold: float

    @property
    def has_external_judge_key(self) -> bool:
        return is_valid_external_api_key(self.judge_api_key) or is_valid_external_api_key(self.deepseek_api_key)

    @classmethod
    def from_env(cls, dotenv_path: Path | None = None) -> "Settings":
        _load_dotenv_if_present(dotenv_path or (PROJECT_ROOT / ".env"))

        llm_provider = _normalize_provider(os.getenv("LOWALT_LLM_PROVIDER"), "local")
        deepseek_key = (
            os.getenv("DEEPSEEK_API_KEY")
            or os.getenv("LOWALT_DEEPSEEK_API_KEY")
            or ""
        ).strip()
        judge_key = (os.getenv("LOWALT_JUDGE_API_KEY") or deepseek_key).strip()
        raw_judge_prov = (os.getenv("LOWALT_JUDGE_PROVIDER") or "").strip().lower()

        if raw_judge_prov in {"local", "deepseek"}:
            judge_provider: ProviderName = raw_judge_prov  # type: ignore[assignment]
        elif is_valid_external_api_key(judge_key):
            judge_provider = "deepseek"
        else:
            judge_provider = llm_provider

        default_clean_bench = PROJECT_ROOT / "data/evaluation/benchmark_clean_60.jsonl"
        legacy_bench = PROJECT_ROOT / "data/evaluation/benchmark_60.jsonl"
        default_bench = default_clean_bench if default_clean_bench.exists() else legacy_bench

        return cls(
            knowledge_path=Path(os.getenv("LOWALT_KB_PATH", PROJECT_ROOT / "data/processed/knowledge_base.jsonl")),
            source_manifest_path=Path(os.getenv("LOWALT_MANIFEST_PATH", PROJECT_ROOT / "data/source_manifest.csv")),
            expansion_registry_path=Path(
                os.getenv("LOWALT_EXPANSION_REGISTRY_PATH", PROJECT_ROOT / "data/curated/expansion_registry.json")
            ),
            formula_cards_path=Path(
                os.getenv("LOWALT_FORMULA_CARDS_PATH", PROJECT_ROOT / "data/curated/aero_engineering_formula_cards.jsonl")
            ),
            health_audit_path=Path(
                os.getenv("LOWALT_HEALTH_AUDIT_PATH", PROJECT_ROOT / "data/ingest_health_audit.json")
            ),
            lancedb_path=Path(os.getenv("LOWALT_LANCEDB_PATH", PROJECT_ROOT / "data/index/lancedb")),
            lancedb_table=os.getenv("LOWALT_LANCEDB_TABLE", "lowaltitude_chunks"),
            bge_model_path=Path(os.getenv("LOWALT_BGE_MODEL_PATH", PROJECT_ROOT / "models/bge-m3")),
            benchmark_path=Path(os.getenv("LOWALT_BENCHMARK_PATH", default_bench)),
            blind_benchmark_path=Path(
                os.getenv("LOWALT_BLIND_BENCHMARK_PATH", PROJECT_ROOT / "data/evaluation/blind_engineering_40.jsonl")
            ),
            perturbed_benchmark_path=Path(
                os.getenv("LOWALT_PERTURBED_BENCHMARK_PATH", PROJECT_ROOT / "data/evaluation/perturbed_b1_12.jsonl")
            ),
            calibration_path=Path(
                os.getenv("LOWALT_CALIBRATION_PATH", PROJECT_ROOT / "data/evaluation/synthetic_judge_sanity_30.jsonl")
            ),
            human_blind_review_path=Path(
                os.getenv("LOWALT_HUMAN_BLIND_REVIEW_PATH", PROJECT_ROOT / "data/evaluation/human_blind_review_sheet_30.jsonl")
            ),
            eval_output_dir=Path(os.getenv("LOWALT_EVAL_DIR", PROJECT_ROOT / "out/evaluation")),
            llm_provider=llm_provider,
            local_base_url=os.getenv("LOWALT_LLM_BASE_URL", LOCAL_DEFAULT_BASE_URL).rstrip("/"),
            local_model=os.getenv("LOWALT_LLM_MODEL", LOCAL_DEFAULT_MODEL),
            local_api_key=os.getenv("LOWALT_LLM_API_KEY", "local"),
            deepseek_base_url=os.getenv("LOWALT_DEEPSEEK_BASE_URL", DEEPSEEK_DEFAULT_BASE_URL).rstrip("/"),
            deepseek_model=os.getenv("LOWALT_DEEPSEEK_MODEL", DEEPSEEK_DEFAULT_MODEL),
            deepseek_api_key=deepseek_key,
            judge_provider=judge_provider,
            judge_provider_explicit=raw_judge_prov,
            judge_model_override=os.getenv("LOWALT_JUDGE_MODEL", "").strip(),
            judge_api_key=judge_key,
            llm_timeout=float(os.getenv("LOWALT_LLM_TIMEOUT", "180")),
            evidence_top_k=int(os.getenv("LOWALT_EVIDENCE_TOP_K", "6")),
            recall_pool_k=int(os.getenv("LOWALT_RECALL_POOL_K", "30")),
            rerank_pool_k=int(os.getenv("LOWALT_RERANK_POOL_K", "20")),
            coverage_score_threshold=float(os.getenv("LOWALT_COVERAGE_THRESHOLD", "0.620")),
        )

    def resolve_judge_gate(
        self,
        explicit_choice: str | None = None,
        *,
        generation_provider: ProviderName | None = None,
        allow_untrusted_self_judge: bool = False,
    ) -> tuple[JudgeProviderChoice, JudgeTrustTier]:
        """Enforce honest dual-mode judge gate without silently allowing same-model self-judging."""
        gen_prov = generation_provider or self.llm_provider
        choice = (explicit_choice or "").strip().lower()
        if not choice:
            if self.judge_provider_explicit == "rule_only":
                choice = "rule_only"
            elif self.has_external_judge_key and self.judge_provider_explicit in {"", "deepseek"}:
                choice = "deepseek"
            elif self.judge_provider_explicit == "deepseek":
                choice = "deepseek"
            elif allow_untrusted_self_judge:
                choice = "local"
            else:
                raise PermissionError(
                    "未检测到有效异源裁判密钥 (DEEPSEEK_API_KEY / LOWALT_JUDGE_API_KEY)，已阻断本地同源模型默认静默自生自判！"
                    " 请在 .env 中配置异源 API Key，或指定 --judge-provider rule_only 运行确定性门禁，"
                    "或显式传入 --allow-untrusted-self-judge 输出带诚实水印的受控基线。"
                )

        if choice == "rule_only":
            return "rule_only", "DETERMINISTIC_RULE_ONLY_GATE"

        if choice == "deepseek":
            if not self.has_external_judge_key:
                raise PermissionError(
                    "已请求异源裁判 (deepseek)，但未配置有效 DEEPSEEK_API_KEY 或 LOWALT_JUDGE_API_KEY。"
                )
            if gen_prov == "deepseek" and not allow_untrusted_self_judge:
                raise PermissionError(
                    "生成端与裁判端同为 deepseek，违反异源隔离原则；若需强制运行请显式传入 --allow-untrusted-self-judge。"
                )
            trust: JudgeTrustTier = (
                "TRUSTED_HETEROGENEOUS_JUDGE"
                if gen_prov != "deepseek"
                else "UNTRUSTED_LOCAL_SELF_JUDGE_PENDING_EXTERNAL_KEY"
            )
            return "deepseek", trust

        if choice == "local":
            if not allow_untrusted_self_judge:
                raise PermissionError(
                    "严禁在未声明情况下使用本地同源模型 (local:Qwen3-8B) 充当可信裁判！"
                    " 若需在本机无外部密钥时运行端到端烟雾基线，请显式传入 --allow-untrusted-self-judge。"
                )
            return "local", "UNTRUSTED_LOCAL_SELF_JUDGE_PENDING_EXTERNAL_KEY"

        raise ValueError(f"Unsupported judge provider choice: {choice}")

    def resolve_endpoint(
        self,
        provider: ProviderName | None = None,
        *,
        for_judge: bool = False,
        api_key_override: str | None = None,
        model_override: str | None = None,
    ) -> EndpointConfig:
        chosen = provider or (self.judge_provider if for_judge else self.llm_provider)
        if chosen == "deepseek":
            model = (
                model_override
                or (self.judge_model_override if for_judge and self.judge_model_override else "")
                or self.deepseek_model
            )
            raw_key = (
                api_key_override
                if api_key_override is not None
                else (self.judge_api_key if for_judge and self.judge_api_key else self.deepseek_api_key)
            )
            return EndpointConfig(
                provider="deepseek",
                base_url=self.deepseek_base_url,
                model=model,
                api_key=raw_key.strip(),
                timeout=self.llm_timeout,
            )
        model = (
            model_override
            or (self.judge_model_override if for_judge and self.judge_model_override else "")
            or self.local_model
        )
        return EndpointConfig(
            provider="local",
            base_url=self.local_base_url,
            model=model,
            api_key=(api_key_override if api_key_override is not None else self.local_api_key).strip() or "local",
            timeout=self.llm_timeout,
        )

    def with_provider(
        self,
        provider: ProviderName,
        *,
        deepseek_api_key: str | None = None,
        deepseek_model: str | None = None,
    ) -> "Settings":
        clean_key = deepseek_api_key.strip() if deepseek_api_key is not None else self.deepseek_api_key
        return replace(
            self,
            llm_provider=provider,
            deepseek_api_key=clean_key,
            judge_api_key=clean_key if deepseek_api_key is not None else self.judge_api_key,
            deepseek_model=deepseek_model.strip() if deepseek_model else self.deepseek_model,
        )
