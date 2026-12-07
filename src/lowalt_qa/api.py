from __future__ import annotations

import asyncio
import json
from collections import Counter
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError

from .config import ProviderName, Settings
from .engineering_tools import TOOL_REGISTRY, execute_engineering_tool
from .evaluation import aggregate_quality_metrics, compute_judge_human_agreement
from .llm import DualBackendLLMClient
from .retriever import HybridRetriever
from .schemas import AUTHORITY_LABELS_ZH, CATEGORY_LABELS_ZH, DISCIPLINE_LABELS_ZH
from .workflows import RAGService


class AskRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    mode: Literal["basic_rag", "multi_agent"] = "multi_agent"
    provider: ProviderName | None = None
    session_id: str | None = None
    design_slots: dict[str, Any] | None = None


class CompareRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    provider: ProviderName | None = None
    session_id: str | None = None
    design_slots: dict[str, Any] | None = None


class LLMConfigRequest(BaseModel):
    provider: ProviderName
    deepseek_api_key: str | None = None
    deepseek_model: str | None = None


class HumanAuditRequest(BaseModel):
    sample_id: str = Field(min_length=1)
    mode: Literal["basic_rag", "multi_agent"]
    key_points_hit_ids: list[int]
    abstained_correctly: bool | None = None
    notes: str = ""


class ToolRunRequest(BaseModel):
    tool_name: str = Field(min_length=1, max_length=80)
    arguments: dict[str, Any] = Field(default_factory=dict)


settings = Settings.from_env()
retriever = HybridRetriever.from_settings(settings)
llm_client = DualBackendLLMClient(settings)
service = RAGService(retriever, llm_client, settings)

app = FastAPI(title="低空飞行器设计领域专家智能体系统", version="2.0.0")
WEB_DIR = Path(__file__).parent / "web"
WEB_PATH = WEB_DIR / "index.html"
if WEB_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


@app.get("/")
def home() -> FileResponse:
    return FileResponse(WEB_PATH, media_type="text/html; charset=utf-8")


@app.get("/api/health")
def health() -> dict[str, Any]:
    entries = retriever.entries
    zh_count = sum(1 for e in entries if e.language == "zh")
    cat_counts = Counter(e.category for e in entries)
    disc_counts = Counter(e.discipline for e in entries)
    tier_counts = Counter(e.authority_tier for e in entries)
    return {
        "status": "ok",
        "knowledge_entries": len(entries),
        "knowledge_sources": len({e.source_id for e in entries}),
        "zh_ratio": round(zh_count / max(1, len(entries)), 4),
        "disciplines": {
            disc: {"count": cnt, "label": DISCIPLINE_LABELS_ZH.get(disc, disc)}
            for disc, cnt in sorted(disc_counts.items(), key=lambda x: -x[1])
        },
        "authority_tiers": {
            t: {"count": cnt, "label": AUTHORITY_LABELS_ZH.get(t, t)}
            for t, cnt in sorted(tier_counts.items())
        },
        "categories": {
            cat: {"count": cnt, "label": CATEGORY_LABELS_ZH.get(cat, cat)}
            for cat, cnt in sorted(cat_counts.items(), key=lambda x: -x[1])
        },
        "index_engine": "LanceDB + Singleton FP16 BGE-M3 (Dense + Sparse + ColBERT + T1~T5)",
        "evidence_budget": settings.evidence_top_k,
        "llm": llm_client.health_info(),
    }


@app.post("/api/tools/run")
def run_tool(request: ToolRunRequest) -> dict[str, Any]:
    if request.tool_name not in TOOL_REGISTRY:
        raise HTTPException(status_code=400, detail=f"未知工程计算工具: {request.tool_name}")
    try:
        return execute_engineering_tool(request.tool_name, request.arguments)
    except (ValueError, ValidationError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/config/llm")
def update_llm_config(request: LLMConfigRequest) -> dict[str, Any]:
    llm_client.configure_runtime(
        request.provider,
        deepseek_api_key=request.deepseek_api_key,
        deepseek_model=request.deepseek_model,
    )
    return {"status": "updated", "llm": llm_client.health_info()}


@app.post("/api/answer")
async def answer(request: AskRequest) -> dict[str, Any]:
    try:
        return await asyncio.to_thread(
            service.answer,
            request.query,
            request.mode,
            provider_override=request.provider,
            session_id=request.session_id,
            design_slots=request.design_slots,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/compare")
async def compare_modes(request: CompareRequest) -> dict[str, Any]:
    try:
        def _run_both() -> dict[str, Any]:
            basic = service.answer(
                request.query,
                "basic_rag",
                provider_override=request.provider,
                session_id=request.session_id,
                design_slots=request.design_slots,
            )
            agentic = service.answer(
                request.query,
                "multi_agent",
                provider_override=request.provider,
                session_id=request.session_id,
                design_slots=request.design_slots,
            )
            basic_ids = {e["id"] for e in basic["evidence"]}
            agent_ids = {e["id"] for e in agentic["evidence"]}
            return {
                "query": request.query,
                "basic_rag": basic,
                "multi_agent": agentic,
                "diff": {
                    "shared_evidence_ids": sorted(basic_ids & agent_ids),
                    "multi_agent_exclusive_ids": sorted(agent_ids - basic_ids),
                    "latency_delta_ms": round(agentic["metrics"]["latency_ms"] - basic["metrics"]["latency_ms"], 1),
                    "token_delta": agentic["metrics"]["total_tokens"] - basic["metrics"]["total_tokens"],
                },
            }

        return await asyncio.to_thread(_run_both)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/api/evaluation")
def get_evaluation() -> dict[str, Any]:
    summary_path = settings.eval_output_dir / "summary.json"
    if not summary_path.exists():
        samples = _read_jsonl(settings.benchmark_path)
        return {
            "question_count": len(samples),
            "tier_counts": dict(Counter(str(s.get("tier", "")) for s in samples)),
            "scenario_counts": dict(Counter(str(s.get("scenario", "")) for s in samples)),
            "modes": {},
            "cases": {},
            "agreement": None,
        }

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    judge_reviews = _read_jsonl(settings.eval_output_dir / "judge_reviews.jsonl")
    human_reviews = _read_jsonl(settings.eval_output_dir / "human_reviews.jsonl")

    summary["human_reviews"] = {f"{r['mode']}:{r['sample_id']}": r for r in human_reviews}
    summary["judge_reviews"] = {f"{r['mode']}:{r['sample_id']}": r for r in judge_reviews}
    summary["agreement"] = compute_judge_human_agreement(judge_reviews, human_reviews) if human_reviews else summary.get("agreement")
    return summary


@app.post("/api/evaluation/human_review")
def save_human_review(request: HumanAuditRequest) -> dict[str, Any]:
    summary_path = settings.eval_output_dir / "summary.json"
    if not summary_path.exists():
        raise HTTPException(status_code=409, detail="请先执行评测生成 summary.json")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    cases = summary.get("cases", {}).get(request.mode, [])
    sample = next((c for c in cases if str(c.get("id")) == request.sample_id), None)
    if sample is None:
        raise HTTPException(status_code=404, detail="未找到对应评测样本")

    expected = sample.get("expected_points", [])
    hit_ids = sorted({i for i in request.key_points_hit_ids if 0 <= i < len(expected)})
    human_path = settings.eval_output_dir / "human_reviews.jsonl"
    existing = _read_jsonl(human_path)
    by_key = {(r["mode"], r["sample_id"]): r for r in existing}
    by_key[(request.mode, request.sample_id)] = {
        "sample_id": request.sample_id,
        "mode": request.mode,
        "scenario": sample.get("scenario", ""),
        "tier": sample.get("tier", ""),
        "is_abstention_case": not bool(sample.get("gold_chunk_ids")),
        "review_basis": "人工盲审复核",
        "key_points_total": len(expected),
        "key_points_hit": len(hit_ids),
        "key_points_hit_ids": hit_ids,
        "abstained_correctly": request.abstained_correctly,
        "notes": request.notes[:200],
    }
    human_path.parent.mkdir(parents=True, exist_ok=True)
    human_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in by_key.values()),
        encoding="utf-8",
    )
    judge_reviews = _read_jsonl(settings.eval_output_dir / "judge_reviews.jsonl")
    agreement = compute_judge_human_agreement(judge_reviews, list(by_key.values()))
    return {"status": "saved", "audited_count": len(by_key), "agreement": agreement}
