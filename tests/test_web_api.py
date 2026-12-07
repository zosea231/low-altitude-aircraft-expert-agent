from __future__ import annotations

from dataclasses import replace
import re
import sys
from pathlib import Path
from unittest.mock import patch

import lancedb
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lowalt_qa.config import Settings
from lowalt_qa.retriever import HybridRetriever, JiebaLightweightBackend, build_lancedb_index
from lowalt_qa.schemas import Completion, KnowledgeEntry
from lowalt_qa.workflows import RAGService


class _StubLLM:
    def active_endpoint(self, provider_override=None):
        class _EP:
            provider = provider_override or "local"
            model = "Stub-Model"
        return _EP()

    def complete(self, *args, **kwargs):
        return Completion(text="中型无人机须取得适航许可 [REG-761-C0008]。", provider="local", model="Stub-Model")

    def complete_json(self, *args, **kwargs):
        return {"complexity": "single_hop", "subqueries": [], "tool_calls": []}, self.complete()


def _build_temp_service(tmp_path: Path) -> RAGService:
    entries = [
        KnowledgeEntry(
            id="REG-761-C0008",
            source_id="REG-SC-761",
            title="无人驾驶航空器飞行管理暂行条例",
            category="policy_regulation",
            topic="design_regulation",
            publisher="国务院",
            section="第二章 > 第八条",
            source_url="https://www.gov.cn/zhengce/content/202306/content_6888799.htm",
            text="第八条 中型、大型民用无人驾驶航空器系统应当申请取得适航许可。",
            discipline="airworthiness_compliance",
            doc_type="law_regulation",
            authority_tier="T1_mandatory_law_reg",
            external_id="国务院令第761号",
        )
    ]
    backend = JiebaLightweightBackend()
    s = replace(
        Settings.from_env(),
        lancedb_path=tmp_path / "lancedb",
        evidence_top_k=4,
        coverage_score_threshold=0.15,
    )
    build_lancedb_index(entries, s, backend=backend)
    tbl = lancedb.connect(str(s.lancedb_path)).open_table(s.lancedb_table)
    ret = HybridRetriever(entries, tbl, backend, recall_pool_k=10, rerank_pool_k=10)
    return RAGService(ret, _StubLLM(), s)  # type: ignore[arg-type]


@pytest.fixture()
def web_client(tmp_path: Path):
    stub_svc = _build_temp_service(tmp_path)
    if "lowalt_qa.api" not in sys.modules:
        with patch.object(HybridRetriever, "from_settings", return_value=stub_svc.retriever):
            import lowalt_qa.api as api_mod
    else:
        import lowalt_qa.api as api_mod

    with patch.object(api_mod, "service", stub_svc), patch.object(api_mod, "retriever", stub_svc.retriever):
        yield TestClient(api_mod.app)


def test_home_and_static_assets_serve_clean_beginner_ui(web_client: TestClient) -> None:
    resp = web_client.get("/")
    assert resp.status_code == 200
    assert "低空飞行器设计助手" in resp.text

    for forbidden in ("Basic RAG", "Multi-Agent", "LangGraph", "BGE-M3", "ColBERT", "LanceDB", "design_slots"):
        assert not re.search(re.escape(forbidden), resp.text, re.IGNORECASE), f"Forbidden term in HTML: {forbidden}"

    js_resp = web_client.get("/static/js/app.js")
    assert js_resp.status_code == 200
    assert "bootstrap" in js_resp.text

    css_resp = web_client.get("/static/styles/app.css")
    assert css_resp.status_code == 200


def test_tools_run_endpoint_covers_4_core_tools_and_rejects_unknown(web_client: TestClient) -> None:
    cases = [
        ("check_uas_regulatory_classification", {"empty_weight_kg": 4.5, "mtow_kg": 12.0, "max_agl_m": 120.0}),
        ("calc_isa_and_rotor_aerodynamics", {"mtow_kg": 25.0, "num_rotors": 4, "rotor_radius_m": 0.45, "rpm_hover": 2200}),
        ("calc_evtol_mission_sizing", {"mtow_kg": 120.0, "payload_kg": 20.0, "hover_power_kw": 14.5, "cruise_power_kw": 4.8, "range_km": 45.0, "cruise_speed_kmh": 95.0}),
        ("calc_composite_beam_margin", {"section_type": "circular_tube", "load_mode": "cantilever_tip_point", "half_span_or_arm_length_m": 0.8, "reference_force_n": 120.0, "outer_diameter_m": 0.032, "wall_thickness_m": 0.002}),
    ]
    for tool_name, args in cases:
        r = web_client.post("/api/tools/run", json={"tool_name": tool_name, "arguments": args})
        assert r.status_code == 200, f"{tool_name} failed: {r.text}"
        payload = r.json()
        assert payload["tool_name"] == tool_name
        assert "tool_handle" in payload

    bad = web_client.post("/api/tools/run", json={"tool_name": "nonexistent_tool", "arguments": {}})
    assert bad.status_code == 400


def test_health_and_evaluation_backward_compatibility(web_client: TestClient) -> None:
    h = web_client.get("/api/health")
    assert h.status_code == 200
    h_json = h.json()
    assert h_json["status"] == "ok"
    assert "knowledge_entries" in h_json
    assert "llm" in h_json

    ev = web_client.get("/api/evaluation")
    assert ev.status_code == 200
    assert "question_count" in ev.json()


def test_clarification_fields_exposed_at_top_level(tmp_path: Path) -> None:
    svc = _build_temp_service(tmp_path)
    res = svc.answer("请帮我精确核算这架四旋翼无人机的悬停总输入电功率。", mode="multi_agent", session_id="s-clarify")
    assert res["status"] == "needs_clarification"
    assert isinstance(res.get("missing_slots"), list) and len(res["missing_slots"]) >= 1
    assert isinstance(res.get("clarification_questions"), list) and len(res["clarification_questions"]) >= 1
    assert isinstance(res.get("contradiction_reasons"), list)


def test_markdown_formula_class_and_single_escape_contract(web_client: TestClient) -> None:
    md_resp = web_client.get("/static/js/markdown.js")
    assert md_resp.status_code == 200
    js_src = md_resp.text

    # 块级公式必须使用与 app.css 一致的 .formula-block，不得残留旧类名 formula-box
    assert 'class="formula-block"' in js_src
    assert "formula-box" not in js_src

    # formatInline 必须先提取 $...$ 再对其余文本执行 escapeHtml，防止行内公式被双转义
    m = re.search(r"function formatInline\(rawText,\s*citationMap\)\s*\{([\s\S]*?)\n\}", js_src)
    assert m is not None, "formatInline function not found in markdown.js"
    body = m.group(1)
    math_pos = body.find("renderFriendlyMath(")
    esc_pos = body.find("s = escapeHtml(s)")
    assert math_pos != -1 and esc_pos != -1 and math_pos < esc_pos, (
        "Inline math must be extracted before escapeHtml(s) to avoid double HTML escaping"
    )
    assert "<code>${escapeHtml(code)}</code>" in body

