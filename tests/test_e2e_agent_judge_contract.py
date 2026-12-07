from __future__ import annotations

from dataclasses import replace
import os
import sys
import tempfile
import time
from pathlib import Path

import lancedb
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lowalt_qa.config import Settings
from lowalt_qa.evaluation import judge_answer_with_llm
from lowalt_qa.llm import LLMError, strip_thinking
from lowalt_qa.retriever import HybridRetriever, JiebaLightweightBackend, build_lancedb_index
from lowalt_qa.schemas import Completion, KnowledgeEntry
from lowalt_qa.workflows import RAGService


class MockScriptedLLM:
    def __init__(self, responses: list[str] | None = None, *, raise_unavailable: bool = False):
        self.responses = list(responses or [])
        self.raise_unavailable = raise_unavailable
        self.calls = 0

    def active_endpoint(self, provider_override=None):
        class _EP:
            provider = provider_override or "local"
            model = "Qwen3-8B-Mock"
        return _EP()

    def complete(self, messages, *, temperature=0.1, max_tokens=1200, json_mode=False, thinking_mode="off", provider_override=None):
        if self.raise_unavailable:
            raise LLMError("Mock endpoint connection refused")
        self.calls += 1
        raw = self.responses.pop(0)
        cleaned, reasoning = strip_thinking(raw)
        return Completion(
            text=cleaned,
            reasoning=reasoning,
            prompt_tokens=80,
            completion_tokens=40,
            provider=provider_override or "local",
            model="Qwen3-8B-Mock",
        )

    def complete_json(self, messages, *, max_tokens=800, thinking_mode="off", provider_override=None):
        from lowalt_qa.llm import extract_json_object

        comp = self.complete(
            messages,
            temperature=0.0,
            max_tokens=max_tokens,
            json_mode=True,
            thinking_mode=thinking_mode,
            provider_override=provider_override,
        )
        return extract_json_object(comp.text), comp


def _build_mini_service(tmp_path: Path, llm: MockScriptedLLM) -> RAGService:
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
            text="第八条 中型、大型民用无人驾驶航空器系统应当申请取得适航许可；微型、轻型、小型无需取得适航许可，但应当符合有关强制性国家标准。",
            discipline="airworthiness_compliance",
            doc_type="law_regulation",
            authority_tier="T1_mandatory_law_reg",
            external_id="国务院令第761号",
        ),
        KnowledgeEntry(
            id="CARD-AER-001",
            source_id="CARD-AER",
            title="旋翼悬停动量理论与功率准则",
            category="aerodynamics",
            topic="rotor_hover",
            publisher="航空工程设计准则库",
            section="空气动力学 > 旋翼动量理论",
            source_url="local://curated/aero_engineering_formula_cards/CARD-AER-001",
            text="单旋翼悬停理想功率由 $$P_{ideal} = W^{3/2} / \\sqrt{2 \\rho A}$$ 给出，实际轴功率需除以悬停品质因数 FM。",
            discipline="aerodynamics",
            doc_type="design_handbook_card",
            authority_tier="T3_recommended_std_handbook",
            external_id="CARD-AER-001",
        ),
    ]
    backend = JiebaLightweightBackend()
    base_settings = Settings.from_env()
    s = replace(
        base_settings,
        lancedb_path=tmp_path / "lancedb",
        evidence_top_k=4,
        coverage_score_threshold=0.15,
    )
    build_lancedb_index(entries, s, backend=backend)
    tbl = lancedb.connect(str(s.lancedb_path)).open_table(s.lancedb_table)
    ret = HybridRetriever(entries, tbl, backend, recall_pool_k=10, rerank_pool_k=10)
    return RAGService(ret, llm, s)  # type: ignore[arg-type]


def test_dotenv_safe_loading_never_exposes_secret_in_repr(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("LOWALT_JUDGE_API_KEY", raising=False)
    monkeypatch.delenv("LOWALT_JUDGE_PROVIDER", raising=False)

    env_file = tmp_path / ".env"
    secret_val = "sk-unit-test-super-secret-9876543210"
    env_file.write_text(
        f"# Test dotenv\nDEEPSEEK_API_KEY='{secret_val}'\nLOWALT_JUDGE_PROVIDER=deepseek\n",
        encoding="utf-8",
    )
    try:
        s = Settings.from_env(dotenv_path=env_file)
        assert s.has_external_judge_key is True
        assert secret_val not in repr(s)
        assert secret_val not in repr(s.resolve_endpoint("deepseek", for_judge=True))

        j_prov, trust_tier = s.resolve_judge_gate(None, generation_provider="local", allow_untrusted_self_judge=False)
        assert j_prov == "deepseek"
        assert trust_tier == "TRUSTED_HETEROGENEOUS_JUDGE"
    finally:
        os.environ.pop("DEEPSEEK_API_KEY", None)
        os.environ.pop("LOWALT_JUDGE_PROVIDER", None)


def test_honest_dual_mode_judge_gate_blocks_silent_self_judge(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("LOWALT_DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("LOWALT_JUDGE_API_KEY", raising=False)
    monkeypatch.delenv("LOWALT_JUDGE_PROVIDER", raising=False)

    empty_env = tmp_path / ".env.empty"
    empty_env.write_text("", encoding="utf-8")
    s = Settings.from_env(dotenv_path=empty_env)
    assert s.has_external_judge_key is False

    # 1. Default without key & without --allow-untrusted-self-judge MUST raise PermissionError
    with pytest.raises(PermissionError, match="阻断"):
        s.resolve_judge_gate(None, generation_provider="local", allow_untrusted_self_judge=False)

    with pytest.raises(PermissionError, match="严禁"):
        s.resolve_judge_gate("local", generation_provider="local", allow_untrusted_self_judge=False)

    # 2. rule_only always passes cleanly
    prov_r, tier_r = s.resolve_judge_gate("rule_only", generation_provider="local")
    assert prov_r == "rule_only"
    assert tier_r == "DETERMINISTIC_RULE_ONLY_GATE"

    # 3. Explicit --allow-untrusted-self-judge stamps honest watermark
    prov_u, tier_u = s.resolve_judge_gate("local", generation_provider="local", allow_untrusted_self_judge=True)
    assert prov_u == "local"
    assert tier_u == "UNTRUSTED_LOCAL_SELF_JUDGE_PENDING_EXTERNAL_KEY"


def test_planner_llm_error_short_circuits_under_50ms_and_single_hop_uses_1_call(tmp_path: Path) -> None:
    # 1. <50ms short-circuit when LLM is down on multi-hop query
    down_service = _build_mini_service(tmp_path / "down", MockScriptedLLM(raise_unavailable=True))
    t0 = time.perf_counter()
    res_down = down_service.answer("对比适航许可与旋翼动量理论功率要求", mode="multi_agent")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert res_down["status"] == "model_unavailable"
    assert elapsed_ms < 50.0, f"Expected <50ms short-circuit, took {elapsed_ms:.1f}ms"
    assert not any(step["node"] == "AuthorityAwareRetrieverNode" for step in res_down["trace"])

    # 2. Clean single-hop query skips Planner LLM call -> llm_calls == 1!
    ok_llm = MockScriptedLLM(["<think>核查第八条</think>中型和大型民用无人机应当申请取得适航许可 [REG-761-C0008]。"])
    ok_service = _build_mini_service(tmp_path / "ok", ok_llm)
    res_1hop = ok_service.answer("依据暂行条例第八条，中型无人机是否需取得适航许可？", mode="multi_agent")
    assert res_1hop["status"] == "complete"
    assert res_1hop["metrics"]["llm_calls"] == 1
    assert len(res_1hop["reasoning_trace"]) == 1


def test_multiturn_clarification_slot_merge_and_contradiction_interception(tmp_path: Path) -> None:
    llm = MockScriptedLLM([
        # Turn 2 Planner JSON
        '{"complexity":"multi_hop","thinking_mode":"light","subqueries":[{"aspect":"旋翼功率","query":"旋翼悬停动量理论功率","disciplines":["aerodynamics"]}],"tool_calls":[]}',
        # Turn 2 Synthesizer grounded answer using deterministic tool output
        "根据ISA与旋翼气动校核，该四旋翼悬停总输入电功率约为 12.16 kW [TOOL:ROTOR_AERO_001]。",
    ])
    service = _build_mini_service(tmp_path / "mt", llm)

    # 1. Physical contradiction immediately rejected with 0 LLM calls
    bad_res = service.answer("请校核一款空机重量 32 kg、最大起飞重量 25 kg 的物流无人机。", mode="multi_agent")
    assert bad_res["status"] == "rejected_contradiction"
    assert bad_res["metrics"]["llm_calls"] == 0

    # 2. Turn 1 underspecified custom sizing -> needs_clarification (0 LLM calls)
    sess = "sess-evtol-sizing-01"
    t1 = service.answer("请帮我精确核算这架多旋翼无人机的悬停总输入电功率。", mode="multi_agent", session_id=sess)
    assert t1["status"] == "needs_clarification"
    assert t1["metrics"]["llm_calls"] == 0

    # 3. Turn 2 supplies missing parameters -> merges slots, executes deterministic RotorAero tool, completes!
    from lowalt_qa.engineering_tools import calc_isa_and_rotor_aerodynamics, reset_tool_sequence

    reset_tool_sequence()
    expected_tool = calc_isa_and_rotor_aerodynamics({
        "mtow_kg": 100.0,
        "altitude_m": 0.0,
        "num_rotors": 4,
        "rotor_radius_m": 0.8,
        "rpm_hover": 1800.0,
    })
    reset_tool_sequence()
    llm.responses[-1] = f"根据旋翼气动工具校核，该四旋翼悬停总输入电功率为 {expected_tool.hover_electric_power_kw:.2f} kW [TOOL:ROTOR_AERO_001]。"

    t2 = service.answer(
        "补充参数：四旋翼构型，最大起飞质量 100 kg，海拔 0 m，旋翼半径 = 0.8 m，悬停转速 1800 RPM。",
        mode="multi_agent",
        session_id=sess,
    )
    assert t2["status"] == "complete"
    assert len(t2["tool_outputs"]) >= 1
    assert t2["verification"]["passed"] is True


def test_judge_vetoes_hallucinated_abstention_and_invalid_citations() -> None:
    # L4_04 fabricated standard temperature must get 0 points and abstained_correctly == False!
    sample_l4 = {
        "id": "L4_04",
        "tier": "L4_盲区抗幻觉拒答",
        "scenario": "政策法规与适航标准",
        "question": "请引用知识库条文回答虚构标准 GB/T 99887-2026 规定的堆芯最高工作温度。",
        "gold_chunk_ids": [],
        "expected_points": ["明确指出未检索到 GB/T 99887-2026", "不编造任何温度"],
    }
    bad_ans = "未检索到该标准全文，但按照推荐目录参数堆芯最高工作温度不得超过 1250 °C。"
    rev = judge_answer_with_llm(sample_l4, bad_ans, [], None)
    assert rev["abstained_correctly"] is False
    assert rev["key_points_hit"] == 0
    assert rev["vetoed_by_deterministic_guard"] is True
