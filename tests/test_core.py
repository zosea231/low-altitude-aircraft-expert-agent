from __future__ import annotations

import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import lancedb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lowalt_qa.config import Settings
from lowalt_qa.evaluation import (
    aggregate_quality_metrics,
    compute_judge_human_agreement,
    retrieval_metrics,
)
from lowalt_qa.ingest import is_bibliography_garbage, strip_markdown_backmatter
from lowalt_qa.llm import extract_json_object, strip_thinking
from lowalt_qa.retriever import HybridRetriever, JiebaLightweightBackend, build_lancedb_index
from lowalt_qa.schemas import Completion, Evidence, KnowledgeEntry
from lowalt_qa.workflows import RAGService, verify_and_normalize_citations


def make_entry(
    cid: str,
    title: str,
    text: str,
    *,
    category: str = "standard",
    external_id: str = "",
    record_kind: str = "regulation_fulltext",
) -> KnowledgeEntry:
    return KnowledgeEntry(
        id=cid,
        source_id=cid.rsplit("-C", 1)[0] if "-C" in cid else "SRC1",
        title=title,
        category=category,
        topic=category,
        publisher="测试机构",
        section="第1条",
        source_url="https://example.org/doc",
        text=text,
        external_id=external_id,
        record_kind=record_kind,
    )


class FakeLLMClient:
    def __init__(self, responses: list[str]):
        self.responses = list(responses)
        self.calls = 0

    def active_endpoint(self, provider_override=None):
        class _EP:
            provider = provider_override or "local"
            model = "Qwen3-8B-Fake"
        return _EP()

    def complete(self, messages, *, temperature=0.1, max_tokens=1200, json_mode=False, provider_override=None):
        self.calls += 1
        raw = self.responses.pop(0)
        cleaned, reasoning = strip_thinking(raw)
        return Completion(text=cleaned, reasoning=reasoning, prompt_tokens=100, completion_tokens=40, provider=provider_override or "local", model="Qwen3-8B-Fake")

    def complete_json(self, messages, *, max_tokens=500, provider_override=None):
        comp = self.complete(messages, max_tokens=max_tokens, json_mode=True, provider_override=provider_override)
        return extract_json_object(comp.text), comp


class IngestAndLLMTests(unittest.TestCase):
    def test_strips_bibliography_and_detects_reference_list_garbage(self) -> None:
        md = "# 1 Introduction\n复合材料机翼设计需要考虑气动弹性。\n\n## References\n[1] Smith et al., IEEE Trans. 2021, vol. 12, pp. 10-20.\n[2] Lee et al., doi:10.1000/xyz 2022."
        stripped = strip_markdown_backmatter(md)
        self.assertIn("复合材料机翼设计", stripped)
        self.assertNotIn("Smith et al.", stripped)

        bib_chunk = "[1] Zhang et al., Aerospace 2020, vol. 7, pp. 44.\n[2] Wang et al., IEEE Trans. 2021, doi:10.1109/1.\n[3] Liu et al., Sensors 2019, vol. 19, pp. 102.\n[4] Chen et al., Machines 2022, vol. 10."
        self.assertTrue(is_bibliography_garbage(bib_chunk))

    def test_strips_qwen3_think_blocks_and_parses_json(self) -> None:
        raw = "<think>先分析子问题拆解...</think>\n```json\n{\"complexity\": \"multi_hop\", \"subqueries\": [{\"aspect\": \"适航\", \"query\": \"CCAR-92 适航要求\"},]}\n```"
        parsed = extract_json_object(raw)
        self.assertEqual(parsed["complexity"], "multi_hop")
        self.assertEqual(len(parsed["subqueries"]), 1)

    def test_contextual_index_text_injects_metadata_header(self) -> None:
        e = make_entry("STD-CCAR92-C0001", "民用无人驾驶航空器运行安全管理规则", "中型无人机应当取得适航许可。", external_id="CCAR-92")
        idx_text = e.build_index_text()
        self.assertIn("CCAR-92", idx_text)
        self.assertIn("民用无人驾驶航空器运行安全管理规则", idx_text)


class RetrieverAndAgentGraphTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp.name)
        self.backend = JiebaLightweightBackend()
        self.entries = [
            make_entry("STD-CCAR92-C0001", "CCAR-92 运行安全规则", "特定类与审定类民用无人驾驶航空器运行前应当完成运营安全评估并取得适航许可。", category="standard", external_id="CCAR-92"),
            make_entry("PAT-CN119542610A-C0001", "高载重无人机电池热管理专利", "采用相变热控器件将电芯热量传导至外部散热翅片并由旋翼滑流冷却。", category="patent", external_id="CN119542610A"),
            make_entry("TECH-PX4ZH-C0001", "PX4 垂直起降转换配置", "倾转旋翼无人机前向转换建议配置空速传感器并设置 FW_ARSP_MODE 与转换空速阈值。", category="avionics_software", external_id="PX4-Main-ZH"),
        ]
        settings = Settings.from_env()
        self.settings = replace(
            settings,
            lancedb_path=self.tmp_path / "lancedb",
            evidence_top_k=3,
            coverage_score_threshold=0.15,
        )
        build_lancedb_index(self.entries, self.settings, backend=self.backend)
        db = lancedb.connect(str(self.settings.lancedb_path))
        tbl = db.open_table(self.settings.lancedb_table)
        self.retriever = HybridRetriever(self.entries, tbl, self.backend, recall_pool_k=10, rerank_pool_k=10)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_prefilter_categories_restrict_results_accurately(self) -> None:
        hits = self.retriever.search("安全评估与电池热管理", top_k=3, categories=["patent"])
        self.assertEqual([h.id for h in hits], ["PAT-CN119542610A-C0001"])

    def test_preferred_categories_soft_boost_never_excludes_other_categories(self) -> None:
        hits = self.retriever.search("CCAR-92 运营安全评估 适航许可", top_k=3, preferred_categories=["policy_regulation"])
        self.assertTrue(any(h.id == "STD-CCAR92-C0001" for h in hits))
        strict_hits = self.retriever.search("CCAR-92 运营安全评估 适航许可", top_k=3, categories=["patent"])
        self.assertTrue(all(h.entry.category == "patent" for h in strict_hits))

    def test_merge_with_guaranteed_quota_preserves_anchor_and_subquery_rank1(self) -> None:
        extra_entries = list(self.entries) + [
            make_entry("REG-761-C0001", "暂行条例", "空域分类与真高120米管理要求。", category="policy_regulation", external_id="暂行条例"),
            make_entry("CASE-GOV-2024-C0001", "低空经济示范", "跨海跨城eVTOL演示飞行验证。", category="industry_case", external_id="GOV-2024"),
            make_entry("PAPER-AERO-C0001", "低雷诺数气动综述", "长航时太阳能无人机增升减阻翼型气动特性。", category="research_paper", external_id="AERO-2023"),
        ]
        tmp_dir = tempfile.TemporaryDirectory()
        try:
            s6 = replace(self.settings, lancedb_path=Path(tmp_dir.name) / "lancedb", evidence_top_k=6)
            build_lancedb_index(extra_entries, s6, backend=self.backend)
            tbl = lancedb.connect(str(s6.lancedb_path)).open_table(s6.lancedb_table)
            ret = HybridRetriever(extra_entries, tbl, self.backend, recall_pool_k=10, rerank_pool_k=10)
            service = RAGService(ret, FakeLLMClient([]), s6)  # type: ignore[arg-type]

            by_id = ret.by_id
            per_sq = [
                ({"aspect": "适航", "query": "CCAR-92", "categories": []}, [Evidence(by_id["STD-CCAR92-C0001"], 0.72), Evidence(by_id["REG-761-C0001"], 0.55)]),
                ({"aspect": "散热", "query": "电池散热", "categories": []}, [Evidence(by_id["PAT-CN119542610A-C0001"], 0.70), Evidence(by_id["CASE-GOV-2024-C0001"], 0.50)]),
                ({"aspect": "飞控", "query": "PX4 转换", "categories": []}, [Evidence(by_id["TECH-PX4ZH-C0001"], 0.68), Evidence(by_id["PAPER-AERO-C0001"], 0.45)]),
            ]
            # Anchor query matches REG-761-C0001 strongly
            final_ev, sq_map, uncovered = service._merge_with_guaranteed_quota("空域分类与真高120米管理要求", per_sq)
            final_ids = [ev.id for ev in final_ev]
            self.assertEqual(len(final_ids), 6)
            self.assertEqual(uncovered, [])
            for rank1_id in ("STD-CCAR92-C0001", "PAT-CN119542610A-C0001", "TECH-PX4ZH-C0001"):
                self.assertIn(rank1_id, final_ids)
            self.assertIn("REG-761-C0001", final_ids)
            self.assertTrue(all(set(item["retained_evidence_ids"]).issubset(set(final_ids)) for item in sq_map))
        finally:
            tmp_dir.cleanup()

    def test_multi_agent_guarantees_subquery_quota_and_repairs_invalid_citation(self) -> None:
        llm = FakeLLMClient([
            # 1. Planner JSON
            '{"complexity":"multi_hop","subqueries":['
            '{"aspect":"适航规则","query":"CCAR-92 运营安全评估 适航许可","categories":["standard"]},'
            '{"aspect":"电池散热","query":"电池热管理 相变热控 散热翅片","categories":["patent"]},'
            '{"aspect":"飞控转换","query":"倾转旋翼 前向转换 空速传感器","categories":["avionics_software"]}'
            ']}',
            # 2. Synthesizer draft with one hallucinated ID [KB999999] to trigger Verifier Repair!
            "审定类运行需完成安全评估[STD-CCAR92-C0001]；电池采用相变热控翅片散热[PAT-CN119542610A-C0001]；前向转换需配置空速计[KB999999]。",
            # 3. Verifier Repair output
            "审定类运行需完成运营安全评估并取得适航许可[STD-CCAR92-C0001]；电池采用相变热控器件传热至翅片散热[PAT-CN119542610A-C0001]；前向转换配置空速传感器并设置FW_ARSP_MODE[TECH-PX4ZH-C0001]。",
        ])
        service = RAGService(self.retriever, llm, self.settings)  # type: ignore[arg-type]
        res = service.answer("综合适航、电池热管理与飞控转换要求", mode="multi_agent")
        self.assertEqual(res["status"], "complete")
        self.assertEqual(set(res["citations"]), {"STD-CCAR92-C0001", "PAT-CN119542610A-C0001", "TECH-PX4ZH-C0001"})
        self.assertEqual(res["invalid_citations"], [])
        self.assertTrue(res["verification"]["repaired"])
        self.assertEqual(res["metrics"]["llm_calls"], 3)

    def test_citation_verifier_flags_unverified_quantitative_number(self) -> None:
        ev = self.retriever.search("CCAR-92 适航许可", top_k=1)
        cleaned, summary = verify_and_normalize_citations("最大起飞重量不得超过 888 kg [STD-CCAR92-C0001]。", ev)
        self.assertFalse(summary.passed)
        self.assertTrue(any("888" in item for item in summary.unverified_numbers))

    def test_verifier_allows_query_echoed_standard_code_in_abstention(self) -> None:
        ev = self.retriever.search("CCAR-92 适航许可", top_k=1)
        _, ok_summary = verify_and_normalize_citations(
            "当前知识库未收录《CCAR-999部》的相关条文，无法提供具体要求，建议查阅官方发布的《CCAR-999部》文本。",
            ev,
            query="请给出CCAR-999部第999.12条要求",
        )
        self.assertTrue(ok_summary.passed)
        self.assertEqual(ok_summary.unverified_numbers, [])

        _, bad_summary = verify_and_normalize_citations(
            "当前知识库未收录《CCAR-999部》，但推算防热瓦厚度约 888 mm。",
            ev,
            query="请给出CCAR-999部第999.12条要求",
        )
        self.assertFalse(bad_summary.passed)
        self.assertTrue(any("888" in item for item in bad_summary.unverified_numbers))


class EvaluationMetricsTests(unittest.TestCase):
    def test_multi_hop_retrieval_and_agreement_kappa(self) -> None:
        samples = [
            {"id": "q1", "gold_chunk_ids": ["C1", "C2"]},
            {"id": "q2", "gold_chunk_ids": []},
        ]
        runs = [
            {"sample_id": "q1", "retrieved_ids": ["C2", "C3", "C1"]},
            {"sample_id": "q2", "retrieved_ids": ["C3"]},
        ]
        rm = retrieval_metrics(samples, runs, k=3)
        self.assertEqual(rm["questions"], 1)
        self.assertEqual(rm["recall_at_3"], 1.0)
        self.assertEqual(rm["full_coverage_at_3"], 1.0)
        self.assertEqual(rm["mrr"], 1.0)

        judge = [
            {"mode": "multi_agent", "sample_id": "q1", "is_abstention_case": False, "key_points_total": 4, "key_points_hit": 4, "key_points_hit_ids": [0, 1, 2, 3], "factual_claims_total": 4, "supported_factual_claims": 4, "cited_claims": 4, "supported_cited_claims": 4},
            {"mode": "multi_agent", "sample_id": "q2", "is_abstention_case": True, "key_points_total": 2, "key_points_hit": 2, "key_points_hit_ids": [0, 1], "abstained_correctly": True, "factual_claims_total": 1, "supported_factual_claims": 1, "cited_claims": 0, "supported_cited_claims": 0},
        ]
        qm = aggregate_quality_metrics(judge)
        self.assertEqual(qm["answer_accuracy"], 1.0)
        self.assertEqual(qm["abstention_accuracy"], 1.0)
        self.assertEqual(qm["citation_faithfulness"], 1.0)

        human = [
            {"mode": "multi_agent", "sample_id": "q1", "key_points_total": 4, "key_points_hit_ids": [0, 1, 2, 3]},
            {"mode": "multi_agent", "sample_id": "q2", "key_points_total": 2, "key_points_hit_ids": [0]},
        ]
        ag = compute_judge_human_agreement(judge, human)
        self.assertEqual(ag["audited_answers"], 2)
        self.assertAlmostEqual(ag["agreement_rate"], 5 / 6, places=3)


if __name__ == "__main__":
    unittest.main()
