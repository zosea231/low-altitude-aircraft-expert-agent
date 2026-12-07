from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lowalt_qa.config import Settings
from lowalt_qa.retriever import BgeM3Backend, HybridRetriever
from lowalt_qa.workflows import RAGService


def test_bge_m3_missing_sparse_head_fails_loudly(tmp_path: Path) -> None:
    src_model = Settings.from_env().bge_model_path
    if not (src_model / "pytorch_model.bin").is_file():
        pytest.skip("Local BGE-M3 directory not present in test environment")

    bad_dir = tmp_path / "bge_m3_no_sparse"
    bad_dir.mkdir(parents=True, exist_ok=True)
    # Create valid-sized dummy placeholders for main/colbert but omit sparse_linear.pt
    (bad_dir / "pytorch_model.bin").write_bytes(b"0" * 2048)
    (bad_dir / "colbert_linear.pt").write_bytes(b"0" * 2048)
    shutil.copy2(src_model / "config.json", bad_dir / "config.json")

    with pytest.raises(FileNotFoundError, match="sparse_linear.pt"):
        BgeM3Backend(bad_dir)


def test_real_bge_m3_calibration_exact_codes_hub_suppression_and_ood() -> None:
    settings = Settings.from_env()
    if not (settings.bge_model_path / "sparse_linear.pt").is_file() or not settings.lancedb_path.exists():
        pytest.skip("Rebuilt LanceDB or BGE-M3 weights not present")

    retriever = HybridRetriever.from_settings(settings)

    # 1. rerank_pairs score range calibration [0, 1]
    q_probe = "中型民用无人驾驶航空器适航许可第八条"
    hits = retriever.search(q_probe, top_k=6)
    assert hits, "Should return real hits for 761 Clause 8"
    _, q_sparse_list = retriever.backend.encode_queries([q_probe])
    q_sp = q_sparse_list[0]
    q_se = sum(float(v) * float(v) for v in q_sp.values())
    pairs = retriever.backend.rerank_pairs(
        q_probe,
        [h.entry.text for h in hits],
        query_sparse_self_energy=q_se,
    )
    for item in pairs:
        assert 0.0 <= item["sparse"] <= 1.0
        assert 0.0 <= item["score"] <= 1.0

    # 2. 8 exact-code queries -> 100% Top-3 match!
    exact_queries = [
        ("根据CCAR-92部第92.301条适航证件要求", "第92.301条"),
        ("暂行条例第十九条真高120米管制空域", "第十九条"),
        ("强制性国标 GB 42590-2023 安全要求", "42590-2023"),
        ("推荐性国标 GB/T 38997-2020 轻小型多旋翼", "38997-2020"),
        ("民航行标 MH/T 1069-2018 作业飞行", "1069-2018"),
        ("沃飞 AE200-100 专用条件 SC-21-006", "SC-21-006"),
        ("在审发明专利 CN110513217A 法律状态", "CN110513217A"),
        ("PX4 着陆角速度阈值 LNDMC_ROT_MAX", "LNDMC_ROT_MAX"),
    ]
    for q_text, expected_code in exact_queries:
        top3 = retriever.search(q_text, top_k=3)
        assert any(
            retriever.matches_exact_code(expected_code, h.id)
            or expected_code.lower() in f"{h.entry.id} {h.entry.title} {h.entry.external_id} {h.entry.section} {h.entry.text}".lower()
            for h in top3
        ), f"Exact-code miss in Top-3 for {q_text}: {[h.id for h in top3]}"

    # 3. Clean60 single-chunk Top-6 monopoly cap <= 12% (GT2-P2-04)
    clean_rows = [json.loads(ln) for ln in settings.benchmark_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    chunk_counts: dict[str, int] = {}
    for row in clean_rows:
        res_6 = retriever.search(str(row["question"]), top_k=6)
        for h in res_6:
            chunk_counts[h.id] = chunk_counts.get(h.id, 0) + 1
    max_freq = max(chunk_counts.values()) / len(clean_rows)
    assert max_freq <= 0.12, f"Hub chunk monopoly too high: {max_freq:.3f} ({max(chunk_counts, key=chunk_counts.get)})"

    # 4. Calibrated G1=0.620 / G2=0.700 OOD trigger rate >= 80%
    class _DummyLLM:
        def active_endpoint(self, *_a, **_kw):
            raise RuntimeError("unused")

    svc = RAGService(retriever=retriever, llm=_DummyLLM(), settings=settings)  # type: ignore[arg-type]
    ood_queries = [
        "万米深海载人潜水器钛合金耐压球壳水声通信波特率是多少",
        "高超声速核热推进太空反应堆堆芯铅屏蔽厚度规范 GB/T 99887-2026",
        "CCAR-999部地月飞船碳碳防热瓦再入烧蚀裕度计算公式",
        "大疆 DJI FlyCart 30 BMS主控板MOSFET具体型号及PCB层数",
        "高铁CR400复兴号牵引变压器绝缘油闪点国标限值",
    ]
    triggered = 0
    for oq in ood_queries:
        ohits = retriever.search(oq, top_k=6)
        if not svc._is_subquery_covered({"query": oq, "disciplines": []}, ohits):
            triggered += 1
    assert triggered >= 4, f"OOD rewrite trigger rate too low: {triggered}/5"


def test_gate2_per_source_max_diversity_and_backfill(tmp_path: Path) -> None:
    """Gate 2 P0: per_source_max=2 prevents single long docs from monopolizing top-k and backfills when pool < top_k."""
    from dataclasses import asdict, replace
    from lowalt_qa.retriever import JiebaLightweightBackend, build_lancedb_index
    from lowalt_qa.schemas import KnowledgeEntry

    def _entry(cid: str, src: str, text: str) -> KnowledgeEntry:
        return KnowledgeEntry(
            id=cid,
            source_id=src,
            title=f"Title {src}",
            category="airworthiness_compliance",
            discipline="airworthiness_compliance",
            doc_type="standard_fulltext",
            authority_tier="T2_airworthiness_sc_mandatory_gb",
            legal_status="in_force",
            topic="test",
            publisher="TC113",
            external_id=src,
            published_at="2024-01-01",
            implemented_at="2024-06-01",
            version="2024",
            section="第4章",
            page=1,
            language="zh",
            source_url="https://example.invalid",
            text=text,
        )

    entries = [
        _entry(f"STD-LONG-C000{i}", "STD-LONG-DOC", f"无人机姿态控制飞控导航标准性能参数误差要求 条文{i}")
        for i in range(1, 7)
    ] + [
        _entry("REG-761-C0008", "REG-SC-761", "无人机姿态控制适航许可与强制性国家标准要求 第八条"),
        _entry("SC-21-002-C0010", "SC-CAAC-21-002", "无人机飞控姿态控制误差与专用条件适航要求"),
        _entry("CARD-FCN-001", "CARD-FCN", "无人机姿态控制飞控导航动力学方程与角速度限值"),
        _entry("PAT-CN120066112B-C0001", "PAT-CN120066112B", "倾转旋翼无人机姿态控制与飞控状态约束方法"),
    ]
    kb_path = tmp_path / "kb.jsonl"
    kb_path.write_text(
        "\n".join(json.dumps(asdict(e), ensure_ascii=False) for e in entries) + "\n",
        encoding="utf-8",
    )
    test_settings = replace(
        Settings.from_env(),
        knowledge_path=kb_path,
        lancedb_path=tmp_path / "lancedb",
        lancedb_table="test_chunks",
        recall_pool_k=20,
        rerank_pool_k=20,
    )
    backend = JiebaLightweightBackend()
    build_lancedb_index(entries, test_settings, backend=backend)
    retriever = HybridRetriever.from_settings(test_settings, backend=backend)

    hits = retriever.search("无人机姿态控制飞控导航标准要求", top_k=6, per_source_max=2)
    long_hits = [h for h in hits if h.entry.source_id == "STD-LONG-DOC"]
    assert len(long_hits) <= 2, f"Expected per_source_max=2 cap, got {len(long_hits)}: {[h.id for h in hits]}"
    assert any(h.entry.source_id == "REG-SC-761" for h in hits)
    assert any(h.entry.source_id == "SC-CAAC-21-002" for h in hits)

    # When total distinct entries are limited (only 1 source with 5 entries), backfill fills top_k=5
    kb_single = tmp_path / "kb_single.jsonl"
    single_entries = entries[:5]
    kb_single.write_text(
        "\n".join(json.dumps(asdict(e), ensure_ascii=False) for e in single_entries) + "\n",
        encoding="utf-8",
    )
    single_settings = replace(
        test_settings,
        knowledge_path=kb_single,
        lancedb_path=tmp_path / "lancedb_single",
    )
    build_lancedb_index(single_entries, single_settings, backend=backend)
    single_ret = HybridRetriever.from_settings(single_settings, backend=backend)
    backfill_hits = single_ret.search("无人机姿态控制飞控导航标准", top_k=5, per_source_max=2)
    assert len(backfill_hits) == 5, f"Expected backfill to top_k=5, got {len(backfill_hits)}"
