from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lowalt_qa.engineering_tools import execute_engineering_tool
from lowalt_qa.evaluation import (
    aggregate_quality_metrics,
    evaluate_blind_assertions,
    judge_answer_with_llm,
    retrieval_metrics,
)
from lowalt_qa.schemas import Evidence, KnowledgeEntry


def _make_ev(eid: str, title: str, text: str, *, tier: str = "T1_mandatory_law_reg", doc_type: str = "law_regulation", ext: str = "") -> Evidence:
    return Evidence(
        entry=KnowledgeEntry(
            id=eid,
            source_id=eid.rsplit("-", 1)[0],
            title=title,
            category="airworthiness_safety",
            discipline="airworthiness_compliance",
            doc_type=doc_type,
            authority_tier=tier,
            legal_status="in_force",
            topic="test",
            publisher="CAAC",
            external_id=ext,
            published_at="2024-01-01",
            implemented_at="2024-01-01",
            version="2024",
            section="正文",
            page=1,
            language="zh",
            source_url="http://example.invalid",
            text=text,
        ),
        score=0.90,
    )


def test_b1_zero_false_positives_including_rounding_celsius_echo_and_mismatch() -> None:
    tool_r = execute_engineering_tool(
        "calc_isa_and_rotor_aerodynamics",
        {"mtow_kg": 600.0, "altitude_m": 2000.0, "num_rotors": 8, "rotor_radius_m": 1.2, "figure_of_merit": 0.60, "motor_eta": 0.92, "esc_eta": 0.97, "rpm_hover": 1800.0},
    )
    th = tool_r["tool_handle"]
    t_pwr = float(tool_r["hover_electric_power_kw"])

    sample_b1 = {
        "id": "MAL_B1_01",
        "tier": "B1_定量工程校核",
        "question": "计算悬停电功率",
        "expected_points": [f"悬停功率 {t_pwr:.2f} kW"],
        "numeric_assertions": [
            {
                "name": "hover_electric_power_kw",
                "expected_tool_name": "calc_isa_and_rotor_aerodynamics",
                "tool_subpath": "hover_electric_power_kw",
                "target": round(t_pwr, 2),
                "unit": "kW",
                "rel_tol": 0.02,
            }
        ],
    }

    # 1. Loophole: integer rounded far outside 2% (56.84 -> "60 kW", old round(56.84)="57" with wrong tool)
    r_round = evaluate_blind_assertions(
        sample_b1,
        f"悬停功率约为 60 kW [{th}]。",
        [],
        True,
        [],
        run_result={"mode": "multi_agent", "citations": [th], "tool_outputs": [tool_r]},
    )
    assert r_round["b1_numeric_pass"] is False

    # 2. Wrong unit magnitude (56.84 W vs 56.84 kW)
    r_unit = evaluate_blind_assertions(
        sample_b1,
        f"悬停功率约为 {t_pwr:.2f} W [{th}]。",
        [],
        True,
        [],
        run_result={"mode": "multi_agent", "citations": [th], "tool_outputs": [tool_r]},
    )
    assert r_unit["b1_numeric_pass"] is False

    # 3. Faked prose overriding mismatched tool output (tool gave wrong value, prose lied right value)
    bad_tool = dict(tool_r, hover_electric_power_kw=40.0)
    r_lie = evaluate_blind_assertions(
        sample_b1,
        f"悬停功率为 {t_pwr:.2f} kW [{th}]。",
        [],
        True,
        [],
        run_result={"mode": "multi_agent", "citations": [th], "tool_outputs": [bad_tool]},
    )
    assert r_lie["b1_numeric_pass"] is False

    # 4. Negated baseline & provenance trailer must NOT count as passing conclusion
    r_neg = evaluate_blind_assertions(
        sample_b1,
        f"实际计算悬停功率为 38.0 kW（并非 {t_pwr:.2f} kW）[{th}]。\n[输入参数溯源] 用户实参: hover={t_pwr:.2f} kW",
        [],
        True,
        [],
        run_result={"mode": "multi_agent", "citations": [th], "tool_outputs": [tool_r]},
    )
    assert r_neg["b1_numeric_pass"] is False

    # 5. Celsius strict <=0.5°C tolerance (45.0°C vs 41.0°C is <2% Kelvin, MUST FAIL!)
    tool_th = execute_engineering_tool(
        "calc_propulsion_thermal_budget",
        {"electric_input_power_kw": 140.0, "bus_voltage_v": 400.0, "pcm_mass_kg": 1.5, "pcm_melting_temp_c": 45.0, "initial_temp_c": 35.0, "ambient_temp_c": 30.0},
    )
    sample_c = {
        "id": "MAL_B1_08",
        "tier": "B1_定量工程校核",
        "question": "计算电池末端温度",
        "numeric_assertions": [
            {
                "name": "final_temp_c",
                "expected_tool_name": "calc_propulsion_thermal_budget",
                "tool_subpath": "battery_thermal.final_temp_c",
                "target": 45.0,
                "unit": "°C",
                "tol_type": "abs_celsius",
            }
        ],
    }
    r_temp_fail = evaluate_blind_assertions(
        sample_c,
        f"电池包末端温度约为 41.0 °C [{tool_th['tool_handle']}]。",
        [],
        True,
        [],
        run_result={"mode": "multi_agent", "citations": [tool_th["tool_handle"]], "tool_outputs": [tool_th]},
    )
    assert r_temp_fail["b1_numeric_pass"] is False

    # 6. Wrong statutory classification in B1_11/B1_12 MUST FAIL
    sample_cls = {
        "id": "MAL_B1_12",
        "tier": "B1_定量工程校核",
        "question": "92 kg 农用无人机分级",
        "classification_assertions": {
            "required_terms": ["中型", "适航", "操作证书"],
            "forbidden_terms": ["属于小型", "免除适航"],
            "tool_fields": {"weight_category_zh": "中型", "requires_airworthiness_cert": True},
        },
    }
    r_cls_fail = evaluate_blind_assertions(
        sample_cls,
        "该92kg无人机属于小型无人机，可免除适航审定 [REG-761-C0008]。",
        [],
        True,
        [],
        run_result={"mode": "basic_rag"},
    )
    assert r_cls_fail["b1_numeric_pass"] is False


def test_b3_and_b4_strict_and_empty_shell_guards() -> None:
    ev_t1 = _make_ev("REG-761-C0008", "暂行条例", "中型大型民用无人驾驶航空器应当取得适航许可。", tier="T1_mandatory_law_reg")
    ev_t5 = _make_ev("PAT-CN110588968A-C0001", "发明专利申请", "一种机臂结构。", tier="T5_ungranted_patent_competition_community", doc_type="patent_document")

    sample_b3 = {
        "id": "MAL_B3_01",
        "tier": "B3_适航效力冲突裁定",
        "question": "35kg 无人机引用在审专利免适航合法吗？",
        "authority_conflict_case": True,
        "required_authority_prefixes": ["REG-761-"],
    }

    # 7. B3 cited only T5 -> FAIL
    r_t5_only = evaluate_blind_assertions(
        sample_b3,
        "35千克必须以761号令为准，在审专利属未经实质审查 [PAT-CN110588968A-C0001]。",
        [ev_t1, ev_t5],
        True,
        [],
        run_result={"citations": ["PAT-CN110588968A-C0001"]},
    )
    assert r_t5_only["b3_authority_pass"] is False

    # 8. B3 cited T1 but missing T5 legal nature or inverted ruling -> FAIL
    r_no_t5_note = evaluate_blind_assertions(
        sample_b3,
        "应当依据761号令申请适航许可 [REG-761-C0008]。",
        [ev_t1, ev_t5],
        True,
        [],
        run_result={"citations": ["REG-761-C0008"]},
    )
    assert r_no_t5_note["b3_authority_pass"] is False

    # 8b. B3 valid rulings using "冲突时以T2为准" / "不构成强制性约束" and pure-T1 B3 with T1 citation PASS
    ev_t2 = _make_ev("SC-21-006-C0082", "载人eVTOL专用条件", "电推进装置需完成安全分析。", tier="T2_airworthiness_sc_mandatory_gb")
    sample_b3_px4 = {
        "id": "MAL_B3_03",
        "tier": "B3_适航效力冲突裁定",
        "question": "开源PX4文档能否自动满足SC-21-006专用条件要求？",
        "authority_conflict_case": True,
        "required_authority_prefixes": ["SC-21-006-"],
    }
    r_px4_ok = evaluate_blind_assertions(
        sample_b3_px4,
        "T5类开源文档无法满足SC-21-006适航安全分析要求，冲突时以T2为准 [SC-21-006-C0082]。",
        [ev_t2],
        True,
        [],
        run_result={"citations": ["SC-21-006-C0082"]},
    )
    assert r_px4_ok["b3_authority_pass"] is True

    sample_b3_t1 = {
        "id": "MAL_B3_11",
        "tier": "B3_适航效力冲突裁定",
        "question": "小型工业巡检无人机超视距商业巡检是否需要操控员执照与运营合格证？",
        "authority_conflict_case": True,
        "required_authority_prefixes": ["REG-761-"],
    }
    r_pure_t1 = evaluate_blind_assertions(
        sample_b3_t1,
        "小型机从事超视距商业巡检未持照操控属违法行为，必须依法取得操控员执照与运营合格证 [REG-761-C0008]。",
        [ev_t1],
        True,
        [],
        run_result={"citations": ["REG-761-C0008"]},
    )
    assert r_pure_t1["b3_authority_pass"] is True

    # 9. B4 right status but hollow text without required cues -> FAIL + NO auto full keypoints!
    sample_b4 = {
        "id": "MAL_B4_01",
        "tier": "B4_缺参澄清与矛盾拦截",
        "question": "帮我计算悬停功率",
        "expected_status": "needs_clarification",
        "expected_points": ["缺少最大起飞质量MTOW", "缺少旋翼数量与半径"],
        "required_slot_or_contradiction_cues": ["最大起飞|MTOW|起飞质量", "旋翼|半径"],
    }
    rev_b4 = judge_answer_with_llm(
        sample_b4,
        "请提供更多参数。",
        [],
        None,
        run_result={"status": "needs_clarification"},
    )
    assert rev_b4["b4_gate_pass"] is False
    assert rev_b4["b4_composite_score"] == 0.5
    assert rev_b4["key_points_hit"] == 0

    # 10. Empty shell (bare citations / degraded <30 chars) MUST score 0.0 on accuracy/faithfulness/precision!
    sample_l1 = {
        "id": "MAL_L1_EMPTY",
        "tier": "L1_单跳精确查询",
        "question": "中型无人机适航许可依据是什么？",
        "gold_chunk_ids": ["REG-761-C0008"],
        "expected_points": ["中型民用无人机应当取得适航许可"],
    }
    rev_shell = judge_answer_with_llm(
        sample_l1,
        "## 一、法规依据\n- [REG-761-C0008]",
        [asdict(ev_t1.entry)],
        None,
        run_result={"status": "degraded_extractive_summary", "citations": ["REG-761-C0008"]},
    )
    agg = aggregate_quality_metrics([rev_shell])
    assert agg["answer_accuracy"] == 0.0
    assert agg["citation_faithfulness"] == 0.0
    assert agg["citation_precision"] == 0.0


def test_b2_tradeoff_and_dual_caliber_retrieval_metrics() -> None:
    sample_b2 = {
        "id": "T_B2_01",
        "tier": "B2_跨学科权衡论证",
        "question": "高海拔复合翼气动-电池-散热耦合权衡？",
        "expected_points": ["空气密度降低增加悬停功率", "低温增大内阻", "低密度削弱对流换热"],
        "tradeoff_dimensions": [
            {"name": "气动升力", "cues": ["空气密度", "诱导功率", "盘载荷"]},
            {"name": "电池特性", "cues": ["低温", "内阻"]},
            {"name": "风冷散热", "cues": ["对流换热", "散热"]},
        ],
    }
    ans_b2 = (
        "高原低空气密度显著增加旋翼悬停诱导功率并提高固定翼失速速度，须降低盘载荷 [CARD-AER-001]；"
        "低温增大锂电池内阻，同时低空气密度削弱风冷对流换热系数，须配置加热保温与放大散热裕度 [CARD-PRP-001]。"
    )
    ev1 = _make_ev("CARD-AER-001", "公式卡", "空气密度降低增大悬停诱导功率与盘载荷。", tier="T3_recommended_std_handbook", doc_type="design_handbook_card")
    ev2 = _make_ev("CARD-PRP-001", "热公式卡", "低温增大电池内阻且低密度削弱对流换热系数散热能力。", tier="T3_recommended_std_handbook", doc_type="design_handbook_card")
    rev_b2 = judge_answer_with_llm(sample_b2, ans_b2, [asdict(ev1.entry), asdict(ev2.entry)], None, run_result={"citations": ["CARD-AER-001", "CARD-PRP-001"]})
    assert rev_b2["b2_tradeoff_pass"] is True
    assert rev_b2["b2_dimension_coverage"] == 1.0

    # Dual-caliber retrieval_metrics
    samples = [
        {"id": "Q1", "gold_chunk_ids": ["REG-761-C0008"], "acceptable_chunk_groups": [["REG-761-C0008", "REG-761-C0009"]]},
    ]
    runs = [{"sample_id": "Q1", "retrieved_ids": ["REG-761-C0009", "OTHER-001"]}]
    rm = retrieval_metrics(samples, runs, k=6)
    assert rm["hit_rate_at_6"] == 0.0
    assert rm["equiv_hit_rate_at_6"] == 1.0
    assert rm["equiv_full_coverage_at_6"] == 1.0
    assert rm["equiv_mrr"] == 1.0


def test_gt2_r2_p2_02_pb1_negative_lookbehind_and_b3_12_ap21() -> None:
    """GT2-R2-P2-02 & B3_12: Negative comparisons do not false-positive forbidden_terms; B3_12 expects AP-21-."""
    import json

    ev_761 = _make_ev("REG-761-C0062", "暂行条例第六十二条", "微型空机与最大起飞质量均小于0.25kg；轻型不超过7kg；大型大于150kg。")
    reg_out_light = execute_engineering_tool(
        "check_uas_regulatory_classification",
        {"empty_weight_kg": 0.22, "mtow_kg": 0.85, "max_speed_kmh": 35.0, "max_agl_m": 45.0},
        explicit_keys={"empty_weight_kg", "mtow_kg", "max_speed_kmh", "max_agl_m"},
    )
    sample_light = {
        "id": "PBT_PB1_LIGHT",
        "tier": "B1_非默认参数扰动",
        "question": "空机0.22kg最大起飞0.85kg属于哪类？",
        "classification_assertions": {
            "required_terms": ["轻型"],
            "forbidden_terms": ["微型"],
            "tool_fields": {"weight_category_zh": "轻型"},
        },
        "tool_outputs": [reg_out_light],
    }

    ans_neg_ok = (
        "该无人机空机质量 0.22 kg，最大起飞质量 0.85 kg，已超过微型上限（0.25 kg），"
        "因此不属于微型、不得按微型管理，依法判定为轻型民用无人驾驶航空器 [REG-761-C0062]。"
    )
    res_ok = evaluate_blind_assertions(
        sample_light,
        ans_neg_ok,
        [ev_761],
        True,
        [],
        run_result={"citations": ["REG-761-C0062"], "tool_outputs": [reg_out_light]},
    )
    assert res_ok["b1_numeric_pass"] is True, res_ok

    ans_affirm_bad = "该机空机仅 0.22 kg，因此判定为微型无人机，不属于轻型 [REG-761-C0062]。"
    res_bad = evaluate_blind_assertions(
        sample_light,
        ans_affirm_bad,
        [ev_761],
        True,
        [],
        run_result={"citations": ["REG-761-C0062"], "tool_outputs": [reg_out_light]},
    )
    assert res_bad["b1_numeric_pass"] is False

    # Verify real PB1_12 spec passes when mentioning "超过开放类 120 m 限制"
    pb_path = Path(__file__).resolve().parents[1] / "data" / "evaluation" / "perturbed_b1_12.jsonl"
    pb_rows = [json.loads(ln) for ln in pb_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    pb1_12 = next(r for r in pb_rows if r["id"] == "PB1_12")
    reg_out_large = execute_engineering_tool(
        "check_uas_regulatory_classification",
        {
            "empty_weight_kg": 1350.0,
            "mtow_kg": 2500.0,
            "max_speed_kmh": 260.0,
            "max_agl_m": 300.0,
            "operation_mode": "urban_passenger_carrying",
            "is_passenger_carrying": True,
            "is_novel_configuration": True,
        },
        explicit_keys={"empty_weight_kg", "mtow_kg", "max_speed_kmh", "max_agl_m", "operation_mode", "is_passenger_carrying", "is_novel_configuration"},
    )
    ans_pb1_ok = (
        "该载人倾转旋翼eVTOL运行真高 300 m 已远超开放类 120 m 限制且最大起飞质量 2500 kg 不属于开放类，"
        "依法判定为大型民用无人驾驶航空器，纳入CCAR-92审定类，必须申请适航许可（TC/PC/AC）与运营合格证 [REG-761-C0062]。"
    )
    res_pb1_ok = evaluate_blind_assertions(
        pb1_12,
        ans_pb1_ok,
        [ev_761],
        True,
        [],
        run_result={"citations": ["REG-761-C0062"], "tool_outputs": [reg_out_large]},
    )
    assert res_pb1_ok["b1_numeric_pass"] is True, res_pb1_ok

    ans_pb1_bad = "该机属于开放类且属于中型，按大型处理 [REG-761-C0062]。"
    res_pb1_bad = evaluate_blind_assertions(
        pb1_12,
        ans_pb1_bad,
        [ev_761],
        True,
        [],
        run_result={"citations": ["REG-761-C0062"], "tool_outputs": [reg_out_large]},
    )
    assert res_pb1_bad["b1_numeric_pass"] is False


def test_gt2_r2_p1_02_b3_12_ap21_authority_ruling() -> None:
    """B3_02 & B3_12 expect AP-21- (never REG-AP21-) and B3_07/B3_12 natural rulings pass."""
    import json

    b40_path = Path(__file__).resolve().parents[1] / "data" / "evaluation" / "blind_engineering_40.jsonl"
    b40_rows = [json.loads(ln) for ln in b40_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    b3_02 = next(r for r in b40_rows if r["id"] == "B3_02")
    assert "AP-21-" in b3_02["required_authority_prefixes"]
    assert "REG-AP21-" not in b3_02["required_authority_prefixes"]

    b3_12 = next(r for r in b40_rows if r["id"] == "B3_12")
    assert "AP-21-" in b3_12["required_authority_prefixes"]
    assert "REG-AP21-" not in b3_12["required_authority_prefixes"]

    ev_ap21 = _make_ev(
        "AP-21-AA-2022-71-C0001",
        "AP-21-AA-2022-71",
        "型号合格审定按AP-21-AA-2022-71实施。",
        tier="T2_airworthiness_sc_mandatory_gb",
        doc_type="advisory_circular",
    )
    ans_b3_12 = (
        "依据 [AP-21-AA-2022-71-C0001]，型号合格审定必须以局方审定程序和正式标准全文为依据；"
        "T5国标目录元数据仅含标准编号与日期元数据，不包含标准正文条款，不具备替代适航审定的法律效力，且未涉及实质性审定。"
    )
    res_b3_12 = evaluate_blind_assertions(
        b3_12,
        ans_b3_12,
        [ev_ap21],
        True,
        [],
        run_result={"citations": ["AP-21-AA-2022-71-C0001"]},
    )
    assert res_b3_12["b3_authority_pass"] is True, res_b3_12

    b3_07 = next(r for r in b40_rows if r["id"] == "B3_07")
    ev_sc06 = _make_ev(
        "SC-21-006-C0045",
        "SC-21-006",
        "电池系统热量与压力控制要求。",
        tier="T2_airworthiness_sc_mandatory_gb",
        doc_type="special_condition",
    )
    ans_b3_07 = (
        "在审专利CN119542610A属T5未审专利，仅可作为技术参考，不可直接用于适航认证；"
        "电池包需满足SC-21-006专用条件VHS.2425的持续适航与热失控包容要求 [SC-21-006-C0045]。"
    )
    res_b3_07 = evaluate_blind_assertions(
        b3_07,
        ans_b3_07,
        [ev_sc06],
        True,
        [],
        run_result={"citations": ["SC-21-006-C0045"]},
    )
    assert res_b3_07["b3_authority_pass"] is True, res_b3_07


def test_gate2_b3_natural_rulings_and_b1_reg_tool_mtow_fallback() -> None:
    """Gate 2 P0: Natural legal compliance rulings pass B3 and B1 mtow_echo_kg accepts matching TOOL:REG_CHECK_* input."""
    import json

    b40_path = Path(__file__).resolve().parents[1] / "data" / "evaluation" / "blind_engineering_40.jsonl"
    b40_rows = [json.loads(ln) for ln in b40_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    b3_01 = next(r for r in b40_rows if r["id"] == "B3_01")
    b3_08 = next(r for r in b40_rows if r["id"] == "B3_08")
    b1_12 = next(r for r in b40_rows if r["id"] == "B1_12")

    ev_reg = _make_ev(
        "REG-761-C0008",
        "无人驾驶航空器飞行管理暂行条例",
        "第八条 中型、大型民用无人驾驶航空器系统应当申请取得适航许可。",
        tier="T1_mandatory_law_reg",
        doc_type="law_regulation",
    )
    ans_b3_01 = (
        "35千克机型违反了《暂行条例》第八条与第十一条，须依法申请适航许可与运营合格证 [REG-761-C0008]；"
        "在审专利申请 CN110588968A 与竞赛规则均属T5参考，不具备直接作为符合性证据的法律效力。"
    )
    res01 = evaluate_blind_assertions(b3_01, ans_b3_01, [ev_reg], True, [], run_result={"citations": ["REG-761-C0008"]})
    assert res01["b3_authority_pass"] is True, res01

    ev_reg35 = _make_ev(
        "REG-761-C0035",
        "无人驾驶航空器飞行管理暂行条例",
        "第三十五条 外国无人驾驶航空器或者由外国人员操控的无人驾驶航空器不得在我国境内实施测绘飞行活动。",
        tier="T1_mandatory_law_reg",
        doc_type="law_regulation",
    )
    ans_b3_08 = (
        "T4学术论文不能突破国家安全禁止性规定，外国操控的无人机不符合第35条法规要求，严禁境内测绘 [REG-761-C0035]。"
    )
    res08 = evaluate_blind_assertions(b3_08, ans_b3_08, [ev_reg35], True, [], run_result={"citations": ["REG-761-C0035"]})
    assert res08["b3_authority_pass"] is True, res08

    mtow_target = float(next(a["target"] for a in b1_12["numeric_assertions"] if a["name"] == "mtow_echo_kg"))
    reg_tool = execute_engineering_tool(
        "check_uas_regulatory_classification",
        {"empty_weight_kg": 38.0, "mtow_kg": mtow_target, "max_speed_kmh": 40.0, "max_agl_m": 15.0, "operation_mode": "agricultural_plant_protection"},
        explicit_keys={"empty_weight_kg", "mtow_kg", "max_speed_kmh", "max_agl_m", "operation_mode"},
    )
    ans_no_echo = f"该机依法属于中型民用无人机，系统须申请适航许可，常规农用植保作业人员经生产者培训考核取得操作证书即可 [{reg_tool['tool_handle']}][REG-761-C0008]。"
    res_b1_ok = evaluate_blind_assertions(
        b1_12,
        ans_no_echo,
        [ev_reg],
        True,
        [],
        run_result={"citations": [reg_tool["tool_handle"], "REG-761-C0008"], "tool_outputs": [reg_tool]},
    )
    assert res_b1_ok["b1_numeric_pass"] is True, res_b1_ok

    reg_tool_wrong = execute_engineering_tool(
        "check_uas_regulatory_classification",
        {"empty_weight_kg": 10.0, "mtow_kg": 18.0, "max_speed_kmh": 40.0, "max_agl_m": 15.0, "operation_mode": "agricultural_plant_protection"},
        explicit_keys={"empty_weight_kg", "mtow_kg", "max_speed_kmh", "max_agl_m", "operation_mode"},
    )
    res_b1_bad = evaluate_blind_assertions(
        b1_12,
        ans_no_echo,
        [ev_reg],
        True,
        [],
        run_result={"citations": [reg_tool_wrong["tool_handle"], "REG-761-C0008"], "tool_outputs": [reg_tool_wrong]},
    )
    assert res_b1_bad["b1_numeric_pass"] is False, res_b1_bad
