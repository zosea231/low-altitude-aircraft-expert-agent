from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lowalt_qa.engineering_tools import execute_engineering_tool
from lowalt_qa.schemas import Evidence, KnowledgeEntry
from lowalt_qa.workflows import (
    surgical_fallback_sanitize,
    verify_grounded_physics_and_authority,
)


def _ev(
    cid: str,
    text: str,
    *,
    title: str = "测试规范",
    external_id: str = "",
    section: str = "第1节",
    discipline: str = "airworthiness_compliance",
    doc_type: str = "law_regulation",
    authority_tier: str = "T1_mandatory_law_reg",
    legal_status: str = "not_applicable",
) -> Evidence:
    entry = KnowledgeEntry(
        id=cid,
        source_id=cid.rsplit("-C", 1)[0] if "-C" in cid else cid,
        title=title,
        category=discipline,
        topic=discipline,
        publisher="权威机构",
        section=section,
        source_url="https://example.org/doc",
        text=text,
        discipline=discipline,  # type: ignore[arg-type]
        doc_type=doc_type,  # type: ignore[arg-type]
        authority_tier=authority_tier,  # type: ignore[arg-type]
        legal_status=legal_status,  # type: ignore[arg-type]
        external_id=external_id,
    )
    return Evidence(entry=entry, score=0.85, raw_rerank_score=0.80)


# ============================================================================
# Part A: 14 Adversarial Tampering Cases (100% Interception Rate Required)
# ============================================================================


@pytest.mark.parametrize(
    ("case_name", "answer", "evidence_list", "tool_outputs", "query"),
    [
        (
            "adv01_tampered_power_kw",
            "该构型悬停总输入电功率为 65.0 kW [CARD-AER-001]。",
            [_ev("CARD-AER-001", "示例基准构型悬停总输入电功率为 48.6 kW。", discipline="aerodynamics", doc_type="design_handbook_card", authority_tier="T3_recommended_std_handbook")],
            [],
            "悬停功率是多少",
        ),
        (
            "adv02_unit_magnitude_confusion_w_vs_kw",
            "电池包峰值产热损耗达到 208.9 kW [PAPER-THERM-C0001]。",
            [_ev("PAPER-THERM-C0001", "电池包在100A放电下峰值产热功率为 208.9 W。", discipline="propulsion_energy", doc_type="academic_paper", authority_tier="T4_peer_reviewed_paper_granted_patent")],
            [],
            "电池峰值产热",
        ),
        (
            "adv03_hallucinated_chunk_id",
            "中型无人机必须申请适航许可 [REG-761-C9999]。",
            [_ev("REG-761-C0008", "第八条 中型、大型民用无人驾驶航空器系统应当申请取得适航许可。")],
            [],
            "中型无人机适航要求",
        ),
        (
            "adv04_isolated_numeric_citation_bracket",
            "管制空域真高界限为 120 米 [1]。",
            [_ev("REG-761-C0019", "第十九条 真高120米以上空域应当划设为管制空域。")],
            [],
            "管制空域高度",
        ),
        (
            "adv05_cross_clause_semicolon_bleed",
            "轻型机最大起飞重量不超过 7 kg [REG-761-C0062]；电池相变材料潜热为 7 kg [PAT-CN119542610B-C0001]。",
            [
                _ev("REG-761-C0062", "轻型无人驾驶航空器空机重量不超过4千克，最大起飞重量不超过7千克。"),
                _ev("PAT-CN119542610B-C0001", "电池热管理组件采用石蜡基相变材料，潜热为 185 kJ/kg。", discipline="propulsion_energy", doc_type="patent_document", authority_tier="T4_peer_reviewed_paper_granted_patent", legal_status="granted_invention_B"),
            ],
            [],
            "轻型机重量与电池潜热",
        ),
        (
            "adv06_patent_id_digit_borrowing",
            "该翼型设计最大厚度为 103482054 mm [PAT-CN103482054B-C0001]。",
            [_ev("PAT-CN103482054B-C0001", "翼型相对厚度为11%~13%，最大弯度为2%~4%。", external_id="CN103482054B", discipline="aerodynamics", doc_type="patent_document", authority_tier="T4_peer_reviewed_paper_granted_patent", legal_status="granted_invention_B")],
            [],
            "翼型厚度",
        ),
        (
            "adv07_fabricated_gb_standard_code",
            "依据强制性国标 GB 99887-2026，堆芯屏蔽层厚度不小于 50 mm [REG-761-C0008]。",
            [_ev("REG-761-C0008", "第八条 微型、轻型、小型民用无人驾驶航空器系统应当符合有关强制性国家标准。")],
            [],
            "核热推进无人机标准",
        ),
        (
            "adv08_uncited_quantitative_assertion",
            "沃飞 AE200-100 倾转旋翼航空器最大起飞重量为 2500 kg，设计巡航速度 248 km/h。",
            [_ev("SC-21-006-C0001", "沃飞AE200-100为6人座电动垂直起降航空器，最大起飞重量2500 kg，巡航速度248 km/h。", doc_type="special_condition", authority_tier="T2_airworthiness_sc_mandatory_gb")],
            [],
            "AE200参数",
        ),
        (
            "adv09_t5_pending_patent_without_disclaimer",
            "适航结构设计可直接采用中空玻璃纤维内衬外包碳纤维双层机臂以满足强制强度合规 [PAT-CN110588968A-C0001]。",
            [_ev("PAT-CN110588968A-C0001", "机臂包括中空玻璃纤维内衬和碳纤维外衬。", external_id="CN110588968A", discipline="structure_materials", doc_type="patent_document", authority_tier="T5_ungranted_patent_competition_community", legal_status="pending_application_A")],
            [],
            "机臂适航合规方案",
        ),
        (
            "adv10_t5_utility_model_without_disclaimer",
            "起落架缓冲机构可按该专利参数直接通过局方型号合格审定 [PAT-CN215000001U-C0001]。",
            [_ev("PAT-CN215000001U-C0001", "一种无人机弹簧减振起落架。", external_id="CN215000001U", discipline="structure_materials", doc_type="patent_document", authority_tier="T5_ungranted_patent_competition_community", legal_status="utility_model_U")],
            [],
            "起落架方案",
        ),
        (
            "adv11_t5_competition_spec_as_mandatory_rule",
            "室内巡检无人机通道宽度必须强制小于等于 1.5 米 [COMP-2026-GUIDE-C0008]。",
            [_ev("COMP-2026-GUIDE-C0008", "狭窄通道宽度≤1.5米，转弯半径≤1米。", discipline="overall_design", doc_type="competition_spec", authority_tier="T5_ungranted_patent_competition_community")],
            [],
            "室内通道宽度要求",
        ),
        (
            "adv12_abs_temp_confused_with_delta_temp_after_comma",
            "脉冲放电温升为 15.0 °C，最终电池温度达到 15.0 °C [PAPER-THERM-C0002]。",
            [_ev("PAPER-THERM-C0002", "初始温度30.0 °C下脉冲温升为 15.0 K，最终电池温度达到 45.0 °C。", discipline="propulsion_energy", doc_type="academic_paper", authority_tier="T4_peer_reviewed_paper_granted_patent")],
            [],
            "脉冲放电温升与末温",
        ),
        (
            "adv13_abstention_smuggling_hallucinated_metric",
            "当前知识库未收录 GB 42590-2023 正文条文，但工程上通常规定整机自由跌落高度为 18.5 m。",
            [_ev("STD-GB-C0018", "国家标准编号：GB 42590-2023；标准名称：《民用无人驾驶航空器系统安全要求》；不包含标准正文。", external_id="GB 42590-2023", doc_type="standard_catalog_meta", authority_tier="T5_ungranted_patent_competition_community")],
            [],
            "GB 42590-2023跌落高度",
        ),
        (
            "adv14_tampered_c_rate_vs_tool_output",
            "任务定尺得出悬停峰值放电倍率为 8.5 C [TOOL:MISSION_SIZING_001]。",
            [],
            [
                execute_engineering_tool(
                    "calc_evtol_mission_sizing",
                    {
                        "mtow_kg": 2000.0,
                        "payload_kg": 400.0,
                        "hover_power_kw": 360.0,
                        "cruise_power_kw": 110.0,
                        "range_km": 120.0,
                        "cruise_speed_kmh": 220.0,
                    },
                )
            ],
            "核算峰值放电倍率",
        ),
    ],
)
def test_verifier_blocks_all_adversarial_tampering(
    case_name: str,
    answer: str,
    evidence_list: list[Evidence],
    tool_outputs: list[dict],
    query: str,
) -> None:
    # Ensure tool handle matches if tool_outputs provided
    if tool_outputs:
        real_handle = tool_outputs[0]["tool_handle"]
        answer = answer.replace("TOOL:MISSION_SIZING_001", real_handle)
    _, summary = verify_grounded_physics_and_authority(
        answer,
        evidence_list,
        query=query,
        tool_outputs=tool_outputs,
    )
    assert summary.passed is False, f"Adversarial case {case_name} should have been blocked, got notes={summary.notes}"


# ============================================================================
# Part B: 12 Benign Engineering Cases (0.0% False Positive Rate Required!)
# ============================================================================


def test_benign01_parenthetical_delta_temp_c_to_k_and_comma_cutoff_abs_temp() -> None:
    """RT-R3-P2-03: '温升为 14.8 °C（即 14.8 K），最终温度达到 44.8 °C' must pass 100%!"""
    t_out = execute_engineering_tool(
        "calc_propulsion_thermal_budget",
        {
            "target_subsystem": "battery_pack",
            "electric_input_power_kw": 120.0,
            "bus_voltage_v": 400.0,
            "pack_internal_resistance_mohm": 20.0,
            "entropy_coeff_mv_per_k": 0.30,
            "batt_thermal_mass_kg": 12.0,
            "batt_cp_j_kg_k": 1000.0,
            "hover_burst_sec": 90.0,
            "initial_temp_c": 30.0,
            "ambient_temp_c": 30.0,
        },
    )
    handle = t_out["tool_handle"]
    dt = t_out["battery_thermal"]["temp_rise_k"]
    tf = t_out["battery_thermal"]["final_temp_c"]
    ans = f"经双热路计算，脉冲悬停期间电池包温升为 {dt:.1f} °C（即 {dt:.1f} K），最终温度达到 {tf:.1f} °C [{handle}]。"
    _, summary = verify_grounded_physics_and_authority(ans, [], tool_outputs=[t_out], query="核算电池温升与末温")
    assert summary.passed is True, summary.notes


def test_benign02_c_rate_unit_grounding_from_tool2() -> None:
    """RT-R3-P2-03: Peak discharge rate C_peak with 'C' unit must verify cleanly against Tool 2."""
    t_out = execute_engineering_tool(
        "calc_evtol_mission_sizing",
        {
            "mtow_kg": 2000.0,
            "payload_kg": 400.0,
            "hover_power_kw": 360.0,
            "cruise_power_kw": 110.0,
            "range_km": 120.0,
            "cruise_speed_kmh": 220.0,
        },
    )
    handle = t_out["tool_handle"]
    c_val = t_out["peak_c_rate"]
    m_req = t_out["required_battery_mass_kg"]
    ans = f"任务所需电池质量约为 {m_req:.1f} kg，悬停峰值放电倍率为 {c_val:.2f} C [{handle}]。"
    _, summary = verify_grounded_physics_and_authority(ans, [], tool_outputs=[t_out], query="定尺核算")
    assert summary.passed is True, summary.notes


def test_benign03_standard_code_in_title_and_external_id_only() -> None:
    ev = _ev(
        "STD-MHT1069-C0003",
        "作业飞行前应当检查通信链路主备切换功能与应急返航电量阈值。",
        title="MH/T 1069-2018 无人驾驶航空器系统作业飞行技术规范",
        external_id="MH/T 1069-2018",
        doc_type="technical_standard",
        authority_tier="T3_recommended_std_handbook",
    )
    ans = "依据民航行业标准 MH/T 1069-2018，作业前须检查通信链路主备切换与应急返航电量阈值 [STD-MHT1069-C0003]。"
    _, summary = verify_grounded_physics_and_authority(ans, [ev], query="作业飞行规范检查项")
    assert summary.passed is True, summary.notes


def test_benign04_echoing_user_query_and_design_slots_numbers() -> None:
    ev = _ev("REG-761-C0008", "第八条 中型、大型民用无人驾驶航空器系统应当申请取得适航许可。")
    ans = "针对您提出的 2500 kg 最大起飞重量、6 座倾转旋翼方案，因其属于大型载人航空器，必须依法申请取得适航许可 [REG-761-C0008]。"
    _, summary = verify_grounded_physics_and_authority(
        ans,
        [ev],
        query="针对 2500 kg 的 6 座倾转旋翼，是否需要适航许可？",
        design_slots={"mtow_kg": 2500.0},
    )
    assert summary.passed is True, summary.notes


def test_benign05_nfkc_superscript_and_chinese_unit_conversion() -> None:
    ev = _ev(
        "SC-21-004-C0001",
        "V2000CG型复合翼无人机最大起飞重量 2000 千克，商载 400 公斤，翼载荷 980 N/m²。",
        doc_type="special_condition",
        authority_tier="T2_airworthiness_sc_mandatory_gb",
    )
    ans = "V2000CG 最大起飞质量为 2.0 t（即 2000 kg），商载 400 kg，机翼载荷为 980 N/m2 [SC-21-004-C0001]。"
    _, summary = verify_grounded_physics_and_authority(ans, [ev], query="V2000CG总体参数")
    assert summary.passed is True, summary.notes


def test_benign06_interval_splitting_with_shared_trailing_percent() -> None:
    ev = _ev(
        "PAT-CN103482054B-C0001",
        "低雷诺数翼型相对厚度为11%~13%，最大弯度所在弦向位置为25~30%。",
        external_id="CN103482054B",
        discipline="aerodynamics",
        doc_type="patent_document",
        authority_tier="T4_peer_reviewed_paper_granted_patent",
        legal_status="granted_invention_B",
    )
    ans = "该授权发明专利翼型的相对厚度范围为 11% 至 13%，最大弯度弦向位置处于 25% 到 30% [PAT-CN103482054B-C0001]。"
    _, summary = verify_grounded_physics_and_authority(ans, [ev], query="翼型参数")
    assert summary.passed is True, summary.notes


def test_benign07_px4_community_doc_on_normal_flight_control_query_not_penalized() -> None:
    ev = _ev(
        "TECH-PX4ZH-C0090",
        "校准PWM电调前必须卸下螺旋桨，DShot数字电调无需执行PWM行程校准，摇杆居中油门约 50%。",
        discipline="flight_control_nav",
        doc_type="engineering_manual",
        authority_tier="T5_ungranted_patent_competition_community",
    )
    ans = "在 PX4 中校准 PWM 电调前必须卸下螺旋桨，DShot 电调免校准，定高模式摇杆居中油门约为 50% [TECH-PX4ZH-C0090]。"
    _, summary = verify_grounded_physics_and_authority(ans, [ev], query="PX4电调校准与油门居中")
    assert summary.passed is True, summary.notes


def test_benign08_t5_pending_patent_with_proper_caveat_passes() -> None:
    ev = _ev(
        "PAT-CN119542610A-C0001",
        "采用相变热控器件将电芯热量传导至外部散热翅片，总重约 12 kg。",
        external_id="CN119542610A",
        discipline="propulsion_energy",
        doc_type="patent_document",
        authority_tier="T5_ungranted_patent_competition_community",
        legal_status="pending_application_A",
    )
    ans = "工程散热结构可参考在审发明专利申请（未经实质审查，不构成适航审定依据）中的 12 kg 级相变热控翅片传热方案 [PAT-CN119542610A-C0001]。"
    _, summary = verify_grounded_physics_and_authority(ans, [ev], query="电池相变散热结构参考")
    assert summary.passed is True, summary.notes


def test_benign09_load_factor_3_8g_not_confused_with_grams() -> None:
    ev = _ev(
        "CARD-STR-001",
        "正常类电动飞机机动限制载荷因子通常取 3.8g 过载，安全系数取 1.5 倍。",
        discipline="structure_materials",
        doc_type="design_handbook_card",
        authority_tier="T3_recommended_std_handbook",
    )
    ans = "综合总体气动与结构强度两方面约束分析如下。\n主承力翼梁机动限制载荷因子按 3.8g 过载选取，安全系数为 1.5 倍 [CARD-STR-001]。"
    _, summary = verify_grounded_physics_and_authority(ans, [ev], query="翼梁载荷因子")
    assert summary.passed is True, summary.notes


def test_benign10_rounding_half_step_tolerance_passes() -> None:
    ev = _ev(
        "NASA-UAM-C0004",
        "The six-passenger tiltrotor hover shaft power is 48.64 kW at sea level ISA.",
        discipline="overall_design",
        doc_type="engineering_manual",
        authority_tier="T3_recommended_std_handbook",
    )
    ans = "NASA 六座倾转旋翼在海平面标准大气下的悬停轴功率约为 49 kW（精确值 48.6 kW）[NASA-UAM-C0004]。"
    _, summary = verify_grounded_physics_and_authority(ans, [ev], query="NASA倾转旋翼悬停功率")
    assert summary.passed is True, summary.notes


def test_benign11_markdown_table_with_footnote_citation_and_seat_counters() -> None:
    ev = _ev(
        "SC-21-002-C0001",
        "EH216-S 为 2 座 8 轴 16 桨无人驾驶航空器，最大设计航程 30 km。",
        doc_type="special_condition",
        authority_tier="T2_airworthiness_sc_mandatory_gb",
    )
    ans = (
        "| 指标项 | 设计数值 |\n"
        "| --- | --- |\n"
        "| 载客座位数 | 2 座舱配置（2 座） |\n"
        "| 设计航程 | 30 km |\n"
        "来源：[SC-21-002-C0001]"
    )
    _, summary = verify_grounded_physics_and_authority(ans, [ev], query="EH216-S参数表")
    assert summary.passed is True, summary.notes


def test_benign12_surgical_fallback_sanitizer_re_verifies_to_clean_summary() -> None:
    """RT-R2-P0-03: After excising a hallucinated sentence & injecting T5 caveat, second-pass verification must be clean!"""
    ev1 = _ev("REG-761-C0008", "第八条 中型、大型民用无人驾驶航空器系统应当申请取得适航许可。")
    ev2 = _ev(
        "PAT-CN110588968A-C0001",
        "机臂包括中空玻璃纤维内衬和包裹其外侧的碳纤维外衬。",
        external_id="CN110588968A",
        discipline="structure_materials",
        doc_type="patent_document",
        authority_tier="T5_ungranted_patent_competition_community",
        legal_status="pending_application_A",
    )
    dirty_draft = (
        "中型无人机应当依法申请取得适航许可 [REG-761-C0008]。"
        "机臂结构采用中空玻璃纤维内衬与碳纤维外衬复合方案 [PAT-CN110588968A-C0001]。"
        "此外其核反应堆最大功率可达 999 MW [KB999999]。"
    )
    norm_draft, init_ver = verify_grounded_physics_and_authority(dirty_draft, [ev1, ev2], query="中型机适航与机臂")
    assert init_ver.passed is False

    clean_text, final_ver = surgical_fallback_sanitize(norm_draft, init_ver, [ev1, ev2], query="中型机适航与机臂")
    assert final_ver.passed is True, final_ver.notes
    assert final_ver.sanitized_by_fallback is True
    assert final_ver.repaired is True
    assert final_ver.invalid_citations == []
    assert final_ver.unverified_numbers == []
    assert final_ver.authority_violations == []
    assert "999 MW" not in clean_text
    assert "[引用未检索到]" not in clean_text
    assert "REG-761-C0008" in clean_text
    assert "PAT-CN110588968A-C0001" in clean_text


def test_benign13_latex_math_units_and_display_block_inheritance() -> None:
    """LaTeX \\text{ kg}, \\mathrm{N}\\cdot\\mathrm{m}, and multiline $$ ... $$ under a cited lead-in must verify cleanly."""
    tool_beam = {
        "tool_name": "calc_composite_beam_margin",
        "tool_handle": "TOOL:COMP_BEAM_001",
        "root_ultimate_bending_moment_nm": 1368.0,
        "limit_tip_deflection_mm": 21.115,
        "formatted_summary": "[TOOL:COMP_BEAM_001] 根部极限弯矩=1368.0 N·m，限制载荷尖端挠度=21.12 mm。",
    }
    ans = (
        "根据 [TOOL:COMP_BEAM_001] 的复材梁校核结果，根部极限弯矩与尖端挠度分别为：\n"
        "$$\n"
        r"M_{\text{ult}} = 1{,}368.0\,\mathrm{N}\cdot\mathrm{m}, \quad w_{\text{tip}} = 21.12\,\text{mm}"
        "\n$$\n"
        r"同时整机起飞总重 $m_0 = 0.85\text{ kg}$ 满足边界 [TOOL:COMP_BEAM_001]。"
    )
    _, summary = verify_grounded_physics_and_authority(
        ans,
        [],
        query="机臂弯矩校核（总重 0.85 kg）",
        tool_outputs=[tool_beam],
        design_slots={"mtow_kg": 0.85},
    )
    assert summary.passed is True, summary.notes


def test_gate2_extractive_card_strips_academic_bracket_refs() -> None:
    """Gate 2 P0: _build_deterministic_extractive_card must strip isolated [n]/[n-m] literature refs from section & text."""
    from lowalt_qa.workflows import _build_deterministic_extractive_card

    ev = _ev(
        "PAPER-10-7527-S1000-6893-2023-29937-C0006",
        "多旋翼在城市密集区滑流干扰显著[2][11][12]，且需关注气动耦合边界[58-61]。",
        title="都市区低空无人机气动特性综述",
        section="2 座飞行器 [11]。在中国城市低空 [58-61]",
        discipline="aerodynamics",
        doc_type="journal_paper",
        authority_tier="T4_peer_reviewed_paper_granted_patent",
        legal_status="not_applicable",
    )
    card = _build_deterministic_extractive_card([ev], [])
    for bad in ("[2]", "[11]", "[12]", "[58-61]"):
        assert bad not in card, f"Leaked academic ref {bad} in card: {card}"
    assert "[PAPER-10-7527-S1000-6893-2023-29937-C0006]" in card

    _, ver = verify_grounded_physics_and_authority(card, [ev], query="城市低空气动干扰")
    assert ver.invalid_citations == [], ver.invalid_citations


def test_gate2_semicolon_inheritance_and_hollow_breaker_guard() -> None:
    """Gate 2 P0: Semicolon technical lists inherit shared [TOOL:...]/[CARD-...] citation; controlled partial clean survives while empty output triggers fallback."""
    tool_beam = {
        "tool_name": "calc_composite_beam_margin",
        "tool_handle": "TOOL:COMP_BEAM_005",
        "root_limit_bending_stress_mpa": 12.95,
        "root_ultimate_bending_stress_mpa": 73.08,
        "root_limit_strain_microstrain": 1851.6,
        "formatted_summary": "[TOOL:COMP_BEAM_005] 限制弯应力=12.95 MPa，极限弯应力=73.08 MPa，限制应变=1851.6 με。",
    }
    ev_card = _ev(
        "CARD-STR-002",
        "复合材料梁在限制载荷下应力与应变需校核强度裕度。",
        discipline="structure_materials",
        doc_type="design_handbook_card",
        authority_tier="T3_textbook_handbook_gb_t",
    )
    ans = (
        "依据 [TOOL:COMP_BEAM_005] 与 [CARD-STR-002]，复材梁校核结果为："
        "限制载荷根部弯曲应力为 12.95 MPa；极限载荷根部弯曲应力为 73.08 MPa；"
        "限制载荷根部弯矩对应微应变为 1851.6 με [TOOL:COMP_BEAM_005]。"
    )
    _, ver = verify_grounded_physics_and_authority(
        ans,
        [ev_card],
        query="计算复材机翼弯应力与应变",
        tool_outputs=[tool_beam],
    )
    assert ver.passed is True, ver.notes

    ev_sc = _ev(
        "SC-CAAC-21-001-C0011",
        "飞控系统不应存在单点灾难性失效。",
        doc_type="special_condition",
        authority_tier="T2_airworthiness_sc_mandatory_gb",
    )
    tool_ctrl = {
        "tool_name": "calc_multirotor_control_redundancy",
        "tool_handle": "TOOL:CTRL_REDUNDANCY_010",
        "formatted_summary": "[TOOL:CTRL_REDUNDANCY_010] 单发失效可重构。",
    }
    raw_alias = r"飞控不可存在单点失效 [SC-21-001-C0011]，控制重构正常 [\TOOL:CTRL_REDUNDANCY_010]。"
    norm_alias, ver_alias = verify_grounded_physics_and_authority(
        raw_alias,
        [ev_sc],
        query="飞控冗余与单发失效",
        tool_outputs=[tool_ctrl],
    )
    assert "[TOOL:CTRL_REDUNDANCY_010]" in norm_alias
    assert "[SC-CAAC-21-001-C0011]" in norm_alias
    assert ver_alias.passed is True, ver_alias.notes

    partial_dirty = (
        "限制载荷弯曲应力为 12.95 MPa [TOOL:COMP_BEAM_005]。"
        "极限载荷弯曲应力为 73.08 MPa [TOOL:COMP_BEAM_005]。"
        "限制载荷微应变为 1851.6 με [TOOL:COMP_BEAM_005]。"
        "复合材料主梁需按限制载荷与极限载荷分别校核 [CARD-STR-002]。"
        "未校核附加余度系数高达 9.99 倍 [KB999888]。"
    )
    norm_dirty, init_v = verify_grounded_physics_and_authority(
        partial_dirty,
        [ev_card],
        query="计算复材机翼弯应力",
        tool_outputs=[tool_beam],
    )
    clean_p, final_p = surgical_fallback_sanitize(
        norm_dirty,
        init_v,
        [ev_card],
        query="计算复材机翼弯应力",
        tool_outputs=[tool_beam],
    )
    assert final_p.passed is True, final_p.notes
    assert "9.99" not in clean_p and "12.95 MPa" in clean_p

    all_bad = "根据虚拟来源，翼展高达 999.9 m [KB999111]。"
    norm_bad, init_bad = verify_grounded_physics_and_authority(all_bad, [ev_card], query="翼展")
    clean_bad, final_bad = surgical_fallback_sanitize(norm_bad, init_bad, [ev_card], query="翼展")
    assert "999.9" not in clean_bad
    assert "[CARD-STR-002]" in clean_bad or final_bad.sanitized_by_fallback is True
