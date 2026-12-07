from __future__ import annotations

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lowalt_qa.config import Settings
from lowalt_qa.engineering_tools import execute_engineering_tool
from lowalt_qa.llm import Completion
from lowalt_qa.schemas import Evidence, KnowledgeEntry
from lowalt_qa.workflows import (
    RAGService,
    build_deterministic_tool_calls,
    extract_design_slots_with_provenance,
    merge_tool_arguments,
    verify_grounded_physics_and_authority,
)


def _dummy_ev(eid: str = "CARD-AER-001", text: str = "悬停诱导功率与盘载荷公式。") -> Evidence:
    return Evidence(
        entry=KnowledgeEntry(
            id=eid,
            source_id="CARD-AER",
            title="工程公式卡",
            category="aerodynamics_propulsion",
            discipline="aerodynamics",
            doc_type="design_handbook_card",
            authority_tier="T3_recommended_std_handbook",
            legal_status="reference_standard",
            topic="aero",
            publisher="Lab",
            external_id="",
            published_at="2024-01-01",
            implemented_at="2024-01-01",
            version="1.0",
            section="Formula",
            page=1,
            language="zh",
            source_url="http://example.invalid",
            text=text,
        ),
        score=0.88,
        raw_rerank_score=0.85,
    )


def test_r1_zero_parameter_drop_and_merge_priority() -> None:
    q = "一款海拔 2000 m 作业的八旋翼无人机，最大起飞质量 600 kg，单桨半径 1.2 m，悬停转速 1800 RPM，悬停品质因数 FM=0.60、电机效率 92%、电调效率 97%。请计算悬停总输入电功率。"
    slots, exp_keys = extract_design_slots_with_provenance(q)
    assert slots["mtow_kg"] == 600.0
    assert slots["num_rotors"] == 8
    assert slots["rotor_radius_m"] == pytest.approx(1.2)
    assert slots["figure_of_merit"] == pytest.approx(0.60)
    assert slots["motor_eta"] == pytest.approx(0.92)
    assert slots["esc_eta"] == pytest.approx(0.97)
    assert {"figure_of_merit", "motor_eta", "esc_eta", "rotor_radius_m"}.issubset(exp_keys)

    calls = build_deterministic_tool_calls(q, slots)
    assert calls and calls[0].tool_name == "calc_isa_and_rotor_aerodynamics"

    # Simulate LLM planner hallucinating FM=0.72 (explicit regex must win!) while adding valid avionics_power_kw=1.2
    merged = merge_tool_arguments(
        "calc_isa_and_rotor_aerodynamics",
        calls[0].arguments,
        {"figure_of_merit": 0.72, "avionics_power_kw": 1.2, "motor_eta": "85%", "invalid_neg": -5},
        exp_keys,
    )
    assert merged["figure_of_merit"] == pytest.approx(0.60)
    assert merged["motor_eta"] == pytest.approx(0.92)
    assert merged["esc_eta"] == pytest.approx(0.97)
    assert merged["avionics_power_kw"] == pytest.approx(1.2)

    out = execute_engineering_tool("calc_isa_and_rotor_aerodynamics", calls[0].arguments, explicit_keys=exp_keys)
    out_def = execute_engineering_tool(
        "calc_isa_and_rotor_aerodynamics",
        {"mtow_kg": 600.0, "altitude_m": 2000.0, "num_rotors": 8, "rotor_radius_m": 1.2, "rpm_hover": 1800.0},
    )
    # Applying FM=0.60, motor=0.92, esc=0.97 vs defaults (0.72, 0.88, 0.95) must reflect exact physics ratio (98.76 vs 87.85 kW)
    expected_ratio = (0.72 * 0.88 * 0.95) / (0.60 * 0.92 * 0.97)
    assert out["hover_electric_power_kw"] == pytest.approx(out_def["hover_electric_power_kw"] * expected_ratio, rel=0.002)
    assert out["hover_electric_power_kw"] == pytest.approx(98.76, rel=0.005)
    assert "figure_of_merit" in out["applied_user_inputs"]
    assert "delta_isa_c" in out["defaulted_inputs"]
    assert "[输入参数溯源] 用户实参:" in out["formatted_summary"]


def test_all_six_tools_non_default_slot_extraction() -> None:
    # Tool 1 extra + Tool 2
    q12 = (
        "X8 共轴八桨，最大起飞质量 350 kg，有效载荷 70 kg，单桨半径 1.0 m，海拔 1500 m，ISA+15°C，共轴干扰因子 1.28，"
        "75%半径处弦长 120 mm，航电功率 1.5 kW，升阻比 11，巡航推进效率 83%，结构空重比 48%，"
        "设计航程 110 km，巡航速度 160 km/h，逆风 15 km/h，起飞悬停 90 s，着陆悬停 90 s，过渡时长 45 s，"
        "过渡功率系数 0.92，备份巡航 25 min，电芯比能量 310 Wh/kg，成组效率 80%，DoD 90%，SOH 92%。"
    )
    s12, _ = extract_design_slots_with_provenance(q12)
    c12 = {c.tool_name: c.arguments for c in build_deterministic_tool_calls(q12 + " 计算悬停与电池质量闭合", s12)}
    assert c12["calc_isa_and_rotor_aerodynamics"]["delta_isa_c"] == pytest.approx(15.0)
    assert c12["calc_isa_and_rotor_aerodynamics"]["coaxial_interference_factor"] == pytest.approx(1.28)
    assert c12["calc_isa_and_rotor_aerodynamics"]["chord_75_m"] == pytest.approx(0.12)
    assert c12["calc_evtol_mission_sizing"]["non_battery_empty_fraction"] == pytest.approx(0.48)
    assert c12["calc_evtol_mission_sizing"]["pack_integration_factor"] == pytest.approx(0.80)
    assert c12["calc_evtol_mission_sizing"]["max_dod"] == pytest.approx(0.90)
    assert c12["calc_evtol_mission_sizing"]["eol_soh"] == pytest.approx(0.92)

    # Tool 3 box_spar + custom moduli
    q3 = (
        "校核盒形复材机翼主梁：半翼展 2.0 m，1g基准单侧升力 850 N，限制载荷因子 4.2，安全系数 1.6，"
        "盒梁宽度 55 mm，盒梁高度 85 mm，缘条厚度 3.5 mm，腹板厚度 2.0 mm，等效模量 128 GPa，"
        "极限强度 980 MPa，极限剪切强度 105 MPa，BVID折减系数 1.35，复材密度 1620 kg/m³。"
    )
    s3, _ = extract_design_slots_with_provenance(q3)
    c3 = build_deterministic_tool_calls(q3, s3)
    assert len(c3) == 1 and c3[0].tool_name == "calc_composite_beam_margin"
    assert c3[0].arguments["section_type"] == "box_spar"
    assert c3[0].arguments["box_width_m"] == pytest.approx(0.055)
    assert c3[0].arguments["knockdown_factor"] == pytest.approx(1.35)

    # Tool 4 PCM + >200°C adiabatic invalid flag
    q4 = (
        "母线总输入电功率 180 kW，稳态持续功率 90 kW，母线电压 500 V，电池内阻 30 mΩ，熵热系数 0.45 mV/K，"
        "电池热质量 8 kg，电池比热 950 J/(kg·K)，相变材料质量 2.0 kg，PCM熔点 45 °C，PCM潜热 200 kJ/kg，"
        "电驱热质量 2.0 kg，电驱比热 450 J/(kg·K)，峰值悬停时长 120 s，初始温度 30 °C，环境温度 30 °C，"
        "对流换热系数 85 W/(m²·K)，翅片效率 90%。请计算电池与电驱温升。"
    )
    s4, ek4 = extract_design_slots_with_provenance(q4)
    c4 = build_deterministic_tool_calls(q4, s4)
    assert c4 and c4[0].tool_name == "calc_propulsion_thermal_budget"
    out4 = execute_engineering_tool("calc_propulsion_thermal_budget", c4[0].arguments, explicit_keys=ek4)
    assert out4["battery_thermal"]["final_temp_c"] >= 45.0

    extreme_th = execute_engineering_tool(
        "calc_propulsion_thermal_budget",
        {
            "electric_input_power_kw": 250.0, "bus_voltage_v": 400.0,
            "motor_eta": 0.80, "esc_eta": 0.90, "drive_thermal_mass_kg": 1.2, "hover_burst_sec": 90.0,
        },
    )
    assert extreme_th["drive_thermal"]["adiabatic_approximation_invalid"] is True
    assert "绝热温升超200°C" in extreme_th["formatted_summary"]

    # Tool 5 + Tool 6
    q56 = (
        "非交替六旋翼（PPNNPN）无人机空机质量 12 kg，最大起飞质量 32 kg，单桨最大推力 80 N，"
        "机臂半径 0.72 m，旋翼外倾角 15 °，反扭矩系数 0.025，失效桨编号 2，最大平飞速度 115 km/h，真高 140 m。"
        "请核算单发失效控制冗余并按761号令分类。"
    )
    s56, _ = extract_design_slots_with_provenance(q56)
    c56 = {c.tool_name: c.arguments for c in build_deterministic_tool_calls(q56, s56)}
    assert c56["calc_multirotor_control_redundancy"]["arm_radius_m"] == pytest.approx(0.72)
    assert c56["calc_multirotor_control_redundancy"]["cant_angle_deg"] == pytest.approx(15.0)
    assert c56["calc_multirotor_control_redundancy"]["failed_rotor_index"] == 2
    assert c56["check_uas_regulatory_classification"]["max_speed_kmh"] == pytest.approx(115.0)


def test_anti_false_claim_and_anti_empty_shell_sanitization() -> None:
    # Defaulted FM=0.72 tool output, but LLM lies in prose claiming FM=0.60 -> MUST trigger parameter_adoption_violations!
    out_def = execute_engineering_tool(
        "calc_isa_and_rotor_aerodynamics",
        {"mtow_kg": 120.0, "altitude_m": 0.0, "num_rotors": 4, "rotor_radius_m": 0.85, "rpm_hover": 1800.0},
        explicit_keys={"mtow_kg", "altitude_m", "num_rotors", "rotor_radius_m", "rpm_hover"},
    )
    th = out_def["tool_handle"]
    pwr = out_def["hover_electric_power_kw"]
    _, ver_lie = verify_grounded_physics_and_authority(
        f"采用用户设定的悬停品质因数 FM=0.60，核算悬停电功率为 {pwr:.2f} kW [{th}]。",
        [],
        query="计算 120 kg 四旋翼悬停电功率",
        tool_outputs=[out_def],
    )
    assert not ver_lie.passed
    assert ver_lie.parameter_adoption_violations

    # Anti-empty-shell degradation in LangGraph when both generate & repair fail verification
    ev1 = _dummy_ev("CARD-AER-001", "基于动量理论与叶素理论可得四旋翼悬停电功率核算公式及共轴双桨干扰因子。")
    ev2 = _dummy_ev("CARD-AER-002", "海平面标准大气密度为 1.225 kg/m³，高海拔空气密度随温度压力递减。")

    class _MockRetriever:
        def search(self, *_a, **_kw):
            return [ev1, ev2]

        def matches_exact_code(self, *_a, **_kw):
            return False

        def is_low_df_heading_match(self, *_a, **_kw):
            return False

    class _MockEndpoint:
        provider = "local"
        model = "mock-qwen"

    class _HollowLLM:
        def active_endpoint(self, *_a, **_kw):
            return _MockEndpoint()

        def complete_json(self, *_a, **_kw):
            return {
                "complexity": "multi_hop",
                "thinking_mode": "off",
                "subqueries": [{"aspect": "s1", "query": "对比", "disciplines": ["aerodynamics"]}],
                "tool_calls": [],
            }, Completion(text="{}", provider="local", model="mock-qwen")

        def complete(self, *_a, **_kw):
            # Repeatedly produce hallucinated 999.9 kW numbers so verify -> repair -> surgical_sanitizer trips circuit breaker
            return Completion(text="悬停需用功率 999.9 kW，温升 888.8 °C [CARD-AER-001]。", provider="local", model="mock-qwen")

    svc = RAGService(retriever=_MockRetriever(), llm=_HollowLLM(), settings=Settings.from_env())  # type: ignore[arg-type]
    res = svc.answer("对比动量理论与叶素理论的高海拔修正差异及工程计算前提？", mode="multi_agent")
    assert res["status"] == "degraded_extractive_summary"
    assert res["verification"]["passed"] is False
    assert "受控证据摘要卡片" in res["answer"]


def test_v21_pb1_04_b1_08_slots_and_latex_space_surface() -> None:
    from lowalt_qa.workflows import _normalize_unit_surface, extract_physical_quantities

    # 1. LaTeX backslash-space normalization & quantity extraction
    norm_s = _normalize_unit_surface(r"I_{bus} = 320.00\ \text{A}, T=42.00\ ^\circ\text{C}")
    assert "320.00 A" in norm_s and "42.00 °C" in norm_s
    qs = extract_physical_quantities(norm_s)
    assert any(q["dim"] == "current_a" and q["si"] == pytest.approx(320.0, rel=1e-4) for q in qs)
    assert any(q["dim"] == "abs_temp_k" and abs(q["si"] - (273.15 + 42.0)) <= 0.1 for q in qs)

    # 2. PB1_04 natural phrasing
    q_pb1_04 = (
        "某复合翼运输机任务电池校核：最大起飞质量 420 kg，有效载荷 80 kg，悬停电功率 85 kW，巡航电功率 24 kW，"
        "附加系统功率 2.0 kW，垂直起飞悬停时长 90 s，垂直着陆悬停时长 90 s，过渡总时长 45 s，过渡功率系数 0.95，"
        "设计航程 80 km，巡航速度 140 km/h，备份巡航 15 min。"
    )
    s_pb4, ek_pb4 = extract_design_slots_with_provenance(q_pb1_04)
    assert s_pb4["transition_power_factor"] == pytest.approx(0.95)
    assert s_pb4["reserve_min"] == pytest.approx(15.0)
    assert {"transition_power_factor", "reserve_min"}.issubset(ek_pb4)

    # 3. B1_08 natural reverse PCM & pulse phrasing -> exact 45.00 °C
    q_b1_08 = (
        "某eVTOL电池包耦合 1.5 kg 石蜡基相变材料（熔点 45 °C，潜热185 kJ/kg），母线输入电功率 140 kW，"
        "母线电压 400 V，初始温度 35 °C，环境温度 30 °C（电池质量12 kg，内阻18 mΩ，脉冲90 s）。请定量核算。"
    )
    s_b8, ek_b8 = extract_design_slots_with_provenance(q_b1_08)
    assert s_b8["pcm_mass_kg"] == pytest.approx(1.5)
    assert s_b8["pcm_melting_temp_c"] == pytest.approx(45.0)
    assert s_b8["pcm_latent_heat_kj_kg"] == pytest.approx(185.0)
    assert s_b8["batt_thermal_mass_kg"] == pytest.approx(12.0)
    assert s_b8["pack_internal_resistance_mohm"] == pytest.approx(18.0)
    assert s_b8["hover_burst_sec"] == pytest.approx(90.0)
    assert {"pcm_mass_kg", "pcm_melting_temp_c", "pcm_latent_heat_kj_kg", "batt_thermal_mass_kg", "pack_internal_resistance_mohm", "hover_burst_sec"}.issubset(ek_b8)
    c_b8 = build_deterministic_tool_calls(q_b1_08 + " 温升", s_b8)
    out_b8 = execute_engineering_tool("calc_propulsion_thermal_budget", c_b8[0].arguments, explicit_keys=ek_b8)
    assert out_b8["battery_thermal"]["final_temp_c"] == pytest.approx(45.00, abs=0.05)


def test_v21_abstention_cues_lookahead_card_and_slot_guards() -> None:
    from lowalt_qa.workflows import (
        _build_deterministic_extractive_card,
        _clean_empty_shells_and_renumber,
    )

    # 1. Tool warning containing "超出" must NOT trigger abstention branch or skip tool_dim_pools
    out_th = execute_engineering_tool(
        "calc_propulsion_thermal_budget",
        {
            "electric_input_power_kw": 120.0,
            "continuous_power_kw": 75.0,
            "bus_voltage_v": 600.0,
            "pack_internal_resistance_mohm": 25.0,
            "motor_eta": 0.91,
            "esc_eta": 0.96,
            "batt_thermal_mass_kg": 15.0,
            "hover_burst_sec": 120.0,
            "initial_temp_c": 25.0,
            "ambient_temp_c": 25.0,
        },
        explicit_keys={
            "electric_input_power_kw",
            "continuous_power_kw",
            "bus_voltage_v",
            "pack_internal_resistance_mohm",
            "motor_eta",
            "esc_eta",
            "batt_thermal_mass_kg",
            "hover_burst_sec",
            "initial_temp_c",
            "ambient_temp_c",
        },
    )
    th_id = out_th["tool_handle"]
    warn_text = (
        f"母线峰值电流 200.00 A，电池包末端温度 33.01 °C；电驱末端温度达 1155.53 °C，超出最高许用上限 110.0 °C [{th_id}]。"
    )
    _, ver_warn = verify_grounded_physics_and_authority(warn_text, [], query="母线 600 V 电功率 120 kW", tool_outputs=[out_th])
    assert ver_warn.passed is True, ver_warn.notes
    assert ver_warn.unverified_numbers == []

    # 2. Display-math lookahead binding (该温度由... / standalone $$ [TOOL:...] $$)
    math_ans = (
        "### 1. 末端温度\n"
        "$$ T_{\\text{final}} = 33.01\\ ^\\circ\\text{C} $$\n"
        f"该温度由工具 [{th_id}] 计算得出，母线峰值电流 200.00 A [{th_id}]。\n\n"
        "### 2. 独立引用块\n"
        "$$ I_{\\text{bus}} = 200.00\\ \\text{A} $$\n"
        "该结果由确定性热管理模型积分给出。\n"
        f"$$ [{th_id}] $$\n"
    )
    _, ver_math = verify_grounded_physics_and_authority(math_ans, [], query="600 V 120 kW", tool_outputs=[out_th])
    assert ver_math.passed is True, ver_math.notes

    # 3. Deterministic extractive card with $$ cutoff and multi-sentence tool summary verifies cleanly
    ev_dd = _dummy_ev(
        "CARD-PRP-010",
        "终温分段方程为：" + "A" * 175 + "$$T_{\\text{end}} = \\begin{cases} T_0 + E_g / C_b, & T_0 \\ge T_m $$。",
    )
    card_txt = _build_deterministic_extractive_card([ev_dd], [out_th])
    assert card_txt.count("$$") % 2 == 0
    _, ver_card = verify_grounded_physics_and_authority(card_txt, [ev_dd], query="600 V 120 kW", tool_outputs=[out_th])
    assert ver_card.passed is True, ver_card.notes

    # 4. Pack usable specific energy must not trigger false cell_specific_energy_wh_kg mismatch
    out_mis = execute_engineering_tool(
        "calc_evtol_mission_sizing",
        {
            "mtow_kg": 1800.0,
            "payload_kg": 300.0,
            "hover_power_kw": 320.0,
            "cruise_power_kw": 110.0,
            "range_km": 160.0,
            "cruise_speed_kmh": 220.0,
            "cell_specific_energy_wh_kg": 320.0,
            "pack_integration_factor": 0.8,
        },
        explicit_keys={
            "mtow_kg",
            "payload_kg",
            "hover_power_kw",
            "cruise_power_kw",
            "range_km",
            "cruise_speed_kmh",
            "cell_specific_energy_wh_kg",
            "pack_integration_factor",
        },
    )
    mis_id = out_mis["tool_handle"]
    _, ver_mis = verify_grounded_physics_and_authority(
        f"电池包可用比能量 e_usable = 207.36 Wh/kg，电池包比能量 207.36 Wh/kg，总任务电能量 156.90 kWh [{mis_id}]。",
        [],
        query="电芯比能量 320 Wh/kg 成组效率 80%",
        tool_outputs=[out_mis],
    )
    assert ver_mis.parameter_adoption_violations == []

    # 5. _clean_empty_shells_and_renumber removes repair-prompt leaks, double rules, and orphaned colon lead-ins
    dirty = (
        "---\n---\n"
        "电池包末端温度为：\n"
        "该温度由工具模型计算。\n"
        "额定载荷要求如下：\n"
        "- 有效载荷 80 kg 满足要求 [TOOL:TEST]。\n"
        "### 8. 物理量纲与引用核验器检出的违规项\n"
        "【唯一合法工程工具计算结果】\n"
        "---"
    )
    cleaned = _clean_empty_shells_and_renumber(dirty)
    assert "物理量纲与引用核验器检出的违规项" not in cleaned
    assert "唯一合法工程工具计算结果" not in cleaned
    assert "电池包末端温度为：" not in cleaned
    assert "额定载荷要求如下：" in cleaned
    assert "---\n---" not in cleaned


def test_v21_chinese_chunk_id_unit_exponents_and_reg_contradiction() -> None:
    from lowalt_qa.workflows import _normalize_unit_surface, extract_physical_quantities

    # 1. Chinese characters inside chunk ID must be recognized without triggering uncited/invalid errors
    ev_zh = _dummy_ev("PAPER-低空无人机先进热管理技术研究进展-C0001", "无人机热管理可采用相变材料吸收脉冲热峰值。")
    _, ver_zh = verify_grounded_physics_and_authority(
        "采用相变材料吸收电池脉冲热峰值 [PAPER-低空无人机先进热管理技术研究进展-C0001]。",
        [ev_zh],
        query="热管理方案",
    )
    assert ver_zh.passed is True, ver_zh.notes
    assert "PAPER-低空无人机先进热管理技术研究进展-C0001" in ver_zh.valid_citations

    # 2. Trailing unit exponents N/m^2 and m^4 normalize to N/m² and m⁴ while leaving numeric powers untouched
    norm_u = _normalize_unit_surface(r"$$ DL = 129.61\ \text{N/m}^2, \quad I = 1.76\ \text{m}^{4}, \quad (1.1)^3 = 1.331 $$")
    assert "129.61 N/m²" in norm_u
    assert "1.76 m⁴" in norm_u
    assert "(1.1)^3" in norm_u
    qs_u = extract_physical_quantities(norm_u)
    assert any(q["dim"] == "pressure_pa" and q["si"] == pytest.approx(129.61, rel=1e-4) for q in qs_u)
    assert any(q["dim"] == "inertia_m4" and q["si"] == pytest.approx(1.76, rel=1e-4) for q in qs_u)

    # 3. Regulatory weight-class contradiction vs check_uas_regulatory_classification tool output must be caught
    reg_out = execute_engineering_tool(
        "check_uas_regulatory_classification",
        {"empty_weight_kg": 0.22, "mtow_kg": 0.85, "max_speed_kmh": 35.0, "max_agl_m": 45.0},
        explicit_keys={"empty_weight_kg", "mtow_kg", "max_speed_kmh", "max_agl_m"},
    )
    assert reg_out["weight_category_zh"] == "轻型"
    _, ver_cls = verify_grounded_physics_and_authority(
        "该机空机质量 0.22 kg，最大起飞质量 0.85 kg，判定为微型无人机 [CARD-AIR-001]。",
        [_dummy_ev("CARD-AIR-001", "微型需满足空机与最大起飞质量均小于0.25 kg，轻型为不超过7 kg。")],
        query="0.22 kg 0.85 kg 分类",
        tool_outputs=[reg_out],
    )
    assert ver_cls.passed is False
    assert ver_cls.parameter_adoption_violations


def test_gt2_r2_p1_01_redteam_test_a_b_c_c2_and_synonyms() -> None:
    """GT2-R2-P1-01: Red-team TEST_A/B/C/C2 phrasings and synonyms route 100% and land in applied_user_inputs."""
    # TEST_A: coaxial/rotor aerodynamics with 单桨直径 2.4 m -> rotor_radius_m=1.2
    q_a = (
        "请定量计算某共轴八旋翼（4轴8桨，上下共轴布局）飞行器悬停性能："
        "最大起飞重量 1200 kg，单桨直径 2.4 m，悬停品质因数 0.72，电机效率 92%，电调效率 97%，ISA +15 °C。"
    )
    slots_a, exp_a = extract_design_slots_with_provenance(q_a)
    assert slots_a["rotor_diameter_m"] == pytest.approx(2.4)
    assert slots_a["rotor_radius_m"] == pytest.approx(1.2)
    assert "rotor_radius_m" in exp_a
    calls_a = build_deterministic_tool_calls(q_a, slots_a)
    aero_a = next(c for c in calls_a if c.tool_name == "calc_isa_and_rotor_aerodynamics")
    out_a = execute_engineering_tool("calc_isa_and_rotor_aerodynamics", aero_a.arguments, explicit_keys=exp_a)
    assert out_a["applied_user_inputs"]["rotor_radius_m"] == pytest.approx(1.2)
    assert out_a["applied_user_inputs"]["figure_of_merit"] == pytest.approx(0.72)
    assert out_a["applied_user_inputs"]["motor_eta"] == pytest.approx(0.92)
    assert out_a["applied_user_inputs"]["esc_eta"] == pytest.approx(0.97)
    assert out_a["applied_user_inputs"]["delta_isa_c"] == pytest.approx(15.0)
    # Also check 旋翼外径 and contextual bare 直径 + LLM merge conversion
    slots_ext, _ = extract_design_slots_with_provenance("多旋翼悬停功率，旋翼外径 2.4 m，直径保持。")
    assert slots_ext["rotor_radius_m"] == pytest.approx(1.2)
    slots_bare, _ = extract_design_slots_with_provenance("共轴双桨多旋翼总重 1200 kg，直径 2.4 m，计算悬停功率。")
    assert slots_bare["rotor_radius_m"] == pytest.approx(1.2)
    merged_a = merge_tool_arguments(
        "calc_isa_and_rotor_aerodynamics",
        aero_a.arguments,
        {"rotor_diameter_m": 2.4, "rotor_radius_m": 0.99, "motor_eta": 0.85},
        exp_a,
    )
    assert merged_a["rotor_radius_m"] == pytest.approx(1.2)
    assert merged_a["motor_eta"] == pytest.approx(0.92)
    merged_llm_d = merge_tool_arguments(
        "calc_isa_and_rotor_aerodynamics",
        {"mtow_kg": 1200.0},
        {"rotor_diameter_m": 2.4},
        {"mtow_kg"},
    )
    assert merged_llm_d["rotor_radius_m"] == pytest.approx(1.2)

    # TEST_B: propulsion thermal budget with 悬停脉冲输入电功率 180 kW & 120 s 大功率悬停脉冲 (+ synonyms)
    q_b = (
        "请核算电池包热管理温升：悬停脉冲输入电功率 180 kW，母线电压 800 V，"
        "电池包等效内阻 18 mΩ，电池受热质量 85 kg，耦合相变材料质量 2.5 kg，120 s 大功率悬停脉冲。"
    )
    slots_b, exp_b = extract_design_slots_with_provenance(q_b)
    assert slots_b["electric_input_power_kw"] == pytest.approx(180.0)
    assert slots_b["bus_voltage_v"] == pytest.approx(800.0)
    assert slots_b["hover_burst_sec"] == pytest.approx(120.0)
    calls_b = build_deterministic_tool_calls(q_b, slots_b)
    th_b = next(c for c in calls_b if c.tool_name == "calc_propulsion_thermal_budget")
    out_b = execute_engineering_tool("calc_propulsion_thermal_budget", th_b.arguments, explicit_keys=exp_b)
    assert out_b["applied_user_inputs"]["electric_input_power_kw"] == pytest.approx(180.0)
    assert out_b["applied_user_inputs"]["bus_voltage_v"] == pytest.approx(800.0)
    assert out_b["applied_user_inputs"]["hover_burst_sec"] == pytest.approx(120.0)
    for alt_b in ("系统输入电功率 180 kW，工作电压 800 V，大功率悬停脉冲 120 s，温升", "电驱动输入功率 180 kW，总线电压 800 V，温升"):
        sb_alt, _ = extract_design_slots_with_provenance(alt_b)
        assert sb_alt["electric_input_power_kw"] == pytest.approx(180.0)
    sb_suf, _ = extract_design_slots_with_provenance("大功率悬停脉冲 120 s 温升")
    assert sb_suf["hover_burst_sec"] == pytest.approx(120.0)

    # TEST_C: hexarotor OEI with 单旋翼最大推力 145 N, 扭矩推力比 0.025 N·m/N
    q_c = (
        "六旋翼单发失效容错分析：最大起飞重量 36 kg，单旋翼最大推力 145 N，"
        "机臂分布半径 0.85 m，扭矩推力比 0.025 N·m/N，第1号桨失效。"
    )
    slots_c, exp_c = extract_design_slots_with_provenance(q_c)
    assert slots_c["max_thrust_per_rotor_n"] == pytest.approx(145.0)
    assert slots_c["reaction_torque_coeff"] == pytest.approx(0.025)
    calls_c = build_deterministic_tool_calls(q_c, slots_c)
    ctrl_c = next(c for c in calls_c if c.tool_name == "calc_multirotor_control_redundancy")
    out_c = execute_engineering_tool("calc_multirotor_control_redundancy", ctrl_c.arguments, explicit_keys=exp_c)
    assert out_c["applied_user_inputs"]["max_thrust_per_rotor_n"] == pytest.approx(145.0)
    assert out_c["applied_user_inputs"]["reaction_torque_coeff"] == pytest.approx(0.025)

    # TEST_C2: standalone c_tau=0.025 m + 偏航反扭矩系数 synonym
    q_c2 = "六旋翼单桨失效可控力矩球分析：最大起飞重量 36 kg，单旋翼最大推力 145 N，机臂分布半径 0.85 m，c_tau=0.025 m，第1号桨失效。"
    slots_c2, exp_c2 = extract_design_slots_with_provenance(q_c2)
    assert slots_c2["reaction_torque_coeff"] == pytest.approx(0.025)
    calls_c2 = build_deterministic_tool_calls(q_c2, slots_c2)
    ctrl_c2 = next(c for c in calls_c2 if c.tool_name == "calc_multirotor_control_redundancy")
    out_c2 = execute_engineering_tool("calc_multirotor_control_redundancy", ctrl_c2.arguments, explicit_keys=exp_c2)
    assert out_c2["applied_user_inputs"]["reaction_torque_coeff"] == pytest.approx(0.025)
    s_yaw, _ = extract_design_slots_with_provenance("六旋翼单发失效，偏航反扭矩系数 k_tau=0.025，单轴最大推力 145 N。")
    assert s_yaw["reaction_torque_coeff"] == pytest.approx(0.025)
    assert s_yaw["max_thrust_per_rotor_n"] == pytest.approx(145.0)

    # Plus composite beam & mission sizing synonyms
    q_beam = "碳纤维复材圆管机臂校核：圆管截面外径 120 mm，截面壁厚 4 mm，悬臂长 1.8 m，设计过载 3.5g，结构安全系数 1.5，弯曲模量 70 GPa，基准载荷 450 N，湿热×BVID折减系数 0.72。"
    s_beam, _ = extract_design_slots_with_provenance(q_beam)
    c_beam = build_deterministic_tool_calls(q_beam, s_beam)
    assert any(c.tool_name == "calc_composite_beam_margin" for c in c_beam)
    assert s_beam["knockdown_factor"] == pytest.approx(0.72)

    q_mis = "复合翼eVTOL电池定尺：最大起飞质量 500 kg，单程航程 120 km，经济巡航速度 150 km/h，悬停需用功率 90 kW，巡航需用功率 35 kW，结构质量比 0.44，CTP成组系数 0.82。"
    s_mis, _ = extract_design_slots_with_provenance(q_mis)
    c_mis = build_deterministic_tool_calls(q_mis, s_mis)
    assert any(c.tool_name == "calc_evtol_mission_sizing" for c in c_mis)
    assert s_mis["non_battery_empty_fraction"] == pytest.approx(0.44)
    assert s_mis["pack_integration_factor"] == pytest.approx(0.82)


def test_gt2_r2_p1_02_ap_ac_citations_and_p2_01_leak_strip() -> None:
    """GT2-R2-P1-02 & GT2-R2-P2-01: AP/AC citations validate cleanly; repair meta leak headings/lines are stripped."""
    from lowalt_qa.workflows import _clean_empty_shells_and_renumber

    ev_ap = Evidence(
        entry=KnowledgeEntry(
            id="AP-21-AA-2022-71-C0001",
            source_id="AP-21-AA-2022-71",
            title="AP-21-AA-2022-71",
            category="airworthiness_safety",
            discipline="airworthiness_compliance",
            doc_type="advisory_circular",
            authority_tier="T2_normative_ac_spec",
            legal_status="in_force",
            topic="ap",
            publisher="CAAC",
            external_id="AP-21-AA-2022-71",
            published_at="2022-01-01",
            implemented_at="2022-01-01",
            version="2022",
            section="总则",
            page=1,
            language="zh",
            source_url="http://example.invalid",
            text="民用无人驾驶航空器系统适航审定程序要求。",
        ),
        score=0.95,
    )
    ev_ac = _dummy_ev("AC-92-AA-2024-02-C0003", "运营合格证审核要求。")
    _, ver_ap_ac = verify_grounded_physics_and_authority(
        "依据 [AP-21-AA-2022-71-C0001] 开展型号适航审定，并按 [AC-92-AA-2024-02-C0003] 审核运营许可。",
        [ev_ap, ev_ac],
        query="AP-21 与 AC-92 关系",
    )
    assert ver_ap_ac.passed is True, ver_ap_ac.notes
    assert "AP-21-AA-2022-71-C0001" in ver_ap_ac.valid_citations
    assert "AC-92-AA-2024-02-C0003" in ver_ap_ac.valid_citations
    assert ver_ap_ac.invalid_citations == []

    leaked_tail = (
        "依据 [AP-21-AA-2022-71-C0001] 应完成适航审查。\n"
        "### 6. 物理量纲与引用核验器违规项修正\n"
        "核验器检出的违规项已在终稿中删除。"
    )
    stripped = _clean_empty_shells_and_renumber(leaked_tail)
    assert "物理量纲与引用核验器" not in stripped
    assert "违规项修正" not in stripped
    assert "核验器检出" not in stripped
    assert "AP-21-AA-2022-71-C0001" in stripped


def test_gt2_r2_p1_03_anti_hollow_breaker_b3_07_l3_18_and_l1_15_catalog() -> None:
    """GT2-R2-P1-03: Disclaimers never bypass circuit breaker on B3_07/L3_18, while L1_15 catalog facts pass."""
    from lowalt_qa.workflows import _is_genuine_kb_abstention

    assert _is_genuine_kb_abstention(
        "- 本分析基于法规证据链，未引用任何**T5-未审专利申请**或**T5-目录元数据**的正文条款。"
    ) is False
    assert _is_genuine_kb_abstention(
        "依据761号令必须取得运营合格证 [REG-761-C0008]。\n**注**：所有结论均基于提供的证据链，未涉及未收录的数值或未审专利内容。"
    ) is False
    assert _is_genuine_kb_abstention("未在检索证据中找到关于核动力飞艇的具体适航条款。") is True

    # L1_15 valid cited T5 catalog statement with trailing disclaimer passes cleanly
    ev_gb_cat = Evidence(
        entry=KnowledgeEntry(
            id="STD-GB-C0012",
            source_id="STD-GB-CAT",
            title="国家标准目录元数据",
            category="airworthiness_safety",
            discipline="airworthiness_compliance",
            doc_type="standard_catalog_meta",
            authority_tier="T5_ungranted_patent_competition_community",
            legal_status="catalog_metadata_only",
            topic="gb",
            publisher="SAMR",
            external_id="GB/T 47827.1-2026",
            published_at="2026-03-01",
            implemented_at="2026-09-01",
            version="2026",
            section="目录",
            page=1,
            language="zh",
            source_url="http://example.invalid",
            text="GB/T 47827.1-2026 发布日期 2026-03-01，实施日期 2026-09-01。",
        ),
        score=0.92,
    )
    ans_l1_15 = (
        "国家标准 GB/T 47827.1-2026 的实施日期为 2026 年 9 月 1 日 [STD-GB-C0012]。\n"
        "该记录来自国家标准信息公共服务平台官方目录元数据（T5目录级），仅含标准号与日期元数据，不包含标准正文的具体技术指标或试验细则条文。"
    )
    _, ver_l1_15 = verify_grounded_physics_and_authority(ans_l1_15, [ev_gb_cat], query="GB/T 47827.1-2026 实施日期")
    assert ver_l1_15.passed is True, ver_l1_15.notes
    assert ver_l1_15.factual_sentence_count >= 1
    assert "STD-GB-C0012" in ver_l1_15.valid_citations
    assert _is_genuine_kb_abstention(ans_l1_15) is False

    # Reproduce B3_07 (heavy strip + trailing T5 disclaimer) & L3_18 (0 facts + trailing note) in full graph
    ev_reg = _dummy_ev("REG-761-C0008", "中型民用无人驾驶航空器应当取得适航许可，操控员应持执照并取得运营合格证。")
    ev_sc = _dummy_ev("SC-21-006-C0001", "正常类航空器适航专用条件要求提供系统安全性评估。")

    class _MockRetriever:
        def search(self, *_a, **_kw):
            return [ev_reg, ev_sc]

        def matches_exact_code(self, *_a, **_kw):
            return False

        def is_low_df_heading_match(self, *_a, **_kw):
            return False

    class _MockEndpoint:
        provider = "local"
        model = "mock-qwen"

    def _run_gutted_graph(draft_text: str) -> dict:
        class _GuttedLLM:
            def active_endpoint(self, *_a, **_kw):
                return _MockEndpoint()

            def complete_json(self, *_a, **_kw):
                return {
                    "complexity": "multi_hop",
                    "thinking_mode": "off",
                    "subqueries": [{"aspect": "s1", "query": "法规适航效力", "disciplines": ["airworthiness_compliance"]}],
                    "tool_calls": [],
                }, Completion(text="{}", provider="local", model="mock-qwen")

            def complete(self, *_a, **_kw):
                return Completion(text=draft_text, provider="local", model="mock-qwen")

        svc = RAGService(retriever=_MockRetriever(), llm=_GuttedLLM(), settings=Settings.from_env())  # type: ignore[arg-type]
        return svc.answer("未审专利与条例冲突时如何适用适航标准？", mode="multi_agent")

    b3_07_draft = (
        "依据法规要求最大航速不得超过 999 km/h 且有效载荷达 888 kg [REG-761-C0008]。"
        "同时需按 777 kg 起飞重量完成 666 小时耐久试验 [SC-21-006-C0001]。\n"
        "- 本分析基于法规证据链，未引用任何**T5-未审专利申请**或**T5-目录元数据**的正文条款。"
    )
    res_b3_07 = _run_gutted_graph(b3_07_draft)
    assert res_b3_07["status"] == "degraded_extractive_summary"
    assert res_b3_07["verification"]["passed"] is False

    l3_18_draft = (
        "该构型实测升阻比达 99.9 且电池比能量达 999 Wh/kg [REG-761-C0008]。\n"
        "**注**：所有结论均基于提供的证据链，未涉及未收录的数值或未审专利内容。"
    )
    res_l3_18 = _run_gutted_graph(l3_18_draft)
    assert res_l3_18["status"] == "degraded_extractive_summary"
    assert res_l3_18["verification"]["passed"] is False
