#!/usr/bin/env python3
"""Build 126 aerospace engineering formula/criteria cards and expansion_registry.json.

Strictly offline, pure CPU/stdlib + lightweight schema check (never imports torch/lancedb/FlagEmbedding).
Outputs:
  1. data/curated/aero_engineering_formula_cards.jsonl (6 disciplines x 21 cards = 126 cards)
  2. data/curated/expansion_registry.json (exact_files, prefix_rules, gb_catalog_fixes)
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from lowalt_qa.schemas import (  # noqa: E402
    DISCIPLINE_LABELS_ZH,
    VALID_AUTHORITY_TIERS,
    VALID_DISCIPLINES,
    VALID_DOC_TYPES,
    KnowledgeEntry,
    detect_actual_language,
)

CARDS_OUT_PATH = PROJECT_ROOT / "data" / "curated" / "aero_engineering_formula_cards.jsonl"
REGISTRY_OUT_PATH = PROJECT_ROOT / "data" / "curated" / "expansion_registry.json"

DISCIPLINE_SOURCE_IDS: dict[str, str] = {
    "overall_design": "CARD-OVR",
    "aerodynamics": "CARD-AER",
    "structure_materials": "CARD-STR",
    "propulsion_energy": "CARD-PRP",
    "flight_control_nav": "CARD-FCN",
    "airworthiness_compliance": "CARD-AIR",
}


def _compact_prose_segment(seg: str) -> str:
    """Convert verbose inline LaTeX unit/range wrappers in prose to clean UTF-8 SI text for GroundedPhysicsVerifier."""
    # Convert pure inline unit wrappers ($\text{...}$) and power units
    unit_repls = [
        (r"$\text{kWh/(kg}\cdot\text{km)}$", "kWh/(kg·km)"),
        (r"$\text{W/(m}^2\cdot\text{K)}$", "W/(m²·K)"),
        (r"$\text{W/(m}\cdot\text{K)}$", "W/(m·K)"),
        (r"$\text{J/(kg}\cdot\text{K)}$", "J/(kg·K)"),
        (r"$\text{J/(mol}\cdot\text{K)}$", "J/(mol·K)"),
        (r"$\text{V/(Pa}\cdot\text{m)}$", "V/(Pa·m)"),
        (r"$\text{r/(min}\cdot\text{V)}$", "RPM/V"),
        (r"$\text{N}\cdot\text{m/A}$", "N·m/A"),
        (r"$\text{N}\cdot\text{m}^2$", "N·m²"),
        (r"$\text{N}\cdot\text{m/m}$", "N·m/m"),
        (r"$\text{N}\cdot\text{m}$", "N·m"),
        (r"$\text{kg}\cdot\text{m}^2/\text{s}$", "kg·m²/s"),
        (r"$\text{kg}\cdot\text{m}^2$", "kg·m²"),
        (r"$\text{Pa}\cdot\text{s}$", "Pa·s"),
        (r"$\text{Pa}\cdot\text{m}$", "Pa·m"),
        (r"$\Omega\cdot\text{m}$", "Ω·m"),
        (r"$\text{kg/m}^3$", "kg/m³"),
        (r"$\text{N/m}^2$", "N/m²"),
        (r"$\text{m/s}^2$", "m/s²"),
        (r"$\text{rad/s}^2$", "rad/s²"),
        (r"$\text{m}^2/\text{s}$", "m²/s"),
        (r"$\text{人/m}^2$", "人/m²"),
        (r"$\text{g/m}^2$", "g/m²"),
        (r"$\text{rad}^{-1}$", "rad⁻¹"),
        (r"$\text{fh}^{-1}$", "fh⁻¹"),
        (r"$\text{h}^{-1}$", "h⁻¹"),
        (r"$\text{m}^4$", "m⁴"),
        (r"$\text{m}^3$", "m³"),
        (r"$\text{m}^2$", "m²"),
        (r"$\mu\varepsilon$", "με"),
        (r"$\text{m}\Omega$", "mΩ"),
        (r"$\Omega$", "Ω"),
        (r"$^\circ$", "°"),
    ]
    for old, new in unit_repls:
        seg = seg.replace(old, new)

    # Convert simple $\text{UNIT}$ wrappers in prose
    seg = re.sub(r"\$\\text\{([A-Za-z0-9/._-]+)\}\$", r"\1", seg)

    # Convert inline numeric/percentage/temperature/unit expressions like $1200\sim 2200\text{ N/m}^2$
    def _clean_inline_num_math(m: re.Match[str]) -> str:
        inner = m.group(1)
        # Keep real symbolic equations/variables in $...$
        if any(tok in inner for tok in ("\\frac", "\\sqrt", "\\partial", "\\sum", "\\int", "\\mathbf", "\\boldsymbol", "_", "\\alpha", "\\beta", "\\gamma", "\\theta", "\\omega", "\\sigma", "\\tau", "\\rho", "\\eta", "\\lambda", "\\phi", "\\psi", "\\Delta", "\\kappa", "\\in", "\\approx", "=")):
            return m.group(0)
        conv = inner
        conv = conv.replace(r"\sim ", "~").replace(r"\sim", "~")
        conv = conv.replace(r"\%", "%").replace(r"^\circ\text{C}", "°C").replace(r"^\circ", "°")
        conv = conv.replace(r"\,\mu\varepsilon", " με").replace(r"\mu\varepsilon", "με")
        conv = conv.replace(r"\,\mu\text{m}", " μm").replace(r"\,\mu\text{s}", " μs").replace(r"\,\mu\text{Pa}", " μPa")
        conv = conv.replace(r"\,\text{m}\Omega", " mΩ")
        conv = conv.replace(r"\text{ N/m}^2", " N/m²").replace(r"\text{ kg/m}^3", " kg/m³").replace(r"\text{ m/s}^2", " m/s²")
        conv = conv.replace(r"\text{ rad/s}^2", " rad/s²").replace(r"\text{ g/m}^2", " g/m²")
        conv = re.sub(r"\\text\{\s*([A-Za-z0-9/._-]+)\}", r" \1", conv)
        conv = conv.replace(r"\,", " ").replace(r"\cdot ", "·")
        if "\\" not in conv and "^" not in conv:
            return re.sub(r"\s+", " ", conv).strip()
        return m.group(0)

    seg = re.sub(r"\$([^$\n]+)\$", _clean_inline_num_math, seg)
    return seg


def _compact_card_text(raw_text: str) -> str:
    """Preserve $$...$$ display math intact (only tightening \\qquad -> \\quad) while compacting prose SI notation."""
    parts = re.split(r"(\$\$[\s\S]*?\$\$)", raw_text)
    out: list[str] = []
    for p in parts:
        if p.startswith("$$") and p.endswith("$$"):
            math_p = p.replace(r"\qquad ", r"\quad ").replace("  ", " ")
            out.append(math_p)
        else:
            out.append(_compact_prose_segment(p))
    return "".join(out)


def _card(
    card_id: str,
    discipline: str,
    topic: str,
    title: str,
    section_leaf: str,
    publisher: str,
    formula_block: str,
    symbols_block: str,
    criteria_block: str,
    ref_block: str,
) -> dict[str, str]:
    """Construct a strictly formatted 20-field aerospace formula & design criteria card."""
    disc_zh = DISCIPLINE_LABELS_ZH[discipline]
    section = f"{disc_zh} > {section_leaf.strip()}"
    raw_text = (
        f"【核心公式】{formula_block.strip()}\n"
        f"【物理量与SI量纲定义】{symbols_block.strip()}\n"
        f"【适用假设与工程设计判据】{criteria_block.strip()}\n"
        f"【权威参考来源】{ref_block.strip()}"
    )
    text = _compact_card_text(raw_text)
    return {
        "id": card_id,
        "source_id": DISCIPLINE_SOURCE_IDS[discipline],
        "external_id": card_id,
        "title": title.strip(),
        "discipline": discipline,
        "category": discipline,
        "doc_type": "design_handbook_card",
        "authority_tier": "T3_recommended_std_handbook",
        "legal_status": "not_applicable",
        "topic": topic.strip(),
        "publisher": publisher.strip(),
        "published_at": "2026-11",
        "version": "v2.0",
        "section": section,
        "page": "",
        "source_url": f"local://curated/aero_engineering_formula_cards/{card_id}",
        "record_kind": "design_formula_card",
        "license_note": "航空工程基础物理方程与公开适航准则结构化卡片",
        "language": "zh",
        "text": text,
    }


# ==============================================================================
# 1. OVERALL DESIGN (CARD-OVR-001 ~ CARD-OVR-021, 21 cards)
# ==============================================================================

OVERALL_DESIGN_CARDS: list[dict[str, str]] = [
    _card(
        "CARD-OVR-001",
        "overall_design",
        "electric_breguet_range_endurance",
        "纯电动固定翼/复合翼巡航 Breguet 航程与航时基本方程",
        "纯电动Breguet航程与航时方程",
        "Raymer《Aircraft Design: A Conceptual Approach》(6th Ed.) / 航空工程设计准则库",
        r"纯电航空器飞行全程总质量恒定，定常平飞最大理论航程与航时闭式方程为：$$R = \frac{3.6\,e_{\text{usable}}}{g_0}\,\eta_{\text{tot}}\left(\frac{L}{D}\right)\frac{m_{\text{batt}}}{m_{\text{MTOW}}}, \quad E = \frac{R}{3.6\,V_c}$$",
        r"$R$ 为静风航程（km），$E$ 为航时（h），$e_{\text{usable}}$ 为电池可用比能量（Wh/kg），$g_0=9.80665\text{ m/s}^2$，$\eta_{\text{tot}}=\eta_{\text{esc}}\eta_{\text{motor}}\eta_{\text{prop}}$ 为电推进总效率，$L/D$ 为巡航升阻比，$m_{\text{batt}}/m_{\text{MTOW}}$ 为电池质量分数，$V_c$ 为巡航真空速（m/s）。",
        r"适用于纯电固定翼、复合翼巡航段及倾转旋翼固定翼模态初估，禁套用含 $\ln(W_i/W_f)$ 的燃油方程。工程中 $\eta_{\text{tot}}$ 常取 0.68~0.78，复合翼 $L/D \approx 8\sim 13$，倾转旋翼达 13~17；实际航线须扣除起降悬停电耗与 15~30 min 适航备份。",
        r"Raymer《Aircraft Design: A Conceptual Approach》6th Ed. Ch. 3 & 20；Hepperle (DLR, 2012)。",
    ),
    _card(
        "CARD-OVR-002",
        "overall_design",
        "evtol_multiphase_mission_mass_closure",
        "eVTOL 多阶段任务剖面能量积分与全机质量闭合方程",
        "eVTOL多阶段任务能量与质量闭合",
        "NASA Ames《Concept Vehicles for VTOL Air Taxi Operations》/ 总体定尺准则库",
        r"计入悬停、过渡、逆风巡航与备份的能量积分及总重闭合方程为：$$E_{\text{tot}} = P_h\frac{t_{\text{hv}}+\alpha_{\text{tr}} t_{\text{tr}}}{3600} + P_c\left(\frac{R}{V_c - V_w} + \frac{t_r}{60}\right), \quad \Delta m = m_0(1 - f_{e,\text{nb}}) - m_{\text{pay}} - \frac{1000 E_{\text{tot}}}{e_{\text{usable}}} \ge 0$$",
        r"$E_{\text{tot}}$ 为总电耗（kWh），$P_h, P_c$ 为悬停与巡航电功率（kW），$t_{\text{hv}}, t_{\text{tr}}$ 为悬停与过渡时长（s），$R$ 为航程（km），$V_c, V_w$ 为巡航真空速与逆风（km/h，$V_c > V_w$），$t_r$ 为备份时间（min），$m_0$ 为总重（kg），$f_{e,\text{nb}}$ 为非电池空重比。",
        r"质量闭合判据为 $\Delta m \ge 0$。载人 eVTOL 典型 $f_{e,\text{nb}} \in [0.48, 0.56]$，$\alpha_{\text{tr}} \in [0.75, 1.05]$，须校核悬停峰值倍率 $C_{\text{peak}} = 1000 P_h/(m_{\text{batt}} e_{\text{pack}}) \le 4.0\text{ C}$。",
        r"Johnson, Silva & Solis (NASA Ames, 2018)；《飞机设计手册 第5册》。",
    ),
    _card(
        "CARD-OVR-003",
        "overall_design",
        "wing_power_loading_constraint_diagram",
        "固定翼/复合翼翼载荷与比功率约束图 (W/S)-(P/W) 耦合方程",
        "翼载荷与功率载荷匹配约束图",
        "Gudmundsson《General Aviation Aircraft Design》/ Roskam《Airplane Design》",
        r"由定常巡航、爬升率与起降失速联合界定的电推进比功率下界与翼载荷上界方程为：$$\left(\frac{P_{\text{elec}}}{W}\right)_{\text{req}} = \frac{1}{\eta_{\text{tot}}}\left[\frac{\rho V^3 C_{D0}}{2(W/S)} + \frac{2 K}{\rho V}\left(\frac{W}{S}\right) + V_{\text{ROC}} + \frac{V}{g_0}\dot{V}\right], \quad \left(\frac{W}{S}\right)_{\max} = \frac{1}{2}\rho_{\text{SL}} V_{s0}^2 C_{L,\max}$$",
        r"$P_{\text{elec}}/W$ 为输入电比功率（W/N），$W/S$ 为机翼翼载荷（N/m²），$\rho$ 为飞行高度空气密度（kg/m³），$V$ 为真空速（m/s），$C_{D0}$ 为零升阻力系数，$K=1/(\pi AR e)$ 为诱导阻力因子，$V_{\text{ROC}}$ 为垂直爬升率（m/s），$V_{s0}$ 为着陆构型失速速度（m/s）。",
        r"在 $(W/S)\text{-}(P/W)$ 平面绘制失速竖直线、爬升曲线、高空巡航曲线与转换走廊边界，设计点宜选在可行域左下角（最小比功率且适度高翼载荷以降低突风敏感度）。复合翼 eVTOL 无跑道滑跑约束，$W/S$ 常取 1200~2200 N/m² 以减阻减重。",
        r"Gudmundsson《General Aviation Aircraft Design》2nd Ed. Ch. 3 Constraint Analysis；Roskam Part I。",
    ),
    _card(
        "CARD-OVR-004",
        "overall_design",
        "empty_weight_fraction_regression",
        "低空无人机与 eVTOL 空机结构质量分数幂律回归准则",
        "空机结构质量分数经验回归",
        "Raymer《Aircraft Design: A Conceptual Approach》/《飞机设计手册 第5册》",
        r"概念设计阶段不含动力电池的全机空机质量分数满足统计幂律模型：$$f_{e,\text{nb}} = \frac{m_{\text{struct}} + m_{\text{prop}} + m_{\text{sys}}}{m_{\text{MTOW}}} = A\,\left(m_{\text{MTOW}}\right)^{C} K_{\text{comp}} K_{\text{vtol}}$$",
        r"$f_{e,\text{nb}}$ 为非电池空重比，$m_{\text{MTOW}}$ 为最大起飞质量（kg），$A, C$ 为统计系数（轻小型机 $A \approx 0.62,\ C \approx -0.045$），$K_{\text{comp}}$ 为碳纤复材减重因子（0.85~0.92），$K_{\text{vtol}}$ 为垂直起降附加质量因子（多旋翼 0.92，复合翼 1.04~1.08，倾转旋翼 1.10~1.16）。",
        r"适用于 5~3500 kg 电推进航空器初估。统计基准：纯多旋翼 $f_{e,\text{nb}} \approx 0.42\sim 0.50$；复合翼（Lift+Cruise）含机臂与机翼约 0.50~0.56；倾转旋翼含倾转机构与加强翼盒约 0.52~0.58。初估低于 0.40 须重做部件重量分解。",
        r"Raymer《Aircraft Design: A Conceptual Approach》6th Ed. Table 3.1 & Ch. 15；NASA/TM-20210026170。",
    ),
    _card(
        "CARD-OVR-005",
        "overall_design",
        "tail_volume_coefficients_sizing",
        "平尾与垂尾无量纲尾容量系数 V_HT 与 V_VT 定尺准则",
        "平尾与垂尾尾容量系数定尺",
        "Raymer《Aircraft Design: A Conceptual Approach》/ Etkin《Dynamics of Flight》",
        r"水平尾翼与垂直尾翼的面积-力臂耦合定尺采用无量纲尾容量系数定义：$$V_{HT} = \frac{L_{HT} S_{HT}}{\bar{c} S_w}, \quad V_{VT} = \frac{L_{VT} S_{VT}}{b_w S_w}$$",
        r"$V_{HT}, V_{VT}$ 分别为平尾与垂尾容量系数（无量纲），$S_w, S_{HT}, S_{VT}$ 为主机翼参考面积、平尾面积与垂尾面积（m²），$\bar{c}$ 为主机翼平均气动弦长（m），$b_w$ 为主机翼翼展（m），$L_{HT}, L_{VT}$ 为主翼四分之一弦点（或设计重心）至平尾、垂尾气动中心的纵向力臂（m）。",
        r"适用于常规尾翼、T 尾及双尾撑复合翼定尺；V 尾按水平与垂直投影面积折算。低空固定翼与复合翼典型推荐区间：$V_{HT} \in [0.50, 0.80]$（复合翼过渡段升力桨下洗对平尾俯仰干扰强，宜取 0.65~0.85），$V_{VT} \in [0.04, 0.07]$（翼尖分布式推进需抑制单发失效偏航力矩，宜取 $\ge 0.06$）。",
        r"Raymer《Aircraft Design: A Conceptual Approach》6th Ed. Section 6.4 & Table 6.4；《飞机设计手册 第5册》。",
    ),
    _card(
        "CARD-OVR-006",
        "overall_design",
        "longitudinal_static_margin_cg_envelope",
        "全机气动中性点与纵向静稳定裕度 SM 重心包线方程",
        "纵向静稳定裕度与重心包线",
        "Etkin《Dynamics of Flight》/ Nelson《Flight Stability and Automatic Control》",
        r"固定翼巡航全机中性点坐标与纵向静稳定裕度（Static Margin）方程为：$$\frac{x_{NP}}{\bar{c}} = \frac{x_{\text{ac},w}}{\bar{c}} + \eta_{HT} V_{HT} \frac{C_{L\alpha,HT}}{C_{L\alpha,w}}\left(1 - \frac{\mathrm{d}\varepsilon}{\mathrm{d}\alpha}\right), \quad SM = -\frac{\partial C_m}{\partial C_L} = \frac{x_{NP} - x_{CG}}{\bar{c}}$$",
        r"$x_{NP}, x_{\text{ac},w}, x_{CG}$ 为中性点、翼身气动中心及质心纵向坐标（m，向后为正），$\bar{c}$ 为平均气动弦长（m），$\eta_{HT}$ 为平尾动压比（0.85~0.98），$C_{L\alpha,w}, C_{L\alpha,HT}$ 为主翼与平尾升力线斜率（rad⁻¹），$\mathrm{d}\varepsilon/\mathrm{d}\alpha$ 为下洗率（0.30~0.45）。",
        r"纵向静稳定充要条件为后重心极限下 $SM > 0$。固定翼与复合翼全商载包线内宜保持 $SM \in [+0.05, +0.18]$（5%~18% $\bar{c}$）；$SM < 0.05$ 易受阵风发散，$SM > 0.25$ 则配平阻力过大。",
        r"Nelson《Flight Stability and Automatic Control》Ch. 2；Etkin《Dynamics of Flight》Ch. 2。",
    ),
    _card(
        "CARD-OVR-007",
        "overall_design",
        "configuration_breakeven_range_tradeoff",
        "多旋翼、复合翼（Lift+Cruise）与倾转旋翼盈亏平衡航程模型",
        "多旋翼与复合翼及倾转旋翼航程权衡",
        "NASA/TM-20210026170 /《航空学报》eVTOL总体设计综述",
        r"两种构型在相同起飞总重与商载下总任务电耗相等的盈亏平衡航程 $R_{\text{be}}$ 判据为：$$R_{\text{be}} = \frac{E_{\text{vt},2} - E_{\text{vt},1}}{e_{\text{cr},1} - e_{\text{cr},2}}, \quad e_{\text{cr},k} = \frac{m_{\text{MTOW}} g_0}{3600\,\eta_{\text{tot},k} (L/D)_{\text{eff},k}}$$",
        r"$R_{\text{be}}$ 为临界盈亏平衡航程（km），$E_{\text{vt},k}$ 为第 $k$ 种构型垂直起降与过渡段固定能耗（kWh），$e_{\text{cr},k}$ 为单位巡航里程能耗率（kWh/km），$(L/D)_{\text{eff},k}$ 为等效巡航升阻比（多旋翼 2.5~4.5，复合翼 8.5~12.5，倾转旋翼 13~17）。",
        r"构型选型定量分界：1）短航程 $R < 20\sim 30\text{ km}$ 且高频起降场景（末端配送/观光），纯多旋翼无死重机翼与倾转机构，综合能耗最优；2）中程 $30 \le R \le 120\text{ km}$，复合翼凭简单分离动力与高可靠性占优；3）城际长航程 $R > 120\sim 150\text{ km}$，倾转旋翼消除停转升力桨寄生阻力，巡航比能耗最低。",
        r"Johnson & Silva (NASA, 2021) UAM Engineering Development；邓景辉《航空学报》2024。",
    ),
    _card(
        "CARD-OVR-008",
        "overall_design",
        "conversion_corridor_speed_bounds",
        "倾转/复合构型转换走廊（Conversion Corridor）速度包线初估准则",
        "转换走廊上下界速度包线",
        "Maisel et al.《The History of the XV-15 Tilt Rotor Research Aircraft》(NASA SP-2000-4517)",
        r"旋翼承载向机翼承载安全转换的允许空速走廊 $[V_{\min}(\beta_m), V_{\max}(\beta_m)]$ 方程为：$$V_{\min}(\beta_m) = \sqrt{\frac{2\max(0,\,W - T_{\max}\sin\beta_m)}{\rho S_w C_{L,\max}(\beta_m)}}, \quad V_{\max}(\beta_m) = \min\left(V_{\text{st}}(\beta_m),\ V\big|_{P_s=P_{\max}}\right)$$",
        r"$\beta_m$ 为短舱倾角（90° 悬停，0° 平飞），$V_{\min}$ 为气动失速下界空速（m/s），$V_{\max}$ 为电驱连续功率上限 $P_{\max}$（W）与桨毂结构限制 $V_{\text{st}}$ 决定的上界空速（m/s），$C_{L,\max}(\beta_m)$ 为计及滑流增升的主翼最大升力系数。",
        r"合格判据：全倾角区间 $\beta_m \in [0^\circ, 90^\circ]$ 内走廊宽度 $\Delta V = V_{\max} - V_{\min}$ 须大于 10~15 m/s（或 $\ge 0.25\,V_{s,\text{fw}}$），保证单发降功率或突风扰动下具备无失速退回悬停或加速入巡航的双向安全裕度。",
        r"Maisel et al. (NASA SP-2000-4517) XV-15 Conversion Corridor；Ducard & Allenspach (AST, 2021)。",
    ),
    _card(
        "CARD-OVR-009",
        "overall_design",
        "vertiport_obstacle_climb_gradient",
        "起降场（Vertiport）净空障碍物限制面与越障爬升梯度方程",
        "起降场净空与越障爬升梯度约束",
        "FAA EB 105A / EASA PTS-VPT-DSN / 民航垂直起降场技术规范",
        r"离场起始爬升段越障净爬升梯度 $\gamma_c$ 与所需最小剩余功率裕度耦合关系为：$$\tan\gamma_c = \frac{V_{\text{ROC}}}{V_h} \ge \tan\gamma_{\text{OLS}} + \frac{\Delta h_m}{d_{\text{obs}}}, \quad V_{\text{ROC}} = \eta_{\text{tot}}\frac{P_{\text{avail}} - P_{\text{level}}(V)}{W}$$",
        r"$\gamma_c$ 为实际航迹爬升角（rad），$V_{\text{ROC}}$ 为垂直爬升率（m/s），$V_h$ 为计风水平地速（m/s），$\tan\gamma_{\text{OLS}}$ 为起降场进离场障碍物限制面（OLS）基准坡度（无量纲），$\Delta h_m$ 为障碍物垂直安全净空（m），$d_{\text{obs}}$ 为水平距离（m），$P_{\text{avail}}, P_{\text{level}}$ 为可用与平飞需用功率（W）。",
        r"城市高密度楼宇起降场 OLS 坡度常达 8%~12.5%（4.6°~7.1°），显著陡于传统跑道的 2.4%~3.3%。审定类载人 eVTOL 在关键动力单元失效（OEI）及高温高原工况下，离场过渡路径仍须保持正爬升梯度 $\ge 2.5\%\sim 4.5\%$ 且垂直净空 $\Delta h_m \ge 10.7\text{ m}$（35 ft）。",
        r"EASA《PTS-VPT-DSN》Vertiport Design Specifications；FAA Engineering Brief No. 105A。",
    ),
    _card(
        "CARD-OVR-010",
        "overall_design",
        "payload_range_sensitivity_growth_factor",
        "纯电航空器起飞总重增长因子 GF 与商载-航程灵敏度导数",
        "商载航程灵敏度与总重增长因子",
        "Raymer《Aircraft Design: A Conceptual Approach》/ Torenbeek《Synthesis of Subsonic Airplane Design》",
        r"固定任务剖面下商载或死重增量引起的总重放大因子 $GF$ 与固定总重下的商载-航程偏导数为：$$GF = \frac{\partial m_{\text{MTOW}}}{\partial m_{\text{pay}}} = \frac{1}{1 - f_{e,\text{nb}} - f_{\text{batt}}}, \quad \frac{\partial R}{\partial m_{\text{pay}}} = -\frac{3.6\,e_{\text{usable}}\eta_{\text{tot}}(L/D)}{g_0\,m_{\text{MTOW}}}$$",
        r"$GF$ 为总重增长因子（无量纲），$m_{\text{MTOW}}, m_{\text{pay}}$ 为最大起飞质量与商载（kg），$f_{e,\text{nb}}$ 为非电池空重比，$f_{\text{batt}}$ 为电池质量分数，$R$ 为设计航程（km），$e_{\text{usable}}$ 为电池可用比能量（Wh/kg）。",
        r"要求子系统质量分数邻域近似不变且 $f_{e,\text{nb}} + f_{\text{batt}} < 1$。纯电 eVTOL 常见 $f_{e,\text{nb}} \approx 0.52,\ f_{\text{batt}} \approx 0.30$，得 $GF \approx 5.56$，即结构死重每超重 1 kg 需放大全机总重 5.56 kg，故复材减重具有极高全局杠杆收益。",
        r"Raymer《Aircraft Design: A Conceptual Approach》6th Ed. Section 19.3 Weight Sensitivity。",
    ),
    _card(
        "CARD-OVR-011",
        "overall_design",
        "wing_loading_stall_speed_coupling",
        "翼载荷 W/S、最大升力系数与巡航/失速速度耦合设计准则",
        "翼载荷与失速速度耦合设计准则",
        "Anderson《Aircraft Performance and Design》/ AC-92-AA-2024-02",
        r"机翼平飞失速速度与纯电远航最优翼载荷的定量耦合关系为：$$V_s = \sqrt{\frac{2(W/S)}{\rho C_{L,\max}}}, \quad \left(\frac{W}{S}\right)_{\text{opt}} = \frac{1}{2}\rho_{\text{cr}} V_{\text{cr}}^2 \sqrt{\frac{\pi AR e C_{D0}}{3}}$$",
        r"$V_s$ 为无动力气动失速速度（m/s），$W/S$ 为翼载荷（N/m²），$\rho, \rho_{\text{cr}}$ 为当地与巡航高度空气密度（kg/m³），$C_{L,\max}$ 为全机三维最大升力系数（无增升襟翼取 1.25~1.50，单缝襟翼取 1.7~2.1），$V_{\text{cr}}$ 为巡航真空速（m/s），$AR$ 为展弦比，$e$ 为奥斯瓦尔德效率因子。",
        r"跑道起降固定翼受接地速度限制，$W/S$ 常取 150~800 N/m²；复合翼与倾转旋翼摆脱跑道滑跑限制，可将 $W/S$ 提至巡航减阻最优区（1200~2400 N/m²），但须校核转换走廊下界 $V_{\min} \ge 1.2\,V_s$ 时过渡电耗不超预算且应急迫降速度可控。",
        r"Anderson《Aircraft Performance and Design》Ch. 5；民航局 AC-92-AA-2024-02 中型无人机适航标准。",
    ),
    _card(
        "CARD-OVR-012",
        "overall_design",
        "disk_loading_specific_power_tradeoff",
        "悬停盘载荷 DL 与理想比功率、下洗射流速度耦合选型准则",
        "悬停盘载荷与比功率及下洗速度选型",
        "Leishman《Principles of Helicopter Aerodynamics》/ NASA UAM Concept Studies",
        r"地面投影盘载荷与悬停功率载荷（单位功率升力）及远场收缩尾流下洗速度的耦合方程为：$$DL = \frac{W}{A_{\text{proj}}}, \quad \frac{W}{P_{\text{hov,shaft}}} = \frac{FM}{\kappa_{\text{eff}}}\sqrt{\frac{2\rho}{DL_{\text{iso}}}}, \quad w_{\infty} = 2 v_i = \sqrt{\frac{2\,DL}{\rho}}$$",
        r"$DL$ 为地面投影盘载荷（N/m²），$A_{\text{proj}}$ 为旋翼地面投影总面积（m²，共轴双桨只计单层投影面积），$W/P_{\text{hov,shaft}}$ 为悬停功率载荷（N/W），$FM$ 为悬停品质因数，$\kappa_{\text{eff}}$ 为干扰修正因子，$w_{\infty}$ 为充分发展远场下洗滑流速度（m/s）。",
        r"低盘载荷可降低悬停比功率与地面吹袭风速，但增大旋翼直径、桨重与巡航废阻。工程选型谱系：大直径多旋翼 $DL \approx 100\sim 250\text{ N/m}^2$；复合翼载人 eVTOL 250~480 N/m²；倾转旋翼 450~800 N/m²；涵道风扇 $>1200\text{ N/m}^2$。当 $DL > 500\text{ N/m}^2$ 时海平面远场下洗超 28.6 m/s，须加强起降场人员防护。",
        r"Leishman《Principles of Helicopter Aerodynamics》2nd Ed. Section 2.3 & Fig. 2.6。",
    ),
    _card(
        "CARD-OVR-013",
        "overall_design",
        "hybrid_electric_degree_of_hybridization",
        "串联/并联混合电推进系统功率混合度 H_P 与能量混合度 H_E 定尺方程",
        "混合电推进功率与能量混合度定尺",
        "Finger, Braun & Bil《Progress in Aerospace Sciences》/ 分布式混合电推进准则",
        r"油电/氢电混合推进采用双无量纲混合度表征动力拓扑，全任务储能系统总质量方程为：$$H_P = \frac{P_{\text{em}}}{P_{\text{tot}}}, \quad H_E = \frac{E_{\text{batt}}}{E_{\text{batt}} + E_{\text{fuel}}\eta_g}, \quad m_e = \frac{1000 E_{\text{tot}} H_E}{e_{\text{usable}}} + \frac{3.6\times 10^6 E_{\text{tot}}(1 - H_E)}{\text{LHV}\,\eta_{\text{th}}\eta_g}$$",
        r"$H_P, H_E \in [0,1]$ 为功率混合度与轴端能量混合度，$P_{\text{em}}, P_{\text{tot}}$ 为电机与推进总峰值功率（kW），$E_{\text{tot}}$ 为全任务电能量需求（kWh），$\text{LHV}$ 为燃料低热值（煤油 $4.31\times 10^7\text{ J/kg}$，氢 $1.20\times 10^8\text{ J/kg}$），$\eta_{\text{th}}, \eta_g$ 为热机与发电机效率。",
        r"串联混动推进轴全由电机驱动（$H_P=1$），发电组按巡航均功定尺工作于高效区，垂直起降尖峰缺口 $\Delta P = P_h - P_{\text{gen}}$ 由高功率锂电池削峰填谷。航程超 250~400 km 时混电总储能质量显著低于纯锂电方案。",
        r"Finger et al. (2020) Hybrid-Electric Aircraft Sizing；朱炳杰等《航空学报》2022。",
    ),
    _card(
        "CARD-OVR-014",
        "overall_design",
        "wetted_area_parasite_drag_buildup",
        "全机浸润面积比与部件累积零升阻力系数 C_D0 估算准则",
        "全机浸润面积与零升阻力部件累积法",
        "Raymer《Aircraft Design: A Conceptual Approach》Ch. 12 Aerodynamics",
        r"亚音速无人机与 eVTOL 全机零升寄生阻力系数由部件表面摩擦、形状干扰与外露停转附件废阻叠加计算：$$C_{D0} = \frac{1}{S_w}\sum_{i=1}^{N_c} C_{f,i}\,FF_i\,Q_i\,S_{\text{wet},i} + \frac{\sum (D/q)_{\text{prot}}}{S_w}, \quad C_{f,\text{turb}} = \frac{0.455}{\left(\log_{10} Re_L\right)^{2.58}}$$",
        r"$C_{D0}$ 为基于参考翼面积 $S_w$（m²）的全机零升阻力系数，$C_{f,i}$ 为平板摩阻系数，$FF_i$ 为形状因子（机翼 1.15~1.35，机身 1.10~1.28），$Q_i$ 为气动干扰因子（1.0~1.3），$S_{\text{wet},i}$ 为浸润面积（m²），$(D/q)_{\text{prot}}$ 为固定起落架、机臂支杆及停转升力桨等效废阻面积（m²）。",
        r"工程基准：收放起落架倾转旋翼 $C_{D0} \approx 0.022\sim 0.032$；带外露八旋翼支杆、短舱与固定滑撬的复合翼，附加废阻占全机 $C_{D0}$ 达 30%~45%，使总 $C_{D0}$ 增至 0.038~0.058。双叶停转升力桨须顺桨锁死对准来流，将废阻压至横向停桨的 1/5 以下。",
        r"Raymer《Aircraft Design: A Conceptual Approach》6th Ed. Section 12.5 Component Buildup Method。",
    ),
    _card(
        "CARD-OVR-015",
        "overall_design",
        "max_lift_to_drag_optimal_speeds",
        "抛物线极曲线最大升阻比 (L/D)_max 与有利/远航速度准则",
        "最大升阻比与有利及远航速度方程",
        "Anderson《Introduction to Flight》/ Raymer《Aircraft Design》",
        r"抛物线极曲线 $C_D = C_{D0} + K C_L^2$ 下，纯电巡航最大航程速度与最大航时速度方程为：$$\left(\frac{L}{D}\right)_{\max} = \frac{1}{2\sqrt{C_{D0} K}}, \quad V_{\text{mr}} = \sqrt{\frac{2(W/S)}{\rho}\sqrt{\frac{K}{C_{D0}}}}, \quad V_{\text{me}} = 3^{-1/4} V_{\text{mr}} \approx 0.7598\,V_{\text{mr}}$$",
        r"$(L/D)_{\max}$ 为最大升阻比，$C_{D0}$ 为零升阻力系数，$K=1/(\pi AR e)$ 为诱导阻力因子，$V_{\text{mr}}$ 为静风远航真空速（m/s，对应 $C_{D,i}=C_{D0}$），$V_{\text{me}}$ 为螺旋桨有利留空真空速（m/s，对应 $C_{D,i}=3 C_{D0}$）。",
        r"适用于 $M < 0.5$ 无激波附着流区。遇逆风 $V_{\text{hw}} > 0$ 时最优远航速度应高于静风 $V_{\text{mr}}$（满足 $\mathrm{d}P/\mathrm{d}V = P/(V - V_{\text{hw}})$）；监控中继盘旋任务飞 $V_{\text{me}}$，城际点对点运输飞 $V_{\text{mr}}$ 或 Carson 经济速度 $1.316\,V_{\text{mr}}$。",
        r"Anderson《Aircraft Performance and Design》Ch. 5；Carson (AIAA, 1980)。",
    ),
    _card(
        "CARD-OVR-016",
        "overall_design",
        "takeoff_ground_roll_sizing",
        "固定翼与短距起降（eSTOL）无人机起飞地面滑跑距离闭式估算",
        "固定翼与短距起降滑跑距离方程",
        "Anderson《Aircraft Performance and Design》/ Roskam《Airplane Design》",
        r"按均方根速度 $0.707\,V_{\text{LOF}}$ 处净加速度近似，轮式起飞地面滑跑距离闭式方程为：$$S_G = \frac{1.44\,(W/S)}{g_0 \rho C_{L,\max}\left[\bar{T}/W - \mu_r - \frac{0.72}{C_{L,\max}}\left(C_{D0} + K_{\text{GE}} C_{L,r}^2 - \mu_r C_{L,r}\right)\right]}$$",
        r"$S_G$ 为水平硬化跑道滑跑距离（m），离地速度 $V_{\text{LOF}} = 1.1\,V_{s,\text{TO}}$（m/s），$W/S$ 为翼载荷（N/m²），$g_0=9.80665\text{ m/s}^2$，$\rho$ 为机场密度（kg/m³），$C_{L,\max}$ 为起飞构型最大升力系数，$\bar{T}$ 为平均推力（N），$\mu_r$ 为摩擦系数（沥青 0.03~0.04，草地 0.08~0.10），$K_{\text{GE}}$ 为地效诱导因子。",
        r"高原高温机场因 $\rho$ 下降使 $S_G$ 按 $1/\rho$ 显著拉长；短距起降（eSTOL）货运无人机通过机翼前缘分布式螺旋桨吹气滑流将等效 $C_{L,\max}$ 提升至 3.5~5.0，可将 $S_G$ 压缩至 50~100 m 以内。",
        r"Anderson《Aircraft Performance and Design》Section 6.7；AC-92-AA-2024-02。",
    ),
    _card(
        "CARD-OVR-017",
        "overall_design",
        "coordinated_turn_radius_load_factor",
        "水平定常协调盘旋载荷因子、最小转弯半径与盘旋失速速度方程",
        "协调盘旋过载与最小转弯半径准则",
        "Phillips《Mechanics of Flight》/ Anderson《Aircraft Performance and Design》",
        r"零侧滑水平定常协调转弯的滚转坡度、法向过载系数、转弯半径及盘旋失速速度耦合方程为：$$n = \frac{L}{W} = \frac{1}{\cos\phi}, \quad R_{\text{turn}} = \frac{V^2}{g_0\sqrt{n^2 - 1}} = \frac{V^2}{g_0\tan\phi}, \quad V_{s,\text{turn}} = V_{s,1g}\sqrt{n}$$",
        r"$n$ 为法向机动载荷因子（无量纲），$\phi$ 为机体滚转坡度角（rad 或 °），$V$ 为真空速（m/s），$R_{\text{turn}}$ 为水平盘旋半径（m），$g_0=9.80665\text{ m/s}^2$，$V_{s,1g}$ 为平飞 $1g$ 失速速度（m/s），$V_{s,\text{turn}}$ 为坡度 $\phi$ 下的盘旋失速速度（m/s）。",
        r"城市低空航路转弯与电子围栏规避轨迹规划核心约束：$\phi=45^\circ$ 时 $n=1.414,\ V_{s,\text{turn}}=1.189\,V_{s,1g}$；$\phi=60^\circ$ 时 $n=2.0,\ V_{s,\text{turn}}=1.414\,V_{s,1g}$，诱导阻力增至平飞的 $n^2=4$ 倍。最小转弯半径受结构限制过载 $n_{\max}$、可用推力与机动角点速度 $V^* = V_{s,1g}\sqrt{n_{\max}}$ 共同限制。",
        r"Anderson《Aircraft Performance and Design》Section 6.10 Turning Flight and V-n Diagram。",
    ),
    _card(
        "CARD-OVR-018",
        "overall_design",
        "vertiport_d_value_tlof_fato_sizing",
        "垂直起降场航空器基准尺寸 D 值与 TLOF/FATO 场地兼容定尺准则",
        "垂直起降场D值与场地几何包线准则",
        "EASA PTS-VPT-DSN / FAA EB 105A / MH 5013 民用直升机场规范",
        r"eVTOL 与大型多旋翼总体几何包络与城市起降场（Vertiport）机位尺寸兼容判据为：$$D_{\text{ref}} = 2\max_{\mathbf{p} \in \Omega_{\text{veh}}} \|\mathbf{p}_{xy} - \mathbf{p}_0\|_2, \quad D_{\text{TLOF}} \ge 0.83\,D_{\text{ref}}, \quad D_{\text{FATO}} \ge 1.5\,D_{\text{ref}}, \quad D_{\text{SA}} \ge 2.0\,D_{\text{ref}}$$",
        r"$D_{\text{ref}}$ 为旋翼旋转状态（含桨尖与翼尖）最小外接圆直径即基准 $D$ 值（m），$D_{\text{TLOF}}$ 为接地和离地区最小特征尺寸（m，亦须 $\ge 1.0\,D_{\text{UCW}}$ 起落架轮距），$D_{\text{FATO}}$ 为最终进近和起飞区最小尺寸（m，常取 $1.5\sim 2.0\,D_{\text{ref}}$），$D_{\text{SA}}$ 为安全区外包尺寸（m）。",
        r"城市楼顶停机坪与既有直升机场（典型设计 $D \le 15\text{ m}$）兼容性直接约束 eVTOL 翼展与桨盘布局：主流 4~6 座载人 eVTOL（如 AE200、Joby S4）普遍将外接圆严格控制在 $D_{\text{ref}} \le 14.5\sim 15.0\text{ m}$ 以内，并校核起落架接地压强满足楼顶甲板集中载荷限值。",
        r"EASA《PTS-VPT-DSN》Chapter C Physical Characteristics；FAA Engineering Brief 105A。",
    ),
    _card(
        "CARD-OVR-019",
        "overall_design",
        "landing_gear_turnover_stroke_sizing",
        "起落架纵向擦尾角、侧向防倾覆角与缓冲行程总体布置准则",
        "起落架防侧翻角与缓冲行程布置准则",
        "Currey《Aircraft Landing Gear Design: Principles and Practices》(AIAA)",
        r"起落架相对最高重心的防侧翻角 $\psi_{\text{to}}$ 与着陆冲击最小垂直缓冲行程 $S_{\text{st}}$ 方程为：$$\tan\psi_{\text{to}} = \frac{h_{CG}}{d_{\perp}} \le \tan\psi_{\max}, \quad S_{\text{st}} \ge \frac{V_{\text{sink}}^2}{2 g_0 \left(\eta_s n_g - k_L\right)}$$",
        r"$\psi_{\text{to}}$ 为侧翻角（°），$h_{CG}$ 为最高重心离地高（m），$d_{\perp}$ 为重心投影至前主支撑连线垂直距（m），$V_{\text{sink}}$ 为最大着陆下沉率（2.0~3.05 m/s），$\eta_s$ 为吸能效率（油气式 0.75~0.85，复材弓形撬 0.45~0.55），$n_g$ 为着陆过载（2.5~3.5），$k_L=L_{\text{land}}/W \in [0.67, 1.0]$。",
        r"防倾覆与净空准则：1）侧翻角 $\psi_{\text{to}} \le 55^\circ\sim 60^\circ$（斜坡与强侧风要求 $\le 50^\circ$）；2）主轮位于后重心后方夹角 15°~20° 防坐尾，擦尾角大于失速仰角 2°~3°；3）缓冲器全压缩态桨尖离地净空仍须 $\ge 0.18\sim 0.30\text{ m}$。",
        r"Currey《Aircraft Landing Gear Design: Principles and Practices》AIAA Ch. 3 & Ch. 5。",
    ),
    _card(
        "CARD-OVR-020",
        "overall_design",
        "direct_operating_cost_energy_intensity",
        "低空货运无人机与载人 eVTOL 吨座公里比能耗与直接运行成本模型",
        "吨座公里比能耗与直接运行成本模型",
        "NASA UAM Market & Economics Study / 低空经济商业化总体评估准则",
        r"衡量构型商业经济性的充电端商载比能耗 $\text{SEC}$ 与单航次直接运行成本 $\text{DOC}$ 分解方程为：$$\text{SEC} = \frac{E_{\text{tot}}}{\eta_c m_{\text{pay}} R}, \quad \text{DOC} = c_e\frac{E_{\text{tot}}}{\eta_c} + \frac{C_{\text{pack}}}{N_{\text{life}}}\frac{E_{\text{tot}}}{E_{\text{pack}}} + c_{\text{fix}} t_b + C_{\text{vp}}$$",
        r"$\text{SEC}$ 为商载比能耗（kWh/(kg·km)），$E_{\text{tot}}$ 为航次耗能（kWh），$\eta_c$ 为充电效率（0.88~0.93），$C_{\text{pack}}$ 为整包替换费（元），$N_{\text{life}}$ 为至 80%~85% SOH 退役的等效满放循环次数，$c_{\text{fix}}$ 为维保折旧保险机组小时费率，$t_b$ 为轮挡时间（h），$C_{\text{vp}}$ 为起降费。",
        r"电推进低空装备成本特征：电费占 DOC 常不足 5%~8%，而高倍率起降造成的锂电池摊销折旧（第二项）高达变动成本的 25%~45%。将悬停峰值倍率从 4C 降至 2.5C 并限 $\text{DoD} \le 80\%$，可使 $N_{\text{life}}$ 从 600 次增至 1500 次以上，显著降低吨公里成本。",
        r"Bills, Sripad & Viswanathan (CMU, 2020) Electric Aircraft Battery Economics；NASA UAM Study。",
    ),
    _card(
        "CARD-OVR-021",
        "overall_design",
        "headwind_ground_speed_reserve_sizing",
        "低空风场航线地速闭合条件与返航临界点（PNR）航程包线准则",
        "逆风地速闭合与返航临界点航程准则",
        "ICAO Annex 6 / CCAR-92 运行规则 / 航空领航与任务规划准则",
        r"持续风场下有效地面速度闭合及考虑逆风往返的不落地返航临界点（PNR）距离方程为：$$V_g = \sqrt{V_{\text{TAS}}^2 - V_{w\perp}^2} - V_{w\parallel}, \quad t_u = \frac{E_{\text{usable}}}{P_c} - \frac{t_{\text{res}}}{60}, \quad R_{\text{PNR}} = t_u\frac{V_{g,1} V_{g,2}}{V_{g,1} + V_{g,2}}$$",
        r"$V_g$ 为有效地面速度（km/h），$V_{\text{TAS}}$ 为巡航真空速，$V_{w\parallel}, V_{w\perp}$ 为逆风与正侧风分量，$t_u$ 为扣除起降过渡与备份时间 $t_{\text{res}}$（min）后的净巡航时间（h），$V_{g,1}, V_{g,2}$ 为去返程地速，$R_{\text{PNR}}$ 为最远安全返航半径（km）。",
        r"总体定尺红线：须满足 $V_{\text{TAS}} > \sqrt{V_{w\perp}^2 + V_{w\parallel}^2}$（纯逆风下 $V_{\text{TAS}} > V_{\text{hw}}$，否则 $V_g \le 0$ 无法闭合）。低空 100~300 m 常见 8~12 m/s 季风，设计巡航真空速应不低于最大任务抗风风速的 2.2~2.5 倍。",
        r"CCAR-92部运行能量储备要求；GB/T 38930-2020 轻小型无人机抗风性要求。",
    ),
]


# ==============================================================================
# 2. AERODYNAMICS (CARD-AER-001 ~ CARD-AER-021, 21 cards)
# ==============================================================================

AERODYNAMICS_CARDS: list[dict[str, str]] = [
    _card(
        "CARD-AER-001",
        "aerodynamics",
        "isa_atmosphere_sutherland_viscosity",
        "ISA 对流层/同温层标准大气模型与 Sutherland 动力黏度方程",
        "ISA标准大气与Sutherland黏度方程",
        "ISO 2533:1975 国际标准大气 / Anderson《Fundamentals of Aerodynamics》",
        r"计及温差 $\Delta T_{\text{ISA}}$ 的标准大气状态与 Sutherland 空气动力黏度方程为：$$T = T_{\text{ISA}}(h) + \Delta T_{\text{ISA}}, \quad \rho = \frac{p(h)}{R_{\text{gas}} T}, \quad a = \sqrt{\gamma R_{\text{gas}} T}, \quad \mu = 1.716\times 10^{-5}\left(\frac{T}{273.15}\right)^{1.5}\frac{383.55}{T + 110.4}$$",
        r"$h$ 为海拔（m）；对流层（$h \le 11\text{ km}$）$T_{\text{ISA}}=288.15-0.0065 h$（K），$p=101325(1-0.0065 h/288.15)^{5.255876}$（Pa）；同温层 $T_{\text{ISA}}=216.65\text{ K}$；$R_{\text{gas}}=287.053\text{ J/(kg·K)}$，$\gamma=1.4$，$\rho$ 为密度（kg/m³），$a$ 为音速（m/s），$\mu$ 为黏度（Pa·s）。",
        r"高原高温（海拔 4000 m 且 ISA+20°C）使密度 $\rho$ 较海平面 1.225 kg/m³ 降约 38%，旋翼悬停理想功率按 $\rho^{-1/2}$ 增约 27%、失速真空速增大且风冷恶化，是高原低空装备首要校核工况。",
        r"ISO 2533:1975 Standard Atmosphere；Anderson《Fundamentals of Aerodynamics》6th Ed. Ch. 1 & 15。",
    ),
    _card(
        "CARD-AER-002",
        "aerodynamics",
        "actuator_disk_hover_momentum",
        "单旋翼悬停一维激盘动量理论（Actuator Disk）与诱导速度方程",
        "单旋翼悬停动量理论与诱导速度",
        "Leishman《Principles of Helicopter Aerodynamics》(2nd Ed., Ch. 2)",
        r"无黏不可压定常轴对称激盘模型下，悬停旋翼盘面诱导速度 $v_h$、远场尾流速度 $w_\infty$ 与孤立无干扰理想诱导功率 $P_{\text{id,iso}}$ 为：$$v_h = \sqrt{\frac{T}{2\rho A}}, \quad w_\infty = 2 v_h, \quad P_{\text{id,iso}} = T v_h = \frac{T^{3/2}}{\sqrt{2\rho A}}$$",
        r"$T$ 为旋翼悬停总拉力（N，无下载荷时等于重力 $W$），$\rho$ 为空气密度（kg/m³），$A = N_r\pi R^2$ 为平面无重叠独立旋翼总桨盘面积（m²），$v_h$ 为桨盘平面轴向诱导下洗速度（m/s），$P_{\text{id,iso}}$ 为热力学理论最小诱导气动功率（W）。",
        r"动量守恒与能量守恒联合决定远场充分发展滑流截面必收缩为桨盘面积的一半（$A_\infty = A/2$）。该式给出升力推进器悬停气动功率的物理下限；实际轴功率还须计入桨叶黏性型阻、非均匀入流、叶尖涡损失与旋翼间气动干扰。",
        r"Leishman《Principles of Helicopter Aerodynamics》2nd Ed. Section 2.2 Eq. (2.11)-(2.16)。",
    ),
    _card(
        "CARD-AER-003",
        "aerodynamics",
        "coaxial_rotor_interference_leishman",
        "Leishman 上下共轴双桨尾流收缩与诱导功率干扰因子 κ_coax 方程",
        "共轴双桨尾流收缩与诱导干扰方程",
        "Leishman《Principles of Helicopter Aerodynamics》(2nd Ed., Section 2.15)",
        r"上下共轴反转双桨共享流管，地面投影面积 $A_{\text{proj}}$ 与悬停轴功率耦合方程为：$$A_{\text{proj}} = \frac{N_r}{2}\pi R^2, \quad P_{\text{hov}} = \frac{\kappa_{\text{coax}}}{FM}\frac{W^{3/2}}{\sqrt{2\rho(N_r\pi R^2)}} = \frac{\kappa_{\text{coax}}}{\sqrt{2}\,FM}\frac{W^{3/2}}{\sqrt{2\rho A_{\text{proj}}}}$$",
        r"$N_r$ 为旋翼总数（共轴必为偶数，如 X8 构型 $N_r=8$，共 4 个投影圆），$R$ 为单桨半径（m），$A_{\text{proj}}$ 为地面物理投影总面积（m²），$\kappa_{\text{coax}}$ 为相对等拉力独立双桨的共轴诱导干扰因子，$FM$ 为单桨悬停品质因数。",
        r"严禁将 X8 共轴八桨当作平面独立八旋翼漏乘 $\kappa_{\text{coax}}$ 或翻倍投影面积！等扭矩配平下零间距极限 $\kappa_{\text{coax}} = \sqrt{2} \approx 1.4142$，完全收缩理论值 1.2808；轴向间距 $z/D \ge 0.18\sim 0.25$ 时工程常取 $\kappa_{\text{coax}} \in [1.22, 1.28]$。",
        r"Leishman《Principles of Helicopter Aerodynamics》2nd Ed. Section 2.15 Eq. (2.112)-(2.121)。",
    ),
    _card(
        "CARD-AER-004",
        "aerodynamics",
        "bemt_solidity_figure_of_merit",
        "叶素动量理论（BEMT）旋翼几何实度 σ 与悬停品质因数 FM 方程",
        "叶素动量理论实度与悬停品质因数",
        "Leishman《Principles of Helicopter Aerodynamics》/ Johnson《Rotorcraft Aeromechanics》",
        r"计入径向叶素型阻与非均匀下洗修正，旋翼实度 $\sigma$、悬停功率系数 $C_P$ 及品质因数 $FM$ 闭式方程为：$$\sigma = \frac{N_b c_{0.75}}{\pi R}, \quad C_P = \frac{\kappa_i C_T^{3/2}}{\sqrt{2}} + \frac{\sigma C_{d0}}{8}, \quad FM = \frac{C_T^{3/2}/\sqrt{2}}{\kappa_i C_T^{3/2}/\sqrt{2} + \sigma C_{d0}/8}$$",
        r"$\sigma$ 为旋翼实度，$N_b$ 为叶片数，$c_{0.75}$ 为 $0.75R$ 弦长（m），$R$ 为半径（m），$C_T = T/(\rho \pi R^2 V_{\text{tip}}^2)$ 为推力系数，$\kappa_i$ 为诱导损失因子（1.12~1.18），$C_{d0}$ 为翼型零升阻力系数（0.009~0.016），$FM \in (0,1)$ 为悬停品质因数。",
        r"峰值 $FM$ 出现在平均叶片升力系数 $\bar{C}_L = 6 C_T/\sigma \approx 0.55\sim 0.70$ 处。消费级小注塑桨 $FM \approx 0.52\sim 0.65$，经扭转与弦长优化的航空碳纤 eVTOL 旋翼 $FM \approx 0.70\sim 0.80$（物理上限约 0.85）。",
        r"Leishman《Principles of Helicopter Aerodynamics》2nd Ed. Section 2.7 & Ch. 3 BEMT。",
    ),
    _card(
        "CARD-AER-005",
        "aerodynamics",
        "forward_flight_rotor_power_decomposition",
        "多旋翼与直升机前飞总需用气动功率四分量分解方程",
        "前飞旋翼需用功率四分量分解",
        "Johnson《Helicopter Theory》/ Leishman《Principles of Helicopter Aerodynamics》Ch. 5",
        r"前进比 $\mu = V\cos\alpha_D / V_{\text{tip}}$ 下，旋翼前飞总轴功率分解为诱导、叶型、机身寄生与爬升四项之和：$$P_{\text{rotor}} = \kappa_{\text{fwd}} T v_i + \rho A V_{\text{tip}}^3 \frac{\sigma C_{d0}}{8}\left(1 + 4.65\mu^2\right) + \frac{1}{2}\rho V^3 f_e + W V_{\text{ROC}}$$",
        r"四项依次为诱导功率 $P_i$、型阻功率 $P_0$、机身废阻功率 $P_p$ 与爬升功率 $P_c$（W）；$V$ 为真空速（m/s），$\alpha_D$ 为桨盘前倾角（rad），$v_i$ 为 Glauert 前飞诱导速度（m/s），$\kappa_{\text{fwd}} \approx 1.15\sim 1.25$，$f_e = C_{D0} S_{\text{ref}}$ 为等效废阻面积（m²）。",
        r"旋翼机呈“马鞍形”功率曲线：低速前飞（$\mu \approx 0.08\sim 0.15$）入流流量大增使 $P_i$ 显著下降，出现最小功率续航速度；高速段（$\mu > 0.22$）寄生功率 $P_p \propto V^3$ 急剧发散，限制纯多旋翼经济巡航常不超过 60~90 km/h。",
        r"Leishman《Principles of Helicopter Aerodynamics》2nd Ed. Section 5.3 Eq. (5.29)-(5.38)。",
    ),
    _card(
        "CARD-AER-006",
        "aerodynamics",
        "advancing_blade_tip_mach_divergence",
        "前进桨叶叶尖马赫数 M_tip,adv 压缩性激波阻力发散判据",
        "前进叶尖马赫数与激波阻力发散判据",
        "Johnson《Rotorcraft Aeromechanics》(Cambridge Univ. Press) / 旋翼气动声学准则",
        r"悬停叶尖圆周速度与前飞叠加后的前行侧（$\psi = 90^\circ$）叶尖马赫数及激波发散判据为：$$V_{\text{tip}} = \frac{2\pi\,\text{RPM}}{60} R, \quad M_{\text{tip,hov}} = \frac{V_{\text{tip}}}{a}, \quad M_{\text{tip,adv}} = \frac{V_{\text{tip}} + V_c\cos\alpha_D}{a} < M_{dd}$$",
        r"$\text{RPM}$ 为转速（r/min），$R$ 为旋翼半径（m），$V_{\text{tip}}$ 为叶尖线速度（m/s），$V_c$ 为前飞真空速（m/s），$a = \sqrt{\gamma R_{\text{gas}} T}$ 为当地音速（m/s），$M_{\text{tip,hov}}, M_{\text{tip,adv}}$ 为悬停与前行叶尖马赫数，$M_{dd} \approx 0.78\sim 0.82$ 为阻力发散马赫数。",
        r"三级门限：1）绿区低噪（城市载人 eVTOL）：$M_{\text{tip,hov}} \in [0.42, 0.58],\ M_{\text{tip,adv}} < 0.65$（叶尖速 145~195 m/s）；2）黄区声学告警：$0.65 \le M_{\text{tip,adv}} < 0.78$；3）红区激波禁区：$M_{\text{tip,adv}} \ge 0.78$，出现局部激波、型阻暴增与高速脉冲噪声（HSI）。",
        r"Johnson《Rotorcraft Aeromechanics》Ch. 7 Compressibility；邓景辉《航空学报》2024。",
    ),
    _card(
        "CARD-AER-007",
        "aerodynamics",
        "low_reynolds_laminar_separation_bubble",
        "旋翼 75% 半径特征雷诺数与低雷诺数层流分离泡（LSB）转捩准则",
        "低雷诺数特征尺度与层流分离泡判据",
        "Mueller & DeLaurier《Annual Review of Fluid Mechanics》/ Lissaman 低雷诺数翼型理论",
        r"旋翼 $0.75R$ 代表剖面与机翼平均气动弦长雷诺数定义及低雷诺数最小型阻标度关系为：$$Re_{0.75} = \frac{\rho c_{0.75}\sqrt{(0.75\Omega R)^2 + V_c^2}}{\mu}, \quad Re_{\bar{c}} = \frac{\rho V_c\bar{c}}{\mu}, \quad C_{d,\min} \propto Re^{-0.5}\ (Re < 2\times 10^5)$$",
        r"$Re_{0.75}, Re_{\bar{c}}$ 为无量纲弦向雷诺数，$\rho$ 为空气密度（kg/m³），$\mu$ 为动力黏度（Pa·s），$c_{0.75}$ 为 $0.75R$ 处桨叶弦长（m），$\bar{c}$ 为机翼平均气动弦长（m），$\Omega$ 为旋翼角速度（rad/s），$V_c$ 为前飞速度（m/s）。",
        r"轻小型与高空无人机气动雷区：$Re < 7\times 10^4$ 时层流分离后无法再附，升阻比骤降；$7\times 10^4 \le Re \le 3\times 10^5$（告警线 $Re_{0.75} < 10^5$）形成层流分离泡（LSB），导致极曲线迟滞与压差阻力突增。该区间严禁套用 NACA 0015 等高雷诺数厚翼型，宜选 E387、SD7037、S1223 等薄弯翼型或贴促转捩粗糙带。",
        r"Lissaman (1983)《Low-Reynolds-Number Airfoils》Ann. Rev. Fluid Mech.；李广佳等《航空学报》2024。",
    ),
    _card(
        "CARD-AER-008",
        "aerodynamics",
        "finite_wing_lift_slope_oswald_efficiency",
        "三维有限翼展升力线斜率修正（Helmbold-Polhamus）与奥斯瓦尔德效率因子 e",
        "有限翼展升力线斜率与诱导阻力因子",
        "Anderson《Fundamentals of Aerodynamics》(6th Ed., Ch. 5) / Raymer Ch. 12",
        r"计及有限展弦比翼尖涡下洗及后掠角的全机三维升力线斜率 $C_{L\alpha}$ 与诱导阻力极曲线方程为：$$C_{L\alpha} = \frac{2\pi AR}{2 + \sqrt{4 + \frac{AR^2(1 - M^2)}{\eta_{\text{af}}^2}\left(1 + \frac{\tan^2\Lambda_{1/2}}{1 - M^2}\right)}}, \quad C_D = C_{D0} + \frac{C_L^2}{\pi AR e}$$",
        r"$AR = b^2/S_w$ 为机翼几何展弦比（无量纲），$M$ 为自由流马赫数，$\eta_{\text{af}} \approx 0.95$ 为二维翼型升力效率，$\Lambda_{1/2}$ 为半弦线后掠角（rad），$C_{L\alpha}$ 为三维升力线斜率（rad⁻¹），$e$ 为奥斯瓦尔德展向综合效率因子（无量纲）。",
        r"适用于 $AR \ge 2$ 亚音速直翼与后掠翼，精度优于仅适合大展弦比的经典 Prandtl 公式。直翼经验估算 $e = 1.78(1 - 0.045 AR^{0.68}) - 0.64$（典型 $e \in [0.75, 0.88]$）；复合翼机翼若串联多根升力桨纵梁破坏椭圆环量分布，$e$ 会退化 0.05~0.12，需用整流角片与翼梢小翼补偿。",
        r"Raymer《Aircraft Design: A Conceptual Approach》6th Ed. Eq. (12.6) & (12.48)；Anderson Ch. 5。",
    ),
    _card(
        "CARD-AER-009",
        "aerodynamics",
        "ground_effect_cheeseman_bennett",
        "旋翼近地悬停地面效应（IGE）Cheeseman-Bennett 推力增益公式",
        "地面效应Cheeseman-Bennett推力增益",
        "Cheeseman & Bennett (ARC R&M 3021, 1955) / Leishman Section 5.8",
        r"镜像涡源法推导的恒功率近地地面效应（IGE）相对无地效（OGE）推力增益与恒推力诱导功率折减方程为：$$\left(\frac{T_{\text{IGE}}}{T_{\text{OGE}}}\right)_{P} = \frac{1}{1 - \left(\frac{R}{4 z_g}\right)^2\frac{1}{1 + (\mu / \lambda_i)^2}}, \quad \left(\frac{P_{i,\text{IGE}}}{P_{i,\text{OGE}}}\right)_{T} \approx 1 - \left(\frac{R}{4 z_g}\right)^2$$",
        r"$T_{\text{IGE}}, T_{\text{OGE}}$ 为有地效与无地效旋翼拉力（N），$P_{i,\text{IGE}}, P_{i,\text{OGE}}$ 为对应诱导功率（W），$R$ 为旋翼半径（m），$z_g$ 为桨盘距刚性地面高度（m），$\mu$ 为前进比，$\lambda_i = v_i/V_{\text{tip}}$ 为入流比（悬停 $\mu=0$）。",
        r"理论适用域 $z_g/R \ge 0.5$（即 $z_g/D \ge 0.25$）：悬停 $z_g = R$ 时推力增益约 6.7%；$z_g/D \ge 2.0$ 时增益 $<0.4\%$ 可忽略。多旋翼或倾转旋翼多股尾流在机身下方对冲形成向上“喷泉流”，会产生下载荷跳变与姿态扰动，着陆高度环须防积分饱和。",
        r"Cheeseman & Bennett (1955) ARC R&M 3021；Leishman《Principles of Helicopter Aerodynamics》Eq. (5.69)。",
    ),
    _card(
        "CARD-AER-010",
        "aerodynamics",
        "dep_slipstream_high_lift_augmentation",
        "分布式电推进（DEP）机翼前缘滑流增升有效动压与等效升力系数模型",
        "分布式电推进滑流增升气动耦合模型",
        "Patterson, Derlaga & Borer (NASA Langley, AIAA 2016) / 黄俊《航空学报》2021",
        r"前缘分布式螺旋桨对浸润翼段产生轴向加速与迎角修正，有效速度与全翼等效升力系数为：$$V_{\text{eff}} = \sqrt{\left(V_\infty + k_s w_p \cos i_p\right)^2 + \left(k_s w_p \sin i_p\right)^2}, \quad C_{L,\text{DEP}} = C_{L,0}\left(1 - \eta_s + \eta_s\frac{V_{\text{eff}}^2}{V_\infty^2}\frac{\alpha_{\text{eff}}}{\alpha}\right)$$",
        r"$V_\infty$ 为来流速度（m/s），$w_p = \frac{1}{2}(-V_\infty + \sqrt{V_\infty^2 + 2 T_p/(\rho A_p)})$ 为桨盘诱导增量（m/s），$k_s \in [1.0, 2.0]$ 为滑流发展因子（弦区取 1.5~1.8），$i_p$ 为桨轴安装角，$\eta_s = S_{\text{blown}}/S_w$ 为浸润翼面积比，$C_{L,0}$ 为无滑流升力系数。",
        r"NASA X-57 前缘高升力 DEP 构型在起降时开启全部小桨（$\eta_s \approx 0.8$），可将有效最大升力系数从 1.6 倍增至 3.8~4.5，允许缩减机翼面积 40%~55% 以压降巡航摩阻；巡航段折叠小桨，仅由翼尖桨回收涡能。",
        r"Patterson et al. (NASA Langley, AIAA 2016-3922)；黄俊《航空学报》2021。",
    ),
    _card(
        "CARD-AER-011",
        "aerodynamics",
        "fwh_aeroacoustic_mach_scaling",
        "旋翼气动声学 Ffowcs Williams-Hawkings 方程远场声压级与马赫数标度律",
        "FW-H旋翼噪声分解与马赫数标度律",
        "Ffowcs Williams & Hawkings (1969) / Schmitz《Aeroacoustics of Rotorcraft》",
        r"基于 FW-H 方程，远场声功率由厚度噪声（$\propto M_{\text{tip}}^8$）与载荷噪声（$\propto M_{\text{tip}}^6$）主导，基频与标度律为：$$f_{\text{BPF}} = \frac{N_b\,\text{RPM}}{60}, \quad \Pi_{\text{load}} \propto \frac{\rho A V_{\text{tip}}^6 C_T^2}{a^3}, \quad \Delta\text{SPL} \approx 60\log_{10}\!\left(\frac{V_{\text{tip},2}}{V_{\text{tip},1}}\right)$$",
        r"$f_{\text{BPF}}$ 为叶片通过基频（Hz），$N_b$ 为叶片数，$\Pi_{\text{load}}$ 为偶极子载荷声功率（W），$M_{\text{tip}}=V_{\text{tip}}/a$ 为叶尖马赫数，$\Delta\text{SPL}$ 为定几何降速声压级降幅（dB，参考 $20\text{ }\mu\text{Pa}$）。",
        r"城市低空降噪准则：载人 eVTOL 采用大实度多叶（3~5 叶）、低叶尖速（150~180 m/s）及非均匀叶片相位调制分散谐波尖峰，可将 150 m 飞越噪声压制在 62~67 dBA 以内（比轻型直升机低约 15 dB）。",
        r"Ffowcs Williams & Hawkings (1969) Phil. Trans. R. Soc. A；Leishman Ch. 14。",
    ),
    _card(
        "CARD-AER-012",
        "aerodynamics",
        "vortex_ring_state_descent_boundary",
        "旋翼垂直与斜下降涡环状态（VRS）诱导流场失稳速度包线判据",
        "旋翼下降涡环状态VRS危险包线判据",
        "Johnson (NASA TP-2005-213467) / Leishman Section 2.4 Vertical Climb and Descent",
        r"旋翼轴向下降速度 $V_d$（向下为正）与悬停特征诱导速度 $v_h = \sqrt{T/(2\rho A)}$ 比值进入尾流回卷区时激盘假设失效，Wolkovitch-Peters 涡环危险包线为：$$0.7\,v_h \le V_d \le 2.0\,v_h \quad \land \quad V_{\text{horiz}} < 0.6\,v_h\ (\text{或 }\mu < 0.10)$$",
        r"$V_d$ 为垂直下降率（m/s，向下为正），$v_h$ 为当前高度与总重下的悬停诱导下洗速度（m/s），$V_{\text{horiz}}$ 为水平前飞速度分量（m/s），$\mu = V_{\text{horiz}}/V_{\text{tip}}$ 为前进比。",
        r"当垂直下降率接近下洗速度（尤以 $1.0\,v_h\sim 1.5\,v_h$ 核区）且无水平来流吹散时，桨尖涡在桨盘周围堆积回卷形成非定常涡环，触发升力骤降掉高、姿态剧烈抖振与功率反常激增。着陆轨迹铁律：纯垂直下降段严控 $V_d \le 0.5\,v_h$（常取 1.5~3.0 m/s），快速下高必须采用 $V_{\text{horiz}} \ge 1.2\,v_h$ 斜下降避开涡环区。",
        r"Johnson (NASA/TP-2005-213467) Vortex Ring State Model；Leishman Section 2.4.2。",
    ),
    _card(
        "CARD-AER-013",
        "aerodynamics",
        "ducted_fan_diffuser_thrust_augmentation",
        "涵道风扇（Ducted Fan）尾喷管扩散比 σ_d 与唇口吸力推力增强方程",
        "涵道风扇扩散比与推力增强动量理论",
        "Pereira (Univ. of Maryland, 2008) / Leishman Section 6.5 Ducted Fans",
        r"理想薄间隙涵道风扇抑制尾流收缩并产生唇口负压吸力，同转子面积 $A_r$ 下相对孤立开式旋翼的悬停拉力增益与功率折减比为：$$T_{\text{tot}} = T_{\text{rotor}} + T_{\text{duct}} = \rho A_e w_e^2, \quad \left(\frac{T_{\text{duct}}}{T_{\text{open}}}\right)_{P} = (2\sigma_d)^{1/3}, \quad \left(\frac{P_{\text{duct}}}{P_{\text{open}}}\right)_{T} = \frac{1}{\sqrt{2\sigma_d}}$$",
        r"$A_r$ 为涵道内转子盘面积（m²），$A_e$ 为涵道尾喷口面积（m²），$\sigma_d = A_e/A_r$ 为尾喷管面积扩散比（直筒涵道 $\sigma_d = 1.0$，扩张喷管 $\sigma_d \in [1.0, 1.25]$，过大则内壁分离），$w_e$ 为出口射流速度（m/s）。",
        r"直筒涵道（$\sigma_d=1.0$）同功率推力提高 $2^{1/3}=1.26$ 倍（唇口吸力占总推力 50%），同推力诱导功率降至 $70.7\%$。工程红线：1）叶尖间隙须严控在 $\delta_{\text{tip}}/R \le 0.5\%\sim 1.5\%$ 以防泄漏涡破坏唇口吸力；2）横风与前飞时上风唇口冲量阻力及抬头力矩大，$V > 25\text{ m/s}$ 时涵道结构死重易抵消悬停收益。",
        r"Leishman《Principles of Helicopter Aerodynamics》2nd Ed. Section 6.5.2 Eq. (6.36)-(6.45)。",
    ),
    _card(
        "CARD-AER-014",
        "aerodynamics",
        "prandtl_tip_loss_hyperbolic_twist",
        "Prandtl 叶尖损失因子 F(r) 与理想最小诱导功率双曲扭转律",
        "Prandtl叶尖损失因子与理想桨叶扭转律",
        "Glauert (1935) / Leishman《Principles of Helicopter Aerodynamics》Ch. 3",
        r"有限叶片数 $N_b$ 离散螺旋尾涡引起的径向叶尖升力衰减由 Prandtl 尖端损失函数 $F(\bar{r})$ 修正，悬停理想双曲几何扭转分布为：$$F(\bar{r}) = \frac{2}{\pi}\arccos\left[\exp\left(-\frac{N_b(1 - \bar{r})}{2\lambda(\bar{r})}\right)\right], \quad \theta_{\text{id}}(\bar{r}) = \frac{\theta_{\text{tip}}}{\bar{r}}$$",
        r"$\bar{r} = r/R \in (0, 1]$ 为无量纲径向站位，$N_b$ 为叶片数，$\lambda(\bar{r}) = (V_c + v_i)/V_{\text{tip}}$ 为当地入流比，$F(\bar{r}) \in (0, 1]$ 为动量环流折减系数（$\bar{r} \to 1$ 时 $F \to 0$），$\theta_{\text{id}}(\bar{r}), \theta_{\text{tip}}$ 为径向与叶尖桨叶安装角（rad）。",
        r"BEMT 迭代计入 $F(\bar{r})$ 可消除叶尖载荷奇异，三叶旋翼等效有效盘半径比 $B_{\text{eff}} \approx 0.96\sim 0.98$（诱导功率增约 4%~6%）。纯悬停多旋翼桨根尖负扭转差常取 18°~28°；倾转旋翼兼顾高前进比巡航工况，根尖扭转差须增至 35°~45° 以防巡航桨根产生负拉力。",
        r"Leishman《Principles of Helicopter Aerodynamics》2nd Ed. Section 3.3.6 Eq. (3.85)-(3.89)。",
    ),
    _card(
        "CARD-AER-015",
        "aerodynamics",
        "retreating_blade_stall_advance_ratio",
        "旋翼高速前飞后行桨叶反流区直径与动态失速前进比极限 μ_max",
        "后行桨叶反流区与动态失速前进比判据",
        "Johnson《Rotorcraft Aeromechanics》/ Leishman Ch. 5 & Ch. 9 Dynamic Stall",
        r"前飞旋翼后行侧（$\psi \in [180^\circ, 360^\circ]$）桨根圆形反流区边界与避免后行失速的最大叶片载荷系数 $C_T/\sigma$ 约束为：$$\bar{r}_{\text{rev}}(\psi) = -\mu\sin\psi, \quad \left(\frac{C_T}{\sigma}\right)_{\max} \approx \frac{C_{l,\max,\text{dyn}}}{6}\left(\frac{1 - \mu^2 + \frac{9}{4}\mu^4}{1 + \frac{3}{2}\mu}\right)\ (\mu \le 0.45)$$",
        r"$\mu = V\cos\alpha_D / V_{\text{tip}}$ 为桨盘前进比，$\bar{r}_{\text{rev}}$ 为反流圆无量纲径向边界（$\psi=270^\circ$ 处反流区直径为 $\mu R$），$C_T/\sigma$ 为叶片载荷系数，$C_{l,\max,\text{dyn}}$ 为翼型非定常动态失速最大升力系数。",
        r"随前飞速度升高（$\mu > 0.30\sim 0.38$），前行侧受激波马赫数 $M_{\text{tip}}(1+\mu) < 0.80$ 封顶，后行侧动压按 $(1-\mu)^2$ 萎缩，为配平滚转力矩后行桨被迫进入深动态失速并诱发剧烈交变疲劳载荷，将纯边条旋翼极速限制在 300~350 km/h；突破该极限需机翼复合卸载或倾转旋翼轴流巡航。",
        r"Leishman《Principles of Helicopter Aerodynamics》2nd Ed. Section 5.2 & Ch. 9 Dynamic Stall。",
    ),
    _card(
        "CARD-AER-016",
        "aerodynamics",
        "multirotor_planar_interference_download",
        "多旋翼相邻桨尖间隙气动干扰与机翼/机身垂直下载荷（Download）方程",
        "多旋翼平面干扰与机身下载荷损失",
        "McAlister et al. (NASA TM-2002-211411, XV-15 Download) / 多旋翼气动耦合准则",
        r"悬停尾流冲击下方机翼或机臂产生的垂直向下压差阻力 $\Delta W_{\text{DL}}$ 与所需毛推力放大关系为：$$\Delta W_{\text{DL}} \approx C_{D,\text{flat}}\,DL\,S_{\text{imp}}, \quad T_{\text{gross}} = \frac{W}{1 - f_{\text{DL}}}, \quad f_{\text{DL}} = \frac{\Delta W_{\text{DL}}}{T_{\text{gross}}}$$",
        r"$\Delta W_{\text{DL}}$ 为垂直下载荷（N），$C_{D,\text{flat}}$ 为横流钝体阻力系数（未偏襟翼机翼 1.15~1.45，圆管机臂 1.0~1.2，水滴流线管 0.25~0.40），尾流动压 $q_{\text{wake}} \approx DL$（Pa），$S_{\text{imp}}$ 为尾流投影内结构水平遮挡面积（m²），$f_{\text{DL}}$ 为下载荷损失分数。",
        r"设计控制准则：1）平面相邻旋翼桨尖净间隙须保持 $d_{\text{tip}}/D \ge 0.10\sim 0.15$，抑制叶尖涡互吸导致的额外 3%~6% 悬停功率损失与高频干涉噪声；2）倾转旋翼悬停时若机翼襟翼不偏转，$f_{\text{DL}}$ 达 9%~14%，悬停模态须将后缘襟翼下偏 60°~75° 以将 $f_{\text{DL}}$ 压降至 5%~7%。",
        r"McAlister et al. (NASA/TM-2002-211411) Tiltrotor Hover Download；王晓璐等《航空工程进展》2025。",
    ),
    _card(
        "CARD-AER-017",
        "aerodynamics",
        "mean_aerodynamic_chord_taper_ratio",
        "梯形机翼尖根弦比 λ、平均气动弦长 MAC 与展向气动中心闭式积分方程",
        "梯形机翼平均气动弦长与气动中心坐标",
        "Raymer《Aircraft Design: A Conceptual Approach》(6th Ed., Ch. 7)",
        r"梯形机翼（尖根比 $\lambda = c_t/c_r$）的平均气动弦长 $\bar{c}$、展向站位 $y_m$ 及四分之一弦气动中心纵向坐标 $x_{\text{ac}}$ 闭式解为：$$\bar{c} = \frac{2}{3} c_r \frac{1 + \lambda + \lambda^2}{1 + \lambda}, \quad y_m = \frac{b}{6}\frac{1 + 2\lambda}{1 + \lambda}, \quad x_{\text{ac}} = x_{r,0} + y_m\tan\Lambda_{\text{LE}} + 0.25\bar{c}$$",
        r"$c_r, c_t$ 为翼根与翼尖弦长（m），$\lambda \in [0, 1]$ 为尖根比，翼面积 $S_w = \frac{b}{2}(c_r + c_t)$（m²），$b$ 为翼展（m），$\bar{c}$ 为平均气动弦长（m），$y_m$ 为半翼气动中心展向距（m），$\Lambda_{\text{LE}}$ 为前缘后掠角（rad）。",
        r"亚音速直翼优选 $\lambda \in [0.40, 0.50]$（$\lambda \approx 0.45$ 时环量分布逼近理想椭圆翼且模具制造简便）。若 $\lambda < 0.30$，翼尖雷诺数低且局部升力系数偏高，易触发翼尖先失速与副翼反效，须设置 $-2^\circ\sim -4^\circ$ 翼尖负扭转（Washout）。",
        r"Raymer《Aircraft Design: A Conceptual Approach》6th Ed. Section 4.3 & 7.2。",
    ),
    _card(
        "CARD-AER-018",
        "aerodynamics",
        "prandtl_glauert_compressibility_correction",
        "高亚音速桨叶与机翼可压缩流 Prandtl-Glauert 压强及升力系数修正律",
        "亚音速Prandtl-Glauert可压缩性修正",
        "Anderson《Fundamentals of Aerodynamics》(6th Ed., Ch. 11)",
        r"亚音速无激波势流（$M_\infty < M_{\text{cr}}$）下，当地马赫数对二维翼型压力系数、升力线斜率及力矩系数的放大修正律为：$$\beta = \sqrt{1 - M_\infty^2}, \quad C_p = \frac{C_{p,0}}{\beta}, \quad c_{l\alpha}(M_\infty) = \frac{c_{l\alpha,0}}{\sqrt{1 - M_\infty^2}}, \quad c_m = \frac{c_{m,0}}{\beta}$$",
        r"$M_\infty = V_\infty/a_\infty$ 为当地相对马赫数，$\beta$ 为 Prandtl-Glauert 压缩因子，$C_{p,0}, c_{l\alpha,0}, c_{m,0}$ 为不可压极限（$M_\infty \to 0$）下的压力系数、二维升力线斜率（薄翼理论值 $2\pi\text{ rad}^{-1}$）与力矩系数。",
        r"旋翼与螺旋桨外段（$0.7R\sim 1.0R$）常处于 $M \in [0.45, 0.72]$ 强压缩区：如 $M = 0.65$ 时 $\beta = 0.760$，叶素升力线斜率较不可压值放大 31.6%。BEMT 漏计 $\beta$ 会显著低估外段气动载荷与叶根弯矩；逼近临界马赫数 $M_{\text{cr}}$（0.72~0.78）时须改用跨音速翼型极曲线。",
        r"Anderson《Fundamentals of Aerodynamics》6th Ed. Section 11.4 Prandtl-Glauert Rule。",
    ),
    _card(
        "CARD-AER-019",
        "aerodynamics",
        "high_alpha_post_stall_aerodynamics",
        "尾座式（Tail-Sitter）与倾转翼全迎角 [-π, π] 失速后气动混合建模方程",
        "尾座式与倾转翼大迎角失速后气动模型",
        "Beard & McLain《Small Unmanned Aircraft》(Princeton) / Selig 全周迎角实验",
        r"针对尾座式与倾转翼过渡段深失速大迎角区（$|\alpha| \in [15^\circ, 90^\circ]$），采用线化附着流与平板分离流 Sigmoid 加权混合方程：$$C_L(\alpha) = (1 - \sigma_b)(C_{L0} + C_{L\alpha}\alpha) + 2\sigma_b\operatorname{sgn}(\alpha)\sin^2\alpha\cos\alpha, \quad C_{D,\text{sep}} = C_{D,90^\circ}\sin^2\alpha$$",
        r"$\alpha \in [-\pi, \pi]$ 为剖面迎角（rad），$\sigma_b(\alpha) \in [0,1]$ 为以失速迎角 $\alpha_0$（12°~16°）为界的光滑切换函数，$C_{D,90^\circ}$ 为 90° 平板法向阻力系数（三维有限翼展取 1.18~1.35，二维取 1.98）。",
        r"尾座式垂直转平飞时迎角跨越 $90^\circ \to 0^\circ$，线性模型失效。工程准则：用螺旋桨滑流浸润内翼段提高动压，使局部合成有效迎角 $\alpha_e = \arctan(V_\infty\sin\alpha / (V_\infty\cos\alpha + w_p))$ 保持在 $|\alpha_e| \le 14^\circ$ 附着流区，抑制过渡掉高。",
        r"Beard & McLain《Small Unmanned Aircraft: Theory and Practice》Ch. 4 Eq. (4.9)-(4.11)。",
    ),
    _card(
        "CARD-AER-020",
        "aerodynamics",
        "blade_vortex_interaction_noise_criterion",
        "旋翼斜下降进近桨-涡干扰（BVI）脱体距离与降噪轨迹角判据",
        "旋翼斜下降桨涡干扰BVI噪声判据",
        "Schmitz《Aeroacoustics of Rotorcraft》/ Leishman Ch. 14 BVI Noise",
        r"进近斜下降期间后倾桨盘吐出的叶尖涡穿过后继桨叶旋转平面触发强脉冲声压，其幅值标度律与高噪进近角判据为：$$p'_{\text{BVI}} \propto \frac{\Gamma_v \rho V_{\text{rel}}}{h_{\text{miss}}^2 + r_c^2}, \quad \gamma_{\text{BVI,peak}} \approx \arctan\left(\frac{v_i}{V_{\text{app}}}\right) \in [5^\circ, 10^\circ]$$",
        r"$p'_{\text{BVI}}$ 为桨-涡切割脉冲声压幅值（Pa），$\Gamma_v \propto C_T V_{\text{tip}} R / N_b$ 为叶尖涡环量强度（m²/s），$V_{\text{rel}}$ 为切割相对速度（m/s），$h_{\text{miss}}$ 为涡核距桨盘垂直脱体距离（m），$r_c$ 为黏性涡核半径（m），$\gamma_{\text{BVI,peak}}$ 为最易诱发平行切割强噪声的进近下滑角。",
        r"传统 6°~8° 斜进近恰使进流抵消下洗速度导致 $h_{\text{miss}} \to 0$，噪声激增 8~15 dB。eVTOL 低噪进近策略：1）采用分段陡进近航迹（高空减速或 $\gamma > 12^\circ$ 快速下高再转垂直缓冲）使尾流远离桨盘；2）复合翼/多旋翼协同调配前后排桨盘倾角与转速，保持 $h_{\text{miss}}/c \ge 1.5$。",
        r"Leishman《Principles of Helicopter Aerodynamics》2nd Ed. Section 14.5 BVI Noise。",
    ),
    _card(
        "CARD-AER-021",
        "aerodynamics",
        "crosswind_gust_hover_aerodynamic_limit",
        "轻小型多旋翼悬停定常抗风倾角与极限抗风等级（GB/T 38930）校核方程",
        "多旋翼悬停抗风倾角与极限风速校核",
        "GB/T 38930-2020《民用轻小型无人机系统抗风性要求及试验方法》/ 多旋翼飞行力学",
        r"无翼多旋翼在水平定常风速 $V_w$ 中定点悬停时，迎风配平倾角 $\theta_{\text{trim}}$ 与旋翼总推力约束方程为：$$D_w = \frac{1}{2}\rho V_w^2 C_{D,b} S_f, \quad \theta_{\text{trim}} = \arctan\left(\frac{D_w}{W}\right), \quad T_{\text{tot}} = \sqrt{W^2 + D_w^2} \le \eta_m N_r T_{\max}$$",
        r"$V_w$ 为水平风速（m/s），$D_w$ 为机身与旋翼 H 力等效迎风总阻力（N），$C_{D,b} S_f$ 为迎风等效阻尼面积（m²），$\theta_{\text{trim}}$ 为逆风配平倾角（rad 或 °），$N_r$ 为旋翼数，$T_{\max}$ 为单桨最大持续推力（N），$\eta_m \in [0.75, 0.85]$ 为预留阵风姿态调节推力裕度系数。",
        r"对齐 GB/T 38930-2020 蒲福风级（5 级 8.0~10.7 m/s、6 级 10.8~13.8 m/s、7 级 13.9~17.1 m/s）：除总推重比 $\text{TWR} \ge 2.0\sim 2.5$ 外，还须满足稳态倾角 $\theta_{\text{trim}} \le \theta_{\max,\text{ctrl}} - 10^\circ$（飞控限幅常为 35°~45°），并保证下风侧电机叠加阵风配平力矩后不发生 100% 油门饱和。",
        r"GB/T 38930-2020《民用轻小型无人机系统抗风性要求及试验方法》；全权《多旋翼飞行器设计与控制》。",
    ),
]


# ==============================================================================
# 3. STRUCTURE & MATERIALS (CARD-STR-001 ~ CARD-STR-021, 21 cards)
# ==============================================================================

STRUCTURE_MATERIALS_CARDS: list[dict[str, str]] = [
    _card(
        "CARD-STR-001",
        "structure_materials",
        "vn_maneuver_pratt_gust_load_factor",
        "飞行 V-n 机动包线与 Pratt 离散突风载荷因子 Δn_g（含减缓因子 K_g）方程",
        "V-n机动包线与Pratt突风过载方程",
        "CCAR-23 / Lomax《Structural Loads Analysis for Commercial Aircraft》(AIAA)",
        r"纵向对称飞行限制过载由机动包线与 Pratt 余弦离散突风过载取大值确定：$$n_{\text{lim}} = \max\left(n_{\text{man}},\,1 + \Delta n_g\right), \quad \Delta n_g = \frac{K_g \rho_0 U_{de} V_{\text{EAS}} C_{L\alpha}}{2(W/S)}, \quad K_g = \frac{0.88\mu_g}{5.3 + \mu_g}, \quad \mu_g = \frac{2(W/S)}{\rho g_0 \bar{c} C_{L\alpha}}$$",
        r"$n_{\text{lim}}$ 为正限制过载，$\Delta n_g$ 为突风增量过载，$\rho_0=1.225\text{ kg/m}^3$，$U_{de}$ 为派生垂直突风速度（巡航 $V_C$ 取 15.24 m/s），$V_{\text{EAS}}$ 为当量空速（m/s），$C_{L\alpha}$ 为升力线斜率（rad⁻¹），$W/S$ 为翼载荷（N/m²），$\mu_g$ 为质量比，$K_g \in (0, 0.88)$ 为突风减缓因子。",
        r"常规固定翼机动限制过载取 $+3.8g / -1.5g$；当翼载荷 $W/S$ 偏低、巡航速度 $V_C$ 较高且大展弦比碳纤翼 $C_{L\alpha}$ 大时，$1 + \Delta n_g$ 易达 $+4.5g\sim +6.0g$ 反超机动过载，成为主翼根部主导载荷。",
        r"CCAR-23-R4 / AC-92-AA-2024-02 飞行载荷条款；Niu《Airframe Structural Design》Ch. 3。",
    ),
    _card(
        "CARD-STR-002",
        "structure_materials",
        "limit_vs_ultimate_load_safety_factor",
        "适航限制载荷（刚度级）与极限载荷（强度级 f_s=1.5 / 1.33）双级校核准则",
        "适航限制载荷刚度与极限载荷强度准则",
        "CCAR-25.301~305 / SC-21-002~006 / GB 42590-2023 第4.5条机械强度",
        r"航空结构弹性变形刚度与极限承载破坏须严格区分限制载荷与极限载荷双级基准：$$F_{\text{lim}} = n_{\text{lim}} F_{1g}, \quad F_{\text{ult}} = f_s F_{\text{lim}}, \quad \frac{\delta(F_{\text{lim}})}{L} \le 0.08, \quad MS = \frac{\sigma_{\text{allow}}}{\sigma(F_{\text{ult}})} - 1 \ge 0$$",
        r"$F_{1g}$ 为平飞或悬停基准载荷（N），$F_{\text{lim}}$ 为最大限制载荷（N），$f_s$ 为适航安全系数，$F_{\text{ult}}$ 为设计极限载荷（N），$\delta(F_{\text{lim}})$ 为限制载荷下的悬臂端挠度（m），$L$ 为半展长（m），$\sigma_{\text{allow}}$ 为折减许用强度（MPa），$MS$ 为强度安全裕度。",
        r"三大法定红线：1）弹性刚度用限制载荷 $F_{\text{lim}}$ 校核（无永久变形），破坏裕度 $MS \ge 0$ 用极限载荷 $F_{\text{ult}}$ 校核（保持 3 s 不破坏）；2）载人 eVTOL 与中大型审定类机强制取 $f_s = 1.50$；3）微轻小型机按强标 GB 42590-2023 底线不低于 $f_s = 1.33$。",
        r"CCAR-23.303 / SC-21-004 AEC.2200；GB 42590-2023《民用无人驾驶航空器系统安全要求》。",
    ),
    _card(
        "CARD-STR-003",
        "structure_materials",
        "elliptic_wing_exact_bending_deflection",
        "半椭圆升力分布悬臂等截面主梁根部弯矩与翼尖挠度精确闭式积分方程",
        "半椭圆升力悬臂梁精确弯矩与挠度常数",
        "Megson《Aircraft Structures for Engineering Students》/ Euler-Bernoulli 梁精确解",
        r"半翼展 $L$ 上服从半椭圆升力分布 $q(x) = \frac{4 F}{\pi L}\sqrt{1 - (x/L)^2}$ 的悬臂主梁，翼根弯矩与翼尖挠度精确解为：$$M_{\text{root}} = \frac{4}{3\pi} F L \approx 0.424413\,F L, \quad \delta_{\text{tip}} = C\frac{F L^3}{E I}, \quad C = \frac{1}{8} - \frac{4}{45\pi} \approx 0.09670579$$",
        r"$F$ 为单侧半翼总升力（N，刚度取 $F_{\text{lim}}$，强度取 $F_{\text{ult}}$），$L$ 为悬臂半翼展（m），$M_{\text{root}}$ 为翼根弯矩（N·m），$E$ 为翼梁纵向弹性模量（Pa），$I$ 为截面惯性矩（m⁴），$\delta_{\text{tip}}$ 为翼尖弹性挠度（m）。",
        r"对比其他载荷分布系数：均布升力时 $M_{\text{root}} = 0.50\,FL,\ C = 1/8 = 0.125$；机臂末端集中推力时 $M_{\text{root}} = FL,\ C = 1/3 \approx 0.3333$。严禁用粗略值 0.102 替代精确常数 $\frac{1}{8}-\frac{4}{45\pi}$（否则引入 5.21% 偏差）。",
        r"Megson《Aircraft Structures for Engineering Students》6th Ed. Ch. 16 Thin-Walled Beams。",
    ),
    _card(
        "CARD-STR-004",
        "structure_materials",
        "composite_circular_tube_arm_margin",
        "碳纤维空心圆管机臂截面惯性矩、弯曲/横向剪切应力与安全裕度方程",
        "复材空心圆管机臂弯曲与剪切裕度",
        "《飞机设计手册 第10册：复合材料结构设计》/ Gere & Goodno《Mechanics of Materials》",
        r"外径 $D_o$、壁厚 $t_w$（$2 t_w < D_o$，内径 $D_i=D_o-2 t_w$）悬臂复材圆管机臂惯性矩及弯曲、剪切裕度方程为：$$I = \frac{\pi}{64}(D_o^4 - D_i^4), \quad \sigma_u = \frac{M_u D_o}{2 I}, \quad \tau_u = \frac{F_u(D_o^3 - D_i^3)}{24 I t_w}, \quad MS = \frac{\sigma_{\text{mat}} / K_{\text{kd}}}{\sigma_u} - 1$$",
        r"$D_o, D_i, t_w$ 单位为 m，$I$ 为惯性矩（m⁴），截面积 $A_s=\frac{\pi}{4}(D_o^2-D_i^2)$，$\sigma_u, \tau_u$ 为极限载荷下根部最大弯曲正应力与中性轴最大剪应力（Pa），$K_{\text{kd}} \approx 1.35\sim 1.65$ 为湿热与冲击损伤综合折减系数。",
        r"铺层与径厚比准则：纯 0° 拉挤碳管环向与抗剪极弱，锁紧管夹或受反扭冲击易纵向劈裂。航空卷管机臂须含 $\pm 45^\circ$ 抗剪扭层与外层平纹防劈裂织物，且控制径厚比 $D_o/t_w \le 25\sim 35$ 防受压侧壳体 Brazier 屈曲。",
        r"Gere & Goodno《Mechanics of Materials》9th Ed.；《飞机设计手册 第10册》。",
    ),
    _card(
        "CARD-STR-005",
        "structure_materials",
        "thin_walled_box_spar_bredt_batho_torsion",
        "闭室复合材料矩形盒梁（Box Spar）抗弯刚度与 Bredt-Batho 自由扭转方程",
        "闭室薄壁盒梁抗弯与Bredt-Batho扭转",
        "Megson《Aircraft Structures for Engineering Students》(6th Ed., Ch. 17)",
        r"宽 $b$、高 $h$、缘条厚 $t_c$、腹板厚 $t_w$ 的单闭室盒梁惯性矩及扭矩 $T_x$ 下的 Bredt-Batho 剪流与扭率方程为：$$I_{xx} = \frac{b h^3 - (b - 2 t_w)(h - 2 t_c)^3}{12}, \quad q_T = \frac{T_x}{2 \Omega_m}, \quad \frac{\mathrm{d}\theta}{\mathrm{d}x} = \frac{T_x}{4 \Omega_m^2}\oint\frac{\mathrm{d}s}{G t} = \frac{T_x}{G J_T}$$",
        r"$\Omega_m = (b - t_w)(h - t_c)$ 为壁中线闭室面积（m²），$q_T = \tau_T t$ 为恒定扭转剪流（N/m），$T_x$ 为截面扭矩（N·m），$\mathrm{d}\theta/\mathrm{d}x$ 为扭率（rad/m），$G$ 为壁板面内剪切模量（Pa），$J_T$ 为圣维南扭转常数（m⁴）。",
        r"翼盒分工准则：上下缘条集中铺 0° 单向碳纤带以最大化 $E_x I_{xx}$ 抗弯；腹板与蒙皮主铺 $\pm 45^\circ$ 层以最大化剪切模量 $G_{xy}$（约 28~35 GPa，为 0° 层的 7 倍）。严禁在主翼盒无加强大面积开敞口，否则抗扭刚度暴跌 1~2 个数量级。",
        r"Megson《Aircraft Structures for Engineering Students》6th Ed. Section 17.1。",
    ),
    _card(
        "CARD-STR-006",
        "structure_materials",
        "classical_lamination_theory_abd_matrix",
        "经典层合板理论（CLT）面内-耦合-弯曲 [A, B, D] 刚度矩阵本构方程",
        "经典层合板理论ABD刚度矩阵方程",
        "Jones《Mechanics of Composite Materials》(2nd Ed., Ch. 4) / CMH-17",
        r"$N$ 层单向板叠合层合板的内力 $N$、力矩 $M$ 与中面应变 $\varepsilon^0$、曲率 $\kappa$ 本构及 $[A,B,D]$ 矩阵积分为：$$N = A\varepsilon^0 + B\kappa,\ \ M = B\varepsilon^0 + D\kappa, \quad (A_{ij}, B_{ij}, D_{ij}) = \sum_{k=1}^{N}\bar{Q}_{ij}^{(k)}\left(z_k - z_{k-1},\ \frac{z_k^2 - z_{k-1}^2}{2},\ \frac{z_k^3 - z_{k-1}^3}{3}\right)$$",
        r"$N=[N_x, N_y, N_{xy}]^T$ 为面内力流（N/m），$M=[M_x, M_y, M_{xy}]^T$ 为弯扭力矩流（N·m/m），$\bar{Q}_{ij}^{(k)}$ 为第 $k$ 层偏轴折算刚度（Pa），$A_{ij}$ 为面内刚度（N/m），$B_{ij}$ 为拉弯耦合刚度（N），$D_{ij}$ 为弯曲刚度（N·m）。",
        r"防翘曲与剪裁准则：1）铺层关于中面对称时 $B = 0$，消除热压罐高温固化冷却残余热翘曲；2）均衡铺层（$\pm\theta$ 成对等厚）时 $A_{16}=A_{26}=0$，消除拉剪畸变；3）气动弹性剪裁可利用非零 $D_{16}, D_{26}$ 实现机翼弯扭负耦合卸载突风。",
        r"Jones《Mechanics of Composite Materials》2nd Ed. Section 4.3 Laminate Constitutive Equations。",
    ),
    _card(
        "CARD-STR-007",
        "structure_materials",
        "composite_symmetric_balanced_10pct_rule",
        "航空碳纤维层合板对称均衡铺层与四向最小 10% 工程设计法则",
        "复材对称均衡铺层与10%工程法则",
        "CMH-17 (Composite Materials Handbook) /《飞机设计手册 第10册》",
        r"主承力碳纤维环氧层合板（由 $0^\circ, \pm 45^\circ, 90^\circ$ 构成）各向铺层厚度占比 $p_\theta = t_\theta / t_{\text{tot}}$ 与连续同向层数 $n_{\text{contig}}$ 约束为：$$p_{0^\circ} \ge 0.10, \quad p_{+45^\circ} = p_{-45^\circ} \ge 0.10\ (p_{\pm 45^\circ} \ge 0.20), \quad p_{90^\circ} \ge 0.10, \quad n_{\text{contig}} \le 4$$",
        r"$t_{\text{tot}} = \sum t_k$ 为层合板总厚（mm，预浸料单层固化厚常为 0.125~0.15 mm），$p_\theta$ 为对应方向铺层厚度比例（无量纲），$n_{\text{contig}}$ 为相邻同向连续叠放最大单层数（总厚不超过 0.8 mm）。",
        r"10% 法则防止次向载荷或湿热应力由脆弱环氧树脂基体（横向抗拉仅 40~65 MPa，不足纤维向 2200 MPa 的 3%）单独承担：1）至少 10% 的 90° 层提供泊松收缩约束与横向稳定；2）最外表面须包覆 $\pm 45^\circ$ 织物层以提升抗冲击分层与钉孔挤压强度；3）同向连续铺层禁超 4 层，阻断横向基体裂纹引发自由边早发分层。",
        r"CMH-17 Vol. 3 Ch. 7 Laminate Design Guidelines；《飞机设计手册 第10册》铺层设计准则。",
    ),
    _card(
        "CARD-STR-008",
        "structure_materials",
        "tsai_wu_tensor_failure_criterion",
        "正交各向异性复合材料单层板平面应力 Tsai-Wu 二阶张量交互失效判据",
        "复合材料Tsai-Wu张量交互失效准则",
        "Tsai & Wu (J. Composite Materials, 1971) / Daniel & Ishai《Composite Materials》",
        r"材料主轴系 $(1, 2)$ 下计及拉压不对称与多轴应力耦合的首层失效（FPF）包络与强度比 $R_{\text{SF}}$ 方程为：$$F_1\sigma_1 + F_2\sigma_2 + F_{11}\sigma_1^2 + F_{22}\sigma_2^2 + F_{66}\tau_{12}^2 + 2 F_{12}\sigma_1\sigma_2 < 1, \quad R_{\text{SF}} = \frac{-B_f + \sqrt{B_f^2 + 4 A_f}}{2 A_f}$$",
        r"$\sigma_1, \sigma_2, \tau_{12}$ 为主向正应力与剪应力（MPa）；系数为 $F_1 = X_T^{-1} - X_C^{-1},\ F_{11} = (X_T X_C)^{-1},\ F_2 = Y_T^{-1} - Y_C^{-1},\ F_{22} = (Y_T Y_C)^{-1},\ F_{66} = S_{12}^{-2}$，$F_{12} = -\frac{1}{2}\sqrt{F_{11} F_{22}}$；$A_f, B_f$ 为二次项与一次项和。",
        r"Tsai-Wu 准则构成光滑闭合椭圆面（$F_{11}F_{22}-F_{12}^2 > 0$），便于有限元矢量化输出裕度 $MS = R_{\text{SF}} - 1 \ge 0$；但无法区分灾难性纤维断裂与基体微裂纹，渐进损伤精细分析宜联合 Hashin 判据。",
        r"Tsai & Wu (1971)《A General Theory of Strength for Anisotropic Materials》；CMH-17。",
    ),
    _card(
        "CARD-STR-009",
        "structure_materials",
        "hashin_fiber_matrix_failure_criteria",
        "复合材料单向板纤维拉压断裂与基体开裂 Hashin 四模态分离失效判据",
        "复合材料Hashin纤维与基体分模态判据",
        "Hashin (ASME J. Appl. Mech., 1980) / Abaqus 渐进损伤分析规范",
        r"平面应力下分离纤维拉压与基体拉压四模态失效判据（任一 $I_m \ge 1$ 失效）为：$$I_{ft} = \frac{\sigma_1^2}{X_T^2} + \frac{\alpha_H\tau_{12}^2}{S_L^2}, \quad I_{fc} = \frac{\sigma_1^2}{X_C^2}, \quad I_{mt} = \frac{\sigma_2^2}{Y_T^2} + \frac{\tau_{12}^2}{S_L^2}, \quad I_{mc} = \frac{\sigma_2^2}{4 S_T^2} + \left(\frac{Y_C^2}{4 S_T^2} - 1\right)\frac{\sigma_2}{Y_C} + \frac{\tau_{12}^2}{S_L^2}$$",
        r"$I_{ft}, I_{fc}$ 对应 $\sigma_1 \ge 0$ 与 $\sigma_1 < 0$；$I_{mt}, I_{mc}$ 对应 $\sigma_2 \ge 0$ 与 $\sigma_2 < 0$；$X_T, X_C$ 为纤维拉压强度（T700 约 2300/1250 MPa），$Y_T, Y_C$ 为基体拉压强度（55/190 MPa），$S_L, S_T$ 为纵横向剪切强度（MPa）。",
        r"碳纤维抗压 $X_C$ 仅为抗拉 $X_T$ 的 50%~60%（纤维微屈曲控制），正过载下机翼上缘条受压常先于下缘条破坏。渐进损伤中 $I_{mt} \ge 1$ 仅折减基体模量，而 $I_{ft}, I_{fc} \ge 1$ 标志主梁瞬断。",
        r"Hashin (1980) J. Appl. Mech. 47: 329-334。",
    ),
    _card(
        "CARD-STR-010",
        "structure_materials",
        "bvid_hygrothermal_allowable_microstrain",
        "复合材料湿热老化与 BVID 目视勉强可见冲击损伤许用微应变折减准则",
        "复材湿热与BVID冲击损伤许用微应变",
        "FAA AC 20-107B《Composite Aircraft Structure》/ CMH-17 / SC-21-006",
        r"计及 B 基准离散度、高温吸湿与冲击后压缩（CAI）的极限许用微应变及许用应力方程为：$$\varepsilon_{\text{allow}} = \frac{\varepsilon_{0,B}}{K_{\text{env}} K_{\text{BVID}} K_{\text{notch}}} \in [3500,\,4500]\,\mu\varepsilon, \quad \sigma_{\text{allow}} = E_{\text{eff}}\,\varepsilon_{\text{allow}}\times 10^{-6}$$",
        r"$\varepsilon_{\text{allow}}$ 为极限许用主应变（με，$1\text{ με}=10^{-6}$），$\varepsilon_{0,B}$ 为干态 B 基准破坏应变（10000~13000 με），$K_{\text{env}} \approx 1.15\sim 1.25$ 为湿热折减，$K_{\text{BVID}} \approx 1.35\sim 1.65$ 为目视勉强可见冲击损伤（凹坑 0.3~1.0 mm）压缩折减。",
        r"AC 20-107B 损伤容限铁律：含 BVID 的主承力碳纤结构须在不修理状态下终生承受极限载荷不破坏。严禁直接套用完好拉伸强度（$>2000\text{ MPa}$）设计翼梁与机臂；主结构极限微应变严控在 3500~4500 με 内。",
        r"FAA AC 20-107B Composite Aircraft Structure；《中国航空材料手册 第6卷》。",
    ),
    _card(
        "CARD-STR-011",
        "structure_materials",
        "panel_euler_local_buckling_stress",
        "薄壁加筋蒙皮壁板欧拉总体柱屈曲与四边简支板格局部屈曲临界应力",
        "加筋薄壁板欧拉与局部屈曲临界应力",
        "Bruhn《Analysis and Design of Flight Vehicle Structures》/ Niu《Airframe Structural Design》",
        r"受压细长杆欧拉总体屈曲应力与四边简支各向同性/正交各向异性矩形蒙皮板格局部屈曲临界载荷分别为：$$\sigma_{\text{Euler}} = \frac{c_e\pi^2 E I}{A_s L_e^2}, \quad \sigma_{\text{cr,iso}} = \frac{k_c \pi^2 E}{12(1-\nu^2)}\left(\frac{t}{b_p}\right)^2, \quad N_{x,\text{cr}} = \frac{2\pi^2}{b_p^2}\left(\sqrt{D_{11} D_{22}} + D_{12} + 2 D_{66}\right)$$",
        r"$c_e$ 为端部支持系数（两端铰支 1.0，固支 4.0，悬臂 0.25），$L_e$ 为翼肋间距（m），$b_p$ 为相邻长桁/腹板间蒙皮跨宽（m），$t$ 为蒙皮厚（m），$k_c$ 为单压简支长板屈曲系数（4.0），$D_{11}, D_{22}, D_{12}, D_{66}$ 为对称复材蒙皮弯曲刚度分量（N·m），$N_{x,\text{cr}}$ 为临界压应力流（N/m）。",
        r"薄蒙皮机翼在限制载荷以下严禁局部屈曲鼓包以免破坏层流翼型并诱发分层。因 $D_{12}, D_{66}$ 对 $N_{x,\text{cr}}$ 贡献显著，受压上蒙皮将 $\pm 45^\circ$ 铺层置于最外侧（最大化距中面 $z^3$），可比 0° 外置序列提升局部抗屈曲临界载荷达 35%~60%。",
        r"Niu《Composite Airframe Structures》Ch. 9 Buckling of Composite Plates；Bruhn Ch. C5。",
    ),
    _card(
        "CARD-STR-012",
        "structure_materials",
        "composite_bolted_bonded_joint_bearing",
        "复合材料机械螺栓/胶螺混合连接孔边距几何比例与挤压强度校核准则",
        "复材螺栓与胶螺连接边距孔距准则",
        "《飞机设计手册 第10册》/ CMH-17 Vol. 3 Ch. 9 Mechanically Fastened Joints",
        r"直径 $D_f$ 紧固件传递单钉极限载荷 $P_{\text{ult}}$ 时，最小孔边距比例与孔壁挤压（Bearing）强度判据为：$$\frac{e}{D_f} \ge 3.0, \quad \frac{w}{D_f} \ge 4.0\sim 5.0, \quad \frac{p_s}{D_f} \ge 4.0\sim 5.0, \quad \sigma_{\text{br}} = \frac{P_{\text{ult}}}{D_f t_{\text{lam}}} \le \frac{F_{\text{br}}}{K_{\text{fit}} K_{\text{env}}}$$",
        r"$D_f$ 为钛合金或不锈钢紧固件直径（m，禁用裸铝/碳钢钉防电偶腐蚀），$e$ 为顺载端距（m），$w$ 为有效板宽（m），$p_s$ 为钉距（m），$t_{\text{lam}}$ 为连接区层合板厚（m，宜取 $D_f/t_{\text{lam}} \in [1.0, 1.5]$），$F_{\text{br}}$ 为极限挤压强度（准各向同性 T700 约 550~750 MPa），$K_{\text{fit}} \ge 1.15$。",
        r"复材无塑性屈服钝化，各向异性孔边应力集中达 $K_t \approx 4.0\sim 6.5$；连接区宜采用准各向同性铺层 $[45/0/-45/90]_{ns}$ 将 $K_t$ 降至约 3.0 并诱发渐进安全的孔壁挤压模式。胶螺混合连接须满足 AC 20-107B 冗余承载要求。",
        r"CMH-17 Vol. 3 Ch. 9；FAA AC 20-107B Section 6(c)；《飞机设计手册 第10册》。",
    ),
    _card(
        "CARD-STR-013",
        "structure_materials",
        "arm_natural_frequency_rotor_resonance",
        "带端部电驱集中质量的悬臂机臂一阶固有频率与旋翼谐波共振隔离准则",
        "悬臂机臂固有频率与旋翼共振避开裕度",
        "Rao《Mechanical Vibrations》/ HB 8566-2019《多旋翼无人机系统通用要求》",
        r"长 $L$、自重 $m_a$ 且末端挂载电机旋翼集中质量 $M_t$ 的悬臂机臂一阶弯曲固有频率与模态避开准则为：$$f_{n1} = \frac{1}{2\pi}\sqrt{\frac{3 E I}{L^3\left(M_t + \frac{33}{140} m_a\right)}}, \quad f_{n1} \notin \left[0.80\,f_e,\,1.25\,f_e\right], \quad f_e \in \left\{f_{1P},\,N_b f_{1P}\right\}$$",
        r"$f_{n1}$ 为机臂一阶弯曲固有频率（Hz），$E I$ 为等效抗弯刚度（N·m²），$L$ 为悬臂长（m），$m_a = \rho_m A_s L$ 为机臂质量（kg），$M_t$ 为端部电机电调与螺旋桨总质量（kg），$f_{1P} = \text{RPM}/60$ 为转频基频（Hz），$N_b f_{1P}$ 为叶片通过频率（Hz）。",
        r"工作转速包线内严禁 $f_{n1}$ 落入 $1P$ 与 $N_b P$ 的 $\pm 20\%$ 共振禁区。大直径载人 eVTOL 若刚性超频过重，常将 $f_{n1}$ 设计在窗口 $1.30\,f_{1P,\max} < f_{n1} < 0.75\,N_b f_{1P,\text{hov}}$ 内，并校核启停快速越频阻尼安全。",
        r"Rao《Mechanical Vibrations》6th Ed. Rayleigh's Method；HB 8566-2019 模态隔离要求。",
    ),
    _card(
        "CARD-STR-014",
        "structure_materials",
        "sandwich_panel_rigidity_face_wrinkling",
        "PMI 泡沫/Nomex 蜂窝夹芯板等效弯曲刚度与薄面板局部起皱失稳判据",
        "复合材料夹芯板刚度与面板起皱失稳",
        "Zenkert《The Handbook of Sandwich Construction》/ Hoff-Mautner 起皱准则",
        r"薄碳纤面板（厚 $t_f \ll h_c$，模量 $E_f$）与轻质芯材（厚 $h_c$，模量 $E_c, G_c$）夹芯板单位宽抗弯刚度、芯材剪应力及 Hoff 面板受压起皱临界应力为：$$D_{\text{sand}} \approx \frac{E_f t_f (h_c + t_f)^2}{2}, \quad \tau_{\text{core}} \approx \frac{V_s}{h_c + t_f} \le \tau_{c,\text{allow}}, \quad \sigma_{\text{wrinkle}} = 0.5\left(E_f E_c G_c\right)^{1/3}$$",
        r"$t_f$ 为单侧面板厚度（m，机翼蒙皮常取 0.25~0.60 mm），$h_c$ 为 PMI 硬质闭孔泡沫或芳纶蜂窝厚度（m，常取 3~12 mm），$D_{\text{sand}}$ 为单位宽抗弯刚度（N·m），$V_s$ 为单位宽横向剪力（N/m），$\sigma_{\text{wrinkle}}$ 为面板局部短波起皱临界压应力（Pa）。",
        r"夹芯芯材仅增重 15%~20% 即可将面板离轴距扩大 5~10 倍，使局部抗弯刚度提升 25~100 倍并省去密集翼肋。三大设计红线：1）总挠度须计入芯材剪切挠度；2）超薄单层面板受压常由局部起皱（$\sigma_{\text{wrinkle}}$）或蜂窝格凹陷控制；3）螺栓连接点必须局部掏芯灌封高密度环氧糊或实心镶块防压溃。",
        r"Zenkert《The Handbook of Sandwich Construction》Ch. 3 & Ch. 4；《无人机轻量化综述》2025。",
    ),
    _card(
        "CARD-STR-015",
        "structure_materials",
        "aeroelastic_torsional_divergence_speed",
        "大展弦比复合材料机翼静气动弹性扭转发散动压 q_div 与发散空速判据",
        "机翼静气动弹性扭转发散动压与速度",
        "Hodges & Pierce《Introduction to Structural Dynamics and Aeroelasticity》(Cambridge)",
        r"直机翼气动中心位于弹性轴（剪切中心）前方偏心距 $e_a$ 时，静气动弹性扭转发散临界动压与空速闭式解及适航裕度为：$$q_{\text{div}} = \frac{\pi^2 G J}{4 e_a c^2 L^2 C_{L\alpha}}, \quad V_{\text{div}} = \sqrt{\frac{2 q_{\text{div}}}{\rho}} \ge 1.20\,V_D$$",
        r"$q_{\text{div}}$ 为扭转发散临界动压（Pa），$G J$ 为翼盒等效圣维南抗扭刚度（N·m²），$e_a = x_{\text{ea}} - x_{\text{ac}} > 0$ 为弹性轴在四分之一弦气动中心之后的偏心距（m），$c$ 为参考弦长（m），$L$ 为半翼展（m），$C_{L\alpha}$ 为三维升力线斜率（rad⁻¹），$V_D$ 为设计俯冲速度（m/s，$V_D \ge 1.25\sim 1.40\,V_C$）。",
        r"适航红线（CCAR-23.629 / SC-21-006）：全高度包线内扭转发散速度、副翼反效速度与弯扭颤振速度须高于 $V_D$ 至少 20%（动压裕度 $\ge 1.44\,q_D$）。倾转旋翼机翼还须专项校核高速巡航翼尖大惯量旋翼陀螺耦合诱发的回转颤振（Whirl Flutter），翼盒抗扭刚度 $GJ$ 常主导主翼结构重量。",
        r"Hodges & Pierce《Structural Dynamics and Aeroelasticity》Ch. 3；Johnson Ch. 20 Whirl Flutter。",
    ),
    _card(
        "CARD-STR-016",
        "structure_materials",
        "miner_cumulative_fatigue_damage",
        "变幅飞行载荷谱下 S-N 寿命曲线与 Palmgren-Miner 线性累积疲劳损伤准则",
        "S-N疲劳曲线与Miner线性累积损伤准则",
        "姚卫星《结构疲劳寿命分析》/ 周佳怡等《力学学报》2025 复材疲劳进展",
        r"金属接头与复材承力件在多级交变应力谱 $\{\sigma_{\text{eq},i}, n_i\}$ 下的幂律 S-N 寿命与 Miner 线性累积安全寿命判据为：$$N_{f,i} = C_{\text{SN}}\left(\sigma_{\text{eq},i}\right)^{-m_{\text{SN}}}, \quad D_{\text{Miner}} = \sum_{i=1}^{K} \frac{n_i}{N_{f,i}} \le \frac{1}{\text{SF}_{\text{life}}}$$",
        r"$n_i$ 为全服役期内第 $i$ 级交变应力循环次数，$N_{f,i}$ 为该应力级下的疲劳破坏寿命（次），$\sigma_{\text{eq},i}$ 为经 Goodman（金属）或恒寿命图 CLD（复材）修正平均应力后的等效幅值（MPa），$m_{\text{SN}}$ 为疲劳指数（铝合金约 4~7，单向碳纤纵向 12~18），$\text{SF}_{\text{life}}$ 为寿命分散系数。",
        r"旋翼高频旋转使桨毂金属接头、倾转轴承座与电机盘在 1000 fh 内承受超 $10^8$ 次超高周循环载荷。铝合金/钛合金安全寿命件取 $\text{SF}_{\text{life}} = 4.0$（即 $D_{\text{Miner}} \le 0.25$）；碳纤维复材在拉-压交变（$R=-1$）与孔边层间剪切下存在分层扩展，须结合无损检测间隔实施损伤容限管理。",
        r"Niu《Airframe Structural Design》Ch. 16 Fatigue & Damage Tolerance；周佳怡等《力学学报》2025。",
    ),
    _card(
        "CARD-STR-017",
        "structure_materials",
        "interlaminar_shear_delamination_control",
        "复合材料短梁层间剪切强度（ILSS）与变厚度丢层（Ply Drop-Off）防分层准则",
        "层间剪切强度与变厚度丢层防分层准则",
        "ASTM D2344 / CMH-17 Vol. 3 /《飞机设计手册 第10册》",
        r"机翼主梁与桨叶沿展向减薄丢层斜坡区的层间剪应力估算及最小斜坡比约束为：$$\tau_{xz,\max} = \frac{3 V_z}{2 b h}, \quad \tau_{\text{drop}} \approx \frac{E_p t_d \varepsilon_x}{L_t} \le \frac{\text{ILSS}}{K_{\text{kd}} f_s}, \quad \frac{L_t}{t_d} \ge 20\sim 30$$",
        r"$\tau_{xz,\max}$ 为矩形短梁中面最大层间剪应力（MPa），$t_d$ 为单步终止层厚（m），$L_t$ 为丢层阶梯最小错开斜坡长（m），$E_p$ 为终止层模量（Pa），$\varepsilon_x$ 为工作应变，$\text{ILSS}$ 为层间剪切强度（碳纤/环氧仅 70~95 MPa）。",
        r"复材厚度方向无纤维增强，抗剥离强度仅 35~50 MPa。防分层准则：1）变厚度斜坡比禁陡于 1:20（主梁根部宜取 1:30）；2）外表面禁直接截断丢层，须保留至少 2 层连续 $\pm 45^\circ$ 包覆保护层；3）L 形角片内圆角半径 $R_{\text{in}} \ge 2.0\,t_{\text{lam}}$ 防拐角张开分层。",
        r"CMH-17 Vol. 3 Laminate Taper & Curved Beam Strength；ASTM D2344。",
    ),
    _card(
        "CARD-STR-018",
        "structure_materials",
        "landing_sink_rate_shock_absorption",
        "应急硬着陆垂直下沉动能吸收与复合材料弓形架/油气支柱冲击过载方程",
        "着陆下沉动能吸收与冲击过载方程",
        "CCAR-27.725 / GB 42590-2023 / Currey《Aircraft Landing Gear Design》",
        r"航空器以下沉速度 $V_{\text{sink}}$ 触地至垂向速度归零的能量守恒与重心最大着陆冲击过载 $n_{\text{land}}$ 方程为：$$\frac{1}{2} m V_{\text{sink}}^2 + (W - L_a)(S_s + S_t) = F_g(\eta_g S_s + \eta_t S_t), \quad n_{\text{land}} = \frac{F_g + L_a}{W}$$",
        r"$m$ 为着陆质量（kg），$W = m g_0$，$V_{\text{sink}}$ 为触地下沉率（限制值 2.0~3.05 m/s，应急储备 3.66 m/s），$L_a$ 为剩余升力（取 $0.67W\sim 1.0W$），$S_s, S_t$ 为支柱/弓形架与轮胎行程（m），$\eta_g, \eta_t$ 为吸能效率（油气式约 0.80，复材弓形撬与轮胎约 0.47）。",
        r"轻中型机常用碳玻混编弓形滑撬：因吸能效率低（$\eta_g \approx 0.47$）且无阻尼耗散，硬着陆易回弹跳机并在根部折断。改进方案宜采用内层高应变单向玻纤加外层 $\pm 45^\circ$ 碳/芳纶包覆，或串联蜂窝压溃吸能盒限制冲击过载。",
        r"CCAR-27.473 & 27.725 Limit Drop Test；Currey《Aircraft Landing Gear Design》Ch. 4。",
    ),
    _card(
        "CARD-STR-019",
        "structure_materials",
        "crashworthiness_mount_bolt_combined_load",
        "适航应急着陆惯性过载（Crashworthiness）动力/电池安装座拉剪复合校核方程",
        "应急坠撞惯性过载与安装螺栓拉剪校核",
        "CCAR-23.561 / SC-21-002 PEU.C561 / SC-21-006 VHS.2270 应急着陆情况",
        r"高压电池包与头顶电机组件在应急坠撞极限惯性过载 $n_{\text{crash}}$ 下，安装螺栓受轴向拉力 $R_t$ 与剪力 $R_s$ 复合作用的交互裕度方程为：$$F_{\text{crash}} = m_{\text{item}} g_0 n_{\text{crash}}, \quad \left(\frac{R_t}{R_{t,\text{allow}}}\right)^2 + \left(\frac{R_s}{R_{s,\text{allow}}}\right)^3 \le 1.0, \quad MS = \frac{1}{\sqrt{(R_t/R_{t,\text{allow}})^2 + (R_s/R_{s,\text{allow}})^2}} - 1 \ge 0$$",
        r"$m_{\text{item}}$ 为大质量部件质量（kg），$n_{\text{crash}}$ 为适航各向极限应急坠撞过载倍数（载人 eVTOL 专用条件典型包线：向前 9g~16g、向下 6g~16g、侧向 3g~8g、向上 3g~4.5g），$R_t, R_s$ 为最恶单钉极限拉力与剪力（N），$R_{t,\text{allow}}, R_{s,\text{allow}}$ 为螺栓及机体埋件许用拉拔与剪切极限载荷（N）。",
        r"适航耐坠撞硬红线：若座舱上方/后方百公斤级电池包或电机在受控迫降中挣脱安装座侵入乘员舱或撞击短路爆燃，将直接造成致命伤亡。所有电池挂耳、锁销与电机支座除常规飞行载荷外，必须按应急着陆各向极限过载校核 $MS \ge 0$。",
        r"SC-21-002《EH216-S专用条件》应急着陆条款；Bruhn《Flight Vehicle Structures》Ch. D1。",
    ),
    _card(
        "CARD-STR-020",
        "structure_materials",
        "structural_battery_enclosure_mass_efficiency",
        "碳纤维承载式电池包-机身结构功能一体化质量效率 η_mf 准则",
        "承载式电池包与机体结构一体化判据",
        "Thomas & Qidwai (JOM, 2005) / Guibert et al. (UCSD, 2023) 结构储能集成准则",
        r"将独立寄生电池箱体与机身主承力底板/翼盒集成为一体承载结构时，多功能复合体系实现净减重的无量纲质量效率判据为：$$\eta_{mf} = \eta_s + \eta_e = \frac{(E/\rho)_{\text{int}}}{(E/\rho)_{\text{struct,ref}}} + \frac{e_{\text{int}}}{e_{\text{batt,ref}}} > 1.0, \quad \Delta m_{\text{saved}} = m_{s,0} + m_{p,0} - m_{\text{int}} > 0$$",
        r"$\eta_{mf}$ 为结构-储能多功能综合质量效率（无量纲），$\eta_s$ 为相对纯碳纤基准结构的比模量（受弯板按 $E^{1/3}/\rho$）保留率，$\eta_e$ 为相对独立成组电池包的比能量保留率，$m_{s,0}, m_{p,0}, m_{\text{int}}$ 分别为分离式结构质量、独立电池包质量及一体化总成质量（kg）。",
        r"工程实现路线：成熟 Cell-to-Airframe 承载式电池包以碳纤夹芯腹板兼作电芯承力蜂窝骨架、机腹防坠撞吸能板与导热冷板，可将成组效率 $\kappa_{\text{pack}}$ 从 0.70~0.75 提至 0.82~0.86（全机减重 8%~14%）；前沿电化学结构碳纤路线须满足 $\eta_{mf} > 1$ 且限制弯曲应变 $<3500\text{ με}$ 防隔膜内短路。",
        r"Thomas & Qidwai (JOM, 2005) Multifunctional Mass Efficiency；Guibert et al. (arXiv:2307.16521)。",
    ),
    _card(
        "CARD-STR-021",
        "structure_materials",
        "fbg_strain_temperature_shm_sensing",
        "光纤布拉格光栅（FBG）机翼/机臂在线结构健康监测（SHM）温变解耦方程",
        "光纤光栅FBG应变与温度解耦监测方程",
        "Di Sante (Sensors, 2015) / 复材机翼结构健康监测规范",
        r"复材翼梁光纤光栅波长漂移对轴向微应变 $\varepsilon_x$ 与温变 $\Delta T$ 的耦合及免应力参考光栅解耦方程为：$$\frac{\Delta\lambda_1}{\lambda_1} = (1 - p_e)\varepsilon_x + (\alpha_\Lambda + \xi_T)\Delta T, \quad \varepsilon_x = \frac{1}{1 - p_e}\left(\frac{\Delta\lambda_1}{\lambda_1} - \frac{\Delta\lambda_{\text{ref}}}{\lambda_{\text{ref}}}\right)$$",
        r"$\lambda_1 = 2 n_{\text{eff}}\Lambda$ 为中心波长（1550 nm），$p_e \approx 0.22$ 为弹光系数（约 1.20 pm/με），$\alpha_\Lambda, \xi_T$ 为热膨胀与热光系数（约 10~13 pm/K），$\Delta\lambda_{\text{ref}}$ 为免应力参考光栅温漂。",
        r"电推进百安培 PWM 强电磁干扰易使电阻应变片失真；FBG 完全抗 EMI，单根光纤可串联 16~64 测点实时监测弯矩谱。因 10 K 温降等效约 90 με 虚应变，须配同温区参考光栅实时解耦。",
        r"Di Sante (2015) Sensors 15；程思译等 2026。",
    ),
]


# ==============================================================================
# 4. PROPULSION & ENERGY (CARD-PRP-001 ~ CARD-PRP-021, 21 cards)
# ==============================================================================

PROPULSION_ENERGY_CARDS: list[dict[str, str]] = [
    _card(
        "CARD-PRP-001",
        "propulsion_energy",
        "pmsm_bldc_kv_kt_voltage_balance",
        "永磁同步无刷电机（PMSM/BLDC）K_v-K_t 电磁对偶与电枢电压平衡方程",
        "无刷电机Kv-Kt对偶与电压平衡方程",
        "Hanselman《Brushless Permanent Magnet Motor Design》/ 全权《多旋翼飞行器设计与控制》",
        r"无刷直流与永磁同步电机的速度常数 $K_v$（RPM/V）与电磁转矩常数 $K_t$（N·m/A）满足功率守恒倒数关系，稳态端电压与输出轴转矩方程为：$$K_t = \frac{60}{2\pi K_v} \approx \frac{9.5493}{K_v}, \quad U_m = \frac{N_{\text{rpm}}}{K_v} + I_m R_m, \quad M_{\text{shaft}} = K_t\left(I_m - I_0\right)$$",
        r"$K_v$ 为空载反电动势转速常数（RPM/V），$K_t$ 为等效电磁转矩常数（N·m/A），$U_m, I_m$ 为等效输入电压（V）与工作电流（A），$N_{\text{rpm}}$ 为稳态转速（r/min），$R_m$ 为绕组等效内阻（Ω），$I_0$ 为空载铁损与风摩损电流（A），$M_{\text{shaft}}$ 为输出轴转矩（N·m）。",
        r"电机直驱配桨准则：大直径低转速高力效旋翼需高转矩低转速，须选低 $K_v$ 大外转子扁平多极对电机（载人 eVTOL 直驱电机 $K_v \approx 15\sim 60\text{ RPM/V}$，功重比 5~12 kW/kg）或配减速器；误用高 $K_v$ 电机带大桨会导致反电动势过低、电流 $I_m$ 暴涨烧毁绕组。",
        r"全权《多旋翼飞行器设计与控制》第4章动力系统建模；GB/T 39567-2020 无刷伺服电机规范。",
    ),
    _card(
        "CARD-PRP-002",
        "propulsion_energy",
        "motor_copper_iron_loss_peak_efficiency",
        "无刷电机铜损、铁损分解与峰值效率最优工作电流判据",
        "电机铜损铁损与峰值效率工作点方程",
        "Pyrhönen《Design of Rotating Electrical Machines》/ 苗永泽等《航空学报》2025",
        r"计入绕组欧姆铜损 $I_m^2 R_m(T_w)$ 与空载铁损机械损 $U_m I_0$ 的电机效率函数及峰值效率驻点电流 $I_{m,\eta\max}$ 为：$$\eta_m(I_m) = \left(1 - \frac{I_m R_m}{U_m}\right)\left(1 - \frac{I_0}{I_m}\right), \quad I_{m,\eta\max} = \sqrt{\frac{U_m I_0}{R_m}}, \quad \eta_{m,\max} = \left(1 - \sqrt{\frac{I_0 R_m}{U_m}}\right)^2$$",
        r"$I_m, I_0$ 为工作电流与空载电流（A），$U_m$ 为等效驱动电压（V），$R_m(T_w) = R_{m,20}[1 + 0.00393(T_w - 20)]$ 为计入铜正温度系数的热态绕组电阻（Ω，$T_w$ 为绕组摄氏温度），$\eta_m$ 为电机效率（无量纲）。",
        r"高效工作点匹配准则：1）峰值效率出现在可变铜损与空载铁损近似平衡处（常位于峰值电流的 25%~40% 区间），应使长时间巡航或悬停电流落在该高效区（$\eta_m \approx 0.86\sim 0.94$）；2）绕组温升 100°C 会使铜阻激增 39.3%，高功重比电机热电耦合校核须计入热态增阻以防热失稳。",
        r"苗永泽等《eVTOL电驱系统研究进展综述》航空学报 2025；全权《多旋翼飞行器设计与控制》Ch. 4。",
    ),
    _card(
        "CARD-PRP-003",
        "propulsion_energy",
        "propeller_ct_cp_similarity_scaling",
        "定距/变距螺旋桨无量纲拉力系数 C_T、功率系数 C_P 与雷诺-直径相似律",
        "螺旋桨无量纲拉力与功率系数相似律",
        "McCormick《Aerodynamics, Aeronautics, and Flight Mechanics》/ UIUC Propeller Database",
        r"以每秒转数 $n$ 与直径 $D$ 无量纲化，螺旋桨拉力、轴功率、转矩与悬停力效方程为：$$T = C_T\rho n^2 D^4, \quad P_{\text{shaft}} = C_P\rho n^3 D^5, \quad M_{\text{aero}} = \frac{C_P}{2\pi}\rho n^2 D^5, \quad \frac{T}{P_{\text{shaft}}} = \frac{C_T}{C_P n D}$$",
        r"$n = \text{RPM}/60$ 为转速（rev/s），$D$ 为桨径（m），$\rho$ 为空气密度（kg/m³），$C_T, C_P$ 为螺旋桨制拉力与功率系数（换算直升机制：$C_T = \frac{\pi^3}{4}C_{T,\text{heli}}$，$C_P = \frac{\pi^4}{4}C_{P,\text{heli}}$）。",
        r"尺度律：1）同悬停拉力 $T$ 下 $P_{\text{shaft}} \propto D^{-1}\rho^{-1/2}$，放大直径 25% 可省功 20%，但惯量按 $I_p \propto D^5$ 激增恶化变转速带宽（$D > 2.0\text{ m}$ 常需变总距）；2）高原 $\rho$ 下降时维持同升力须按 $n \propto \rho^{-1/2}$ 升速，轴功率按 $\rho^{-1/2}$ 上涨。",
        r"McCormick《Aerodynamics, Aeronautics, and Flight Mechanics》Ch. 6；胡豹等 2025。",
    ),
    _card(
        "CARD-PRP-004",
        "propulsion_energy",
        "propeller_advance_ratio_efficiency",
        "巡航螺旋桨前进比 J = V/(nD) 与推进效率 η_p 变距包络准则",
        "螺旋桨前进比J与巡航推进效率包络",
        "Glauert / Phillips《Mechanics of Flight》Ch. 2 Propeller Propulsion",
        r"轴流前飞螺旋桨无量纲前进比 $J$、推进效率 $\eta_p$ 及理想激盘轴向弗劳德效率上限 $\eta_{\text{id}}$ 方程为：$$J = \frac{V}{n D}, \quad \eta_p(J) = J\frac{C_T(J)}{C_P(J)}, \quad \eta_{\text{id}} = \frac{2}{1 + \sqrt{1 + \frac{8 T}{\pi \rho V^2 D^2}}}$$",
        r"$J$ 为螺旋桨前进比（无量纲），$V$ 为轴向自由流真空速（m/s），$n = \text{RPM}/60$ 为转速（rev/s），$D$ 为桨径（m），$C_T(J), C_P(J)$ 为随前进比变化的拉力与功率系数，$\eta_p \in [0, \eta_{\text{id}})$ 为实际气动推进效率。",
        r"定距桨仅在单一窄区间 $J_{\text{opt}}$（爬升桨 0.45~0.60，巡航桨 0.75~1.05）达峰值效率 $\eta_p \approx 0.78\sim 0.85$；$J \to 0$ 时大螺距桨叶失速，$J$ 过大接近零拉力风车点时效率归零。倾转旋翼跨越零速高推力悬停与 250 km/h 高前进比低推力巡航双工况时，必须采用变总距旋翼包络效率外缘。",
        r"Phillips《Mechanics of Flight》2nd Ed. Section 2.4-2.6 Variable-Pitch Propeller Envelopes。",
    ),
    _card(
        "CARD-PRP-005",
        "propulsion_energy",
        "battery_usable_pack_specific_energy",
        "航空锂离子电池包成组效率、DoD 与寿命末期 SOH 可用比能量折算准则",
        "航空锂电池可用成组比能量折算方程",
        "Sripad & Viswanathan (MRS Bulletin, 2021) / GB/T 46460-2025 无人机锂电池规范",
        r"从电芯比能量 $e_{\text{cell}}$ 到适航可用成组比能量 $e_{\text{usable}}$ 的四级乘积折减方程为：$$e_{\text{pack}} = e_{\text{cell}}\kappa_{\text{pack}}, \quad e_{\text{usable}} = e_{\text{cell}}\kappa_{\text{pack}}\,\text{DoD}_{\max}\,\text{SOH}_{\text{EOL}}$$",
        r"$e_{\text{cell}}$ 为电芯比能量（Wh/kg，高镍/硅碳 260~320，半固态 340~400），$\kappa_{\text{pack}}$ 为成组效率（0.70~0.80），$\text{DoD}_{\max}$ 为最大放电深度（0.80~0.88），$\text{SOH}_{\text{EOL}}$ 为退役寿命末期健康度（0.80~0.85）。",
        r"定尺铁律：严禁直接用 $e_{\text{cell}}$ 算电池重！典型参数（$280\times 0.76\times 0.85\times 0.85$）下，末期可用仅 $e_{\text{usable}} = 153.7\text{ Wh/kg}$（标称值的 54.9%），适航航程验证须以 $\text{SOH}_{\text{EOL}}$ 为准。",
        r"Sripad et al. (2021) MRS Bulletin；GB/T 46460-2025。",
    ),
    _card(
        "CARD-PRP-006",
        "propulsion_energy",
        "high_crate_voltage_sag_peukert",
        "高倍率垂直起降脉冲放电端电压跌落（Voltage Sag）与最大功率边界判据",
        "高倍率放电端电压跌落与功率极限",
        "Plett《Battery Management Systems, Vol. I》/ Kuijpers et al. (2024)",
        r"内阻模型下，恒功率 $P_e$ 抽取电流 $I$、端电压跌落与 Peukert 容量修正为：$$U_{\text{bus}} = U_{\text{ocv}} - I R_{\text{int}} - U_{\text{pol}}, \quad I = \frac{U_{\text{ocv}} - \sqrt{U_{\text{ocv}}^2 - 4 R_{\text{int}} P_e}}{2 R_{\text{int}}}, \quad Q_{\text{eff}} = Q_0\left(\frac{I_0}{I}\right)^{k_P - 1}$$",
        r"$U_{\text{ocv}}, U_{\text{bus}}$ 为开路与母线电压（V），$R_{\text{int}}(\text{SOC},T)$ 为整包内阻（Ω，低温低电量激增），$U_{\text{pol}}$ 为极化压降（V），$k_P \approx 1.03\sim 1.12$ 为 Peukert 指数，倍率 $C_{\text{rate}} = I/Q_{\text{Ah}}$（C）。",
        r"最严苛工况是末端低电量（SOC 15%~20%）低温着陆悬停或 OEI 复飞：此时 $U_{\text{ocv}}$ 低且 $R_{\text{int}}$ 高，大电流易跌破截止线（2.8~3.0 V）致 BMS 限功。须保证末期复飞 $U_{\text{cell}} \ge 3.1\text{ V}$ 且 $C_{\text{peak}} \le 4.0\sim 5.0\text{ C}$。",
        r"Plett《Battery Management Systems》；Kuijpers et al. (arXiv:2408.16494)。",
    ),
    _card(
        "CARD-PRP-007",
        "propulsion_energy",
        "bernardi_battery_irreversible_entropic_heat",
        "Bernardi 锂离子电池不可逆焦耳极化热与可逆电化学熵热产热速率方程",
        "Bernardi锂电池焦耳热与可逆熵热方程",
        "Bernardi, Pawlikowski & Newman (J. Electrochem. Soc., 1985) / 航空电池热管理基准",
        r"放电电流 $I$ 与绝对温度 $T_{0,\text{K}}$ 下电池包总产热功率精确 Bernardi 方程为：$$Q_{\text{batt}} = I^2 R_{\Omega} + I\,T_{0,\text{K}}\left(-\frac{\partial U_{\text{ocv}}}{\partial T}\right), \quad R_{\Omega} = R_{\text{m}\Omega}\times 10^{-3}, \quad T_{0,\text{K}} = T_{0,^\circ\text{C}} + 273.15$$",
        r"$Q_{\text{batt}}$ 为电池产热功率（W，不可逆焦耳热 + 可逆熵热），$I = 1000 P_{\text{kW}} / V_{\text{bus}}$ 为电流（A），$R_{\text{m}\Omega}$ 为直流内阻（mΩ，乘 $10^{-3}$ 化 Ω），$T_{0,\text{K}}$ 为绝对温度（K），$\partial U_{\text{ocv}}/\partial T$ 为整包熵热系数（mV/K 须乘 $10^{-3}$ 化 V/K）。",
        r"量纲防错铁律：严禁漏乘 mΩ→Ω 或 mV/K→V/K 的 $10^{-3}$ 系数，严禁用摄氏温度直乘熵热系数。高倍率悬停（3C~5C）时 $I^2 R_\Omega$ 占 80%~92%；0.5C~1C 巡航段可逆熵热占 20%~35% 不可忽略。",
        r"Bernardi, Pawlikowski & Newman (1985)《A General Energy Balance for Battery Systems》JES 132。",
    ),
    _card(
        "CARD-PRP-008",
        "propulsion_energy",
        "esc_motor_power_electronics_heat_loss",
        "航空电驱系统（SiC/MOSFET 逆变电调 + 永磁电机）总热损耗功率预算方程",
        "电调与电机导通开关热损耗功率预算",
        "Mohan《Power Electronics》/ 孔祥浩、张卓然《航空学报》2018 电推进电力系统",
        r"输入电功率 $P_{\text{elec}}$ 经电调（ESC）与电机转换产生的电驱总废热及三相桥损耗分解为：$$Q_{\text{drive}} = P_{\text{elec}}\left(1 - \eta_{\text{esc}}\eta_{\text{motor}}\right) = Q_{\text{esc}} + Q_{\text{motor}}, \quad Q_{\text{esc}} \approx 6\left[I_{\text{rms}}^2 R_{\text{DS}} + f_{\text{sw}}(E_{\text{on}} + E_{\text{off}})\right]$$",
        r"$P_{\text{elec}}$ 为输入电功率（W），$\eta_{\text{esc}}$ 为电调效率（SiC 约 0.96~0.985，硅基 0.93~0.96），$\eta_{\text{motor}}$ 为电机效率（0.86~0.94），$Q_{\text{esc}}, Q_{\text{motor}}$ 为电调与电机热耗（W），$f_{\text{sw}}$ 为开关频率（16~40 kHz）。",
        r"即便链总效率达 $\eta_{\text{esc}}\eta_{\text{motor}} = 86.4\%$，悬停 400 kW 的载人 eVTOL 电驱瞬时废热仍达 54.4 kW。因短舱内电机电调热质量极小（热时间常数仅数十秒），须独立配置强迫风冷、定子喷油冷或液冷冷板。",
        r"孔祥浩, 张卓然等《分布式电推进飞机电力系统研究综述》航空学报 2018；冯帅等 2026。",
    ),
    _card(
        "CARD-PRP-009",
        "propulsion_energy",
        "dual_thermal_path_adiabatic_rise_rate",
        "电池包与电驱子系统物理隔离双热路绝热脉冲温升速率校核方程",
        "电池与电驱物理隔离双热路绝热温升",
        "SAE AIR6464 航空热管理指南 / 推进与能源双热路校核准则",
        r"起降短时脉冲（时长 $\Delta t$）保守绝热温升校核须将机身电池包与臂端电驱拆分为两条物理隔离回路：$$\dot{T}_{\text{batt}} = \frac{Q_{\text{batt}}}{m_{\text{batt}} c_{p,\text{batt}}}, \quad \dot{T}_{\text{drive}} = \frac{Q_{\text{drive}}}{m_{\text{drive}} c_{p,\text{drive}}}, \quad T_{\text{end}} = T_0 + \dot{T}\,\Delta t$$",
        r"$m_{\text{batt}}, c_{p,\text{batt}}$ 为电池受热质量（kg）与比热容（950~1100 J/(kg·K)）；$m_{\text{drive}}, c_{p,\text{drive}}$ 为电机电调有效热质量（kg）及比热容（420~520 J/(kg·K)）；$\dot{T}$ 为绝热温升率（K/s 或 °C/s）。",
        r"双热路隔离铁律：严禁将电池包大热容与翼尖电驱小热容相加混算！两者相隔数米且许用最高温度迥异（锂电池红线 $T_{\text{batt}} \le 55\sim 60^\circ\text{C}$，H 级绕组与 SiC 壳温上限 $T_{\text{drive}} \le 110\sim 150^\circ\text{C}$），混算会掩盖轻质电驱 60~90 s 悬停过热烧毁风险。",
        r"Incropera《Fundamentals of Heat and Mass Transfer》；GB/T 46460-2025。",
    ),
    _card(
        "CARD-PRP-010",
        "propulsion_energy",
        "pcm_three_stage_phase_change_thermodynamics",
        "电池包耦合相变材料（PCM）显热-等温熔化平台-熔后过热三阶段分段方程",
        "PCM相变材料三阶段分段热力学方程",
        "Faghri & Zhang《Multiphase Systems》/ 低空飞行器相变热管理准则",
        r"记热容 $C_b = m_{\text{batt}} c_p$、潜热 $E_p = 1000 m_{\text{pcm}} L_f$、达熔点显热 $E_m = \max(0, C_b(T_m - T_0))$，产热 $E_g = Q_{\text{batt}}\Delta t$ 终温为：$$T_{\text{end}} = \begin{cases} T_0 + E_g / C_b, & T_0 \ge T_m \lor E_g \le E_m \\ T_m, & T_0 < T_m \land E_m < E_g \le E_m + E_p \\ T_m + (E_g - E_m - E_p) / C_b, & T_0 < T_m \land E_g > E_m + E_p \end{cases}$$",
        r"$T_0, T_m, T_{\text{end}}$ 为初温、PCM 熔点（42~48°C）与终温（°C），$m_{\text{pcm}}$ 为 PCM 质量（kg），$L_f$ 为潜热（石蜡/石墨 PCM 约 160~220 kJ/kg）。",
        r"热力学铁律：1）暴晒初温 $T_0 \ge T_m$ 时起飞前 PCM 已液化耗尽潜热，严禁重复扣减 $E_p$；2）未达熔点（$E_g \le E_m$）时严禁误减潜热算出温度倒降。巡航段靠高空冷风使 PCM 凝固再生。",
        r"相变-辐射热管理综述 (2025)；Wang et al. RSER 2016。",
    ),
    _card(
        "CARD-PRP-011",
        "propulsion_energy",
        "forced_air_fin_heatsink_thermal_resistance",
        "持续巡航强迫风冷翅片散热器最大许用热阻与最小换热面积方程",
        "强迫风冷翅片散热器热阻与面积方程",
        "Incropera《Fundamentals of Heat and Mass Transfer》(8th Ed., Ch. 3)",
        r"稳态热损耗 $Q_c$ 下，受最高许用温度 $T_{\max}$ 与环境风温 $T_{\text{amb}}$ 约束的最大总热阻 $R_{\text{th,max}}$ 及翅片最小换热面积 $A_{\text{req}}$ 为：$$R_{\text{th,max}} = \frac{T_{\max} - T_{\text{amb}}}{Q_c} \ge R_{\text{TIM}} + \frac{1}{\eta_{\text{fin}} h A_{\text{req}}}, \quad A_{\text{req}} = \frac{Q_c}{\eta_{\text{fin}} h \left(T_{\max} - T_{\text{amb}} - Q_c R_{\text{TIM}}\right)}$$",
        r"$Q_c$ 为持续热损耗（W），$T_{\max}, T_{\text{amb}}$ 为器件许用上限与冷却风温（°C），$R_{\text{th,max}}, R_{\text{TIM}}$ 为总许用热阻与界面接触热阻（K/W），$h$ 为强迫对流换热系数（45~120 W/(m²·K)），$\eta_{\text{fin}} \in [0.70, 0.92]$ 为肋片效率。",
        r"风冷省去液冷泵管死重，但内风道压损会产生冷却阻力；宜将悬停电机电调翅片置于旋翼滑流高速环带（$0.5R\sim 0.85R$）下方保证零前飞风速，巡航风道采用收敛排气口降低动量损失。",
        r"Incropera et al.《Fundamentals of Heat and Mass Transfer》8th Ed. Section 3.6。",
    ),
    _card(
        "CARD-PRP-012",
        "propulsion_energy",
        "high_altitude_convective_cooling_derating",
        "高原高空低气压空气密度下降对强迫风冷换热系数 h ∝ ρ^0.8 退化修正方程",
        "高原低气压风冷对流换热退化修正",
        "Incropera《Fundamentals of Heat and Mass Transfer》/ MIL-STD-810H 低气压热效应准则",
        r"由湍流强迫对流关联式 $Nu \propto Re^{0.8} Pr^{1/3}$，恒定冷却风速下高海拔对流换热系数 $h(h)$ 相对海平面基准 $h_0$ 的密度标度退化方程为：$$\frac{h(h)}{h_0} = \left(\frac{\rho(h)}{\rho_0}\right)^{0.8}\left(\frac{k_a(T)}{k_a(T_0)}\right)^{0.2}\left(\frac{\mu(T_0)}{\mu(T)}\right)^{0.8} \approx \left(\frac{\rho(h)}{\rho_0}\right)^{0.8}$$",
        r"$h(h), h_0$ 为海拔 $h$ 与海平面标准大气下的强迫对流换热系数（W/(m²·K)），$\rho(h), \rho_0$ 为对应空气密度（kg/m³），$k_a, \mu$ 为空气导热系数与动力黏度（随温度同向缓变近似相消，密度比 0.8 次幂占主导）。",
        r"高原无人机面临“需用功率上升 + 风冷能力暴跌”双重恶化：海拔 4500 m 处（$\rho/\rho_0 \approx 0.634$），悬停轴功率上升 $+25.6\%$（铜损增幅更大），而风冷换热系数按 $0.634^{0.8}$ 跌至海平面的 69.5%（对流热阻增大 44%）。高原机型风冷散热面积须按最高海拔密度预留 $\ge 1.5\sim 1.8$ 倍裕度或改用密封液冷。",
        r"Incropera《Fundamentals of Heat and Mass Transfer》Ch. 7；GB/T 46460-2025 低气压试验。",
    ),
    _card(
        "CARD-PRP-013",
        "propulsion_energy",
        "hv_bus_series_parallel_harness_tradeoff",
        "电池包串并联拓扑 (N_s S N_p P) 高压母线升压对线束质量与欧姆损耗折减律",
        "高压母线串并联拓扑与线束减重准则",
        "Barzkar & Ghassemi (IEEE Access, 2020) 多电与全电飞机电力系统综述",
        r"电芯数 $N_c = N_s N_p$ 与功率 $P_e$ 恒定时，同相对压降率 $(\Delta V/V_b)$ 下主配电导体质量随母线电压平方反比骤降：$$V_b = N_s U_{\text{cell}}, \quad I_b = \frac{P_e}{V_b}, \quad m_{\text{wire}} = \frac{2 \rho_c \varrho_e L_w^2 P_e}{\left(\Delta V/V_b\right) V_b^2} \propto \frac{1}{V_b^2}$$",
        r"$N_s, N_p$ 为串并联数，$U_{\text{cell}}$ 为单芯标称电压（三元 3.7 V，铁锂 3.2 V），$\rho_c, \varrho_e$ 为导体密度（kg/m³）与电阻率（Ω·m），$L_w$ 为单程线长（m），$\Delta V/V_b \le 2\%\sim 3\%$。",
        r"电压谱系：轻小型机（$<5\text{ kW}$）用 22~52 V；中型复合翼（15~60 kW）用 100~200 V；载人 eVTOL（200~800 kW）须用 400~800 V DC 高压配 SiC 电调减重，长汇流排可用铝排代铜（等电导铝重仅为铜的 48.5%）。",
        r"Barzkar & Ghassemi (2020) IEEE Access。",
    ),
    _card(
        "CARD-PRP-014",
        "propulsion_energy",
        "thermal_runaway_propagation_barrier",
        "航空锂电池包热失控（TR）链式蔓延阻断隔热层最小热阻判据",
        "锂电池热失控蔓延阻断隔热热阻准则",
        "RTCA DO-311A《Rechargeable Lithium Batteries》/ SC-21-006 / GB/T 46460-2025",
        r"热失控单体（峰值 $T_{\text{TR}}$）向邻芯（自产热温度 $T_{\text{on}}$）导热热流须低于散热，气凝胶垫最小面热阻 $R''_{\text{ins}}$ 判据为：$$q''_{\text{TR}} = \frac{k_{\text{ins}}}{\delta_{\text{ins}}}\left(T_{\text{TR}} - T_{\text{adj}}\right) < q''_{\text{cool}}, \quad R''_{\text{ins}} = \frac{\delta_{\text{ins}}}{k_{\text{ins}}} \ge \frac{\Delta H_{\text{adj}}}{A_f C_{\text{cell}}\left(T_{\text{on}} - T_0\right)}$$",
        r"$T_{\text{TR}}$ 为峰值温度（700~950°C），$T_{\text{on}}$ 为邻芯临界温度（120~150°C），$k_{\text{ins}}, \delta_{\text{ins}}$ 为气凝胶导热率（0.018~0.026 W/(m·K)）与厚度（1.5~3.0 mm），$\Delta H_{\text{adj}}$ 为传入热量（J）。",
        r"适航底线（DO-311A / SC-21-002 / 006）：单芯热失控时须靠气凝胶阻断、定向泄压（避开乘员舱与主翼梁）及耐烧穿箱盖，保证 $\ge 15\sim 30\text{ min}$ 应急迫降窗口内无包级爆燃。",
        r"RTCA DO-311A；Sripad et al. (2021)；GB/T 46460-2025。",
    ),
    _card(
        "CARD-PRP-015",
        "propulsion_energy",
        "motor_propeller_torque_speed_matching",
        "无刷电机外特性与定距螺旋桨二次方负载转矩交点稳态转速闭式求解方程",
        "电机与螺旋桨转矩转速稳态匹配方程",
        "全权《多旋翼飞行器设计与控制》第4章 / Drela 电机螺旋桨匹配理论",
        r"给定油门占空比 $\sigma_{\text{thr}} \in (0,1]$ 与母线电压 $V_{\text{bus}}$，联立电机线性电磁转矩与螺旋桨二次方阻矩 $M_{\text{aero}} = k_M \omega^2$ 得唯一稳态角速度解析解 $\omega^*$：$$\omega^* = \frac{-\frac{K_t K_e}{R_m} + \sqrt{\left(\frac{K_t K_e}{R_m}\right)^2 + 4 k_M\left(\frac{K_t \sigma_{\text{thr}} V_{\text{bus}}}{R_m} - M_0\right)}}{2 k_M}$$",
        r"$\omega^* = 2\pi N_{\text{rpm}}/60$ 为稳态角速度（rad/s），$K_e = K_t = 60/(2\pi K_v)$ 为反电势与转矩常数（V·s/rad ≡ N·m/A），$R_m$ 为回路总内阻（Ω），$M_0 = K_t I_0$ 为空载摩擦转矩（N·m），$k_M = \frac{C_P}{8\pi^3}\rho D^5$ 为螺旋桨阻矩系数（N·m·s²/rad²）。",
        r"配桨最优油门窗口：满载额定悬停油门 $\sigma_{\text{thr,hov}}$ 宜落在 45%~58% 区间。若 $<35\%$ 说明电机过重且电调低占空比开关损耗偏高；若 $>68\%$ 则在高原低密度、强阵风姿态配平或单发失效（OEI）重构时缺乏向上加速推力裕度。",
        r"全权《多旋翼飞行器设计与控制》4.4节稳态参数计算；Drela (MIT) Motor-Propeller Matching。",
    ),
    _card(
        "CARD-PRP-016",
        "propulsion_energy",
        "pemfc_polarization_parasitic_heat_balance",
        "氢燃料电池（PEMFC）极化电压、电堆废热功率与空压机寄生损耗平衡方程",
        "氢燃料电池极化效率与废热散热方程",
        "O'Hayre《Fuel Cell Fundamentals》/《航空学报》2025 氢能源无人机综述",
        r"质子交换膜燃料电池电堆低热值效率 $\eta_{\text{st}}$、净电功率 $P_{\text{fc,net}}$ 及冷却回路须排散的低品位废热功率 $Q_{\text{fc}}$ 为：$$\eta_{\text{st}} = \mu_f \frac{V_{\text{cell}}}{1.254}, \quad P_{\text{fc,net}} = N_{\text{fc}} V_{\text{cell}} I_{\text{fc}} - P_{\text{comp}}(h) - P_{\text{BOP}}, \quad Q_{\text{fc}} = N_{\text{fc}}\left(1.254 - V_{\text{cell}}\right) I_{\text{fc}}$$",
        r"$V_{\text{cell}}$ 为单片工作电压（0.62~0.72 V，1.254 V 为氢低热值热中性电势），$\mu_f \approx 0.95\sim 0.99$ 为氢利用率，$N_{\text{fc}}$ 为串联片数，$I_{\text{fc}}$ 为电流（A），$P_{\text{comp}}(h), P_{\text{BOP}}$ 为空压机与辅机功耗（W）。",
        r"两大工程瓶颈：1）电堆效率 50%~55%，输出 50 kW 电功伴随约 45 kW 废热，且膜许用水温仅 75~85°C（与夏温温差小），所需散热器远大于同功率内燃机；2）海拔超 3000 m 氧分压下降，空压机功耗飙升至毛功率的 15%~22%。",
        r"O'Hayre et al.《Fuel Cell Fundamentals》Ch. 3 & 9；《氢能源无人机关键技术研究进展》2025。",
    ),
    _card(
        "CARD-PRP-017",
        "propulsion_energy",
        "battery_cycle_calendar_degradation_model",
        "航空锂电池高倍率循环与日历复合容量衰减（Arrhenius-幂律）寿命模型",
        "锂电池循环与日历复合容量衰减模型",
        "Bills, Sripad & Viswanathan (CMU, 2020) / Schmalstieg 半经验寿命模型",
        r"计及倍率 $C_{\text{rate}}$、绝对温度 $T_{\text{K}}$、$\text{DoD}$ 与安时吞吐量 $Ah$ 的电池健康度 $\text{SOH}$ 复合衰退模型为：$$Q_{\text{loss}} = k_{\text{cal}}\exp\!\left(-\frac{E_{a,1}}{R_u T_{\text{K}}}\right) t^{0.5} + k_{\text{cyc}}(C_{\text{rate}}, \text{DoD})\exp\!\left(-\frac{E_{a,2}}{R_u T_{\text{K}}}\right) Ah^{z}, \quad \text{SOH} = 1 - Q_{\text{loss}}$$",
        r"$Q_{\text{loss}}$ 为不可逆容量损失分数（0.15~0.20 即退役），$E_{a,1}, E_{a,2}$ 为副反应活化能（J/mol），$R_u = 8.3145\text{ J/(mol·K)}$，$t$ 为存储天数（d），$Ah$ 为累计吞吐量（A·h），$z \in [0.55, 0.85]$。",
        r"eVTOL 高频快充快放（起降 3.5C + 2C~3C 快充）严苛：较最佳温窗 [20°C, 35°C] 每升高 10 K，副反应速率约翻倍、寿命减半；$<10^\circ\text{C}$ 低温下若未预热直接 $>1\text{C}$ 快充，负极析锂枝晶会诱发内短路风险。",
        r"Bills, Sripad & Viswanathan (CMU, 2020)《Universal Battery Degradation Model for Electric Aircraft》。",
    ),
    _card(
        "CARD-PRP-018",
        "propulsion_energy",
        "liquid_cold_plate_channel_heat_transfer",
        "高功重比电驱与电池包蛇形微通道液冷冷板对流传热及泵功压降方程",
        "蛇形微通道液冷冷板传热与压降方程",
        "Incropera《Fundamentals of Heat and Mass Transfer》Ch. 8 / 航空液冷热控准则",
        r"50% 水-乙二醇防冻液在水力直径 $D_h = 4 A_c / P_w$ 微通道冷板内的传热、总压降 $\Delta p$ 与水泵电耗 $P_{\text{pump}}$ 为：$$Q_{\text{cool}} = \dot{m}_c c_{p,c}\left(T_{\text{out}} - T_{\text{in}}\right) = h_c A_{\text{ch}}\Delta T_{\text{lm}}, \quad \Delta p = \left(f_D \frac{L_c}{D_h} + \sum K_m\right)\frac{\rho_c u_c^2}{2}, \quad P_{\text{pump}} = \frac{\dot{m}_c \Delta p}{\rho_c \eta_p}$$",
        r"$\dot{m}_c$ 为流量（kg/s），$c_{p,c} \approx 3350\text{ J/(kg·K)}$（冰点 $-37^\circ\text{C}$），$T_{\text{in}}, T_{\text{out}}$ 为进出口液温（°C），$h_c = Nu\,k_c / D_h$ 为内流换热系数（1500~6000 W/(m²·K)），$f_D, K_m$ 为沿程与弯头损失系数。",
        r"eVTOL 电池包内部电芯最大温差红线为 $\Delta T_{\text{max}} \le 5.0\text{ K}$。采用双向逆流分流口琴管冷板替代单向长蛇形管，可降首尾温差 50% 以上并缩减压降至 1/4，使泵功控制在总电功率 0.3%~0.8% 以内。",
        r"Incropera《Fundamentals of Heat and Mass Transfer》8th Ed. Ch. 8 & Ch. 11。",
    ),
    _card(
        "CARD-PRP-019",
        "propulsion_energy",
        "paschen_law_high_voltage_insulation_altitude",
        "高海拔高压电推进（400V~800V）帕邢定律（Paschen's Law）局部放电击穿边界",
        "高海拔高压电推进帕邢击穿绝缘准则",
        "IEC 60664-1 / SAE AS50881 航空布线规范 / 高电压航空绝缘物理准则",
        r"空气间隙击穿电压 $V_b$ 是气压与间距乘积 $(p d)$ 的凸函数，高压 SiC 电驱防电晕局部放电安全判据为：$$V_b(p d) = \frac{B_g\,(p d)}{\ln\left(A_g\,p d\right) - \ln\left[\ln\left(1 + \gamma_{\text{se}}^{-1}\right)\right]}, \quad V_{\text{peak}} = \kappa_{\text{os}} V_{\text{bus}} < \frac{\text{PDIV}(p)}{f_{\text{ins}}}$$",
        r"$p$ 为气压（Pa），$d$ 为电气间隙（m），空气 $A_g \approx 11.25\text{ (Pa·m)}^{-1},\ B_g \approx 273.8\text{ V/(Pa·m)}$，$V_{\text{peak}}$ 为计入 SiC 反射过冲 $\kappa_{\text{os}} \in [1.3, 1.8]$ 的尖峰电压（V），$\text{PDIV}(p)$ 为局部放电起始电压。",
        r"帕邢曲线在 $p d \approx 0.75\text{ Pa·m}$ 处有最低击穿极值 $V_{b,\min} \approx 327\text{ V}$。常压完好的 800 V 电机（尖峰超 1200 V）升至 4000~8000 m 低气压时 PDIV 显著跌落，局部电晕会蚀穿普通漆膜致相间短路，须加大爬电间隙并采用 VPI 浸漆与耐电晕漆包线。",
        r"Madonna et al. (IEEE TIE, 2018) Electrical Machines for More Electric Aircraft PDIV。",
    ),
    _card(
        "CARD-PRP-020",
        "propulsion_energy",
        "redundant_power_bus_sspc_isolation",
        "多发 eVTOL 交叉隔离直流配电母线架构与固态功率控制器（SSPC）故障切除判据",
        "多发隔离配电母线与SSPC故障切除准则",
        "EASA SC-VTOL.2430 / SC-21-002 / SC-21-006 VHS.2430 储能与配电隔离",
        r"含 $M$ 组独立电池支路的容错直流配电网，单支路金属性短路不扩散的焦耳积分（$I^2 t$）与剩余母线应急功率充裕度判据为：$$\int_0^{t_{\text{trip}}} i_f^2(t)\,\mathrm{d}t < \left(I^2 t\right)_{\text{melt}}, \quad (M - 1) P_{\text{pack,peak}} \ge P_{\text{hov,OEI}}, \quad t_{\text{trip,SSPC}} \le 50\,\mu\text{s}$$",
        r"$M$ 为物理与电气隔离的独立电池支路数（载人 eVTOL 常取 $M \ge 4$），$i_f(t)$ 为电调桥臂击穿或汇流排短路电流（A），$t_{\text{trip,SSPC}}$ 为碳化硅固态功率控制器（SSPC）或爆炸熔断器分断时间（s），$P_{\text{pack,peak}}$ 为单包应急峰值输出功率（kW）。",
        r"共模失效阻断红线：严禁将全部电池包无快速双向隔离直接硬并联于单一直流母线，否则任一电调直通短路会瞬间拉垮全机电压致全部旋翼停转。成熟架构采用对角交叉分组独立母线，单母线故障切除时仅损失中心对称动力组，其余独立母线无扰动接管升力完成受控着陆。",
        r"SC-21-006《AE200-100专用条件》VHS.2430 储能与配电独立性；SAE AIR6326。",
    ),
    _card(
        "CARD-PRP-021",
        "propulsion_energy",
        "regenerative_windmilling_overvoltage_limit",
        "陡下滑风车制动/再生发电功率回馈与直流母线过压及电池快充边界判据",
        "下滑风车再生发电与母线过压边界准则",
        "NASA X-57 Regenerative Windmilling Study / 航空四象限电调稳压准则",
        r"陡下滑减速螺旋桨进入负拉力风车象限（$C_T, C_P < 0$），电调回馈母线再生功率 $P_{\text{reg}}$ 与防过压判据为：$$P_{\text{reg}} = \eta_{\text{gen}}\eta_{\text{esc}}\left|P_{\text{wm}}\right| \le \min\left(I_{\text{chg,max}} V_{\text{bus}},\,P_{\text{brk}}\right), \quad V_{\text{bus}} = U_{\text{ocv}} + I_{\text{reg}} R_{\text{int}} \le N_s V_{\text{cell,max}}$$",
        r"$P_{\text{wm}}, P_{\text{reg}}$ 为风车轴功率与回馈电功率（W），$I_{\text{chg,max}}(\text{SOC}, T)$ 为 BMS 最大允许充电电流（A），$P_{\text{brk}}$ 为泄放电阻容量（W），$V_{\text{cell,max}}$ 为单芯充电上限（三元 4.20~4.25 V）。",
        r"高危工况：刚起飞满电（$\text{SOC} > 90\%$）或高空低温（$T < 5^\circ\text{C}$，$I_{\text{chg,max}} \approx 0$）下若开启再生发电，母线电压会毫秒级飙升击穿 MOSFET 或触发 BMS 断电。电调须联动 BMS 限流，满电或低温自动切换为零电流气动阻尼。",
        r"Clarke & Alonso (Stanford) Regenerative Descent；RTCA DO-311A。",
    ),
]


# ==============================================================================
# 5. FLIGHT CONTROL & NAVIGATION (CARD-FCN-001 ~ CARD-FCN-021, 21 cards)
# ==============================================================================

FLIGHT_CONTROL_NAV_CARDS: list[dict[str, str]] = [
    _card(
        "CARD-FCN-001",
        "flight_control_nav",
        "rigid_body_6dof_newton_euler_dynamics",
        "刚体六自由度（6-DOF）机体坐标系牛顿-欧拉平动与转动动力学方程",
        "刚体六自由度牛顿欧拉动力学方程",
        "Stevens, Lewis & Johnson《Aircraft Control and Simulation》(3rd Ed., Ch. 1)",
        r"北东地惯性系与前右下（FRD）固连机体系下，计入哥氏项与旋翼转子陀螺力矩的 6-DOF 非线性动力学方程为：$$m\left(\dot{v}_b + \omega_b \times v_b\right) = m R_{bi} g_i + F_a + F_p, \quad J_b\dot{\omega}_b + \omega_b \times \left(J_b\omega_b + \sum_{k=1}^{N} h_{r,k}\right) = \tau_a + \tau_p$$",
        r"$m$ 为全机质量（kg），$v_b=[u,v,w]^T$ 为机体系线速度（m/s），$\omega_b=[p,q,r]^T$ 为角速率（rad/s），$R_{bi} \in SO(3)$ 为姿态阵（尾座式等大姿态机动须用四元数规避 $\theta=\pm 90^\circ$ 欧拉奇异），$J_b$ 为转动惯量（kg·m²），$h_{r,k}$ 为转子角动量（kg·m²/s）。",
        r"偶数正反桨对称悬停时 $\sum h_{r,k} \approx 0$；一旦单发失效（OEI）打破正反桨平衡，或倾转旋翼短舱快速倾转（附加 $-\sum \dot{h}_{r,k}$ 进动力矩），强陀螺耦合会显著偏移姿态极点，内环控制律须前馈解耦补偿。",
        r"Stevens, Lewis & Johnson《Aircraft Control and Simulation》3rd Ed. Section 1.5。",
    ),
    _card(
        "CARD-FCN-002",
        "flight_control_nav",
        "multirotor_control_allocation_pseudoinverse",
        "多旋翼控制分配混控矩阵 B ∈ R^(4×N) 与带执行器限幅的加权伪逆分配律",
        "多旋翼混控矩阵与加权伪逆控制分配",
        "Johansen & Fossen (Automatica, 2013) / 全权《多旋翼飞行器设计与控制》",
        r"将广义力-力矩指令 $\nu = [T_{\text{tot}}, \tau_x, \tau_y, \tau_z]^T \in \mathbb{R}^4$ 映射至 $N$ 桨非负拉力 $u \in [0, T_{\max}]^N$ 的混控矩阵 $B \in \mathbb{R}^{4\times N}$ 与加权伪逆解为：$$\nu = B u, \quad B_{:,i} = \left[\cos\gamma_i,\,-y_i\cos\gamma_i,\,x_i\cos\gamma_i,\,s_i k_\tau\cos\gamma_i + R_i\sin\gamma_i\right]^T, \quad u^* = W^{-1} B^T\left(B W^{-1} B^T\right)^{-1}\nu$$",
        r"$(x_i, y_i)$ 为机体系桨位坐标（m，臂长 $R_i$），$s_i \in \{+1, -1\}$ 为反扭符号，$k_\tau = Q_i/T_i$ 为反扭力臂（0.015~0.035 m），$\gamma_i$ 为切向侧倾角（平面构型 $\gamma_i=0$），$W \succ 0$ 为健康度加权对角阵。",
        r"抗饱和优先级重分配铁律：伪逆解 $u^*$ 越出 $[0, T_{\max}]$ 时严禁直接硬截断（会扭曲力矩方向致翻滚坠机），须执行三级优先级裁剪：第一保滚转/俯仰 $(\tau_x, \tau_y)$ $\succ$ 第二保总升力 $T_{\text{tot}}$ $\succ$ 最低优先自动缩减偏航 $\tau_z$。",
        r"Johansen & Fossen (2013) Automatica 49: 1087-1103；PX4 Control Allocation。",
    ),
    _card(
        "CARD-FCN-003",
        "flight_control_nav",
        "oei_zero_moment_thrust_lp1",
        "多旋翼单发失效（OEI）零力矩最大剩余升力线性规划（LP-1）必要条件校核",
        "单发失效零力矩最大剩余推力线性规划",
        "Du, Quan et al. (JGCD, 2015) Controllability of Multicopters / 多旋翼容错控制准则",
        r"第 $k$ 桨完全失效（$u_k = 0$）时，剩余健康桨在三轴净寄生力矩严格为零前提下的最大静态总升力由线性规划（LP-1）求解：$$T_{\text{OEI}}^{(k)} = \max_{u} \mathbf{1}^T u \;\;\text{s.t.}\;\; B_{2:4} u = 0,\ 0 \le u_i \le T_{\max}\ (i \neq k),\ u_k = 0, \quad \text{TWR}_{\text{OEI}}^{(k)} = \frac{T_{\text{OEI}}^{(k)}}{W} \ge 1.15$$",
        r"$B_{2:4} \in \mathbb{R}^{3\times N}$ 为混控矩阵三轴力矩行，$T_{\max}$ 为单桨应急峰值可用推力（N），$W = m_{\text{MTOW}} g_0$ 为起飞重力（N），$\text{TWR}_{\text{OEI}}^{(k)}$ 为零力矩静态剩余推重比。",
        r"关键警示：$\text{TWR}_{\text{OEI}} \ge 1.15$ 仅是单发失效 4-DOF 可控的必要条件而非充分条件！平面交替正六旋翼（PNPNPN）单桨停转后对侧同向桨被迫归零，其余四桨虽可满足 $\text{TWR}_{\text{OEI}} > 1.5$，但卡在非负边界上导致对称轴单向不可控，须联合 LP-2 力矩球半径校核。",
        r"Du, Quan, Yang & Cai (2015)《Controllability Analysis for Multirotor Helicopter Rotor Degradation》JGCD。",
    ),
    _card(
        "CARD-FCN-004",
        "flight_control_nav",
        "oei_six_direction_torque_ball_radius_lp2",
        "单发失效额定悬停点六向可控力矩内切球半径 r_τ,min 充要判据（揭示交替正六旋翼秩亏）",
        "单发失效六向可控力矩球半径充要判据",
        "Schneider et al. (ICRA, 2012) / Du & Quan《Journal of Guidance, Control, and Dynamics》",
        r"在悬停平面 $\mathbf{1}^T u = W$ 上，以尺度 $S=[W R, W R, W k_\tau]^T$ 沿三轴正负六向 $d \in \{\pm e_1, \pm e_2, \pm e_3\}$ 求解 LP-2，得 OEI 全姿态可控充要判据：$$r_{\tau,\min}^{(k)} = \min_{d} \left\{\max_{u,\,\alpha \ge 0}\alpha \;\middle|\; \mathbf{1}^T u=W,\ B_{2:4} u = \alpha(S\odot d),\ 0 \le u_i \le T_{\max},\ u_k=0\right\} \ge 0.05$$",
        r"$r_{\tau,\min}^{(k)}$ 为第 $k$ 桨失效后悬停点三维六向最小归一化可控力矩内切球半径（无量纲）。完整 4-DOF 容错悬停充要条件为 $\text{TWR}_{\text{OEI}}^{(k)} \ge 1.15$ 且 $r_{\tau,\min}^{(k)} \ge 0.05$。",
        r"构型分水岭：1）平面四旋翼与平面交替正六旋翼（`+-+-+-`）单桨失效后均有 $r_{\tau,\min} = 0 < 0.05$（0/6 桨 4-DOF 可控）；2）非交替六旋翼（`++--+-`）仅 4/6 桨位可控；3）平面八旋翼、共轴八桨（X8）或切向侧倾六旋翼可实现全桨位 $r_{\tau,\min} > 0.25$ 的真 4-DOF 容错悬停。",
        r"Du, Quan et al. (JGCD, 2015) Positive Controllability；Schneider et al. (ICRA, 2012)。",
    ),
    _card(
        "CARD-FCN-005",
        "flight_control_nav",
        "relaxed_yaw_3dof_emergency_landing",
        "四旋翼/交替六旋翼单发或对桨失效放弃偏航轴（3-DOF）自旋紧急迫降判据",
        "放弃偏航轴3-DOF高速自旋受控迫降",
        "Mueller & D'Andrea (IEEE T-RO, 2014) / Sun, de Visser & Chu (TU Delft, 2020)",
        r"单发失效丧失偏航平衡时，主动放弃偏航控制令机体定常自旋（$\omega_z = r_{\text{spin}}$），降阶 3-DOF 周期稳定迫降条件为：$$T_{3\text{D}}^{(k)} = \max_{u} \mathbf{1}^T u \;\;\text{s.t.}\;\; B_{2:3} u = 0,\ 0 \le u_i \le T_{\max},\ u_k = 0, \quad \frac{T_{3\text{D}}^{(k)}}{W} \ge 1.05, \quad |r_{\text{spin}}| = \sqrt{\frac{|\tau_{z,\text{ub}}|}{k_{d,z}}} < \omega_{\text{sat}}$$",
        r"$B_{2:3} \in \mathbb{R}^{2\times N}$ 为滚转与俯仰约化混控阵，$\tau_{z,\text{ub}}$ 为不平衡反扭力矩（N·m），$k_{d,z}$ 为旋转阻尼系数，$r_{\text{spin}}$ 为稳态自旋角速度（四旋翼剩三桨达 15~35 rad/s），$\omega_{\text{sat}}$ 为陀螺仪量程（须 $\ge 2000\text{ °/s}$）。",
        r"适用边界：将期望推力矢量投影至高速旋转机体系周期调制，可挽救轻小型物流多旋翼免于翻滚坠毁实现软迫降；但因伴随剧烈高速自旋眩晕，严禁将 3-DOF 自旋迫降作为载人 eVTOL 单点失效适航符合性手段。",
        r"Mueller & D'Andrea (2014) IEEE T-RO 30(2): 452-465；Sun et al. (arXiv:2002.07837)。",
    ),
    _card(
        "CARD-FCN-006",
        "flight_control_nav",
        "indi_angular_acceleration_control",
        "增量非线性动态逆（INDI）角加速度直接反馈无模型抗扰姿态控制律",
        "增量非线性动态逆INDI抗扰控制律",
        "Sieberling, Chu & Mulder (JGCD, 2010) / Smeur, Chu & de Croon (JGCD, 2016)",
        r"以同步低通滤波后的实测角加速度 $\dot{\omega}_f$ 代替不确定气动力矩模型，一阶展开求控制增量的 INDI 姿态控制律为：$$J_b\dot{\omega} \approx J_b\dot{\omega}_f + G_m(x)\left(u - u_f\right) \implies u = u_f + G_m^{\dagger}(x) J_b\left(\nu_\omega - \dot{\omega}_f\right)$$",
        r"$\nu_\omega = \dot{\omega}_{\text{ref}} + K_p(\omega_{\text{ref}} - \omega)$ 为期望角加速度伪控制量（rad/s²），$\dot{\omega}_f, u_f$ 为经相同截止频率与相位二阶滤波器同步对齐后的实测角加速度与当前执行器状态（如转速平方 $\Omega_f^2$），$G_m(x) = \partial\tau/\partial u$ 为控制效能矩阵。",
        r"INDI 是倾转过渡段与缺桨容错飞控首选架构：慢于采样率（500~1000 Hz）的切变阵风、滑流干扰力矩与重心偏移均由 $\dot{\omega}_f$ 一步抵消，仅依赖惯量与局部控制导数 $G_m$。工程关键在于 $\dot{\omega}_f$ 与 $u_f$ 滤波延迟必须严格一致，否则相位失配会诱发高频振荡。",
        r"Smeur, Chu & de Croon (2016)《Adaptive INDI for Attitude Control of MAVs》JGCD 39(3)。",
    ),
    _card(
        "CARD-FCN-007",
        "flight_control_nav",
        "cascaded_loop_bandwidth_separation",
        "串级飞行控制系统（执行器-角速率-姿态角-位置外环）频域带宽分离准则",
        "串级飞控内外环带宽分离整定准则",
        "Tischler & Remple《Aircraft and Rotorcraft System Identification》/ PX4 串级飞控规范",
        r"四层串级闭环保证 $\text{PM} \ge 45^\circ$ 与 $\text{GM} \ge 6\text{ dB}$，各环穿越频率（rad/s）须满足 3~5 倍时间尺度分离：$$\omega_p \le \frac{1}{3}\omega_v \le \frac{1}{9}\omega_a \le \frac{1}{27}\omega_r \le \frac{1}{81}\omega_{\text{act}}, \quad \omega_r \le \frac{1}{3\tau_{\text{act}} + 2 T_d}$$",
        r"$\omega_{\text{act}} = 1/\tau_{\text{act}}$ 为执行器带宽（小桨 $\tau_{\text{act}} \approx 15\sim 35\text{ ms}$，大桨定距 eVTOL 劣化至 80~180 ms），$T_d$ 为纯延迟（4~12 ms），$\omega_r, \omega_a, \omega_v, \omega_p$ 为角速率、姿态、速度与位置环带宽。",
        r"大型 eVTOL 定距变转速瓶颈：桨径增至 2.5 m 时惯量按 $D^5$ 激增，$\tau_{\text{act}} \approx 0.15\text{ s}$ 迫使 $\omega_r \le 2.0\text{ rad/s}$，难抑楼宇阵风；引入高带宽（$>30\text{ rad/s}$）变总距舵机直接改变迎角可突破惯量限制。",
        r"Tischler et al.《Practical Methods for Aircraft and Rotorcraft Flight Control Design》(AIAA)。",
    ),
    _card(
        "CARD-FCN-008",
        "flight_control_nav",
        "tiltrotor_transition_corridor_control_bounds",
        "倾转旋翼纵向过渡段切换动力学配平与倾转角速率走廊约束方程",
        "倾转旋翼纵向过渡配平与倾转速率约束",
        "CN120066112B 倾转旋翼状态约束过渡控制 / Ducard & Allenspach (AST, 2021)",
        r"等高加速倾转过渡（$\dot{h} = 0 \implies \theta = \alpha$）下，短舱倾角 $\beta_m(t)$ 与机翼卸载、加速度 $\dot{V}$ 及防失速迎角的耦合约束为：$$T\sin(\beta_m + \alpha) + \frac{1}{2}\rho V^2 S_w C_L = W, \quad T\cos(\beta_m + \alpha) - \frac{1}{2}\rho V^2 S_w C_D = m\dot{V}, \quad \alpha(t) \le \alpha_{\text{stall}} - \Delta\alpha_m$$",
        r"$V$ 为空速（m/s），$\alpha$ 为迎角（预留失速裕度 $\Delta\alpha_m \ge 3^\circ\sim 4^\circ$），$T$ 为总推力（N），$\beta_m$ 为短舱倾角（90° 悬停，0° 巡航），倾转角速率受机械与非定常气动限制满足 $|\dot{\beta}_m| \le 8^\circ\sim 20^\circ\text{/s}$。",
        r"防过渡掉高准则：按开环固定时间下放短舱易在空速未建立时诱发失速下坠；闭环须将倾转角设为空速调度函数 $\beta_{m,\text{cmd}}(V)$，并用 MPC 或障碍李雅普诺夫函数硬约束高度误差 $|\Delta h| \le 2\text{ m}$ 与电机峰值功率。",
        r"Ducard & Allenspach (2021)《Review of designs and flight control of hybrid VTOL UAVs》AST 118。",
    ),
    _card(
        "CARD-FCN-009",
        "flight_control_nav",
        "tecs_airspeed_altitude_decoupling",
        "固定翼/复合翼巡航模态总能量控制系统（TECS）空速与高度解耦控制律",
        "总能量控制TECS空速高度解耦方程",
        "Lambregts (NASA/Boeing, AIAA 1983) Total Energy Control System / PX4 FW Control",
        r"利用无量纲比总机械能率 $\dot{E}_s$（油门推力主导）与比能量分配差率 $\dot{L}_s$（升降舵俯仰主导）解耦空速-高度强耦合的经典 TECS 方程为：$$\dot{E}_s = \frac{\dot{h}}{V} + \frac{\dot{V}}{g_0} = \gamma + \frac{\dot{V}}{g_0} = \frac{T - D}{W}, \quad \dot{L}_s = (2 - w_V)\gamma - w_V\frac{\dot{V}}{g_0}$$",
        r"单位重量总机械能为 $h + V^2/(2 g_0)$（m），$\gamma = \dot{h}/V$ 为航迹倾角（rad），$\dot{V}/g_0$ 为纵向惯性加速度比，$T, D, W$ 为推力、阻力与重力（N），$w_V \in [0, 2]$ 为空速优先权重因子（常规巡航取 $w_V = 1.0$），油门与俯仰角分别按 $\dot{E}_s$ 与 $\dot{L}_s$ 误差作 PI 控制。",
        r"传统独立“升降舵控高、油门控速”在风切变或推力饱和时极易引发拉杆抽干动能的失速螺旋坠机。TECS 在检测到推力打满欠速（Underspeed）时自动将权重置为 $w_V \to 2.0$，强制升降舵低头牺牲高度以优先死保安全空速 $V \ge 1.15\,V_s$ 不失速。",
        r"Lambregts (1983)《Vertical Flight Path and Speed Control Autopilot Using Total Energy Principles》AIAA 83-2239。",
    ),
    _card(
        "CARD-FCN-010",
        "flight_control_nav",
        "es_ekf_imu_mechanization_observability",
        "误差状态扩展卡尔曼滤波（ES-EKF）15维惯导误差传播与航向零偏可观性判据",
        "误差状态卡尔曼滤波ES-EKF与可观性",
        "Solà《Quaternion Kinematics for the Error-State Kalman Filter》/ Farrell《Aided Navigation》",
        r"积分 IMU 比力 $f_b$ 与角速率 $\omega_m$，切空间 15 维误差向量 $\delta x = [\delta p, \delta v, \delta\theta, \delta b_a, \delta b_g]^T$ 传播方程为：$$\delta\dot{p} = \delta v, \quad \delta\dot{v} = -R_{ib}\left[f_b - b_a\right]_\times\delta\theta - R_{ib}\delta b_a + n_a, \quad \delta\dot{\theta} = -\left[\omega_m - b_g\right]_\times\delta\theta - \delta b_g + n_g$$",
        r"$\delta p, \delta v$ 为位置（m）与速度误差（m/s），$\delta\theta \in \mathbb{R}^3$ 为李代数小失准角（rad，规避四元数协方差奇异），$\delta b_a, \delta b_g$ 为加计与陀螺零偏误差，$[\cdot]_\times$ 为反对称叉乘阵。",
        r"可观性判据：定常匀速平飞或悬停时比力恒沿铅垂向 $-g_i$，$[f_b-b_a]_\times$ 核空间对应绕重力轴的偏航误差 $\delta\psi$。若仅靠单天线 GNSS 且无水平加减速机动、磁罗盘或双天线 RTK 测向，航向漂移会诱发多旋翼画圈发散。",
        r"Solà (2017) arXiv:1711.02508；PX4 EKF2。",
    ),
    _card(
        "CARD-FCN-011",
        "flight_control_nav",
        "gnss_denied_vio_lidar_slam_drift",
        "GNSS 拒止环境下双目视觉惯性里程计（VIO）基线深度误差与漂移抑制准则",
        "GNSS拒止双目VIO测距误差与尺度可观性",
        "Scaramuzza & Zhang (IEEE RAM, 2018) / Chang et al. (RAS, 2023) 拒止导航综述",
        r"双目相机立体视差三角测距深度误差 $\sigma_Z$ 随距离二次方增长，无回环重定位下视觉/激光惯性里程计（VIO/LIO）累积水平漂移上界为：$$Z = \frac{f_c B_s}{d}, \quad \sigma_Z = \frac{Z^2}{f_c B_s}\sigma_d, \quad \|\Delta\mathbf{p}_{xy}\|_2 \le \epsilon_{\text{drift}}\,D_{\text{travel}}$$",
        r"$Z$ 为特征点深度（m），$f_c$ 为像素焦距（px），$B_s$ 为双目物理基线（m，机载常取 0.08~0.25 m），$d$ 为视差（px，匹配标准差 $\sigma_d \approx 0.25\sim 0.5\text{ px}$），$D_{\text{travel}}$ 为累计航程（m），$\epsilon_{\text{drift}}$ 为无回环里程漂移率（紧耦合双目 VIO 约 0.3%~1.2%，3D LiDAR-SLAM 约 0.05%~0.3%）。",
        r"高空拒止导航退化对策：当离地高度 $h > 30\sim 50\text{ m}$（$Z \gg 50 B_s$）时，$\sigma_Z$ 发散使双目退化为单目纯方向角传感器；若飞机保持匀速直线巡航（零加速度激励），全局尺度因子将丧失可观性而漂移。高空长航程拒止导航须融合气压/雷达高度表锁定垂向绝对尺度，并结合地形/卫星影像匹配消除累积误差。",
        r"Chang et al. (2023)《UAV autonomous navigation in GPS-denied environments》RAS 170: 104533；arXiv:2303.03804。",
    ),
    _card(
        "CARD-FCN-012",
        "flight_control_nav",
        "pitot_static_ias_to_tas_calibration",
        "皮托管动压测量、指示空速/当量空速与真空速换算 V_TAS = V_IAS√(ρ0/ρ) 方程",
        "动压皮托管标定与指示空速真空速换算",
        "Anderson《Introduction to Flight》(8th Ed., Ch. 4) / 航空大气数据计算机标准",
        r"低亚音速不可压区（$M < 0.3$）皮托管动压 $\Delta p_q = p_0 - p_s$ 与指示/当量空速 $V_{\text{IAS}}$ 及真空速 $V_{\text{TAS}}$ 换算方程为：$$V_{\text{IAS}} \approx V_{\text{EAS}} = \sqrt{\frac{2\Delta p_q}{\rho_0}}, \quad V_{\text{TAS}} = V_{\text{IAS}}\sqrt{\frac{\rho_0}{\rho(h, T)}}$$",
        r"$\Delta p_q$ 为实测动压（Pa），$\rho_0 = 1.225\text{ kg/m}^3$ 为海平面标准密度，$\rho(h,T) = p_s/(R_{\text{gas}} T)$ 为当地大气密度（kg/m³），$V_{\text{IAS}}, V_{\text{EAS}}, V_{\text{TAS}}$ 分别为指示、当量与真实真空速（m/s）。",
        r"双空速分工铁律：1）失速保护、舵面动压调度与突风载荷必须以 $V_{\text{IAS}}$（$V_{\text{EAS}}$）为准，因 $L = \frac{1}{2}\rho_0 V_{\text{EAS}}^2 S C_L$，海平面与高原机翼恒在相同当量空速失速；2）航程地速、风速解算与叶尖马赫数校核必须以 $V_{\text{TAS}}$ 为准（4500 m 处 $V_{\text{TAS}} \approx 1.256\,V_{\text{IAS}}$）。",
        r"Anderson《Introduction to Flight》8th Ed. Section 4.10；RTCA DO-334。",
    ),
    _card(
        "CARD-FCN-013",
        "flight_control_nav",
        "l1_nonlinear_path_following_guidance",
        "固定翼与复合翼大侧风抗饱和 L_1 非线性圆弧轨迹跟踪侧向制导律",
        "固定翼L1非线性圆弧路径跟踪制导律",
        "Park, Deyst & How (MIT, JGCD 2007) / PX4 & ArduPlane 标准侧向制导律",
        r"在地速矢量 $\mathbf{V}_g$ 前方期望路径上取前视弦长距离 $L_1$ 的参考点，生成切向圆弧向心加速度指令 $a_{s,\text{cmd}}$ 与协调滚转角指令 $\phi_{\text{cmd}}$：$$a_{s,\text{cmd}} = 2\frac{V_g^2}{L_1}\sin\eta, \quad L_1 = \frac{1}{\pi}\zeta_{L1} T_{L1} V_g, \quad \phi_{\text{cmd}} = \arctan\left(\frac{a_{s,\text{cmd}}}{g_0}\right)$$",
        r"$V_g = \|\mathbf{V}_g\|$ 为实时水平地速（m/s），$L_1$ 为随地速自适应缩放的前视距离（m），$\eta$ 为地速矢量指向前视参考点连线的方位夹角（rad），$\zeta_{L1}$ 为小偏差等效阻尼比（常取 0.707~0.85），$T_{L1}$ 为制导周期（常取 12~22 s，须满足频率分离 $2\pi/T_{L1} \ll \omega_{\text{roll}}$）。",
        r"$L_1$ 制导核心优势：1）直接以惯性地速航迹角反馈，无需慢速积分器即可天然建立蟹行偏流角（Crab Angle）无静差抵消强侧风；2）大侧偏切入航线时 $\sin\eta$ 自然有界，消除远距离入航滚转积分饱和超调；3）直线航段与盘旋等待圆航迹统一平滑衔接。",
        r"Park, Deyst & How (2007)《Performance and Lyapunov Stability of a Nonlinear Path-Following Guidance Method》JGCD 30(6)。",
    ),
    _card(
        "CARD-FCN-014",
        "flight_control_nav",
        "canted_rotor_yaw_authority_decoupling",
        "旋翼切向侧倾安装角 γ 增强偏航控制力矩与全驱动水平力解耦方程",
        "切向侧倾旋翼偏航力矩增强与混控方程",
        "Rajappa et al. (ICRA, 2015) / 全驱动与侧倾六旋翼容错设计准则",
        r"机臂末端旋翼轴绕径向翻转切向侧倾角 $\gamma_i = s_i \gamma$（$|\gamma| \in [5^\circ, 20^\circ]$），单桨合成偏航力臂放大与垂向升力余弦损耗关系为：$$\tau_{z,i} = s_i\left(k_\tau\cos\gamma + R\sin\gamma\right) u_i = s_i k_{\tau,\text{eff}} u_i, \quad T_z = \cos\gamma\sum_{i=1}^{N} u_i, \quad \frac{P_{\text{cant}}}{P_0} = \left(\cos\gamma\right)^{-3/2}$$",
        r"$\gamma$ 为切向侧倾角（rad 或 °），$R$ 为机臂长（m），$k_\tau = Q_i/T_i$ 为纯气动反扭臂长（0.015~0.03 m），$k_{\tau,\text{eff}}$ 为合成偏航力臂（m），$P_{\text{cant}}/P_0$ 为悬停功率惩罚比。",
        r"工程增效：$R = 0.6\text{ m},\ k_\tau = 0.02\text{ m}$ 六旋翼仅设 $\gamma = 8^\circ$ 微倾角，垂向升力仅损 0.97%（功率仅增 1.47%），却使偏航力臂从 0.02 m 暴增至 0.103 m（放大 5.1 倍），并扩展为 6 维全驱动，赋予正六旋翼单发失效真 4-DOF 静态可控能力。",
        r"Rajappa et al. (2015)《Modeling, Control and Design Optimization for a Fully-Actuated Hexarotor》ICRA。",
    ),
    _card(
        "CARD-FCN-015",
        "flight_control_nav",
        "eso_adrc_wind_gust_rejection",
        "线性扩张状态观测器（LESO）与自抗扰控制（ADRC）总和阵风扰动观测补偿律",
        "扩张状态观测器LESO与自抗扰阵风抑制",
        "韩京清《自抗扰控制技术》/ Gao (ACC, 2003) Bandwidth-Parameterization",
        r"将未建模耦合与阵风力矩集总为扩张状态 $x_3 = f_d(t)$，对姿态通道 $\ddot{\theta} = f_d + b_0 u$ 构造带宽参数化三阶 LESO 与前馈抵消律：$$\dot{z}_1 = z_2 + 3\omega_o(\theta - z_1),\ \dot{z}_2 = z_3 + b_0 u + 3\omega_o^2(\theta - z_1),\ \dot{z}_3 = \omega_o^3(\theta - z_1), \quad u = \frac{\omega_c^2(\theta_r - z_1) - 2\zeta_c\omega_c z_2 - z_3}{b_0}$$",
        r"$z_1, z_2, z_3$ 为姿态角、角速率及总和角加速度扰动 $f_d$ 的估计值，$b_0$ 为标称控制增益，$\omega_o$ 为观测器带宽（rad/s），$\omega_c, \zeta_c$ 为控制带宽与阻尼比。",
        r"抗风抗噪折中准则：常取 $\omega_o \in [3\omega_c, 5\omega_c]$ 快速抵消楼宇切变风与挂载偏心力矩；但 $\omega_o$ 严禁超过旋翼 $1P/N_b P$ 振动频率的 1/3，否则高阶增益 $\omega_o^3$ 会剧烈放大陀螺噪声致电机高频发烫。",
        r"Gao (2003) Bandwidth-Parameterization ACC；郭雷等《中国科学》2020。",
    ),
    _card(
        "CARD-FCN-016",
        "flight_control_nav",
        "actuator_fdi_chi_square_residual_test",
        "执行器与传感器故障检测隔离（FDI）卡尔曼新息残差马氏距离 χ² 检验门限",
        "故障检测隔离FDI残差卡方检验准则",
        "Hwang et al. (JGCD, 2010) FDI Survey / Fourlas & Karras (Machines, 2021)",
        r"基于卡尔曼新息残差 $r_k = y_k - H_k\hat{x}_{k|k-1}$ 及协方差 $S_k = H_k P_{k|k-1} H_k^T + R_k$，构造滑窗 $L_w$ 马氏距离平方和检验量判障：$$\gamma_k = r_k^T S_k^{-1} r_k \sim \chi^2(m), \quad \lambda_k = \sum_{j=k-L_w+1}^{k} \gamma_j \gtrless \chi^2_{1 - P_{\text{FA}}}\left(L_w m\right)$$",
        r"$r_k \in \mathbb{R}^m$ 为新息，零假设下 $\gamma_k \sim \chi^2(m)$，$L_w$ 为防误报滑窗（5~15 拍），$P_{\text{FA}}$ 为允许虚警率（航空级 $10^{-5}\sim 10^{-6}$），$\chi^2_{1-P_{\text{FA}}}(L_w m)$ 为卡方门限。",
        r"电机掉电重构时序红线：八旋翼单发突停横滚角加速度达 8~20 rad/s²，若隔离延迟 $t_{\text{FDI}} > 120\text{ ms}$ 姿态偏转已超 20°。宜融合电调转速/电流遥测直判（$<20\text{ ms}$）与角加速度残差方向匹配，在 30~50 ms 内切除故障通道。",
        r"Fourlas & Karras (2021) Machines 9: 197；CN115610680B。",
    ),
    _card(
        "CARD-FCN-017",
        "flight_control_nav",
        "hybrid_vtol_dynamic_pressure_blending",
        "复合翼（QuadPlane / Lift+Cruise）过渡段旋翼与气动舵面动压平滑权函数分配律",
        "复合翼过渡段旋翼与舵面动压加权交接",
        "Mathur & Atkins (arXiv:2301.12316) / PX4 Standard VTOL Control Architecture",
        r"气动舵面力矩正比于动压（$\propto V_{\text{IAS}}^2$），过渡段固定翼舵面权重 $w_{\text{fw}}$ 与多旋翼权重 $w_{\text{mc}}$ 按指示空速平方平滑交接：$$w_{\text{fw}}(V_{\text{IAS}}) = \operatorname{clip}\!\left(\frac{V_{\text{IAS}}^2 - V_{b0}^2}{V_{\text{tr}}^2 - V_{b0}^2},\,0,\,1\right), \quad w_{\text{mc}} = 1 - w_{\text{fw}}, \quad V_{\text{tr}} \ge 1.15\,V_{s,1g}$$",
        r"$V_{\text{IAS}}$ 为指示空速（m/s），$V_{b0}$ 为舵面有效啮合切入空速（$0.55\sim 0.65\,V_{s,1g}$），$V_{\text{tr}}$ 为完全关停升力桨转入纯固定翼巡航的切出空速（须 $\ge 1.15\sim 1.25\,V_{s,1g}$）。",
        r"双保险准则：1）正向转换若在 $t_{\max} \approx 15\sim 25\text{ s}$ 内未达 $V_{\text{tr}}$，飞控须立即中止转换全开升力桨退回悬停；2）巡航中一旦空速跌破 $0.90\,V_{s,1g}$ 或姿态超限，待命升力电调须在 $<150\text{ ms}$ 内冷启动拉平改出（QuadChute）。",
        r"PX4 VTOL Control Architecture；Mathur & Atkins (2023) QuadPlane Characterization。",
    ),
    _card(
        "CARD-FCN-018",
        "flight_control_nav",
        "triplex_fcc_voting_switchover_budget",
        "审定级三余度非相似飞控计算机（Triplex FCC）中值表决与故障瞬态切换准则",
        "三余度飞控计算机中值表决与隔离准则",
        "SAE ARP4754A / Collinson《Introduction to Avionics Systems》Ch. 4 Fly-by-Wire",
        r"三通道同步并行飞控指令 $\{u_1, u_2, u_3\}$ 采用连续中值表决器融合，交叉比较监控隔离故障通道的判据为：$$u_{\text{vot}} = \operatorname{median}\left(u_1,\,u_2,\,u_3\right), \quad \left|u_i - u_{\text{vot}}\right| > \Delta u_{\text{th}}\ (\forall t \in [t_0, t_0 + T_p]) \implies \text{Isolate}(i)$$",
        r"$u_{\text{vot}}$ 为表决输出指令（天然屏蔽任一单通道突跳极值的硬故障 Hard-over，切换瞬态冲击为零），$\Delta u_{\text{th}}$ 为计入传感器容差与时钟微偏的比较门限，$T_p$ 为抗单粒子翻转（SEU）毛刺确认时间（2~5 个控制周期，总切除时间 $\le 20\sim 50\text{ ms}$）。",
        r"双余度仅能实现故障安全检测（Fail-Passive），三余度或双-双自监控（Dual-Dual）方能实现一次故障继续工作（Fail-Operational）。载人 eVTOL 无机械备份拉杆，飞控全失灵属灾难级（$\le 10^{-9}\text{ /fh}$），须采用非相似处理器架构与独立电源轨防止软硬件共因失效（CCF）同时击穿全余度。",
        r"SAE ARP4754A Civil Aircraft and Systems Development；Collinson《Introduction to Avionics Systems》。",
    ),
    _card(
        "CARD-FCN-019",
        "flight_control_nav",
        "imu_vibration_isolation_notch_filtering",
        "机载 IMU 机械隔振传递率函数与转速跟踪动态陷波滤波器（Dynamic Notch）准则",
        "IMU机械隔振传递率与动态陷波滤波",
        "Rao《Mechanical Vibrations》/ PX4 Gyro Dynamic Notch & Isolation Guide",
        r"单自由度减振垫传递率函数 $T_{\text{vib}}(r_f)$ 与电调转速跟踪二阶动态陷波器 $H_n(s)$ 为：$$T_{\text{vib}}(r_f) = \sqrt{\frac{1 + (2\zeta_m r_f)^2}{(1 - r_f^2)^2 + (2\zeta_m r_f)^2}}\ \left(r_f = \frac{f_{\text{exc}}}{f_n}\right), \quad H_n(s) = \frac{s^2 + \omega_{\text{rpm}}^2}{s^2 + \frac{\omega_{\text{rpm}}}{Q_n} s + \omega_{\text{rpm}}^2}$$",
        r"$f_n = \frac{1}{2\pi}\sqrt{k/m_{\text{imu}}}$ 为隔振固有频率（Hz），$\zeta_m \approx 0.12\sim 0.25$ 为阻尼比，$r_f$ 为频率比，$\omega_{\text{rpm}} = 2\pi\,\text{RPM}/60$（及 $N_b$ 倍频）为实时陷波角频率（rad/s），$Q_n \in [3.0, 8.0]$ 为品质因数。",
        r"双重准则：1）机械隔振仅在 $r_f > \sqrt{2}$ 时衰减，减振垫过硬使 $f_n \approx 1P$ 反而放大振动 2~4 倍致加计削顶（Clipping）冲顶坠机；2）大直径 eVTOL 旋翼 $1P$ 仅 15~25 Hz 难纯靠软垫隔离，须启用电调转速跟踪动态陷波滤除 $1P$ 与 $N_b P$ 谐波。",
        r"Rao《Mechanical Vibrations》Ch. 3；PX4 Filter Tuning Guide。",
    ),
    _card(
        "CARD-FCN-020",
        "flight_control_nav",
        "dual_antenna_rtk_heading_accuracy",
        "双天线载波相位差分（RTK-GNSS）运动基线测向免磁罗盘抗干扰精度方程",
        "双天线RTK载波相位测向基线精度方程",
        "Groves《Principles of GNSS, Inertial, and Multisensor Integrated Navigation Systems》",
        r"刚性安装间距为 $L_{\text{base}}$ 的主从双 GNSS 天线固定 L1/L2 载波整周模糊度后，真北航向角测量标准差与基线长度反比标度律为：$$\sigma_{\psi,\text{rad}} = \frac{\sqrt{2}\,\sigma_{\Delta\Phi}}{L_{\text{base}}\cos\theta}, \quad \sigma_{\psi,\text{deg}} = \frac{180}{\pi}\sigma_{\psi,\text{rad}} \approx \frac{0.25^\circ\sim 0.40^\circ}{L_{\text{base}}\text{ [m]}}$$",
        r"$L_{\text{base}}$ 为主从天线相位中心三维物理基线长度（m），$\sigma_{\Delta\Phi}$ 为载波相位双差噪声加多径残差标准差（L1 波长 0.1903 m，相位测距精度约 2~4 mm），$\theta$ 为基线俯仰角，$\sigma_{\psi,\text{deg}}$ 为地理真北航向一倍标准差（°）。",
        r"大功率电推进与楼顶起降坪刚需配置：当百安培直流母线通流或停靠钢筋混凝土甲板、高压铁塔旁时，传统磁罗盘受数高斯硬/软磁畸变干扰极易失真。采用 $L_{\text{base}} = 1.0\text{ m}$ 机翼/机身双天线移动基线测姿，无需地面基准站即可输出 $\sigma_\psi \le 0.3^\circ$ 的真北航向且完全免疫强电磁干扰。",
        r"Groves《Principles of GNSS, Inertial, and Multisensor Integrated Navigation Systems》2nd Ed. Ch. 10。",
    ),
    _card(
        "CARD-FCN-021",
        "flight_control_nav",
        "c2_link_budget_fresnel_failsafe",
        "超视距指挥控制链路（C2 Link）自由空间链路预算、第一菲涅尔区与失联状态机准则",
        "C2控制链路功率预算与菲涅尔区净空",
        "ITU-R / Gupta et al. (IEEE COMST, 2015) / GB/T 38997-2020 飞控与导航要求",
        r"视距 C2 链路（频率 $f_{\text{MHz}}$、斜距 $d_{\text{km}}$）接收功率裕度 $M_{\text{link}}$（dB）与中点第一菲涅尔区半径 $r_{F1}$ 净空准则为：$$\text{FSPL} = 32.45 + 20\log_{10}(d_{\text{km}} f_{\text{MHz}}), \quad M_{\text{link}} = P_{\text{tx}} + G_{\text{tx}} + G_{\text{rx}} - \text{FSPL} - L_m - S_{\min} \ge 12\text{ dB}, \quad r_{F1} = \frac{1}{2}\sqrt{\frac{c_0 d}{f_{\text{Hz}}}}$$",
        r"$\text{FSPL}$ 为自由空间损耗（dB），$P_{\text{tx}}, S_{\min}$ 为发射功率与接收灵敏度（dBm），$G_{\text{tx}}, G_{\text{rx}}$ 为天线增益（dBi），$L_m$ 为馈线与遮挡损耗（dB），要求视距地形净空 $\ge 0.6\,r_{F1}$（m）。",
        r"天线与失联保护铁律：1）碳纤维层合板导电屏蔽，严禁将 C2 或 GNSS 天线内置全碳纤舱内，须分置机背机腹透波玻纤罩；2）异构冗余链路（数传+4G/5G+卫通）全部中断超 $T_{\text{loss}}$（2~5 s）后，飞控须确定性转入爬升安全高度返航或迫降预设场。",
        r"Gupta et al. (2015) IEEE COMST；Nawaz et al. (2021)；GB 42590-2023。",
    ),
]


# ==============================================================================
# 6. AIRWORTHINESS & COMPLIANCE (CARD-AIR-001 ~ CARD-AIR-021, 21 cards)
# ==============================================================================

AIRWORTHINESS_COMPLIANCE_CARDS: list[dict[str, str]] = [
    _card(
        "CARD-AIR-001",
        "airworthiness_compliance",
        "reg761_five_class_uas_inequality_matrix",
        "国务院令第 761 号第六十二条五类民用无人机法定充要不等式矩阵",
        "761号令五类无人机质量速度高度充要矩阵",
        "国务院、中央军委令第761号《无人驾驶航空器飞行管理暂行条例》第六十二条",
        r"满足 $0 \le m_e \le m_0$ 且非载人时，五类民用无人机顺序互斥充要不等式矩阵为：$$C = \begin{cases} \text{微}, & m_e < 0.25 \land m_0 < 0.25 \land h \le 50 \land V_{\max} \le 40 \\ \text{轻}, & \neg\text{微} \land m_e \le 4 \land m_0 \le 7 \land V_{\max} \le 100 \\ \text{小}, & \neg(\text{微}\lor\text{轻}) \land m_e \le 15 \land m_0 \le 25 \\ \text{中}, & \neg(\text{微}\lor\text{轻}\lor\text{小}) \land m_0 \le 150 \\ \text{大}, & m_0 > 150 \end{cases}$$",
        r"$m_e$ 为不含载荷但含动力电池的空重（kg），$m_0$ 为最大起飞总重（kg），$h$ 为最大真高（m），$V_{\max}$ 为最大平飞速度（km/h）。微型质量为严格小于（$<0.25\text{ kg}$），其余为 $\le$。",
        r"防呆红线：1）微型须同时校验 $m_0 < 0.25\text{ kg}$——空重 0.2 kg 挂 0.5 kg 载荷（$m_0=0.7\text{ kg}$）归轻型；2）空重 3.5 kg、总重 6 kg 但 $V_{\max}=120 > 100\text{ km/h}$，自动升格为小型；3）空重 16 kg、总重 24 kg 超小型空重 15 kg，直接升格为中型触发适航审定！",
        r"国务院令第761号《无人驾驶航空器飞行管理暂行条例》第六十二条。",
    ),
    _card(
        "CARD-AIR-002",
        "airworthiness_compliance",
        "reg761_pilot_license_agricultural_exemption",
        "761 号令第 16/17 条操控员执照与常规农用植保操作证书豁免决策树",
        "761号令操控员执照与农用植保豁免准则",
        "国务院、中央军委令第761号《无人驾驶航空器飞行管理暂行条例》第十六条、第十七条",
        r"操控民用无人机是否强制要求取得中国民航局（CAAC）操控员执照的布尔逻辑方程为：$$\text{ReqLic}_{\text{CAAC}} = \left(\text{Class} \in \{\text{小}, \text{中}, \text{大}\} \lor \text{IsPax}\right) \land \neg\text{Exmpt}_{\text{Agri}}, \quad \text{Exmpt}_{\text{Agri}} = \text{IsAgri} \land \neg\text{IsPax}$$",
        r"$\text{ReqLic}_{\text{CAAC}}$ 表示是否须持民航局操控员执照；$\text{Exmpt}_{\text{Agri}}$ 表示常规农用植保作业法定豁免标志。",
        r"分层资质准则：1）微、轻型在适飞空域（真高 $\le 120\text{ m}$）免执照，飞入管制空域须完全民事行为能力并经培训合格；2）常规农用植保特例豁免（第 16 条第 2 款）：即便植保机总重达 70~120 kg 属中型，在规定农用空域从事常规农林牧渔作业飞行无需民航局操控员执照与运营合格证，但须经生产者培训考核取得操作证书；3）其余小、中、大型一律须持 CAAC 操控员执照。",
        r"《无人驾驶航空器飞行管理暂行条例》（国务院令第761号）第11、16、17条；CCAR-92部 B章。",
    ),
    _card(
        "CARD-AIR-003",
        "airworthiness_compliance",
        "ccar92_operation_risk_categories",
        "CCAR-92 部三类运行风险分级（开放类/特定类/审定类）与运营合格证映射准则",
        "CCAR-92开放特定审定三类运行分级",
        "交通运输部令 2024 年第 1 号《民用无人驾驶航空器运行安全管理规则》（CCAR-92部）",
        r"基于运行风险谱系，CCAR-92 第 92.7 条将民用无人机运行划分为三级风险域，对应安全评估与监管强度单调递增：$$\text{OpCat} = \begin{cases} \text{开放类 (Open)}, & \text{极低风险：微/轻型} \land \text{适飞空域真高}\le 120\text{ m} \land \text{视距内非载人} \\ \text{审定类 (Certified)}, & \text{高风险：载人客运} \lor \text{大型超视距密集人口上空运输} \lor \text{危险品航空运输} \\ \text{特定类 (Specific)}, & \text{中等风险：除开放类与审定类以外的全部运行（经 SORA 运行风险评估核准）} \end{cases}$$",
        r"$\text{OpCat}$ 为运行管理分类，与 761 号令机型重量分类构成二维交叉矩阵（如小型无人机视距内巡检、中型物流机城郊航线运行通常归入特定类，而载人 eVTOL 一律归入审定类）。",
        r"民用无人驾驶航空器运营合格证（OC，761号令第11条及CCAR-92 E章）准入边界：使用除微型以外的民用无人驾驶航空器从事飞行活动的单位，应当向民航局申请取得运营合格证（仅使用最大空机重量 $\le 4\text{ kg}$ 轻型在适飞空域非经营活动或常规农用植保作业除外）。特定类运行须提交运行风险评估报告（SORA）与运行手册；审定类运行则全面对标有人运输航空器标准实施严格适航、机务维修与航行签派体系。",
        r"CCAR-92部《民用无人驾驶航空器运行安全管理规则》第92.7条、C章、D章、E章。",
    ),
    _card(
        "CARD-AIR-004",
        "airworthiness_compliance",
        "ccar92_301_tc_pc_ac_certification_triad",
        "CCAR-92 第 92.301 条中型与大型民用无人机 TC / PC / AC 三证适航准入耦合方程",
        "CCAR-92.301适航三证TC-PC-AC耦合准则",
        "CCAR-92部 D 章第 92.301 条 & 761 号令第八条 / AP-21-AA-2022-71",
        r"从事中型、大型民用无人机系统设计、生产与商业飞行活动，必须依法闭环取得三类核心适航证件（缺一不可）：$$\text{AirwLegal} \iff \text{TC / STC}_{92.301(\text{a})} \land \text{PC}_{92.301(\text{b})} \land \text{AC}_{92.301(\text{c})}$$",
        r"$\text{TC}$ 为型号合格证（设计批准，大改申 $\text{STC}$），证明设计符合适航标准与专用条件；$\text{PC}$ 为生产许可证（生产批准），证明质量体系能持续一致复制经批设计；$\text{AC}$ 为单机适航证（适航批准），证明单机处于安全可用状态。",
        r"分级准入准则（761号令第 8 条）：1）微、轻、小型非载人民用无人机无需取得适航许可，但投放市场前须通过强标 GB 42590-2023 符合性验证；2）存量中大型定型机不作重大更改时可按安全评定申请特殊适航证限场景运行；新研载人 eVTOL 与中大型货运机一律须走完整 TC→PC→AC 取证（如 EH216-S 已集齐三证）。",
        r"CCAR-92部第92.301条；《无人驾驶航空器飞行管理暂行条例》第8、9条；AP-21-AA-2022-71。",
    ),
    _card(
        "CARD-AIR-005",
        "airworthiness_compliance",
        "ccar92_327_special_conditions_applicability",
        "CCAR-92.327 与 CCAR-21.17 新颖独特设计特征《专用条件》制定与适用准则",
        "适航专用条件SC-21系列等效安全准则",
        "CCAR-92部第92.327条 / CCAR-21-R5 第21.17条 / SC-21-002, 003, 004, 006",
        r"新颖构型航空器令既有通用规章（CCAR-23/27）不充分时，局方颁发型号《专用条件》确保安全不低于等效安全基准 $\text{ELOS}$：$$\text{CertBasis} = \text{AirwCode}_{\text{app}} \cup \text{SC-21-XXX}\big|_{\text{ELOS}}, \quad P_{\text{fail}} \le P_{\text{target}}(\text{Severity})$$",
        r"$\text{SC-21-XXX}$ 具 T2 级适航审定基础效力，核心公开谱系含：`SC-21-002`（亿航 EH216-S，2座 8轴16桨载人多旋翼，`PEU`）、`SC-21-003`（TP500，大型固定翼货运，`TP`）、`SC-21-004`（峰飞 V2000CG，2吨复合翼货运，`AEC`）、`SC-21-006`（沃飞 AE200-100，6座倾转旋翼载人，`VHS`）。",
        r"审定对标逻辑：全球尚未固化统一 eVTOL 规章，CAAC 采取“一事一议、向通用标准收敛”策略——设计分布式电推进、电池防热失控、自主飞控或倾转过渡包线时，须对标同构型已发布的 `SC-21` 专用条件确立审定基础与符合性方法。",
        r"CCAR-92第92.327条；民航局《SC-21-002》《SC-21-003》《SC-21-004》《SC-21-006》。",
    ),
    _card(
        "CARD-AIR-006",
        "airworthiness_compliance",
        "arp4761_failure_severity_probability_matrix",
        "SAE ARP4761 / ARP4754A 功能失效状态五级严酷度与每飞行小时概率上限矩阵",
        "ARP4761失效严酷度与概率分配矩阵",
        "SAE ARP4761 & ARP4754A / EASA SC-VTOL.2510 / SC-21-006 VHS.2510",
        r"功能危险性评估（FHA）按后果分级，顶层失效状态每飞行小时平均概率上限 $\lambda_{\text{FH}}$（fh⁻¹）矩阵为：$$\lambda_{\text{FH}} \le \begin{cases} 10^{-9}\ (\text{载人}) \;\text{或}\; 10^{-7}\sim 10^{-6}\ (\text{无人特定}), & \text{Catastrophic (灾难)} \\ 10^{-7}\ (\text{载人}) \;\text{或}\; 10^{-5}\ (\text{无人特定}), & \text{Hazardous (危险)} \\ 10^{-5}\ (\text{载人}) \;\text{或}\; 10^{-4}\ (\text{无人特定}), & \text{Major (重大)} \\ 10^{-3}, & \text{Minor (轻微)} \end{cases}$$",
        r"$\lambda_{\text{FH}}$ 为每飞行小时失效概率上限（fh⁻¹）；第五级 No Safety Effect 无概率约束。载人审定严禁任何单点故障触发灾难级后果。",
        r"差异化适航平衡：城市商业载人 eVTOL（如 AE200-100 `VHS.2510`）必须执行灾难级 $\le 10^{-9}\text{ /fh}$、无单点灾难失效与 DAL A 研制保证；偏远低人口密度无人货运机定量指标可合理设为 $10^{-6}\sim 10^{-7}\text{ /fh}$（DAL B/C），避免过度冗余侵蚀商载。",
        r"SAE ARP4761 & ARP4754A；EASA SC-VTOL.2510；SC-21-006 VHS.2510。",
    ),
    _card(
        "CARD-AIR-007",
        "airworthiness_compliance",
        "fta_minimal_cut_sets_common_cause_failure",
        "故障树分析（FTA）最小割集顶事件概率合成与 β-因子共因失效（CCF）校核方程",
        "故障树最小割集与共因失效独立性校核",
        "SAE ARP4761 Appendix D & I (FTA & Common Cause Analysis)",
        r"暴露时间 $t_e$ 内含 $m$ 个最小割集 $\{C_r\}$ 的顶事件失效概率及双余度计入共因失效因子 $\beta_{\text{CCF}}$ 的真实失效率为：$$P_{\text{top}}(t_e) \approx \sum_{r=1}^{m}\prod_{i \in C_r} q_i(t_e), \quad q_{\text{dup,CCF}} = \left[(1 - \beta_{\text{CCF}})\lambda t_e\right]^2 + \beta_{\text{CCF}}\lambda t_e \gg (\lambda t_e)^2$$",
        r"$q_i(t_e) \approx \lambda_i t_e$ 为底事件不可靠度，$\lambda_i$ 为部件失效率（h⁻¹），$\beta_{\text{CCF}} \in [0.01, 0.10]$ 为致多余度通道同时瘫痪的共因失效耦合因子。",
        r"独立性校核铁律：单通道 $\lambda = 10^{-4}\text{ /fh}$ 时，独立假设下三余度看似 $10^{-12}\text{ /fh}$；但若共用同款固件、同一低压电源或同舱过热，仅 $\beta_{\text{CCF}} = 0.02$ 即退化为一阶项 $\beta_{\text{CCF}}\lambda = 2\times 10^{-6}\text{ /fh}$（劣化百万倍）！ARP4761 强制要求开展共模（CMA）、区域（ZSA）与旋翼打桨特定风险分析（PRA）。",
        r"SAE ARP4761 Appendix D (FTA) & Appendix I (Common Cause Analysis)。",
    ),
    _card(
        "CARD-AIR-008",
        "airworthiness_compliance",
        "jarus_sora_grc_arc_sail_mapping",
        "JARUS SORA 特定类无人机运行风险评估（GRC × ARC → SAIL I~VI）映射准则",
        "JARUS-SORA地面与空中风险SAIL矩阵",
        "JARUS SORA v2.0 / v2.5 / 中国民航局特定类无人机运行风险评估指南",
        r"特定类运行通过特征尺寸与冲击动能确定初始地面风险 $\text{iGRC}$，经缓解措施修正为最终 $\text{fGRC}$，再与剩余空中碰撞风险 $\text{ARC}_{\text{res}}$ 映射为综合保证等级 $\text{SAIL}$：$$E_{\text{imp}} = \frac{1}{2} m_{\text{MTOW}} V_{\text{term}}^2, \quad \text{fGRC} = \text{iGRC} + \Delta M_1 + \Delta M_2 + \Delta M_3, \quad \text{SAIL} = \mathcal{M}_{\text{SORA}}\!\left(\text{fGRC},\,\text{ARC}_{\text{res}}\right) \in \{\text{I}\dots\text{VI}\}$$",
        r"$E_{\text{imp}}$ 为失控坠地动能（J），结合最大特征尺寸（1 m、3 m、8 m 分档）与地面人口密度确定 $\text{iGRC} \in [1, 10]$；$M_1, M_2, M_3$ 为地面遮蔽缓冲、整机降落伞减能与应急响应预案修正（负值降级）；若 $\text{fGRC} > 7$ 则超出特定类上限，强制升级为审定类（Certified）。",
        r"工程降本增效路径：加装通过独立触发认证的整机弹射降落伞（满足 $M_2$ 高鲁棒性要求）可将 $\text{fGRC}$ 削减 1~2 级，使最终等级从高成本 SAIL IV/V 降至 SAIL II/III，显著减轻 24 项运行安全目标（OSO）审定验证负担。",
        r"JARUS《Guidelines on Specific Operations Risk Assessment (SORA)》；CCAR-92部特定类评估规范。",
    ),
    _card(
        "CARD-AIR-009",
        "airworthiness_compliance",
        "gb42590_mandatory_safety_strength_drop_test",
        "强制性国标 GB 42590-2023 结构静强度 1.33 倍底线与电池 10m 自由跌落安全准则",
        "GB42590强标静强度与电池跌落准则",
        "GB 42590-2023《民用无人驾驶航空器系统安全要求》（2024-06-01 强制实施）",
        r"微、轻、小型民用无人机投放中国市场强制准入的结构静强度底线与动力电池自由跌落试验判据为：$$F_{\text{test,GB}} \ge 1.33\,F_{\text{max,op}}, \quad \text{SOC}_{\text{drop}} = 30\% \pm 2\%,\ \ H_{\text{drop}} = 10.0\text{ m}\implies \text{NoFire} \land \text{NoExplosion}$$",
        r"$F_{\text{max,op}}$ 为最大运行载荷（N），机体结构在 $\ge 1.33$ 倍最大运行载荷静力试验下须不破坏且功能正常（中大型适航审定类仍须执行 $f_s = 1.50$）；动力锂电池组调至 $30\% \pm 2\%$ SOC 后从 10.0 m 高度自由跌落至混凝土硬质水平面，观察期内严禁起火或爆炸。",
        r"GB 42590-2023 涵盖全部 17 项强制安全要求：电子围栏、远程识别（广播+网络）、失联/低电量应急处置、1.33 倍机械静强度、锐边与桨叶防护、整机跌落、锂电池滥用安全（过充/过放/短路/热滥用/10 m 跌落）、可控性、防差错接口、感知避让、数据链保护、EMC、抗风、噪声、灯光标志与说明书。",
        r"中华人民共和国强制性国家标准 GB 42590-2023《民用无人驾驶航空器系统安全要求》（T2级法定强标）。",
    ),
    _card(
        "CARD-AIR-010",
        "airworthiness_compliance",
        "remote_id_geofence_stopping_buffer",
        "远程运行识别（Remote ID）刷新延迟与动态电子围栏最小制动缓冲距离运动学公式",
        "远程识别与电子围栏最小制动缓冲距离",
        "GB 46750-2025 运行识别规范 / GB/T 43370-2023 地理围栏 / CN110589018B",
        r"无人机以顺风最大地速 $V_g$ 接近禁飞区时，确保零越界的动态电子围栏最小制动缓冲距离 $D_{\text{buf}}$ 为：$$D_{\text{buf}} = V_g\left(\Delta t_{\text{pos}} + \Delta t_{\text{ctrl}} + \tau_{\text{att}}\right) + \frac{V_g^2}{2 a_{\text{brk}}} + 2\sigma_{\text{HPL}} + 2 R_{\text{turn}}$$",
        r"$V_g$ 为顺风最大地速（m/s），$\Delta t_{\text{pos}} \le 1.0\text{ s}$ 为定位与 Remote ID 刷新周期（GB 46750 广播率 $\ge 1\text{ Hz}$），$\Delta t_{\text{ctrl}}+\tau_{\text{att}} \approx 0.8\sim 1.8\text{ s}$ 为建倾角时间，$a_{\text{brk}}$ 为多旋翼制动减速度（3.5~6.0 m/s²；固定翼计调头直径 $2 R_{\text{turn}}$），$\sigma_{\text{HPL}}$ 为定位误差（5~15 m）。",
        r"动态围栏准则：固定窄缓冲圈（20 m）在高速顺风（$V_g=25\text{ m/s}$ 滑行达 100 m）下必越界；围栏须按实时法向接近地速动态解算提前制动时间距双层告警与强制悬停/返航边界。",
        r"GB 46750-2025；GB/T 43370-2023；CN110589018B。",
    ),
    _card(
        "CARD-AIR-011",
        "airworthiness_compliance",
        "five_tier_authority_hierarchy_guardrail",
        "低空飞行器工程证据五级法律与技术效力体系（T1~T5）越权引用阻断准则",
        "五级证据效力体系T1-T5合规引用边界",
        "《标准化法》/《专利法》/ CCAR-21 & CCAR-92 航空工程证据合规审查规范",
        r"多源异构文献按法定强制力与审定严谨度建立五级严格全序关系 $\text{Rank}(T_1) > \dots > \text{Rank}(T_5)$，冲突时强制服从高阶覆写律：$$\text{Rank}(T_k) = 6 - k\ (k \in \{1,\dots,5\}), \quad e_{\text{low}} \perp_{\text{conflict}} e_{\text{high}} \implies \text{Override}(e_{\text{high}})$$",
        r"$T_1$ 为法律、行政法规（761号令）与部委规章（CCAR-92/21）；$T_2$ 为民航局《专用条件》（SC-21）、适航程序/标准（AP/AC）与强制性国标正文（GB）；$T_3$ 为推荐性国标/行标（GB/T、HB、MH/T）、NASA 报告与标准工程准则卡；$T_4$ 为同行评审论文与授权发明专利（CN...B）；$T_5$ 为未审发明申请（CN...A）、实用新型（CN...U）、赛事规则、开源文档与无正文标准目录。",
        r"三条越权引用红线：1）严禁将未经实质审查的发明专利申请（`CN...A`）或实用新型（`CN...U`）充当已验证工程定律或适航依据；2）严禁将高校飞行器设计竞赛规则充当国家法定标准；3）严禁仅凭 `standard_catalog_meta`（$T_5$ 目录元数据）编造未公开国标的具体试验数值条文，引用 $T_5$ 须显式标注其非强制/未授权边界。",
        r"《中华人民共和国标准化法》；《中华人民共和国专利法》；低空飞行器领域知识库证据分级规范。",
    ),
    _card(
        "CARD-AIR-012",
        "airworthiness_compliance",
        "evtol_sc_single_point_failure_csfl",
        "载人 eVTOL 专用条件（SC-21-002 / SC-21-006）持续安全飞行与着陆（CSFL）准则",
        "载人eVTOL持续安全飞行与着陆CSFL准则",
        "SC-21-002《EH216-S专用条件》/ SC-21-006《AE200-100专用条件》/ EASA SC-VTOL",
        r"人口稠密区商业载人 eVTOL 无法依赖跑道无动力滑翔迫降，专用条件将传统“受控迫降”升级为故障后持续安全飞行与着陆（CSFL）硬约束：$$\forall f \in \mathcal{F}_{\text{single}} \cup \mathcal{F}_{\text{comb}}\colon\quad \text{State}(f) \implies \text{CSFL}\left(r_{\tau,\min} \ge 0.05 \land \gamma_c > 0 \land E_{\text{rem}} \ge E_{\text{divert}}\right)$$",
        r"$\mathcal{F}_{\text{single}}$ 涵盖任意单一电推进支路停转、单一电池包切除、单一作动器卡阻或单通道飞控失效（仅经严苛损伤容限证明概率 $<10^{-9}\text{ /fh}$ 的主翼大梁除外）；CSFL 要求保留足够 4-DOF 操纵裕度、正爬升梯度与备份电量飞抵预设起降场平稳着陆。",
        r"满足 `SC-21-002` 与 `SC-21-006` CSFL 的四大架构刚性措施：1）6~8 轴以上分布式双绕组/交叉母线推进冗余；2）$\ge 4$ 组物理隔舱防热失控蔓延的独立电池组；3）多余度防卡死倾转作动机构（防止单侧短舱卡阻引发致命不对称推力滚转）；4）抗坠撞吸能座椅与乘员约束系统。",
        r"中国民航局《EH216-S专用条件》(SC-21-002) &《AE200-100专用条件》(SC-21-006)；EASA SC-VTOL.2510。",
    ),
    _card(
        "CARD-AIR-013",
        "airworthiness_compliance",
        "cargo_uas_sc_means_of_compliance_moc",
        "货运无人机专用条件（SC-21-003 TP500 / SC-21-004 V2000CG）十类符合性方法矩阵",
        "适航审定十类符合性验证方法MOC0-9准则",
        "AP-21-AA-2022-71《民用无人驾驶航空器系统适航审定管理程序》/ SC-21-003 & SC-21-004",
        r"型号合格审定（TC）中每项适航条款 $C_k$ 必须映射至局方核准的十类符合性验证方法集合 $\text{MOC}(C_k) \subseteq \{\text{MOC }0\dots 9\}$ 并完成证据闭环：$$\forall C_k \in \text{CertBasis}\colon\quad \text{Verified}(C_k) \iff \bigwedge_{m \in \text{MOC}(C_k)} \text{Pass}(C_k, m)$$",
        r"十类标准代码：`MOC 0` 符合性说明；`MOC 1` 说明性文件/图纸；`MOC 2` 计算分析（CFD/FEM/热/载荷）；`MOC 3` 安全性评估（FHA/SSA/FTA）；`MOC 4` 实验室试验（风洞/铁鸟/电池EMC台架）；`MOC 5` 机上地面试验（全机静力极限试验/地面共振）；`MOC 6` 审定试飞；`MOC 7` 制造检查；`MOC 8` 模拟器；`MOC 9` 设备鉴定。",
        r"积木式试验铁律：对于主承力复合材料机翼盒梁（如 `SC-21-004` V2000CG 复合翼与 `SC-21-003` TP500），严禁仅凭 `MOC 2` 有限元仿真报告免除物理试验！须按“试样级→元件连接级→子部件级→全尺寸机翼 `MOC 5` 限制/极限静力试验”验证应变线性度与承载裕度，并通过 `MOC 6` 边界与故障科目试飞闭环。",
        r"中国民航局 AP-21-AA-2022-71 符合性方法表；《TP500专用条件》(SC-21-003)；《V2000CG专用条件》(SC-21-004)。",
    ),
    _card(
        "CARD-AIR-014",
        "airworthiness_compliance",
        "ap21_risk_based_airworthiness_grading",
        "民航适航管理程序 AP-21-AA-2022-71 基于航空器风险等级的分级审定介入度准则",
        "AP-21适航风险分级与局方审查介入度准则",
        "AP-21-AA-2022-71《民用无人驾驶航空器系统适航审定管理程序》（民航规〔2022〕64号）",
        r"依据最大起飞质量、冲击动能、运行空域人口密度与是否载人，将无人机适航审定划分为低、中、高三级风险并决定局方目击审查介入度：$$\text{CertTier} = \mathcal{G}_{\text{AP21}}\left(m_{\text{MTOW}},\,E_{\text{kin}},\,\rho_{\text{pop}},\,\text{IsPax}\right) \in \{\text{Low},\,\text{Medium},\,\text{High}\}$$",
        r"低风险项目（如偏远无人区支线中小型物流机）允许较高比例采用申请人符合性声明与可靠性试飞；中风险项目（如吨级支线货运机 V2000CG / TP500）对标正常类飞机关键条款审查；高风险项目（城市载人 eVTOL 如 EH216-S / AE200）执行全条款局方工程批准与目击试飞。",
        r"系统级审定边界铁律：与有人机仅审飞机本体不同，无人机适航审定对象是完整的“无人驾驶航空器系统（UAS）”。型号合格证（TC）批准构型清单同时包络：① 飞行器机体、② 地面控制站（GCS 软硬件与告警人机界面）、③ C2 指挥控制数据链；地面站软件擅自越界升级将直接导致适航证失效。",
        r"中国民航局《民用无人驾驶航空器系统适航审定管理程序》AP-21-AA-2022-71（2022-12-19，T2级）。",
    ),
    _card(
        "CARD-AIR-015",
        "airworthiness_compliance",
        "ac92_2024_02_medium_uas_airworthiness",
        "中型民用无人机适航标准 AC-92-AA-2024-02（25kg < MTOW ≤ 150kg）核心符合性准则",
        "AC-92-AA-2024-02中型无人机适航标准准则",
        "中国民航局 AC-92-AA-2024-02《中型民用无人驾驶航空器系统适航标准及符合性指导材料（试行）》",
        r"针对最大起飞质量满足下式的中型民用无人机（城市医疗配送、海岛跨海物流、工业巡检吊装主力机型），通用适航取证核心定量边界为：$$25.0\text{ kg} < m_{\text{MTOW}} \le 150.0\text{ kg}, \quad f_{s,\text{ult}} = 1.50, \quad T_{\text{cum,test}} \ge T_{\text{rel}}(\text{ConOps})$$",
        r"$m_{\text{MTOW}}$ 为最大起飞质量（kg），结构极限安全系数统一取 $f_{s,\text{ult}} = 1.50$，环境试验对标 DO-160G 或 GB/T 38058 裁剪条款（工作温窗常覆盖 $-20^\circ\text{C}\sim +55^\circ\text{C}$、防雨淋及飞行振动谱），$T_{\text{cum,test}}$ 为可靠性试飞小时要求。",
        r"`AC-92-AA-2024-02` 打通了中型无人机摆脱“一机一专用条件”走向通用标准取证的通道，覆盖八大模块：飞行性能包线（温度-高度起降总重表、抗侧风包线、过渡走廊无危险掉高）、结构防共振、设计与构造、电推进与锂电池防热失控、多余度飞控导航、地面站三级声光防呆告警（红/黄/提示）、C2 失联保护及持续适航文件（ICA）。",
        r"中国民航局适航司《中型民用无人驾驶航空器系统适航标准（试行）》AC-92-AA-2024-02（2024-08-07）。",
    ),
    _card(
        "CARD-AIR-016",
        "airworthiness_compliance",
        "do178c_do254_design_assurance_levels",
        "机载飞控软件（RTCA DO-178C）与复杂电子硬件（DO-254）研制保证等级 DAL A~E 准则",
        "DO-178C与DO-254软硬件研制保证等级准则",
        "RTCA DO-178C / RTCA DO-254 / SAE ARP4754A 系统与软硬件研制保证映射",
        r"软件与逻辑门缺陷属系统性设计错误，须按失效严酷度映射研制保证等级（DAL A~E）与代码结构覆盖率门槛：$$\text{Cov}(\text{DAL}) = \begin{cases} \text{Stmt }100\% + \text{DC }100\% + \text{MC/DC }100\%, & \text{DAL A (灾难)} \\ \text{Stmt }100\% + \text{DC }100\%, & \text{DAL B (危险)} \\ \text{Stmt }100\%, & \text{DAL C (重大)} \end{cases}$$",
        r"Stmt 为语句覆盖，DC 为分支覆盖，MC/DC 为修正条件判定覆盖；DO-178C 规范机载软件（DAL A 须满足 71 项目标），DO-254 规范 FPGA/ASIC 硬件，DAL D/E 无需结构覆盖。",
        r"开源飞控合规边界：PX4 / ArduPilot（$T_5$ 社区代码）缺乏双向追溯矩阵与 100% MC/DC 测试证据，严禁原样用于载人 eVTOL DAL A/B 审定！适航机须基于认证分区 RTOS（VxWorks 653 / PikeOS）重构安全律，将 AI 感知隔离于低等级分区并由安全监控器兜底。",
        r"RTCA DO-178C Table A-1~A-10；RTCA DO-254。",
    ),
    _card(
        "CARD-AIR-017",
        "airworthiness_compliance",
        "ground_impact_fatality_kinetic_energy_risk",
        "无遮蔽地面人员坠撞预期死亡率（Casualty Expectation）与钝击致死概率模型",
        "地面坠撞致死动能与预期伤亡率风险模型",
        "RCC 321-20 / Clothier et al. / GB/T 44715-2024 轻小型无人机碰撞安全",
        r"每飞行小时预期地面第三者致死率 $E_c$（fh⁻¹）由坠地率 $\lambda_c$、暴露面积 $A_e$、人口密度 $\rho_p$ 与动能致死概率 $P_f$ 给出：$$E_c = \lambda_c A_e \rho_p P_{\text{pen}} P_f, \quad P_f = \left[1 + \sqrt{\frac{\alpha_k}{\beta_k}}\left(\frac{\beta_k}{E_{\text{imp}}}\right)^{\frac{1}{4 p_s}}\right]^{-1}$$",
        r"$A_e = (b+2 r_p)(L + h_p/\tan\gamma_i + 2 r_p)$ 为暴露面积（m²），$\rho_p$ 为人口密度（人/m²），$P_{\text{pen}}$ 为穿透率，$\beta_k = 34\text{ J}$ 为重伤阈值，$\alpha_k \approx 10^6\text{ J}$，$p_s \in (0,1]$，$E_{\text{imp}}$ 为冲击动能（J）。",
        r"物理根源：249 g（$<0.25\text{ kg}$）微型机终端速度 15~20 m/s，动能 $E_{\text{imp}} \approx 28\sim 50\text{ J} < 66\sim 80\text{ J}$ 钝击致死阈值，致死率近零；而 25 kg 机以 30 m/s 坠地动能达 11250 J（露天命中致死率 $>99\%$），严禁飞越密集人群。",
        r"Clothier et al. Casualty Model；GB/T 44715-2024 轻小型无人机碰撞安全。",
    ),
    _card(
        "CARD-AIR-018",
        "airworthiness_compliance",
        "reliability_flight_test_mtbf_chi_square",
        "民用无人机可靠性飞行试验（GB/T 44717-2024）MTBF 单侧置信下限统计抽样方程",
        "可靠性试飞MTBF卡方单侧置信下限方程",
        "GB/T 44717-2024《民用无人机可靠性飞行试验要求与方法》/ GJB 899A",
        r"指数寿命假设下，累计定时截尾试飞时长 $T_{\text{cum}}$（fh）、责任故障数 $r$ 时，$\text{MTBF}$ 在置信度 $(1-\alpha)$ 下的单侧置信下限 $\theta_L$ 为：$$\theta_L = \frac{2 T_{\text{cum}}}{\chi^2_{1-\alpha}(2 r + 2)} \ge \text{MTBF}_{\text{req}}, \quad T_{\text{cum}}\big|_{r=0} \ge -\ln(\alpha)\cdot\text{MTBF}_{\text{req}}$$",
        r"$T_{\text{cum}}$ 为覆盖环境剖面的累计有效试飞小时（fh），$r \in \{0, 1, \dots\}$ 为责任关联故障数，$1-\alpha$ 为统计置信水平（常取 80% 或 90%），$\chi^2_{1-\alpha}(2r+2)$ 为卡方分位数。",
        r"工期核算示例：验证中型物流无人机 $\text{MTBF}_{\text{req}} = 200\text{ fh}$（90% 置信度，$\alpha=0.10$），零故障（$r=0$）最少须累计试飞 $2.3026 \times 200 = 460.5\text{ fh}$；一旦出现 $r=1$ 次责任故障，$\chi^2_{0.90}(4) = 7.7794$，所需总试飞骤增至 777.9 fh。",
        r"GB/T 44717-2024《民用无人机可靠性飞行试验要求与方法》；AC-92-AA-2024-01。",
    ),
    _card(
        "CARD-AIR-019",
        "airworthiness_compliance",
        "hirf_lightning_emc_protection_margin",
        "碳纤维电动航空器高强辐射场（HIRF）与雷击间接效应（IEL）屏蔽搭接裕度准则",
        "碳纤维机体HIRF电磁兼容与防雷搭接准则",
        "RTCA DO-160G Section 20 & 22 / SAE ARP5412 / SC-21-006 VHS.2515~2520",
        r"暴露于高强辐射场 $E_{\text{ext}}$ 或雷击电流 $I_s$ 时，机身屏蔽效能 $\text{SE}_{\text{dB}}$、搭接电阻 $R_{\text{bond}}$ 与线束感应浪涌裕度判据为：$$\text{SE}_{\text{dB}} = 20\log_{10}\!\left(\frac{E_{\text{ext}}}{E_{\text{int}}}\right), \quad V_{\text{ind}} = M_{tf} \frac{\mathrm{d}I_s}{\mathrm{d}t} \le \frac{V_{\text{dmg}}}{\text{SF}_{\text{IEL}}}, \quad R_{\text{bond}} \le 2.5\,\text{m}\Omega$$",
        r"$E_{\text{ext}}, E_{\text{int}}$ 为舱外内场强（V/m，城市雷达 HIRF 峰值达 100~600 V/m），$M_{tf}$ 为转移互感（H），$V_{\text{dmg}}$ 为端口耐浪涌阈值，$\text{SF}_{\text{IEL}} \ge 2.0$（6 dB），$R_{\text{bond}}$ 为直流搭接电阻（mΩ）。",
        r"碳纤维防雷铁律：CFRP 电导率仅为铝的约 1/1000 且层间树脂绝缘，无防护遭雷击会汽化树脂炸裂主翼大梁并感应数千伏尖峰烧毁飞控。全天候审定型 eVTOL 须在最外层共固化延展铜网/铝网（73~195 g/m²），关键总线采用光纤或双层屏蔽线配 TVS。",
        r"RTCA DO-160G Section 20 & 22；SC-21-006 VHS.2515。",
    ),
    _card(
        "CARD-AIR-020",
        "airworthiness_compliance",
        "controlled_airspace_120m_daa_thresholds",
        "761 号令真高 120m 适飞空域边界、飞行计划报批时限与感知避让（DAA）碰撞时间阈值",
        "120m适飞空域边界与DAA碰撞时间判据",
        "国务院令第761号第19条、第26条 / RTCA DO-365B 感知与避让（DAA）标准",
        r"管制空域判定与入侵机水平安全隔离包线（Well Clear）修正接近时间 $\tau_{\text{mod}}$ 方程为：$$\text{IsCtrl} \iff \left(h_{\text{AGL}} > 120\text{ m}\right) \lor \left(p \in \Omega_{\text{ctrl}}\right), \quad \tau_{\text{mod}} = \frac{r_h^2 - D_{\text{HMD}}^2}{\max\left(\varepsilon,\,-\dot{r}_h r_h\right)}$$",
        r"$h_{\text{AGL}}$ 为离地真高（m），$\Omega_{\text{ctrl}}$ 为机场净空区、国界、禁区等法定管制空域，$r_h, \dot{r}_h$ 为水平距离（m）及闭合率（m/s），$D_{\text{HMD}}$ 为最小水平保护盘半径（150~610 m）。",
        r"报批与避撞铁律：1）761 号令第 26 条规定飞入管制空域（含真高 $>120\text{ m}$、中大型机或超视距飞行），须在拟飞前 1 日 12 时前报批（前 1 日 21 时前答复）；2）机载 DAA 预防告警约 $\tau_{\text{mod}} \le 35\sim 55\text{ s}$、机动规避 $\le 25\text{ s}$，严禁将 $<5\text{ s}$ 室内双目绕障充当高速空中防撞。",
        r"《无人驾驶航空器飞行管理暂行条例》第19、26、31条；RTCA DO-365B。",
    ),
    _card(
        "CARD-AIR-021",
        "airworthiness_compliance",
        "ballistic_parachute_min_altitude_sink_speed",
        "整机应急弹射降落伞系统（GB/T 47581 / ASTM F3322）稳降接地速度与最低安全开伞高度方程",
        "整机应急降落伞稳降速度与最低开伞高度",
        "GB/T 47581-2026 旋翼无人机降落伞系统通用要求 / ASTM F3322 Small UAS Parachutes",
        r"弹射伞充气后稳态下降速度 $V_p$、开伞峰值动载 $F_{\text{shk}}$ 与最低有效开伞真高 $H_{\min}$ 方程为：$$V_p = \sqrt{\frac{2 m_0 g_0}{\rho C_{D,p} S_p}} \le V_{\max,d}, \quad F_{\text{shk}} = \frac{1}{2} C_x \rho V_{\text{op}}^2 C_{D,p} S_p, \quad H_{\min} = \Delta h_{\text{trig}} + \Delta h_{\text{inf}} + \Delta h_{\text{dec}}$$",
        r"$S_p$ 为伞衣面积（m²），$C_{D,p}$ 为阻力系数（圆伞 0.75~0.85，十字/环帆伞 1.1~1.4），$V_{\text{op}}$ 为开伞速度（m/s），$C_x \in [1.2, 1.8]$ 为动载系数，$F_{\text{shk}}$ 为主吊带峰值拉力（N，吊点极限强度须 $\ge 1.5\,F_{\text{shk}}$），$H_{\min}$ 为最低开伞真高（m）。",
        r"三大铁律：1）弹射开伞前必须毫秒级刹停全部电机防桨叶绞断伞绳；2）稳降速度严控 $V_p \le 4.5\sim 5.8\text{ m/s}$ 防电池破裂起火；3）常规弹射伞存在 $H_{\min} \approx 15\sim 45\text{ m}$ 低空盲区，载人 eVTOL 起降悬停段不能靠降落伞免除多旋翼动力冗余。",
        r"ASTM F3322；GB/T 47581-2026 旋翼无人机降落伞系统通用要求。",
    ),
]



def build_all_formula_cards() -> list[dict[str, str]]:
    """Return all 126 aerospace engineering formula & criteria cards across 6 disciplines."""
    return (
        OVERALL_DESIGN_CARDS
        + AERODYNAMICS_CARDS
        + STRUCTURE_MATERIALS_CARDS
        + PROPULSION_ENERGY_CARDS
        + FLIGHT_CONTROL_NAV_CARDS
        + AIRWORTHINESS_COMPLIANCE_CARDS
    )


# ==============================================================================
# Task 2: Unified Multi-Source Corpus Expansion Registry (expansion_registry.json)
# ==============================================================================


def _file_entry(
    *,
    manifest_id: str,
    source_id: str,
    external_id: str,
    title: str,
    discipline: str,
    doc_type: str,
    authority_tier: str,
    source_url: str,
    publisher: str,
    published_at: str,
    target_rel_path: str,
    legal_status: str = "not_applicable",
    disposition: str = "ingest",
    implemented_at: str = "",
    record_kind: str = "",
    replaces_title: str = "",
    replaces_doi: str = "",
    replaces_catalog_id: str = "",
    assignee: str = "",
    grant_date: str = "",
    notes: str = "",
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    item: dict[str, Any] = {
        "manifest_id": manifest_id,
        "source_id": source_id,
        "external_id": external_id,
        "title": title,
        "discipline": discipline,
        "category": discipline,
        "doc_type": doc_type,
        "authority_tier": authority_tier,
        "legal_status": legal_status,
        "source_url": source_url,
        "publisher": publisher,
        "published_at": published_at,
        "target_rel_path": target_rel_path,
        "disposition": disposition,
    }
    if implemented_at:
        item["implemented_at"] = implemented_at
    if record_kind:
        item["record_kind"] = record_kind
    if replaces_title:
        item["replaces_title"] = replaces_title
    if replaces_doi:
        item["replaces_doi"] = replaces_doi
    if replaces_catalog_id:
        item["replaces_catalog_id"] = replaces_catalog_id
    if assignee:
        item["assignee"] = assignee
    if grant_date:
        item["grant_date"] = grant_date
    if notes:
        item["notes"] = notes
    if extra:
        item.update(extra)
    return item


def build_expansion_registry() -> dict[str, Any]:
    """Build deterministic multi-source corpus expansion registry aligned with v2.0 blueprints."""
    exact_files: dict[str, dict[str, Any]] = {}

    # --------------------------------------------------------------------------
    # 1A. Manifest A (27 Open Authoritative Sources) + Stock Gov/CAAC/NASA Assets
    # --------------------------------------------------------------------------
    exact_files["reg_761.html"] = _file_entry(
        manifest_id="AUTO-REG-01",
        source_id="REG-SC-761",
        external_id="国务院令第761号",
        title="无人驾驶航空器飞行管理暂行条例",
        discipline="airworthiness_compliance",
        doc_type="law_regulation",
        authority_tier="T1_mandatory_law_reg",
        source_url="https://www.gov.cn/zhengce/content/202306/content_6888799.htm",
        publisher="中华人民共和国国务院、中央军事委员会",
        published_at="2023-05-31",
        implemented_at="2024-01-01",
        record_kind="regulation_fulltext",
        target_rel_path="data/raw/gov/reg_761.html",
        notes="替代残缺SRC00419.txt，完整解析全6章63条（含第10条与第62条15项定义）",
    )
    exact_files["CCAR_92_2024.html"] = _file_entry(
        manifest_id="STOCK-REG-CCAR92",
        source_id="STD-CCAR-92",
        external_id="CCAR-92",
        title="民用无人驾驶航空器运行安全管理规则（CCAR-92部）",
        discipline="airworthiness_compliance",
        doc_type="law_regulation",
        authority_tier="T1_mandatory_law_reg",
        source_url="https://xxgk.mot.gov.cn/2020/jigou/fgs/202401/t20240103_3980642.html",
        publisher="中华人民共和国交通运输部 / 中国民用航空局",
        published_at="2024-01-01",
        implemented_at="2024-01-01",
        record_kind="regulation_fulltext",
        target_rel_path="data/raw/gov/CCAR_92_2024.html",
        notes="在<h4>相关文档</h4>前截断尾部链接噪声，完整解析A~K章189条及全部子款",
    )
    exact_files["SC-21-002_EH216-S_专用条件.pdf"] = _file_entry(
        manifest_id="AUTO-AIRW-01",
        source_id="SC-CAAC-21-002",
        external_id="SC-21-002",
        title="亿航EH216-S型无人驾驶航空器系统专用条件",
        discipline="airworthiness_compliance",
        doc_type="special_condition",
        authority_tier="T2_airworthiness_sc_mandatory_gb",
        source_url="https://www.caac.gov.cn/PHONE/XXGK_17/XXGK/BZGF/ZYTJHHM/202202/P020220222611863596239.pdf",
        publisher="中国民用航空局航空器适航审定司",
        published_at="2022-02-09",
        record_kind="special_condition_fulltext",
        target_rel_path="data/raw/caac_sc/SC-21-002_EH216-S_专用条件.pdf",
        notes="保留第2页型号特征总述（2座/30km/8轴16桨），解析PEU.A000~PEU.J055共91条",
    )
    exact_files["SC-21-003_TP500_专用条件.pdf"] = _file_entry(
        manifest_id="AUTO-AIRW-02",
        source_id="SC-CAAC-21-003",
        external_id="SC-21-003",
        title="TP500型无人驾驶航空器系统专用条件",
        discipline="airworthiness_compliance",
        doc_type="special_condition",
        authority_tier="T2_airworthiness_sc_mandatory_gb",
        source_url="https://www.caac.gov.cn/PHONE/XXGK_17/XXGK/BZGF/ZYTJHHM/202312/P020231208581302428343.pdf",
        publisher="中国民用航空局航空器适航审定司",
        published_at="2023-12-08",
        record_kind="special_condition_fulltext",
        target_rel_path="data/raw/caac_sc/SC-21-003_TP500_专用条件.pdf",
        notes="保留型号总述（500km航程/500kg载重），解析第TP.A001条~第TP.H007条共70条",
    )
    exact_files["SC-21-004_V2000CG_专用条件.pdf"] = _file_entry(
        manifest_id="AUTO-AIRW-03",
        source_id="SC-CAAC-21-004",
        external_id="SC-21-004",
        title="V2000CG型无人驾驶航空器系统专用条件",
        discipline="airworthiness_compliance",
        doc_type="special_condition",
        authority_tier="T2_airworthiness_sc_mandatory_gb",
        source_url="http://www.caac.gov.cn/PHONE/XXGK_17/XXGK/BZGF/ZYTJHHM/202312/P020231208580548172121.pdf",
        publisher="中国民用航空局航空器适航审定司",
        published_at="2023-12-08",
        record_kind="special_condition_fulltext",
        target_rel_path="data/raw/caac_sc/SC-21-004_V2000CG_专用条件.pdf",
        notes="保留型号总述（2000kg总重/400kg商载/复合翼），解析AEC.2000~AEC.2840共77条",
    )
    exact_files["SC-21-006_AE200-100_专用条件征求意见稿.docx"] = _file_entry(
        manifest_id="AUTO-AIRW-04",
        source_id="SC-CAAC-21-006",
        external_id="SC-21-006",
        title="沃飞AE200-100型电动垂直起降航空器专用条件（征求意见稿）",
        discipline="airworthiness_compliance",
        doc_type="special_condition",
        authority_tier="T2_airworthiness_sc_mandatory_gb",
        source_url="https://www.caac.gov.cn/PHONE/HDJL/YJZJ/202312/P020231201323470753292.docx",
        publisher="中国民用航空局航空器适航审定司",
        published_at="2023-12-01",
        record_kind="special_condition_fulltext",
        target_rel_path="data/raw/caac_sc/SC-21-006_AE200-100_专用条件征求意见稿.docx",
        notes="保留前部型号特征总述（6座/2500kg/248km/h/200km），解析VHS.2000~VHS.2778共94条",
    )
    exact_files["SC-21-006_AE200-100_专用条件编制说明.docx"] = _file_entry(
        manifest_id="AUTO-AIRW-04-ATT2",
        source_id="SC-CAAC-21-006-EXP",
        external_id="SC-21-006",
        title="沃飞AE200-100型电动垂直起降航空器专用条件编制说明",
        discipline="airworthiness_compliance",
        doc_type="special_condition",
        authority_tier="T2_airworthiness_sc_mandatory_gb",
        source_url="https://www.caac.gov.cn/PHONE/HDJL/YJZJ/202312/P020231201317653596621.docx",
        publisher="中国民用航空局航空器适航审定司",
        published_at="2023-12-01",
        record_kind="special_condition_explanatory",
        target_rel_path="data/raw/caac_sc/SC-21-006_AE200-100_专用条件编制说明.docx",
        notes="SC-21-006官方配套附件2编制说明，阐明倾转旋翼eVTOL等效安全审定依据",
    )
    exact_files["AP-21-AA-2022-71_适航审定管理程序.pdf"] = _file_entry(
        manifest_id="AUTO-AIRW-05",
        source_id="SC-AP-21-2022-71",
        external_id="AP-21-AA-2022-71",
        title="民用无人驾驶航空器系统适航审定管理程序",
        discipline="airworthiness_compliance",
        doc_type="special_condition",
        authority_tier="T2_airworthiness_sc_mandatory_gb",
        source_url="http://www.caac.gov.cn/XXGK/XXGK/GFXWJ/202302/P020230213509928643135.pdf",
        publisher="中国民用航空局航空器适航审定司",
        published_at="2022-12-19",
        record_kind="airworthiness_procedure_fulltext",
        target_rel_path="data/raw/caac_sc/AP-21-AA-2022-71_适航审定管理程序.pdf",
    )
    exact_files["AC-92-AA-2024-02_中型无人机适航标准试行.pdf"] = _file_entry(
        manifest_id="AUTO-AIRW-06",
        source_id="SC-AC-92-2024-02",
        external_id="AC-92-AA-2024-02",
        title="中型民用无人驾驶航空器系统适航标准及符合性指导材料（试行）",
        discipline="airworthiness_compliance",
        doc_type="special_condition",
        authority_tier="T2_airworthiness_sc_mandatory_gb",
        source_url="https://www.caac.gov.cn/XXGK/XXGK/GFXWJ/202408/P020240807518082185594.pdf",
        publisher="中国民用航空局航空器适航审定司",
        published_at="2024-08-07",
        record_kind="airworthiness_standard_fulltext",
        target_rel_path="data/raw/caac_sc/AC-92-AA-2024-02_中型无人机适航标准试行.pdf",
    )
    exact_files["STD_MHT_1069-2018_无人驾驶航空器系统作业飞行技术规范.pdf"] = _file_entry(
        manifest_id="AUTO-AIRW-07",
        source_id="STD-MHT-1069-2018",
        external_id="MH/T 1069-2018",
        title="无人驾驶航空器系统作业飞行技术规范",
        discipline="airworthiness_compliance",
        doc_type="technical_standard",
        authority_tier="T3_recommended_std_handbook",
        source_url="http://www.caac.gov.cn/PHONE/XXGK_17/XXGK/BZGF/HYBZ/201904/P020240719361941543191.pdf",
        publisher="中国民用航空局",
        published_at="2018-09-21",
        record_kind="standard_fulltext",
        target_rel_path="data/inbox/standards/STD_MHT_1069-2018_无人驾驶航空器系统作业飞行技术规范.pdf",
    )

    # NASA Reports & Glenn BGA Aerodynamics HTMLs (AUTO-NASA-01 ~ 03)
    exact_files["NASA_2018_Johnson_Silva_VTOL_Concept_Vehicles.pdf"] = _file_entry(
        manifest_id="AUTO-NASA-01",
        source_id="NASA-ARF-2018",
        external_id="NASA-ARF-2018",
        title="Concept Vehicles for VTOL Air Taxi Operations",
        discipline="overall_design",
        doc_type="engineering_manual",
        authority_tier="T3_recommended_std_handbook",
        source_url="https://rotorcraft.arc.nasa.gov/Publications/files/Johnson_Silva_ARF2018.pdf",
        publisher="NASA Ames Research Center",
        published_at="2018-01",
        record_kind="nasa_technical_report",
        target_rel_path="data/raw/nasa/NASA_2018_Johnson_Silva_VTOL_Concept_Vehicles.pdf",
    )
    exact_files["NASA_2021_UAM_Engineering_Development_20210026170.pdf"] = _file_entry(
        manifest_id="AUTO-NASA-02",
        source_id="NASA-TM-20210026170",
        external_id="NASA-20210026170",
        title="NASA Concept Vehicles and the Engineering Development of Urban Air Mobility",
        discipline="overall_design",
        doc_type="engineering_manual",
        authority_tier="T3_recommended_std_handbook",
        source_url="https://ntrs.nasa.gov/api/citations/20210026170/downloads/1521_Johnson%20%26%20Silva_122721%20.pdf",
        publisher="NASA Ames Research Center",
        published_at="2021-12",
        record_kind="nasa_technical_report",
        target_rel_path="data/raw/nasa/NASA_2021_UAM_Engineering_Development_20210026170.pdf",
    )
    nasa_bga_pages = [
        ("lift_equation.html", "Lift Equation", "aerodynamics", "https://www1.grc.nasa.gov/beginners-guide-to-aeronautics/lift-equation/"),
        ("what_is_lift.html", "What is Lift?", "aerodynamics", "https://www1.grc.nasa.gov/beginners-guide-to-aeronautics/what-is-lift/"),
        ("bernoulli_and_newton.html", "Bernoulli and Newton", "aerodynamics", "https://www1.grc.nasa.gov/beginners-guide-to-aeronautics/bernoulli-and-newton/"),
        ("drag_equation.html", "The Drag Equation", "aerodynamics", "https://www1.grc.nasa.gov/beginners-guide-to-aeronautics/drag-equation/"),
        ("inclination_effects_on_lift.html", "Inclination Effects on Lift", "aerodynamics", "https://www1.grc.nasa.gov/beginners-guide-to-aeronautics/inclination-effects-on-lift/"),
        ("shape_effects_on_lift.html", "Shape Effects on Lift", "aerodynamics", "https://www1.grc.nasa.gov/beginners-guide-to-aeronautics/shape-effects-on-lift/"),
        ("propeller_thrust.html", "Propeller Thrust", "propulsion_energy", "https://www1.grc.nasa.gov/beginners-guide-to-aeronautics/propeller-thrust/"),
    ]
    for bga_fname, bga_title, bga_disc, bga_url in nasa_bga_pages:
        exact_files[bga_fname] = _file_entry(
            manifest_id="AUTO-NASA-03",
            source_id="NASA-GLENN-BGA",
            external_id="NASA-BGA",
            title=f"NASA Glenn Beginner's Guide to Aeronautics: {bga_title}",
            discipline=bga_disc,
            doc_type="engineering_manual",
            authority_tier="T3_recommended_std_handbook",
            source_url=bga_url,
            publisher="NASA Glenn Research Center",
            published_at="2024",
            record_kind="nasa_aerodynamics_guide",
            target_rel_path=f"data/raw/nasa/bga_html/{bga_fname}",
        )

    # 16 Open-Access arXiv Papers across 6 Disciplines (AUTO-ARXIV-01 ~ 16)
    arxiv_specs = [
        (
            "AUTO-ARXIV-01",
            "ARXIV_2304.14889_NASA_LiftPlusCruise_MDO.pdf",
            "2304.14889",
            "Large-scale multidisciplinary design optimization of the NASA lift-plus-cruise concept using a novel aircraft design framework",
            "overall_design",
            "arXiv (Sarojini et al., UCSD)",
            "2023-04",
        ),
        (
            "AUTO-ARXIV-02",
            "ARXIV_2412.18078_Future_Pathways_eVTOL_Optimization.pdf",
            "2412.18078",
            "Future Pathways for eVTOLs: A Design Optimization Perspective",
            "overall_design",
            "arXiv (Janning et al.)",
            "2024-12",
        ),
        (
            "AUTO-ARXIV-03",
            "ARXIV_2309.10631_HorizonUAM_Multirotor_Powertrain_Sizing.pdf",
            "2309.10631",
            "Battery-Electric Powertrain System Design for the HorizonUAM Multirotor Air Taxi Concept",
            "overall_design",
            "arXiv (Jäger & Bertram, DLR)",
            "2023-09",
        ),
        (
            "AUTO-ARXIV-04",
            "ARXIV_2301.12316_QuadPlane_Wind_Tunnel_Aerodynamics.pdf",
            "2301.12316",
            "Wind Tunnel Testing and Aerodynamic Characterization of a QuadPlane Uncrewed Aircraft System",
            "aerodynamics",
            "arXiv (Mathur & Atkins)",
            "2023-01",
        ),
        (
            "AUTO-ARXIV-05",
            "ARXIV_2604.16501_eVTOL_Propeller_Optimization.pdf",
            "2604.16501",
            "Design Optimization of eVTOL Propellers using a Viscous-Extension Discrete Vortex Method",
            "aerodynamics",
            "arXiv (Kumar & Pathmanabhan)",
            "2026-04",
        ),
        (
            "AUTO-ARXIV-06",
            "ARXIV_2501.01577_Drone_Rotor_Aeroacoustic_Noise.pdf",
            "2501.01577",
            "Bioinspired Drone Rotors for Reduced Aeroacoustic Noise and Improved Efficiency",
            "aerodynamics",
            "arXiv (Prakhar & Seo)",
            "2025-01",
        ),
        (
            "AUTO-ARXIV-07",
            "ARXIV_2202.13936_Rotor_Noise_Shielding_Wings.pdf",
            "2202.13936",
            "Shielding of rotor noise by plates and wings",
            "aerodynamics",
            "arXiv (Carley)",
            "2022-02",
        ),
        (
            "AUTO-ARXIV-08",
            "ARXIV_2501.03964_eVTOL_Wing_Gust_Response.pdf",
            "2501.03964",
            "A comparative study of uncertainty quantification methods in gust response analysis of a Lift-Plus-Cruise eVTOL aircraft wing",
            "structure_materials",
            "arXiv (Wang & Warner)",
            "2025-01",
        ),
        (
            "AUTO-ARXIV-09",
            "ARXIV_2509.19051_Laminated_Composite_Beam_Damage.pdf",
            "2509.19051",
            "A failure mode dependent continuum damage model for laminated composites with optimized model parameters: Application to curved beams",
            "structure_materials",
            "arXiv (Rai & Patel)",
            "2025-09",
        ),
        (
            "AUTO-ARXIV-10",
            "ARXIV_2505.23372_Bend_Twist_Coupled_Composites_Wing.pdf",
            "2505.23372",
            "Lift augmentation by incorporating bend twist coupled composites in flapping wing",
            "structure_materials",
            "arXiv (Kumar & Samanta)",
            "2025-05",
        ),
        (
            "AUTO-ARXIV-11",
            "ARXIV_2307.16521_Load_Carrying_Battery_Pack_Thermo_Mech.pdf",
            "2307.16521",
            "Thermo-mechanical level-set topology optimization of a load carrying battery pack for electric aircraft",
            "propulsion_energy",
            "arXiv (Guibert et al., UCSD)",
            "2023-07",
        ),
        (
            "AUTO-ARXIV-12",
            "ARXIV_2408.16494_Electric_Aircraft_Battery_Thermal_Model.pdf",
            "2408.16494",
            "System-level thermal and electrical modeling of battery systems for electric aircraft design",
            "propulsion_energy",
            "arXiv (Kuijpers et al.)",
            "2024-08",
        ),
        (
            "AUTO-ARXIV-13",
            "ARXIV_2008.01527_Electric_Aircraft_Battery_Degradation.pdf",
            "2008.01527",
            "Universal Battery Performance and Degradation Model for Electric Aircraft",
            "propulsion_energy",
            "arXiv (Bills, Sripad & Viswanathan, CMU)",
            "2020-08",
        ),
        (
            "AUTO-ARXIV-14",
            "ARXIV_2002.07837_Quadrotor_INDI_Fault_Tolerant_Control.pdf",
            "2002.07837",
            "Incremental Nonlinear Fault-Tolerant Control of a Quadrotor with Complete Loss of Two Opposing Rotors",
            "flight_control_nav",
            "arXiv (Sun, de Visser & Chu, TU Delft)",
            "2020-02",
        ),
        (
            "AUTO-ARXIV-15",
            "ARXIV_2108.08520_Tilt_Quadrotor_Fault_Tolerant.pdf",
            "2108.08520",
            "Quad-cone-rotor: A Novel Tilt Quadrotor with Severe-fault-tolerant Ability",
            "flight_control_nav",
            "arXiv",
            "2021-08",
        ),
        (
            "AUTO-ARXIV-16",
            "ARXIV_2303.03804_GNSS_Denied_Visual_Inertial_Navigation_UAV.pdf",
            "2303.03804",
            "Long Distance GNSS-Denied Visual Inertial Navigation for Autonomous Fixed Wing Unmanned Air Vehicles: SO(3) Manifold Filter based on Virtual Vision Sensor",
            "flight_control_nav",
            "arXiv (Gallo & Barrientos)",
            "2023-03",
        ),
    ]
    for man_id, fname, arxiv_id, title, disc, pub, pub_date in arxiv_specs:
        exact_files[fname] = _file_entry(
            manifest_id=man_id,
            source_id=f"ARXIV-{arxiv_id}",
            external_id=f"arXiv:{arxiv_id}",
            title=title,
            discipline=disc,
            doc_type="academic_paper",
            authority_tier="T4_peer_reviewed_paper_granted_patent",
            source_url=f"https://arxiv.org/pdf/{arxiv_id}.pdf",
            publisher=pub,
            published_at=pub_date,
            record_kind="arxiv_fulltext",
            target_rel_path=f"data/inbox/fulltext/{fname}",
        )

    # Stock Gov Policy/Case HTMLs & Competition PDFs (for 11-directory completeness)
    stock_gov_specs = [
        ("POL-NDRC-2026.html", "POL-NDRC-2026", "国家发展改革委低空经济发展司2026年研究课题征集公告", "airworthiness_compliance", "国家发展和改革委员会低空经济发展司", "2026-05-09", "https://www.ndrc.gov.cn/fzggw/jgsj/dks/zygz/202605/t20260509_1405133.html"),
        ("POL-NDRC-2025A.html", "POL-NDRC-2025A", "国家发展改革委推动低空经济安全健康发展专题部署", "airworthiness_compliance", "国家发展和改革委员会低空经济发展司", "2025-07-18", "https://www.ndrc.gov.cn/fzggw/jgsj/dks/zygz/202507/t20250718_1399292.html"),
        ("POL-GOV-2024.html", "POL-GOV-2024", "2024年国务院政府工作报告（低空经济与新兴产业部署）", "overall_design", "中国政府网", "2024-03-12", "https://www.gov.cn/yaowen/liebiao/202403/content_6939153.htm"),
        ("CASE-GOV-2024.html", "CASE-GOV-2024", "中国政府网：低空经济典型行业应用场景与装备实践综述", "overall_design", "中国政府网 / 新华社", "2024-04-03", "https://www.gov.cn/yaowen/liebiao/202404/content_6943071.htm"),
        ("CASE-NDRC-2025B.html", "CASE-NDRC-2025B", "国家发展改革委低空司推进低空经济典型场景高质量发展部署", "overall_design", "国家发展和改革委员会低空经济发展司", "2025-08-12", "https://www.ndrc.gov.cn/fzggw/jgsj/dks/zygz/202508/t20250812_1399767.html"),
        ("CASE-NDRC-2025C.html", "CASE-NDRC-2025C", "国家发展改革委推动低空经济重点场景商业化与基础设施建设部署", "overall_design", "国家发展和改革委员会低空经济发展司", "2025-04-17", "https://www.ndrc.gov.cn/fzggw/jgsj/dks/zygz/202504/t20250417_1397239.html"),
    ]
    for fname, src_id, title, disc, pub, pub_date, url in stock_gov_specs:
        exact_files[fname] = _file_entry(
            manifest_id=f"STOCK-{src_id}",
            source_id=src_id,
            external_id=src_id,
            title=title,
            discipline=disc,
            doc_type="policy_industry_case",
            authority_tier="T3_recommended_std_handbook",
            source_url=url,
            publisher=pub,
            published_at=pub_date,
            target_rel_path=f"data/raw/gov/{fname}",
        )

    exact_files["SRC00552.pdf"] = _file_entry(
        manifest_id="STOCK-COMP-2026",
        source_id="COMP-2026-GUIDE",
        external_id="2026届赛事任务书",
        title="2026第十二届中国研究生未来飞行器创新大赛参赛指南",
        discipline="overall_design",
        doc_type="competition_spec",
        authority_tier="T5_ungranted_patent_competition_community",
        source_url="https://cpipc.acge.org.cn/sysFile/downFile.do?fileId=c053c00f66e543d1bf1206ee86ccb677",
        publisher="中国研究生未来飞行器创新大赛官方平台",
        published_at="2026-05",
        target_rel_path="data/raw/sources/SRC00552.pdf",
    )
    exact_files["SRC00554.pdf"] = _file_entry(
        manifest_id="STOCK-COMP-2025-CHALLENGE",
        source_id="CASE-2025-CHALLENGE",
        external_id="2025届赛事任务书",
        title="低空飞行器空地协同与行业应用挑战赛技术细则",
        discipline="overall_design",
        doc_type="competition_spec",
        authority_tier="T5_ungranted_patent_competition_community",
        source_url="https://cpipc.acge.org.cn/sysFile/downFile.do?fileId=08deb5472be64d188d47a4f48326de38",
        publisher="中国研究生未来飞行器创新大赛官方平台",
        published_at="2025-05",
        target_rel_path="data/raw/sources/SRC00554.pdf",
    )
    exact_files["SRC00553.pdf"] = _file_entry(
        manifest_id="BLACKLIST-SRC00553",
        source_id="COMP-2025-TECH-BLACKLISTED",
        external_id="SRC00553",
        title="2025第十一届中国研究生未来飞行器创新大赛技术指南（英文深空卫星超纲拉黑）",
        discipline="overall_design",
        doc_type="competition_spec",
        authority_tier="T5_ungranted_patent_competition_community",
        source_url="https://cpipc.acge.org.cn/sysFile/downFile.do?fileId=081703d387e141e198517adfba6490b9",
        publisher="中国研究生未来飞行器创新大赛官方平台",
        published_at="2025-05",
        target_rel_path="data/raw/sources/SRC00553.pdf",
        disposition="reject_blacklisted",
        notes="含超纲英文深空探测/卫星赛题且旧版错标中文，永久拉黑隔离不入库",
    )
    exact_files["SRC00419.txt"] = _file_entry(
        manifest_id="DEPRECATED-SRC00419",
        source_id="REG-SC-761-DEPRECATED",
        external_id="国务院令第761号",
        title="无人驾驶航空器飞行管理暂行条例（旧残缺缓存已弃用）",
        discipline="airworthiness_compliance",
        doc_type="law_regulation",
        authority_tier="T1_mandatory_law_reg",
        source_url="https://www.gov.cn/zhengce/content/202306/content_6888799.htm",
        publisher="中华人民共和国国务院、中央军事委员会",
        published_at="2023-05-31",
        target_rel_path="data/raw/sources/SRC00419.txt",
        disposition="reject_deprecated",
        notes="仅剩50条且缺失第六十二条定义，已由data/raw/gov/reg_761.html完整替代",
    )

    # --------------------------------------------------------------------------
    # 1B. Stock data/inbox/fulltext/ 18 Files:
    #     - 11 Unique Intact OA Review PDFs (incl. unregistered 11th double-space PDF)
    #     - 4 Duplicate Copies (SHA-256 / DOI / Title dedup markers)
    #     - 3 Fragment / Corrupt / Zero-Text Scan Files (incl. MAN-LIT-08 overwrite slot)
    # --------------------------------------------------------------------------
    intact_oa_reviews = [
        (
            "STOCK-OA-01",
            "A Review on Vertical...rial Vehicles (UAVs).pdf",
            "PAPER-10-1155-2022-1803638",
            "10.1155/2022/1803638",
            "A Review on Vertical Take-Off and Landing (VTOL) Tilt-Rotor and Tilt Wing Unmanned Aerial Vehicles (UAVs)",
            "aerodynamics",
            "Journal of Engineering",
            "2022",
            "https://openalex.org/W4297983285",
        ),
        (
            "STOCK-OA-02",
            "Aircraft Distributed...hnologies - A Review.pdf",
            "PAPER-10-1109-TTE-2022-3197332",
            "10.1109/tte.2022.3197332",
            "Aircraft Distributed Electric Propulsion Technologies—A Review",
            "propulsion_energy",
            "IEEE Transactions on Transportation Electrification",
            "2022",
            "https://openalex.org/W4290714593",
        ),
        (
            "STOCK-OA-03",
            "PAPER_EN_2020_Ashkan_Barzkar_et_al_Electric_Power_Systems_in_More_and_All_Electric_Aircraf.pdf",
            "PAPER-10-1109-ACCESS-2020-3024168",
            "10.1109/access.2020.3024168",
            "Electric Power Systems in More and All Electric Aircraft: A Review",
            "propulsion_energy",
            "IEEE Access",
            "2020",
            "https://openalex.org/W3088679456",
        ),
        (
            "STOCK-OA-04",
            "aerospace-07-00044-v2.pdf",
            "PAPER-10-3390-AEROSPACE7040044",
            "10.3390/aerospace7040044",
            "A Review of Concepts, Benefits, and Challenges for Future Electrical Propulsion-Based Aircraft",
            "overall_design",
            "Aerospace (MDPI)",
            "2020",
            "https://openalex.org/W3015206257",
        ),
        (
            "STOCK-OA-05",
            "PAPER_EN_2015_Di_Sante_Fibre_Optic_Sensors_for_Structural_Health_Monitoring.pdf",
            "PAPER-10-3390-S150818666",
            "10.3390/s150818666",
            "Fibre Optic Sensors for Structural Health Monitoring of Aircraft Composite Structures: Recent Advances and Applications",
            "structure_materials",
            "Sensors (MDPI)",
            "2015",
            "https://openalex.org/W1498930080",
        ),
        (
            "STOCK-OA-06",
            "PAPER_EN_2020_Gemes_Structural_Health_Monitoring_for_Advanced_Composite_Structures.pdf",
            "PAPER-10-3390-JCS4010013",
            "10.3390/jcs4010013",
            "Structural Health Monitoring for Advanced Composite Structures: A Review",
            "structure_materials",
            "Journal of Composites Science (MDPI)",
            "2020",
            "https://openalex.org/W3001075887",
        ),
        (
            "STOCK-OA-07",
            "PAPER_EN_2021_Graham_Wild_et_al_Need_for_Aerospace_Structural_Health_Monitoring_A_revie.pdf",
            "PAPER-10-36001-IJPHM-2021-V12I3-2368",
            "10.36001/ijphm.2021.v12i3.2368",
            "Need for Aerospace Structural Health Monitoring: A review of aircraft fatigue accidents",
            "structure_materials",
            "International Journal of Prognostics and Health Management",
            "2021",
            "https://openalex.org/W3140139194",
        ),
        (
            "STOCK-OA-08",
            "PAPER_EN_2021_Shashank_Sripad_et_al_A_review_of_safety_considerations_for_batteries_in_airc.pdf",
            "PAPER-10-1557-S43577-021-00097-1",
            "10.1557/s43577-021-00097-1",
            "A review of safety considerations for batteries in aircraft with electric propulsion",
            "propulsion_energy",
            "MRS Bulletin",
            "2021",
            "https://openalex.org/W3168403495",
        ),
        (
            "STOCK-OA-09",
            "PAPER_EN_2021_Fourlas_A_Survey_on_Fault_Diagnosis_and_Fault_Tolerant_Control.pdf",
            "PAPER-10-3390-MACHINES9090197",
            "10.3390/machines9090197",
            "A Survey on Fault Diagnosis and Fault-Tolerant Control Methods for Unmanned Aerial Vehicles",
            "flight_control_nav",
            "Machines (MDPI)",
            "2021",
            "https://openalex.org/W3199415776",
        ),
        (
            "STOCK-OA-10",
            "PAPER_EN_2015_Lav_Gupta_et_al_Survey_of_Important_Issues_in_UAV_Communication_Network.pdf",
            "PAPER-10-1109-COMST-2015-2495297",
            "10.1109/comst.2015.2495297",
            "Survey of Important Issues in UAV Communication Networks",
            "flight_control_nav",
            "IEEE Communications Surveys & Tutorials",
            "2015",
            "https://openalex.org/W2327622231",
        ),
        (
            "STOCK-OA-11",
            "UAV Communication Networks Issues  A Review.pdf",
            "PAPER-10-1007-S11831-020-09418-0",
            "10.1007/s11831-020-09418-0",
            "UAV Communication Networks Issues: A Review",
            "flight_control_nav",
            "Archives of Computational Methods in Engineering (Springer)",
            "2021",
            "https://doi.org/10.1007/s11831-020-09418-0",
        ),
    ]
    for man_id, fname, src_id, doi, title, disc, pub, pub_date, url in intact_oa_reviews:
        extra_meta: dict[str, Any] | None = None
        if "  " in fname:
            extra_meta = {
                "whitespace_normalized_alias": re.sub(r"\s+", " ", fname),
                "authors": "Haque Nawaz, Husnain Mansoor Ali, Asif Ali Laghari",
            }
        exact_files[fname] = _file_entry(
            manifest_id=man_id,
            source_id=src_id,
            external_id=doi,
            title=title,
            discipline=disc,
            doc_type="academic_paper",
            authority_tier="T4_peer_reviewed_paper_granted_patent",
            source_url=url,
            publisher=pub,
            published_at=pub_date,
            record_kind="review_fulltext",
            replaces_title=title,
            replaces_doi=doi,
            target_rel_path=f"data/inbox/fulltext/{fname}",
            extra=extra_meta,
        )

    # Explicit single-space alias compatibility for "UAV Communication Networks Issues  A Review.pdf"
    uav_comm_single_space = "UAV Communication Networks Issues A Review.pdf"
    exact_files[uav_comm_single_space] = {
        **exact_files["UAV Communication Networks Issues  A Review.pdf"],
        "is_whitespace_alias": True,
        "canonical_filename": "UAV Communication Networks Issues  A Review.pdf",
    }

    # 4 Duplicate PDFs in data/inbox/fulltext/ (explicitly quarantined)
    duplicate_oa_specs = [
        (
            "Electric Power Syste...c Aircraft  A Review.pdf",
            "PAPER_EN_2020_Ashkan_Barzkar_et_al_Electric_Power_Systems_in_More_and_All_Electric_Aircraf.pdf",
            "10.1109/access.2020.3024168",
            "Electric Power Systems in More and All Electric Aircraft: A Review",
            "propulsion_energy",
            "sha256_exact_duplicate",
        ),
        (
            "machines-09-00197.pdf",
            "PAPER_EN_2021_Fourlas_A_Survey_on_Fault_Diagnosis_and_Fault_Tolerant_Control.pdf",
            "10.3390/machines9090197",
            "A Survey on Fault Diagnosis and Fault-Tolerant Control Methods for Unmanned Aerial Vehicles",
            "flight_control_nav",
            "sha256_exact_duplicate",
        ),
        (
            "sensors-15-18666-v2.pdf",
            "PAPER_EN_2015_Di_Sante_Fibre_Optic_Sensors_for_Structural_Health_Monitoring.pdf",
            "10.3390/s150818666",
            "Fibre Optic Sensors for Structural Health Monitoring of Aircraft Composite Structures: Recent Advances and Applications",
            "structure_materials",
            "same_doi_edition_duplicate",
        ),
        (
            "Survey of Important ...mmunication Networks.pdf",
            "PAPER_EN_2015_Lav_Gupta_et_al_Survey_of_Important_Issues_in_UAV_Communication_Network.pdf",
            "10.1109/comst.2015.2495297",
            "Survey of Important Issues in UAV Communication Networks",
            "flight_control_nav",
            "same_doi_and_title_duplicate",
        ),
    ]
    for dup_fname, canon_fname, doi, title, disc, reason in duplicate_oa_specs:
        exact_files[dup_fname] = _file_entry(
            manifest_id="QUARANTINE-DUPLICATE",
            source_id="DUP-SKIP",
            external_id=doi,
            title=title,
            discipline=disc,
            doc_type="academic_paper",
            authority_tier="T4_peer_reviewed_paper_granted_patent",
            source_url=f"local://curated/inbox/fulltext/{canon_fname}",
            publisher="Duplicate Quarantine",
            published_at="",
            target_rel_path=f"data/inbox/fulltext/{dup_fname}",
            disposition="skip_duplicate",
            notes=f"重复副本隔离（原因：{reason}），唯一规范主文件为 {canon_fname}",
            extra={"duplicate_of": canon_fname, "dedup_reason": reason},
        )
        if "  " in dup_fname:
            norm_dup = re.sub(r"\s+", " ", dup_fname)
            exact_files[norm_dup] = {
                **exact_files[dup_fname],
                "is_whitespace_alias": True,
                "canonical_filename": dup_fname,
            }

    # 3 Fragment / Zero-Text Scan / Corrupt Files in data/inbox/fulltext/
    # (#1 .wxdownload fragment, #2 25-page 0-char scan, #3 0-page corrupt Chang PDF which is also MAN-LIT-08 target!)
    exact_files["Urban air mobility A... and comparative.pdf.wxdownload"] = _file_entry(
        manifest_id="QUARANTINE-FRAGMENT-01",
        source_id="CORRUPT-FRAGMENT-SKIP",
        external_id="10.1016/j.trc.2021.103377",
        title="Urban air mobility: A comprehensive review and comparative analysis with autonomous and electric ground transportation",
        discipline="overall_design",
        doc_type="academic_paper",
        authority_tier="T4_peer_reviewed_paper_granted_patent",
        source_url="https://openalex.org/W3203424619",
        publisher="Transportation Research Part C",
        published_at="2021",
        target_rel_path="data/inbox/fulltext/Urban air mobility A... and comparative.pdf.wxdownload",
        disposition="reject_fragment",
        notes="未下载完成的.wxdownload残片（53KB），拦截隔离并回退使用summaries/摘要",
        extra={
            "health_issue": "incomplete_wxdownload_fragment",
            "fallback_summary": "summaries/PAPER_EN_2021_Laurie_A_Garrow_et_a_Urban_air_mobility_A_comprehensive.url.txt",
        },
    )
    exact_files["Review of designs an...es of hybrid and.pdf"] = _file_entry(
        manifest_id="QUARANTINE-SCAN-02",
        source_id="CORRUPT-SCAN-SKIP",
        external_id="10.1016/j.ast.2021.107035",
        title="Review of designs and flight control techniques of hybrid and convertible VTOL UAVs",
        discipline="flight_control_nav",
        doc_type="academic_paper",
        authority_tier="T4_peer_reviewed_paper_granted_patent",
        source_url="https://openalex.org/W3195230107",
        publisher="Aerospace Science and Technology",
        published_at="2021",
        target_rel_path="data/inbox/fulltext/Review of designs an...es of hybrid and.pdf",
        disposition="reject_zero_text_scan",
        notes="25页0字符纯图像无文本层扫描件，拦截隔离；未补入MAN-LIT-09文字版前回退使用summaries/摘要",
        extra={
            "health_issue": "zero_text_layer_scan_25_pages",
            "replaced_by_manifest_id": "MAN-LIT-09",
            "fallback_summary": "summaries/PAPER_EN_2021_Guillaume_Ducard_et_Review_of_designs_and_flight_contr.url.txt",
        },
    )

    # --------------------------------------------------------------------------
    # 1C. Manifest B: All 38 Manual Supplement Canonical Files
    #     (MAN-STD-01~11, MAN-POL-01~05, MAN-LIT-01~12, MAN-PAT-01~10)
    # --------------------------------------------------------------------------

    # B1: 11 National / Industry / EASA Standards (MAN-STD-01 ~ MAN-STD-11)
    man_std_specs = [
        ("MAN-STD-01", "STD_GB_42590-2023_民用无人驾驶航空器系统安全要求.pdf", "STD-GB-42590-2023", "GB 42590-2023", "民用无人驾驶航空器系统安全要求", "airworthiness_compliance", "T2_airworthiness_sc_mandatory_gb", "国家市场监督管理总局 / 国家标准化管理委员会", "2023-05-23", "2024-06-01", "STD-GB-C0018", "local://curated/inbox/standards/STD_GB_42590-2023_民用无人驾驶航空器系统安全要求.pdf"),
        ("MAN-STD-02", "STD_GB_46750-2025_民用无人驾驶航空器系统运行识别规范.pdf", "STD-GB-46750-2025", "GB 46750-2025", "民用无人驾驶航空器系统运行识别规范", "airworthiness_compliance", "T2_airworthiness_sc_mandatory_gb", "国家市场监督管理总局 / 国家标准化管理委员会", "2025-10-31", "2026-05-01", "STD-GB-C0027", "local://curated/inbox/standards/STD_GB_46750-2025_民用无人驾驶航空器系统运行识别规范.pdf"),
        ("MAN-STD-03", "STD_GB_46761-2025_民用无人驾驶航空器实名登记和激活要求.pdf", "STD-GB-46761-2025", "GB 46761-2025", "民用无人驾驶航空器实名登记和激活要求", "airworthiness_compliance", "T2_airworthiness_sc_mandatory_gb", "国家市场监督管理总局 / 国家标准化管理委员会", "2025-10-31", "2026-05-01", "STD-GB-C0029", "local://curated/inbox/standards/STD_GB_46761-2025_民用无人驾驶航空器实名登记和激活要求.pdf"),
        ("MAN-STD-04", "STD_GBT_38930-2020_民用轻小型无人机系统抗风性要求及试验方法.pdf", "STD-GBT-38930-2020", "GB/T 38930-2020", "民用轻小型无人机系统抗风性要求及试验方法", "aerodynamics", "T3_recommended_std_handbook", "国家市场监督管理总局 / 国家标准化管理委员会", "2020-06-02", "2021-01-01", "", "local://curated/inbox/standards/STD_GBT_38930-2020_民用轻小型无人机系统抗风性要求及试验方法.pdf"),
        ("MAN-STD-05", "STD_GBT_38997-2020_轻小型多旋翼无人机飞行控制与导航系统通用要求.pdf", "STD-GBT-38997-2020", "GB/T 38997-2020", "轻小型多旋翼无人机飞行控制与导航系统通用要求", "flight_control_nav", "T3_recommended_std_handbook", "国家市场监督管理总局 / 国家标准化管理委员会", "2020-07-21", "2021-02-01", "STD-GB-C0008", "local://curated/inbox/standards/STD_GBT_38997-2020_轻小型多旋翼无人机飞行控制与导航系统通用要求.pdf"),
        ("MAN-STD-06", "STD_GBT_38058-2019_民用多旋翼无人机系统试验方法.pdf", "STD-GBT-38058-2019", "GB/T 38058-2019", "民用多旋翼无人机系统试验方法", "overall_design", "T3_recommended_std_handbook", "国家市场监督管理总局 / 国家标准化管理委员会", "2019-10-18", "2020-05-01", "STD-GB-C0013", "local://curated/inbox/standards/STD_GBT_38058-2019_民用多旋翼无人机系统试验方法.pdf"),
        ("MAN-STD-07", "STD_GBT_46460-2025_无人驾驶航空器用锂离子电池和电池组规范.pdf", "STD-GBT-46460-2025", "GB/T 46460-2025", "无人驾驶航空器用锂离子电池和电池组规范", "propulsion_energy", "T3_recommended_std_handbook", "国家市场监督管理总局 / 国家标准化管理委员会", "2025-10-05", "2026-05-01", "STD-GB-C0030", "local://curated/inbox/standards/STD_GBT_46460-2025_无人驾驶航空器用锂离子电池和电池组规范.pdf"),
        ("MAN-STD-08", "STD_GBT_44717-2024_民用无人机可靠性飞行试验要求与方法.pdf", "STD-GBT-44717-2024", "GB/T 44717-2024", "民用无人机可靠性飞行试验要求与方法", "airworthiness_compliance", "T3_recommended_std_handbook", "国家市场监督管理总局 / 国家标准化管理委员会", "2024-09-29", "2025-01-01", "STD-GB-C0026", "local://curated/inbox/standards/STD_GBT_44717-2024_民用无人机可靠性飞行试验要求与方法.pdf"),
        ("MAN-STD-09", "STD_HB_8566-2019_多旋翼无人机系统通用要求.pdf", "STD-HB-8566-2019", "HB 8566-2019", "多旋翼无人机系统通用要求", "overall_design", "T3_recommended_std_handbook", "国家国防科技工业局 / 航空工业标准", "2019-12-31", "2020-07-01", "", "local://curated/inbox/standards/STD_HB_8566-2019_多旋翼无人机系统通用要求.pdf"),
        ("MAN-STD-10", "STD_MHT_6126-2022_城市场景物流电动多旋翼无人驾驶航空器系统技术要求.pdf", "STD-MHT-6126-2022", "MH/T 6126-2022", "城市场景物流电动多旋翼无人驾驶航空器（轻小型）系统技术要求", "overall_design", "T3_recommended_std_handbook", "中国民用航空局", "2022-05-10", "2022-08-01", "", "local://curated/inbox/standards/STD_MHT_6126-2022_城市场景物流电动多旋翼无人驾驶航空器系统技术要求.pdf"),
        ("MAN-STD-11", "STD_EASA_SC-VTOL-01_Small_Category_VTOL.pdf", "STD-EASA-SC-VTOL-01", "EASA SC-VTOL-01", "Special Condition for Small-Category VTOL Aircraft (SC-VTOL-01)", "airworthiness_compliance", "T3_recommended_std_handbook", "European Union Aviation Safety Agency (EASA)", "2019-07-02", "", "", "https://www.easa.europa.eu/en/document-library/product-certification-consultations/special-condition-vtol"),
    ]
    for man_id, fname, src_id, ext_id, title, disc, tier, pub, pub_date, impl_date, rep_cat_id, url in man_std_specs:
        exact_files[fname] = _file_entry(
            manifest_id=man_id,
            source_id=src_id,
            external_id=ext_id,
            title=title,
            discipline=disc,
            doc_type="technical_standard",
            authority_tier=tier,
            source_url=url,
            publisher=pub,
            published_at=pub_date,
            implemented_at=impl_date,
            record_kind="standard_fulltext",
            replaces_title=title,
            replaces_catalog_id=rep_cat_id,
            target_rel_path=f"data/inbox/standards/{fname}",
        )

    # B2: 5 Airworthiness Policies & Departmental Regulations (MAN-POL-01 ~ MAN-POL-05)
    man_pol_specs = [
        ("MAN-POL-01", "POL_AC-92-AA-2024-01_民用无人驾驶航空器系统适航安全评定指南.pdf", "POL-AC-92-AA-2024-01", "AC-92-AA-2024-01", "民用无人驾驶航空器系统适航安全评定指南", "airworthiness_compliance", "special_condition", "T2_airworthiness_sc_mandatory_gb", "中国民用航空局航空器适航审定司", "2024-02-05", "local://curated/inbox/policies/POL_AC-92-AA-2024-01_民用无人驾驶航空器系统适航安全评定指南.pdf"),
        ("MAN-POL-02", "POL_AC-21-AA-2026-44_限用类无人驾驶航空器系统适航标准.pdf", "POL-AC-21-AA-2026-44", "AC-21-AA-2026-44", "限用类无人驾驶航空器系统适航标准", "airworthiness_compliance", "special_condition", "T2_airworthiness_sc_mandatory_gb", "中国民用航空局航空器适航审定司", "2026-01", "local://curated/inbox/policies/POL_AC-21-AA-2026-44_限用类无人驾驶航空器系统适航标准.pdf"),
        ("MAN-POL-03", "REG_CCAR-21-R5_民用航空产品和零部件合格审定规定.pdf", "REG-CCAR-21-R5", "CCAR-21-R5", "民用航空产品和零部件合格审定规定（第五次修订）", "airworthiness_compliance", "law_regulation", "T1_mandatory_law_reg", "中华人民共和国交通运输部", "2024-05", "local://curated/inbox/policies/REG_CCAR-21-R5_民用航空产品和零部件合格审定规定.pdf"),
        ("MAN-POL-04", "POL_MIIT-2024-52_通用航空装备创新应用实施方案2024-2030.pdf", "POL-MIIT-2024-52", "工信部联重装〔2024〕52号", "通用航空装备创新应用实施方案（2024—2030年）", "overall_design", "policy_industry_case", "T3_recommended_std_handbook", "工业和信息化部、科学技术部、财政部、中国民用航空局", "2024-03-27", "local://curated/inbox/policies/POL_MIIT-2024-52_通用航空装备创新应用实施方案2024-2030.pdf"),
        ("MAN-POL-05", "POL_SC-21-001_CH-4B固定翼无人机系统专用条件.pdf", "SC-CAAC-21-001", "SC-21-001", "CH-4B固定翼无人机系统大兴安岭运行场景适航要求专用条件", "airworthiness_compliance", "special_condition", "T2_airworthiness_sc_mandatory_gb", "中国民用航空局航空器适航审定司", "2021-10-20", "local://curated/inbox/policies/POL_SC-21-001_CH-4B固定翼无人机系统专用条件.pdf"),
    ]
    for man_id, fname, src_id, ext_id, title, disc, dtype, tier, pub, pub_date, url in man_pol_specs:
        exact_files[fname] = _file_entry(
            manifest_id=man_id,
            source_id=src_id,
            external_id=ext_id,
            title=title,
            discipline=disc,
            doc_type=dtype,
            authority_tier=tier,
            source_url=url,
            publisher=pub,
            published_at=pub_date,
            replaces_title=title,
            target_rel_path=f"data/inbox/policies/{fname}",
        )

    # B3: 9 Core Journal Papers + 3 Aerospace Design Handbooks (MAN-LIT-01 ~ MAN-LIT-12)
    man_lit_papers = [
        (
            "MAN-LIT-01",
            "PAPER_ZH_2024_航空学报_电动垂直起降飞行器的技术现状与发展.pdf",
            "data/inbox/papers/PAPER_ZH_2024_航空学报_电动垂直起降飞行器的技术现状与发展.pdf",
            "PAPER-10-7527-S1000-6893-2023-29937",
            "10.7527/S1000-6893.2023.29937",
            "电动垂直起降飞行器的技术现状与发展",
            "电动垂直起降飞行器的技术现状与发展",
            "10.7527/S1000-6893.2023.29937",
            "overall_design",
            "航空学报",
            "2024",
            "https://hkxb.buaa.edu.cn/CN/abstract/article/1000-6893/20134",
            "ingest",
            None,
        ),
        (
            "MAN-LIT-02",
            "PAPER_ZH_2025_航空工程进展_无人机动力布局与桨机气动耦合效应研究综述.pdf",
            "data/inbox/papers/PAPER_ZH_2025_航空工程进展_无人机动力布局与桨机气动耦合效应研究综述.pdf",
            "PAPER-10-16615-J-CNKI-1674-8190-2025-06-01",
            "10.16615/j.cnki.1674-8190.2025.06.01",
            "无人机动力布局与桨机气动耦合效应研究综述",
            "无人机动力布局与桨机气动耦合效应研究综述",
            "10.16615/j.cnki.1674-8190.2025.06.01",
            "aerodynamics",
            "航空工程进展",
            "2025",
            "http://hkgcjz.ijournals.cn/hkgcjz/article/issue/2025_16_6",
            "ingest",
            None,
        ),
        (
            "MAN-LIT-03",
            "PAPER_ZH_2024_航空学报_临近空间太阳能无人机增升减阻技术综述.pdf",
            "data/inbox/papers/PAPER_ZH_2024_航空学报_临近空间太阳能无人机增升减阻技术综述.pdf",
            "PAPER-10-7527-S1000-6893-2023-29644",
            "10.7527/S1000-6893.2023.29644",
            "临近空间太阳能无人机增升减阻技术综述",
            "临近空间太阳能无人机增升减阻技术综述",
            "10.7527/S1000-6893.2023.29644",
            "aerodynamics",
            "航空学报",
            "2024",
            "https://hkxb.buaa.edu.cn/CN/10.7527/S1000-6893.2023.29644",
            "ingest",
            None,
        ),
        (
            "MAN-LIT-04",
            "PAPER_ZH_2025_航空工程进展_无人机轻量化材料结构制造融合进展与挑战.pdf",
            "data/inbox/papers/PAPER_ZH_2025_航空工程进展_无人机轻量化材料结构制造融合进展与挑战.pdf",
            "PAPER-ZH-2025-UAV-LIGHTWEIGHT",
            "HKGC20251219001",
            "无人机轻量化：材料—结构—制造融合进展与挑战",
            "无人机轻量化：材料—结构—制造融合进展与挑战",
            "",
            "structure_materials",
            "航空工程进展",
            "2025",
            "http://hkgcjz.cnjournals.com/hkgcjz/article/html/2025182",
            "ingest",
            {"notes": "精确绑定含冒号与破折号的原题名以自动替换retrieval_manifest纯摘要记录"},
        ),
        (
            "MAN-LIT-05",
            "PAPER_ZH_2025_力学学报_纤维增强复合材料疲劳性能评估与损伤机制研究进展.pdf",
            "data/inbox/papers/PAPER_ZH_2025_力学学报_纤维增强复合材料疲劳性能评估与损伤机制研究进展.pdf",
            "PAPER-10-6052-0459-1879-25-400",
            "10.6052/0459-1879-25-400",
            "纤维增强复合材料疲劳性能评估与损伤机制研究进展",
            "纤维增强复合材料疲劳性能评估与损伤机制研究进展",
            "10.6052/0459-1879-25-400",
            "structure_materials",
            "力学学报",
            "2025",
            "https://pubs.cstam.org.cn/data/article/lxxb/preview/pdf/LXXB-2025-400.pdf",
            "ingest",
            None,
        ),
        (
            "MAN-LIT-06",
            "PAPER_ZH_2025_航空学报_电动垂直起降飞行器电驱系统研究进展综述.pdf",
            "data/inbox/papers/PAPER_ZH_2025_航空学报_电动垂直起降飞行器电驱系统研究进展综述.pdf",
            "PAPER-10-7527-S1000-6893-2025-32000",
            "10.7527/S1000-6893.2025.32000",
            "电动垂直起降飞行器电驱系统研究进展综述",
            "电动垂直起降飞行器电驱系统研究进展综述",
            "10.7527/S1000-6893.2025.32000",
            "propulsion_energy",
            "航空学报",
            "2025",
            "https://hkxb.buaa.edu.cn/CN/abstract/article/1000-6893/20868",
            "ingest",
            None,
        ),
        (
            "MAN-LIT-07",
            "PAPER_ZH_2021_航空学报_分布式电推进飞机设计技术综述.pdf",
            "data/inbox/papers/PAPER_ZH_2021_航空学报_分布式电推进飞机设计技术综述.pdf",
            "PAPER-10-7527-S1000-6893-2020-24037",
            "10.7527/S1000-6893.2020.24037",
            "分布式电推进飞机设计技术综述",
            "分布式电推进飞机设计技术综述",
            "10.7527/S1000-6893.2020.24037",
            "propulsion_energy",
            "航空学报",
            "2021",
            "https://hkxb.buaa.edu.cn/CN/10.7527/S1000-6893.2020.24037",
            "ingest",
            None,
        ),
        (
            "MAN-LIT-08",
            "PAPER_EN_2023_Chang_A_review_of_UAV_autonomous_navigation_in_GPS_denied_environments.pdf",
            "data/inbox/fulltext/PAPER_EN_2023_Chang_A_review_of_UAV_autonomous_navigation_in_GPS_denied_environments.pdf",
            "PAPER-10-1016-J-ROBOT-2023-104533",
            "10.1016/j.robot.2023.104533",
            "A review of UAV autonomous navigation in GPS-denied environments",
            "A review of UAV autonomous navigation in GPS-denied environments",
            "10.1016/j.robot.2023.104533",
            "flight_control_nav",
            "Robotics and Autonomous Systems",
            "2023",
            "https://openalex.org/W4387166575",
            "ingest_if_valid_else_reject_corrupt",
            {
                "stock_health_issue": "zero_page_corrupt_pdf_in_stock_fulltext",
                "notes": "存量同名文件为0页损坏PDF，SourceHealthInspector检测0页时拦截回退摘要；人类用MAN-LIT-08完好PDF覆盖后自动全量入库",
            },
        ),
        (
            "MAN-LIT-09",
            "PAPER_EN_2021_Ducard_Review_of_designs_and_flight_control_techniques_of_hybrid_and_convertible_VTOL_UAVs.pdf",
            "data/inbox/papers/PAPER_EN_2021_Ducard_Review_of_designs_and_flight_control_techniques_of_hybrid_and_convertible_VTOL_UAVs.pdf",
            "PAPER-10-1016-J-AST-2021-107035",
            "10.1016/j.ast.2021.107035",
            "Review of designs and flight control techniques of hybrid and convertible VTOL UAVs",
            "Review of designs and flight control techniques of hybrid and convertible VTOL UAVs",
            "10.1016/j.ast.2021.107035",
            "flight_control_nav",
            "Aerospace Science and Technology",
            "2021",
            "https://openalex.org/W3195230107",
            "ingest",
            {"notes": "显式绑定DOI 10.1016/j.ast.2021.107035替换25页0字符扫描件及纯摘要记录"},
        ),
    ]
    for man_id, fname, rel_path, src_id, ext_id, title, rep_title, rep_doi, disc, pub, pub_date, url, disp, extra_d in man_lit_papers:
        exact_files[fname] = _file_entry(
            manifest_id=man_id,
            source_id=src_id,
            external_id=ext_id,
            title=title,
            discipline=disc,
            doc_type="academic_paper",
            authority_tier="T4_peer_reviewed_paper_granted_patent",
            source_url=url,
            publisher=pub,
            published_at=pub_date,
            record_kind="review_fulltext",
            replaces_title=rep_title,
            replaces_doi=rep_doi,
            target_rel_path=rel_path,
            disposition=disp,
            extra=extra_d,
        )

    man_lit_handbooks = [
        ("MAN-LIT-10", "HDBK_飞机设计手册第5册_总体设计核心章节.pdf", "HDBK-ADM-VOL5", "飞机设计手册-第5册", "飞机设计手册 第5册：民用飞机总体设计（核心章节）", "overall_design", "《飞机设计手册》总编委会 / 航空工业出版社", "2005", "local://curated/inbox/handbooks/HDBK_飞机设计手册第5册_总体设计核心章节.pdf"),
        ("MAN-LIT-11", "HDBK_飞机设计手册第10册_复合材料结构设计核心章节.pdf", "HDBK-ADM-VOL10", "飞机设计手册-第10册", "飞机设计手册 第10册：复合材料结构设计（核心章节）", "structure_materials", "《飞机设计手册》总编委会 / 航空工业出版社", "2001", "local://curated/inbox/handbooks/HDBK_飞机设计手册第10册_复合材料结构设计核心章节.pdf"),
        ("MAN-LIT-12", "HDBK_中国航空材料手册第6卷_碳纤维复合材料许用值表.pdf", "HDBK-CAM-VOL6", "中国航空材料手册-第6卷", "中国航空材料手册（第2版）第6卷：复合材料（核心章节）", "structure_materials", "中国航空材料手册编辑委员会 / 中国标准出版社", "2002", "local://curated/inbox/handbooks/HDBK_中国航空材料手册第6卷_碳纤维复合材料许用值表.pdf"),
    ]
    for man_id, fname, src_id, ext_id, title, disc, pub, pub_date, url in man_lit_handbooks:
        exact_files[fname] = _file_entry(
            manifest_id=man_id,
            source_id=src_id,
            external_id=ext_id,
            title=title,
            discipline=disc,
            doc_type="engineering_manual",
            authority_tier="T3_recommended_std_handbook",
            source_url=url,
            publisher=pub,
            published_at=pub_date,
            record_kind="handbook_chapter",
            target_rel_path=f"data/inbox/handbooks/{fname}",
        )

    # B4: 10 Granted Chinese Invention Patents CN...B (MAN-PAT-01 ~ MAN-PAT-10)
    man_pat_specs = [
        ("MAN-PAT-01", "PAT_CN106394856B_一种复合翼无人机.pdf", "CN106394856B", "一种复合翼无人机", "overall_design", "北京星网船电科技有限公司", "2019-07-02", "https://patents.google.com/patent/CN106394856B/zh", ""),
        ("MAN-PAT-02", "PAT_CN112520024B_一种倾转翼无人机.pdf", "CN112520024B", "一种倾转翼无人机", "overall_design", "杭州巨泳科技有限公司", "2025-02-11", "local://curated/inbox/patents_granted/PAT_CN112520024B_一种倾转翼无人机.pdf", ""),
        ("MAN-PAT-03", "PAT_CN111470032B_一种气动复合控制的无尾飞翼布局无人机及其控制方法.pdf", "CN111470032B", "一种气动复合控制的无尾飞翼布局无人机及其控制方法", "aerodynamics", "中国航天空气动力技术研究院", "2022-04-22", "https://patentimages.storage.googleapis.com/d4/3a/7e/df4d7135fda6e3/CN111470032B.pdf", ""),
        ("MAN-PAT-04", "PAT_CN105620727B_一种低噪声无人机旋翼螺旋桨.pdf", "CN105620727B", "一种低噪声无人机旋翼/螺旋桨", "aerodynamics", "中国科学院合肥物质科学研究院", "2018-03-20", "local://curated/inbox/patents_granted/PAT_CN105620727B_一种低噪声无人机旋翼螺旋桨.pdf", ""),
        ("MAN-PAT-05", "PAT_CN108190000B_碳纤维复合材料无人机多墙式机翼.pdf", "CN108190000B", "碳纤维复合材料无人机多墙式机翼", "structure_materials", "江苏恒神股份有限公司", "2024-04-05", "https://pubchem.ncbi.nlm.nih.gov/patent/CN-108190000-B", ""),
        ("MAN-PAT-06", "PAT_CN115583363B_无人机电机和螺旋桨的组合测试方法装置及介质.pdf", "CN115583363B", "无人机电机和螺旋桨的组合测试方法、装置及介质", "propulsion_energy", "南昌三瑞智能科技有限公司", "2024-04-12", "https://www.patentguru.com/cn/CN115583363B", ""),
        ("MAN-PAT-07", "PAT_CN112421071B_一种用于无人机燃料电池的散热系统.pdf", "CN112421071B", "一种用于无人机燃料电池的散热系统", "propulsion_energy", "中国科学院广州能源研究所", "2022-05-24", "local://curated/inbox/patents_granted/PAT_CN112421071B_一种用于无人机燃料电池的散热系统.pdf", "核准专利权人为中国科学院广州能源研究所"),
        ("MAN-PAT-08", "PAT_CN120066112B_一种考虑状态约束的倾转旋翼无人机过渡段固定时间控制方法.pdf", "CN120066112B", "一种考虑状态约束的倾转旋翼无人机过渡段固定时间控制方法", "flight_control_nav", "河海大学", "2025-07-25", "local://curated/inbox/patents_granted/PAT_CN120066112B_一种考虑状态约束的倾转旋翼无人机过渡段固定时间控制方法.pdf", ""),
        ("MAN-PAT-09", "PAT_CN115610680B_一种无人机故障检测及冗余控制方法及系统.pdf", "CN115610680B", "一种无人机故障检测及冗余控制方法及系统", "flight_control_nav", "航天时代飞鹏有限公司", "2024-10-11", "https://patentimages.storage.googleapis.com/64/89/33/5c8abe17c44f0a/CN115610680B.pdf", "申请公布日2023-01-17，核准授权公告日2024-10-11"),
        ("MAN-PAT-10", "PAT_CN110589018B_一种无人机系统安全能力等级检验及围栏管理系统及方法.pdf", "CN110589018B", "一种无人机系统安全能力等级检验及围栏管理系统及方法", "airworthiness_compliance", "中国民航科学技术研究院", "2021-02-26", "local://curated/inbox/patents_granted/PAT_CN110589018B_一种无人机系统安全能力等级检验及围栏管理系统及方法.pdf", "申请公布日2019-12-20，核准授权公告日2021-02-26"),
    ]
    for man_id, fname, pat_no, title, disc, assignee, grant_dt, url, note in man_pat_specs:
        exact_files[fname] = _file_entry(
            manifest_id=man_id,
            source_id=f"PAT-{pat_no}",
            external_id=pat_no,
            title=title,
            discipline=disc,
            doc_type="patent_document",
            authority_tier="T4_peer_reviewed_paper_granted_patent",
            legal_status="granted_invention_B",
            source_url=url,
            publisher=assignee,
            published_at=grant_dt,
            assignee=assignee,
            grant_date=grant_dt,
            record_kind="patent_granted_fulltext",
            replaces_title=title,
            target_rel_path=f"data/inbox/patents_granted/{fname}",
            notes=note,
        )

    # --------------------------------------------------------------------------
    # 2. Prefix Inference Rules for Unknown Future Incremental Files
    # --------------------------------------------------------------------------
    prefix_rules: list[dict[str, Any]] = [
        {
            "prefix": "STD_GBT_",
            "pattern": "STD_GBT_*",
            "regex": r"^STD_GBT_([A-Za-z0-9.-]+)_",
            "doc_type": "technical_standard",
            "authority_tier": "T3_recommended_std_handbook",
            "legal_status": "not_applicable",
            "source_id_prefix": "STD",
            "default_discipline": "airworthiness_compliance",
            "eliminates_catalog_meta": True,
        },
        {
            "prefix": "STD_GB_",
            "pattern": "STD_GB_*",
            "regex": r"^STD_GB_([A-Za-z0-9.-]+)_",
            "doc_type": "technical_standard",
            "authority_tier": "T2_airworthiness_sc_mandatory_gb",
            "legal_status": "not_applicable",
            "source_id_prefix": "STD",
            "default_discipline": "airworthiness_compliance",
            "eliminates_catalog_meta": True,
        },
        {
            "prefix": "STD_HB_",
            "pattern": "STD_HB_*",
            "regex": r"^STD_HB_([A-Za-z0-9.-]+)_",
            "doc_type": "technical_standard",
            "authority_tier": "T3_recommended_std_handbook",
            "legal_status": "not_applicable",
            "source_id_prefix": "STD",
            "default_discipline": "overall_design",
            "eliminates_catalog_meta": True,
        },
        {
            "prefix": "STD_MHT_",
            "pattern": "STD_MHT_*",
            "regex": r"^STD_MHT_([A-Za-z0-9.-]+)_",
            "doc_type": "technical_standard",
            "authority_tier": "T3_recommended_std_handbook",
            "legal_status": "not_applicable",
            "source_id_prefix": "STD",
            "default_discipline": "airworthiness_compliance",
            "eliminates_catalog_meta": True,
        },
        {
            "prefix": "STD_EASA_",
            "pattern": "STD_EASA_*",
            "regex": r"^STD_EASA_([A-Za-z0-9.-]+)_",
            "doc_type": "technical_standard",
            "authority_tier": "T3_recommended_std_handbook",
            "legal_status": "not_applicable",
            "source_id_prefix": "STD",
            "default_discipline": "airworthiness_compliance",
            "eliminates_catalog_meta": False,
        },
        {
            "prefix": "REG_CCAR-",
            "pattern": "REG_CCAR-*",
            "regex": r"^REG_(CCAR-[A-Za-z0-9.-]+)_",
            "doc_type": "law_regulation",
            "authority_tier": "T1_mandatory_law_reg",
            "legal_status": "not_applicable",
            "source_id_prefix": "REG",
            "default_discipline": "airworthiness_compliance",
        },
        {
            "prefix": "POL_AC-",
            "pattern": "POL_AC-*",
            "regex": r"^POL_(AC-[A-Za-z0-9.-]+)_",
            "doc_type": "special_condition",
            "authority_tier": "T2_airworthiness_sc_mandatory_gb",
            "legal_status": "not_applicable",
            "source_id_prefix": "POL",
            "default_discipline": "airworthiness_compliance",
        },
        {
            "prefix": "POL_SC-",
            "pattern": "POL_SC-*",
            "regex": r"^POL_(SC-[A-Za-z0-9.-]+)_",
            "doc_type": "special_condition",
            "authority_tier": "T2_airworthiness_sc_mandatory_gb",
            "legal_status": "not_applicable",
            "source_id_prefix": "SC",
            "default_discipline": "airworthiness_compliance",
        },
        {
            "prefix": "SC-21-",
            "pattern": "SC-21-*",
            "regex": r"^(SC-21-\d{3})_",
            "doc_type": "special_condition",
            "authority_tier": "T2_airworthiness_sc_mandatory_gb",
            "legal_status": "not_applicable",
            "source_id_prefix": "SC",
            "default_discipline": "airworthiness_compliance",
        },
        {
            "prefix": "POL_MIIT-",
            "pattern": "POL_MIIT-*",
            "regex": r"^POL_(MIIT-[A-Za-z0-9.-]+)_",
            "doc_type": "policy_industry_case",
            "authority_tier": "T3_recommended_std_handbook",
            "legal_status": "not_applicable",
            "source_id_prefix": "POL",
            "default_discipline": "overall_design",
        },
        {
            "prefix": "ARXIV_",
            "pattern": "ARXIV_*",
            "regex": r"^ARXIV_(\d{4}\.\d{4,5})_",
            "doc_type": "academic_paper",
            "authority_tier": "T4_peer_reviewed_paper_granted_patent",
            "legal_status": "not_applicable",
            "source_id_prefix": "ARXIV",
            "default_discipline": "overall_design",
        },
        {
            "prefix": "PAPER_",
            "pattern": "PAPER_*",
            "regex": r"^PAPER_(?:ZH|EN)_\d{4}_",
            "doc_type": "academic_paper",
            "authority_tier": "T4_peer_reviewed_paper_granted_patent",
            "legal_status": "not_applicable",
            "source_id_prefix": "PAPER",
            "default_discipline": "overall_design",
        },
        {
            "prefix": "HDBK_",
            "pattern": "HDBK_*",
            "regex": r"^HDBK_(.+)",
            "doc_type": "engineering_manual",
            "authority_tier": "T3_recommended_std_handbook",
            "legal_status": "not_applicable",
            "source_id_prefix": "HDBK",
            "default_discipline": "overall_design",
        },
        {
            "prefix": "PAT_CN*B_",
            "pattern": "PAT_CN*B_*",
            "regex": r"^PAT_(CN\d{8,12}B)_",
            "doc_type": "patent_document",
            "authority_tier": "T4_peer_reviewed_paper_granted_patent",
            "legal_status": "granted_invention_B",
            "source_id_prefix": "PAT",
            "default_discipline": "overall_design",
        },
        {
            "prefix": "PAT_CN*A_",
            "pattern": "PAT_CN*A_*",
            "regex": r"^PAT_(CN\d{8,12}A)_",
            "doc_type": "patent_document",
            "authority_tier": "T5_ungranted_patent_competition_community",
            "legal_status": "pending_application_A",
            "source_id_prefix": "PAT",
            "default_discipline": "overall_design",
        },
        {
            "prefix": "PAT_CN*U_",
            "pattern": "PAT_CN*U_*",
            "regex": r"^PAT_(CN\d{8,12}[UY])_",
            "doc_type": "patent_document",
            "authority_tier": "T5_ungranted_patent_competition_community",
            "legal_status": "utility_model_U",
            "source_id_prefix": "PAT",
            "default_discipline": "overall_design",
        },
    ]

    # --------------------------------------------------------------------------
    # 3. Legacy National Standard Catalog Dirty-Metadata Fixes (RT-R2-P2-01)
    # --------------------------------------------------------------------------
    fix_c0012 = {
        "catalog_entry_id": "STD-GB-C0012",
        "raw_standard_code": "GB/T47827",
        "fixed_external_id": "GB/T 47827.1-2026",
        "fixed_version": "GB/T 47827.1-2026",
        "fixed_title": "GB/T 47827.1-2026 航空器全生命周期xBOM定义与管理 第1部分：总则",
        "published_at": "2026-07-02",
        "implemented_at": "2026-09-01",
        "normalized_key": "GBT4782712026",
        "fix_reason": "原始目录提取时标准号在分号/小数点处截断为GB/T47827，依据原始全称补齐部分号与年份后缀为 GB/T 47827.1-2026",
    }
    fix_c0003 = {
        "catalog_entry_id": "STD-GB-C0003",
        "raw_standard_code": "GB/T39567-2020",
        "fixed_external_id": "GB/T 39567-2020",
        "fixed_version": "GB/T 39567-2020",
        "fixed_title": "GB/T 39567-2020 多旋翼无人机用无刷伺服电动机系统通用规范",
        "published_at": "2020-12-14",
        "implemented_at": "2021-07-01",
        "foreign_edition_approved_at": "2023-11-02",
        "foreign_edition_note": "国家标准外文翻译版（EN）于 2023-11-02 批准发布；原中文标准发布日为 2020-12-14、实施日为 2021-07-01",
        "normalized_key": "GBT395672020",
        "fix_reason": "旧目录解析误把外文版（; EN;）批准日 2023-11-02 当作原中文标准发布日，导致 published_at > implemented_at (2021-07-01) 日期倒挂",
    }
    gb_catalog_fixes: dict[str, dict[str, Any]] = {
        "STD-GB-C0012": fix_c0012,
        "GB/T47827": fix_c0012,
        "STD-GB-C0003": fix_c0003,
        "GB/T39567-2020": fix_c0003,
        "GB/T 39567-2020": fix_c0003,
    }

    return {
        "schema_version": "2.0",
        "generated_at": "2026-11",
        "description": (
            "低空飞行器设计专家智能体多源异构语料扩展注册表："
            "覆盖清单A全部27项公开源、inbox/fulltext全部18个存量文件（11完好OA综述+4重复隔离+3残片/扫描/损坏处置）、"
            "清单B全部38项人工补料规范文件名、增量前缀推断规则及存量国标目录元数据修正表。"
        ),
        "normalization_conventions": {
            "standard_code_key_regex": r"re.sub(r'[\s/_—:：.-]+', '', code).upper()",
            "paper_title_key_regex": r"re.sub(r'[\W_]+', '', title).lower()",
            "filename_whitespace_collapse": r"re.sub(r'\s+', ' ', filename).strip()",
        },
        "exact_files": exact_files,
        "prefix_rules": prefix_rules,
        "gb_catalog_fixes": gb_catalog_fixes,
    }


# ==============================================================================
# Strict Deterministic Validation Gates
# ==============================================================================

_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\r\t]")
_PUA_GARBAGE_RE = re.compile(r"[\u0700-\u0dff\ue000-\uf8ff\ufffd]")
_CHUNK_SOURCE_PREFIX_RE = re.compile(
    r"^(?:CARD-(?:OVR|AER|STR|PRP|FCN|AIR)|(?:REG|STD|POL|CASE|COMP|TECH|PAT|PAPER|SC|NASA|ARXIV|HDBK)-[A-Za-z0-9_.-]+|DUP-SKIP|CORRUPT-(?:FRAGMENT|SCAN)-SKIP)$"
)

EXPECTED_CARD_KEYS = {
    "id",
    "source_id",
    "external_id",
    "title",
    "discipline",
    "category",
    "doc_type",
    "authority_tier",
    "legal_status",
    "topic",
    "publisher",
    "published_at",
    "version",
    "section",
    "page",
    "source_url",
    "record_kind",
    "license_note",
    "language",
    "text",
}


def validate_formula_cards(cards: list[dict[str, str]]) -> dict[str, Any]:
    assert len(cards) == 126, f"Expected 126 cards, got {len(cards)}"
    disc_counts = Counter(c["discipline"] for c in cards)
    for disc in VALID_DISCIPLINES:
        assert disc_counts[disc] == 21, f"Discipline {disc} has {disc_counts[disc]} cards != 21"

    seen_ids: set[str] = set()
    seen_titles: set[str] = set()
    seen_topics: set[str] = set()
    lengths: list[int] = []
    latex_block_count = 0

    out_of_range = [
        (c["id"], len(c["text"]))
        for c in cards
        if not (350 <= len(c["text"]) <= 800)
    ]
    assert not out_of_range, (
        f"{len(out_of_range)} cards outside [350, 800] chars: {out_of_range}"
    )

    for idx, card in enumerate(cards, 1):
        assert set(card.keys()) == EXPECTED_CARD_KEYS, f"Card #{idx} keys mismatch: {set(card.keys()) ^ EXPECTED_CARD_KEYS}"
        cid = card["id"]
        assert cid not in seen_ids, f"Duplicate card id: {cid}"
        seen_ids.add(cid)
        assert card["external_id"] == cid, f"{cid}: external_id mismatch"
        assert card["source_url"] == f"local://curated/aero_engineering_formula_cards/{cid}", f"{cid}: invalid source_url"
        assert card["doc_type"] == "design_handbook_card", f"{cid}: wrong doc_type"
        assert card["authority_tier"] == "T3_recommended_std_handbook", f"{cid}: wrong authority_tier"
        assert card["legal_status"] == "not_applicable", f"{cid}: wrong legal_status"
        assert card["record_kind"] == "design_formula_card", f"{cid}: wrong record_kind"
        assert card["category"] == card["discipline"], f"{cid}: category != discipline"
        assert " >  > " not in card["section"] and " > " in card["section"], f"{cid}: malformed section {card['section']}"
        assert card["title"] not in seen_titles, f"Duplicate card title: {card['title']}"
        seen_titles.add(card["title"])
        assert card["topic"] not in seen_topics, f"Duplicate card topic: {card['topic']}"
        seen_topics.add(card["topic"])

        txt = card["text"]
        char_len = len(txt)
        assert 350 <= char_len <= 800, f"{cid} text length {char_len} outside required [350, 800] range!"
        lengths.append(char_len)

        for req_tag in ("【核心公式】", "【物理量与SI量纲定义】", "【适用假设与工程设计判据】", "【权威参考来源】"):
            assert req_tag in txt, f"{cid} missing required tag {req_tag}"

        dd_count = txt.count("$$")
        assert dd_count >= 2 and dd_count % 2 == 0, f"{cid} invalid $$ delimiter count={dd_count}"
        latex_block_count += 1

        # Check no Python escape control chars (\f, \t, \r, \b) leaked into JSON strings
        for field_name, field_val in card.items():
            assert not _CONTROL_CHAR_RE.search(field_val), f"{cid}.{field_name} contains raw control char (likely unescaped LaTeX)!"
            assert not _PUA_GARBAGE_RE.search(field_val), f"{cid}.{field_name} contains PUA garbage!"

        # Check brace balance inside $$...$$ blocks (ignoring \{ and \})
        for m in re.finditer(r"\$\$([\s\S]*?)\$\$", txt):
            math_body = re.sub(r"\\[{}]", "", m.group(1))
            depth = 0
            for ch in math_body:
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                assert depth >= 0, f"{cid} unbalanced closing brace in $$ math block"
            assert depth == 0, f"{cid} unbalanced braces (depth={depth}) in $$ math block"

        # Validate live KnowledgeEntry.from_dict() and true Chinese language computation
        entry = KnowledgeEntry.from_dict(card)
        assert entry.language == "zh", f"{cid} computed language is '{entry.language}' instead of 'zh'!"
        assert detect_actual_language(txt) == "zh", f"{cid} detect_actual_language != 'zh'"

    return {
        "total_cards": len(cards),
        "per_discipline": dict(disc_counts),
        "latex_double_dollar_coverage": f"{latex_block_count}/{len(cards)} (100.0%)",
        "min_text_chars": min(lengths),
        "max_text_chars": max(lengths),
        "avg_text_chars": round(sum(lengths) / len(lengths), 1),
    }


def validate_expansion_registry(registry: dict[str, Any]) -> dict[str, Any]:
    exact = registry["exact_files"]
    prefixes = registry["prefix_rules"]
    gb_fixes = registry["gb_catalog_fixes"]

    # Check all 27 Manifest A open target files are registered
    required_manifest_a_files = [
        "reg_761.html",
        "CCAR_92_2024.html",
        "SC-21-002_EH216-S_专用条件.pdf",
        "SC-21-003_TP500_专用条件.pdf",
        "SC-21-004_V2000CG_专用条件.pdf",
        "SC-21-006_AE200-100_专用条件征求意见稿.docx",
        "SC-21-006_AE200-100_专用条件编制说明.docx",
        "AP-21-AA-2022-71_适航审定管理程序.pdf",
        "AC-92-AA-2024-02_中型无人机适航标准试行.pdf",
        "STD_MHT_1069-2018_无人驾驶航空器系统作业飞行技术规范.pdf",
        "NASA_2018_Johnson_Silva_VTOL_Concept_Vehicles.pdf",
        "NASA_2021_UAM_Engineering_Development_20210026170.pdf",
        "lift_equation.html",
        "ARXIV_2304.14889_NASA_LiftPlusCruise_MDO.pdf",
        "ARXIV_2412.18078_Future_Pathways_eVTOL_Optimization.pdf",
        "ARXIV_2309.10631_HorizonUAM_Multirotor_Powertrain_Sizing.pdf",
        "ARXIV_2301.12316_QuadPlane_Wind_Tunnel_Aerodynamics.pdf",
        "ARXIV_2604.16501_eVTOL_Propeller_Optimization.pdf",
        "ARXIV_2501.01577_Drone_Rotor_Aeroacoustic_Noise.pdf",
        "ARXIV_2202.13936_Rotor_Noise_Shielding_Wings.pdf",
        "ARXIV_2501.03964_eVTOL_Wing_Gust_Response.pdf",
        "ARXIV_2509.19051_Laminated_Composite_Beam_Damage.pdf",
        "ARXIV_2505.23372_Bend_Twist_Coupled_Composites_Wing.pdf",
        "ARXIV_2307.16521_Load_Carrying_Battery_Pack_Thermo_Mech.pdf",
        "ARXIV_2408.16494_Electric_Aircraft_Battery_Thermal_Model.pdf",
        "ARXIV_2008.01527_Electric_Aircraft_Battery_Degradation.pdf",
        "ARXIV_2002.07837_Quadrotor_INDI_Fault_Tolerant_Control.pdf",
        "ARXIV_2108.08520_Tilt_Quadrotor_Fault_Tolerant.pdf",
        "ARXIV_2303.03804_GNSS_Denied_Visual_Inertial_Navigation_UAV.pdf",
    ]
    for fn in required_manifest_a_files:
        assert fn in exact, f"Missing Manifest A file in exact_files: {fn}"

    # Check both double-space and single-space variants of 11th OA review PDF
    for uav_fn in (
        "UAV Communication Networks Issues  A Review.pdf",
        "UAV Communication Networks Issues A Review.pdf",
    ):
        assert uav_fn in exact, f"Missing {uav_fn}"
        assert exact[uav_fn]["discipline"] == "flight_control_nav"
        assert exact[uav_fn]["doc_type"] == "academic_paper"
        assert exact[uav_fn]["authority_tier"] == "T4_peer_reviewed_paper_granted_patent"

    # Check all 38 Manifest B items (MAN-STD-01~11, MAN-POL-01~05, MAN-LIT-01~12, MAN-PAT-01~10)
    expected_man_b_ids = (
        {f"MAN-STD-{i:02d}" for i in range(1, 12)}
        | {f"MAN-POL-{i:02d}" for i in range(1, 6)}
        | {f"MAN-LIT-{i:02d}" for i in range(1, 13)}
        | {f"MAN-PAT-{i:02d}" for i in range(1, 11)}
    )
    assert len(expected_man_b_ids) == 38
    found_man_b = {
        v["manifest_id"]: (k, v)
        for k, v in exact.items()
        if not v.get("is_whitespace_alias") and str(v.get("manifest_id", "")).startswith("MAN-")
    }
    assert set(found_man_b.keys()) == expected_man_b_ids, (
        f"Manifest B IDs mismatch: missing={expected_man_b_ids - set(found_man_b.keys())}"
    )

    # Verify critical red-team RT-R2-P2-01 bibliographic audit fields
    assert found_man_b["MAN-PAT-07"][1]["external_id"] == "CN112421071B"
    assert found_man_b["MAN-PAT-07"][1]["publisher"] == "中国科学院广州能源研究所"
    assert found_man_b["MAN-PAT-07"][1]["assignee"] == "中国科学院广州能源研究所"
    assert found_man_b["MAN-PAT-09"][1]["external_id"] == "CN115610680B"
    assert found_man_b["MAN-PAT-09"][1]["published_at"] == "2024-10-11"
    assert found_man_b["MAN-PAT-09"][1]["grant_date"] == "2024-10-11"
    assert found_man_b["MAN-PAT-10"][1]["external_id"] == "CN110589018B"
    assert found_man_b["MAN-PAT-10"][1]["published_at"] == "2021-02-26"
    assert found_man_b["MAN-PAT-10"][1]["grant_date"] == "2021-02-26"
    assert found_man_b["MAN-LIT-04"][1]["replaces_title"] == "无人机轻量化：材料—结构—制造融合进展与挑战"
    assert found_man_b["MAN-LIT-09"][1]["external_id"] == "10.1016/j.ast.2021.107035"

    # Verify every entry in exact_files has valid schema enums & valid source_id prefix
    for fname, meta in exact.items():
        assert meta["discipline"] in VALID_DISCIPLINES, f"{fname}: invalid discipline {meta['discipline']}"
        assert meta["doc_type"] in VALID_DOC_TYPES, f"{fname}: invalid doc_type {meta['doc_type']}"
        assert meta["authority_tier"] in VALID_AUTHORITY_TIERS, f"{fname}: invalid tier {meta['authority_tier']}"
        assert meta["source_url"].startswith(("http://", "https://", "local://curated/")), f"{fname}: invalid source_url"
        assert _CHUNK_SOURCE_PREFIX_RE.match(meta["source_id"]), f"{fname}: source_id {meta['source_id']} incompatible with _CHUNK_ID_CORE"

    # Verify all actual files currently present in data/inbox/fulltext/ are 100% matched in exact_files
    fulltext_dir = PROJECT_ROOT / "data" / "inbox" / "fulltext"
    unmatched_fulltext: list[str] = []
    if fulltext_dir.is_dir():
        for p in sorted(fulltext_dir.iterdir()):
            if p.is_file() and p.name not in exact:
                unmatched_fulltext.append(p.name)
    assert not unmatched_fulltext, f"Unmatched files in data/inbox/fulltext/: {unmatched_fulltext}"

    # Verify prefix_rules coverage
    prefix_map = {r["prefix"]: r["authority_tier"] for r in prefixes}
    expected_prefixes = {
        "STD_GB_": "T2_airworthiness_sc_mandatory_gb",
        "STD_GBT_": "T3_recommended_std_handbook",
        "STD_HB_": "T3_recommended_std_handbook",
        "STD_MHT_": "T3_recommended_std_handbook",
        "STD_EASA_": "T3_recommended_std_handbook",
        "REG_CCAR-": "T1_mandatory_law_reg",
        "POL_AC-": "T2_airworthiness_sc_mandatory_gb",
        "POL_SC-": "T2_airworthiness_sc_mandatory_gb",
        "POL_MIIT-": "T3_recommended_std_handbook",
        "PAPER_": "T4_peer_reviewed_paper_granted_patent",
        "HDBK_": "T3_recommended_std_handbook",
        "PAT_CN*B_": "T4_peer_reviewed_paper_granted_patent",
    }
    for pfx, exp_tier in expected_prefixes.items():
        assert prefix_map.get(pfx) == exp_tier, f"Prefix rule {pfx} mismatch: {prefix_map.get(pfx)} != {exp_tier}"

    # Verify gb_catalog_fixes dates and full standard codes
    assert gb_fixes["STD-GB-C0012"]["fixed_external_id"] == "GB/T 47827.1-2026"
    assert gb_fixes["STD-GB-C0003"]["published_at"] == "2020-12-14"
    assert gb_fixes["STD-GB-C0003"]["implemented_at"] == "2021-07-01"
    assert gb_fixes["STD-GB-C0003"]["foreign_edition_approved_at"] == "2023-11-02"
    for k, fix in gb_fixes.items():
        assert fix["published_at"] <= fix["implemented_at"], f"Date inversion in gb_catalog_fixes[{k}]"
        assert re.search(r"-\d{4}$", fix["fixed_external_id"]), f"Missing year suffix in gb_catalog_fixes[{k}]"

    # Guardrail: ensure zero GPU / vector-DB packages were imported
    for forbidden_pkg in ("torch", "lancedb", "FlagEmbedding"):
        assert forbidden_pkg not in sys.modules, f"Forbidden package imported: {forbidden_pkg}"

    canonical_entries = [k for k, v in exact.items() if not v.get("is_whitespace_alias")]
    return {
        "exact_files_total_keys": len(exact),
        "exact_files_canonical_count": len(canonical_entries),
        "manifest_b_count": len(found_man_b),
        "prefix_rules_count": len(prefixes),
        "gb_catalog_fixes_keys": list(gb_fixes.keys()),
    }


def main() -> int:
    cards = build_all_formula_cards()
    card_stats = validate_formula_cards(cards)

    registry = build_expansion_registry()
    reg_stats = validate_expansion_registry(registry)

    CARDS_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with CARDS_OUT_PATH.open("w", encoding="utf-8", newline="\n") as f:
        for card in cards:
            f.write(json.dumps(card, ensure_ascii=False) + "\n")

    REGISTRY_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with REGISTRY_OUT_PATH.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(registry, f, ensure_ascii=False, indent=2)
        f.write("\n")

    # Round-trip reload verification from disk
    reloaded_cards = [
        json.loads(line)
        for line in CARDS_OUT_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(reloaded_cards) == 126
    reloaded_reg = json.loads(REGISTRY_OUT_PATH.read_text(encoding="utf-8"))
    assert reloaded_reg["schema_version"] == "2.0"

    report = {
        "status": "OK",
        "cards_jsonl_path": str(CARDS_OUT_PATH),
        "registry_json_path": str(REGISTRY_OUT_PATH),
        "formula_cards_validation": card_stats,
        "expansion_registry_validation": reg_stats,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
