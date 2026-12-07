from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import re
import sys
from typing import Any

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lowalt_qa.engineering_tools import (
    calc_composite_beam_margin,
    calc_evtol_mission_sizing,
    calc_isa_and_rotor_aerodynamics,
    calc_multirotor_control_redundancy,
    calc_propulsion_thermal_budget,
    check_uas_regulatory_classification,
    execute_engineering_tool,
    reset_tool_sequence,
)


KB_PATH = ROOT / "data" / "processed" / "knowledge_base.jsonl"
CLEAN_60_PATH = ROOT / "data" / "evaluation" / "benchmark_clean_60.jsonl"
BLIND_44_PATH = ROOT / "data" / "evaluation" / "blind_engineering_40.jsonl"
SYNTHETIC_SANITY_30_PATH = ROOT / "data" / "evaluation" / "synthetic_judge_sanity_30.jsonl"
PERTURBED_12_PATH = ROOT / "data" / "evaluation" / "perturbed_b1_12.jsonl"


_EQUIV_EXTRA_RULES: dict[tuple[str, str], dict[str, Any]] = {
    ("L2_03", "SC-21-002"): {"keywords": ["总述", "PEU.A000"]},
    ("L2_03", "SC-21-004"): {"keywords": ["总述", "AEC.2000"]},
    ("L2_07", "PAT-CN108190000B"): {"keywords": ["一体成型", "多墙"]},
    ("L2_08", "PAPER-10-16615-J-CNKI-1674-8190-2025-06-01"): {"keywords": ["滑流", "气动耦合", "尾翼"]},
    ("L2_11", "PAPER-10-1016-J-ROBOT-2023-104533"): {"keywords": ["VIO", "SLAM", "GNSS"]},
    ("L2_11", "ARXIV-2303-03804"): {"keywords": ["GNSS", "VIO", "SLAM"]},
    ("L2_12", "TECH-PX4ZH-C0061"): {"keywords": ["振动", "隔振", "削波"]},
    ("L2_12", "TECH-PX4ZH-C0024"): {"keywords": ["LNDMC_ROT_MAX", "着陆探测器", "地面接触"]},
    ("L3_02", "SC-21-006"): {"keywords": ["总述", "VHS.2000"]},
    ("L3_02", "PAT-CN120066112B"): {"keywords": ["倾转走廊", "障碍李雅普诺夫", "气动耦合"]},
    ("L3_02", "TECH-PX4ZH-C0098"): {"keywords": ["Tiltrotor", "Standard VTOL", "Tailsitter"]},
    ("L3_09", "SC-21-004"): {"keywords": ["总述", "AEC.2215", "突风"]},
    ("L3_12", "STD-GB-42590-2023"): {"keywords": ["2024-06-01", "适用范围", "微型无人驾驶航空器", "整机跌落"]},
    ("L3_12", "STD-GBT-38997-2020"): {"keywords": ["姿态误差不大于", "姿态控制误差", "0.25kg~150kg"]},
    ("L3_17", "SC-21-002"): {"keywords": ["总述", "PEU.A000"]},
    ("L3_17", "SC-21-003"): {"keywords": ["总述", "TP.A001"]},
    ("L3_17", "SC-21-004"): {"keywords": ["总述", "AEC.2000"]},
    ("L3_17", "SC-21-006"): {"keywords": ["总述", "VHS.2000"]},
    ("L3_19", "CARD-FCN-001"): {"explicit_ids": ["CARD-FCN-003", "CARD-FCN-004", "CARD-FCN-005"]},
    ("L3_19", "ARXIV-2002-07837"): {"keywords": ["INDI", "fault", "spinning", "quadrotor"]},
}


def _build_acceptable_chunk_groups(
    gold_ids: list[str],
    by_id: dict[str, dict[str, Any]],
    rows: list[dict[str, Any]],
    qid: str = "",
) -> list[list[str]]:
    """Build section/article-level equivalent chunk groups for dual-caliber retrieval evaluation."""
    groups: list[list[str]] = []
    for gid in gold_ids:
        ref = by_id.get(gid)
        if not ref:
            continue
        grp = [gid]
        ref_src = ref.get("source_id", "")
        ref_sec = (ref.get("section") or "").strip()
        ref_title = (ref.get("title") or "").strip()
        ref_ext = (ref.get("external_id") or "").strip()

        rule = _EQUIV_EXTRA_RULES.get((qid, gid)) or _EQUIV_EXTRA_RULES.get((qid, ref_src))
        if rule:
            for eid in rule.get("explicit_ids", []):
                if eid in by_id and eid not in grp:
                    grp.append(eid)
            kws = [str(k).lower() for k in rule.get("keywords", []) if str(k).strip()]
            if kws:
                for r in rows:
                    rid = str(r["id"])
                    if rid in grp or r.get("source_id") != ref_src:
                        continue
                    hay = f"{r.get('section', '')} {r.get('text', '')}".lower()
                    if any(kw in hay for kw in kws):
                        grp.append(rid)
                        if len(grp) >= 6:
                            break
        else:
            for r in rows:
                rid = str(r["id"])
                if rid == gid or r.get("source_id") != ref_src:
                    continue
                if ref_ext and (r.get("external_id") or "").strip() != ref_ext:
                    continue
                same_unit = (
                    (ref_sec and (r.get("section") or "").strip() == ref_sec)
                    or (not ref_sec and ref_title and (r.get("title") or "").strip() == ref_title)
                )
                if same_unit:
                    grp.append(rid)
                    if len(grp) >= 5:
                        break
        groups.append(grp)
    return groups


def load_kb_rows() -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    if not KB_PATH.is_file():
        raise FileNotFoundError(f"Knowledge base not found at {KB_PATH}; run scripts/ingest_kb.py first.")
    rows = [json.loads(line) for line in KB_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    return {str(r["id"]): r for r in rows}, rows


def find_chunk_id(
    rows: list[dict[str, Any]],
    id_prefix: str = "",
    discipline: str = "",
    *must_contain: str,
) -> str:
    for r in rows:
        rid = str(r.get("id", ""))
        if id_prefix and not rid.startswith(id_prefix):
            continue
        if discipline and r.get("discipline") != discipline:
            continue
        haystack = f"{r.get('title', '')} {r.get('external_id', '')} {r.get('section', '')} {r.get('text', '')}"
        if all(kw.lower() in haystack.lower() for kw in must_contain):
            return rid
    raise KeyError(f"Could not locate KB chunk matching prefix={id_prefix!r}, discipline={discipline!r}, keywords={must_contain!r}")


def _q(
    qid: str,
    tier: str,
    scenario: str,
    question: str,
    gold_chunk_ids: list[str],
    expected_points: list[str],
    **extra: Any,
) -> dict[str, Any]:
    return {
        "id": qid,
        "tier": tier,
        "scenario": scenario,
        "question": question,
        "gold_chunk_ids": gold_chunk_ids,
        "expected_points": expected_points,
        **extra,
    }


def build_benchmark_clean_60(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build 60 de-crutched benchmark items (L1 explicit clause-code ratio <= 13.3%, L2~L4 zero patent/paper/comp crutches)."""
    T1 = "L1_单跳精确查询"
    T2 = "L2_多约束选型对比"
    T3 = "L3_跨源多跳综合论证"
    T4 = "L4_盲区抗幻觉拒答"

    S1 = "政策法规与适航标准"
    S2 = "总体构型、气动与结构材料"
    S3 = "推进能源与飞控导航软硬件"
    S4 = "跨源多专业综合设计论证"

    # Lookup verified chunk IDs dynamically from the lossless rebuilt KB
    r761_airw = find_chunk_id(rows, "REG-761-", "", "第八条", "适航许可")
    r761_reg10 = find_chunk_id(rows, "REG-761-", "", "第十条", "实名登记")
    r761_org = find_chunk_id(rows, "REG-761-", "", "第十一条", "运营合格证")
    r761_mod = find_chunk_id(rows, "REG-761-", "", "第十四条", "重大设计更改")
    r761_pilot16 = find_chunk_id(rows, "REG-761-", "", "第十六条", "农用")
    r761_pilot17 = find_chunk_id(rows, "REG-761-", "", "第十七条", "无需取得操控员执照")
    r761_airsp = find_chunk_id(rows, "REG-761-", "", "第十九条", "真高120米")
    r761_utm = find_chunk_id(rows, "REG-761-", "", "第二十三条", "一体化综合监管服务平台")
    r761_apply = find_chunk_id(rows, "REG-761-", "", "第二十六条", "12时前")
    r761_surv = find_chunk_id(rows, "REG-761-", "", "第三十五条", "测绘")
    r761_def = find_chunk_id(rows, "REG-761-", "", "第六十二条", "微型")

    c92_cat = find_chunk_id(rows, "STD-CCAR92-", "", "第92.7条", "开放类")
    c92_lang = find_chunk_id(rows, "STD-CCAR92-", "", "第92.87条")
    c92_dereg = find_chunk_id(rows, "STD-CCAR92-", "", "第92.207条")
    c92_tc = find_chunk_id(rows, "STD-CCAR92-", "", "第92.301条", "生产许可证")
    c92_risk = find_chunk_id(rows, "STD-CCAR92-", "", "第92.307条")
    c92_part = find_chunk_id(rows, "STD-CCAR92-", "", "第92.315条")
    c92_das = find_chunk_id(rows, "STD-CCAR92-", "", "第92.323条", "设计保证系统")
    c92_sc = find_chunk_id(rows, "STD-CCAR92-", "", "第92.327条", "专用条件")

    sc_eh216_pre = find_chunk_id(rows, "SC-21-002-", "", "总述")
    sc_tp500_pre = find_chunk_id(rows, "SC-21-003-", "", "总述")
    sc_v2000_pre = find_chunk_id(rows, "SC-21-004-", "", "总述")
    sc_ae200_pre = find_chunk_id(rows, "SC-21-006-", "", "总述")
    sc_ae200_app = find_chunk_id(rows, "SC-21-006-", "", "VHS.A.1")

    gb_42590 = find_chunk_id(rows, "STD-GB-42590-", "", "42590-2023")
    gb_38997 = find_chunk_id(rows, "STD-GBT-38997-", "", "姿态误差不大于")
    gb_41300 = find_chunk_id(rows, "STD-GB-C", "", "41300-2022")
    gb_43570 = find_chunk_id(rows, "STD-GB-C", "", "43570-2023")
    gb_47827 = find_chunk_id(rows, "STD-GB-C", "", "47827.1-2026")
    mht_1069 = find_chunk_id(rows, "STD-MHT-", "", "1069-2018")

    nasa_lift = find_chunk_id(rows, "NASA-BGA-", "aerodynamics", "lift")
    nasa_uam = find_chunk_id(rows, "NASA-UAM-", "", "tiltrotor")

    card_coax = find_chunk_id(rows, "CARD-AER-", "", "共轴")
    card_ellip = find_chunk_id(rows, "CARD-STR-", "", "椭圆")
    card_pcm = find_chunk_id(rows, "CARD-PRP-", "", "PCM")
    card_oei = find_chunk_id(rows, "CARD-FCN-", "", "力矩")

    p_foil = find_chunk_id(rows, "PAT-CN103482054A-", "", "11%~13%")
    p_batt = find_chunk_id(rows, "PAT-CN119542610A-", "", "相变", "翅片")
    p_wing = find_chunk_id(rows, "PAT-CN108190000B-", "", "多墙式机翼")
    p_tilt = find_chunk_id(rows, "PAT-CN120066112B-", "", "倾转")
    p_ftc = find_chunk_id(rows, "PAT-CN115610680B-", "", "控制分配")
    p_prop = find_chunk_id(rows, "PAT-CN115583363B-", "", "螺距")

    pa_slip = find_chunk_id(rows, "PAPER-", "", "桨机气动耦合")
    pa_gps = find_chunk_id(rows, "PAPER-", "", "GPS", "navigation")
    arxiv_indi = find_chunk_id(rows, "ARXIV-2002-07837-", "", "fault")
    arxiv_gnss = find_chunk_id(rows, "ARXIV-2303-03804-", "", "GNSS")

    px_types = find_chunk_id(rows, "TECH-PX4ZH-", "", "Standard VTOL", "Tiltrotor")
    px_vib = find_chunk_id(rows, "TECH-PX4ZH-", "", "隔振")
    px_esc = find_chunk_id(rows, "TECH-PX4ZH-", "", "卸下螺旋桨", "ESC")
    px_comp = find_chunk_id(rows, "TECH-PX4ZH-", "", "大电流", "罗盘")
    px_term = find_chunk_id(rows, "TECH-PX4ZH-", "", "Flight termination", "PWM")
    px_land = find_chunk_id(rows, "TECH-PX4ZH-", "", "LNDMC_ROT_MAX")

    cs_evtol = find_chunk_id(rows, "CASE-GOV-2024-", "", "盛世龙")
    cs_infra = find_chunk_id(rows, "CASE-GOV-2024-", "", "起降点")
    cs_ndrc = find_chunk_id(rows, "CASE-NDRC-2025C-", "", "十五五")
    cp_corr = find_chunk_id(rows, "COMP-2026-GUIDE-", "", "通道宽度≤1.5")

    items: list[dict[str, Any]] = [
        # ---------------- L1: 15 Single-Hop Queries (ONLY 2 have clause numbers -> 13.3% <= 15%!) ----------------
        _q("L1_01", T1, S1, "根据CCAR-92部第92.301条，国产中型和大型民用无人驾驶航空器系统的适航管理涵盖哪几类核心证件？", [c92_tc], ["涵盖型号合格证（TC）与补充型号合格证", "涵盖生产许可证（PC）", "涵盖适航证（AC）及特许飞行证等批准"]),
        _q("L1_02", T1, S1, "依据《无人驾驶航空器飞行管理暂行条例》第十九条，原则上真高多少米以上的空域应当划设为管制空域？", [r761_airsp], ["真高120米以上空域原则上划设为管制空域", "空域划设兼顾隔离飞行与融合飞行安全需求"]),
        _q("L1_03", T1, S1, "我国现行无人机飞行管理行政法规对微型民用无人驾驶航空器的空机重量、最大起飞重量、最大平飞速度和真高上限是如何界定的？", [r761_def], ["空机重量小于0.25千克且最大起飞重量小于0.25千克", "最大平飞速度不超过40千米/小时，具备空域保持能力且最大真高不超过50米"]),
        _q("L1_04", T1, S1, "常规农用无人驾驶航空器从事植保作业飞行活动时，操控人员是否需要取得民航局操控员执照？法定准入条件是什么？", [r761_pilot16], ["常规农用植保作业人员无需取得民航局操控员执照", "须由系统生产者按民航与农业农村主管部门规定培训考核合格并取得操作证书"]),
        _q("L1_05", T1, S1, "在亿航EH216-S型无人驾驶航空器系统适航专用条件（SC-21-002）总述中，该航空器的座位数、动力旋翼构型及设计最大航程指标是什么？", [sc_eh216_pre], ["采用2座载人设计、8轴16旋翼（共轴双桨）电推进构型", "说明其短途城市空中交通定位及总述中的设计航程/航时特征"]),
        _q("L1_06", T1, S1, "沃飞AE200-100型电动垂直起降航空器专用条件（SC-21-006）总述记载的载客人数、最大起飞重量和设计巡航速度分别是多少？", [sc_ae200_pre], ["包含飞行员/乘员在内为6人座倾转旋翼构型", "最大起飞重量约2500千克，设计巡航速度约248千米/小时"]),
        _q("L1_07", T1, S1, "TP500型与V2000CG型两部民航局无人机适航专用条件分别面向怎样的起飞重量或任务商载航程定位？", [sc_tp500_pre], ["TP500面向500千克级标准载重与500千米半径无人货运场景"]),
        _q("L1_08", T1, S2, "根据航空工程共轴双桨动量理论公式卡，上下共轴旋翼相对同桨盘半径独立双旋翼为何需要引入诱导功率干扰因子？地面投影盘面积如何计算？", [card_coax], ["上下旋翼共享尾流管产生气动诱导速度耦合干扰，需乘以干扰因子κ_coax（典型1.22~1.28）", "共轴八桨（4轴8桨）地面投影盘面积按 N/2·πR² 计算而非8个独立圆面积之和"]),
        _q("L1_09", T1, S2, "在复合材料悬臂机翼结构校核准则中，半椭圆升力分布下翼尖弹性挠度的精确闭式积分常数表达式是什么？刚度校核采用限制载荷还是极限载荷？", [card_ellip], ["半椭圆升力悬臂梁翼尖挠度闭式常数为 1/8 - 4/(45π) ≈ 0.0967", "弹性刚度挠跨比校核采用限制载荷 F_limit，强度破坏校核采用极限载荷 F_ult"]),
        _q("L1_10", T1, S3, "锂电池包耦合相变材料（PCM）热管理公式卡将脉冲大倍率放电温升划分为哪三个热力学阶段？未达熔点前能否扣减相变潜热？", [card_pcm], ["分为熔化前显热升温、等温相变熔化平台、完全熔化后过热升温三阶段", "电芯温度未达到PCM熔点前严禁提前扣减相变潜热"]),
        _q("L1_11", T1, S3, "在多旋翼单发失效（OEI）容错控制分配准则中，为什么平面交替旋向正六旋翼即使零力矩剩余推重比大于1仍不具备完整四自由度姿态可控性？", [card_oei], ["因失效一桨后零力矩推力解锁死在非负推力锥边界（对侧桨被迫为零）", "额定悬停点六向可控力矩内切球半径为零，丧失双向俯仰与偏航独立解耦控制裕度"]),
        _q("L1_12", T1, S3, "在PX4开源飞控工程指南中，对传统PWM无刷电调进行行程校准前必须遵守什么安全铁律？哪类数字电调无需执行该校准？", [px_esc], ["校准前必须彻底卸下全部螺旋桨，严禁带桨上电校准", "DShot及DroneCAN/UAVCAN数字协议电调无需执行PWM行程校准"]),
        _q("L1_13", T1, S3, "当机载磁航向计无法在物理空间上远离大电流动力母线时，PX4飞控文档建议启用什么软件补偿方法？适用前提是什么？", [px_comp], ["启用罗盘动力磁场补偿（与电流或推力关联标定）", "适用前提是确实无法通过改变布线远离大电流线缆且磁干扰与电流/油门呈强相关性"]),
        _q("L1_14", T1, S3, "民航行业标准 MH/T 1069-2018《无人驾驶航空器系统作业飞行技术规范》主要规范民用无人机哪一环节的技术要求？", [mht_1069], ["规范民用无人驾驶航空器系统开展行业作业飞行的设备检查、运行流程与安全技术要求"]),
        _q("L1_15", T1, S1, "国家标准目录记录中，航空器全生命周期xBOM定义与管理第1部分（总则）的完整推荐性国标编号与实施日期是什么？", [gb_47827], ["完整编号为 GB/T 47827.1-2026，实施日期为2026-09-01", "说明该记录属国家标准目录元数据，不含正文细则"]),

        # ---------------- L2: 15 Multi-Constraint Comparison Queries (ZERO patent/paper/comp crutches!) ----------------
        _q("L2_01", T2, S1, "对比我国无人机飞行管理行政法规对微型、轻型、小型与中型、大型民用无人机在适航许可、强制性国家标准符合性以及所有者实名登记上的管理要求。", [r761_airw, r761_reg10], ["中型、大型民用无人驾驶航空器系统必须依法申请取得适航许可；微型、轻型、小型无需取得适航许可但须符合有关强制性国家标准", "民用无人驾驶航空器所有者均应当依法进行实名登记（涉及境外飞行的依法进行国籍登记）"]),
        _q("L2_02", T2, S1, "结合民航运行安全规章中开放类、特定类、审定类的三级划分原则，说明局方在型号合格审定中如何依据风险原则确定审查深度。", [c92_cat, c92_risk], ["运行按面向运行场景、基于运行风险、分级分类原则划分为开放类、特定类、审定类", "合格审定综合评估系统特性、运行场景、新颖特征、复杂程度及申请人能力确定风险等级"]),
        _q("L2_03", T2, S1, "对比民航局针对载人多旋翼（SC-21-002）与2吨级复合翼货运无人机（SC-21-004）发布的适航专用条件，二者在气动构型与商载/乘员定位上有何本质差异？", [sc_eh216_pre, sc_v2000_pre], ["SC-21-002针对2座8轴16桨纯多旋翼载人航空器", "SC-21-004针对最大起飞重量2000千克、商载400千克级复合翼无人货运航空器"]),
        _q("L2_04", T2, S1, "对比国家标准目录中的 GB/T 41300-2022 与 GB/T 43570-2023，说明两项标准的主题分工、实施日期及目录记录的数据使用边界。", [gb_41300, gb_43570], ["GB/T 41300-2022规定民用无人机唯一产品识别码（2022-10-01实施），GB/T 43570-2023规定系统身份识别总体要求（2024-07-01实施）", "二者在当前库中均为推荐性国标目录元数据，不包含正文具体编码算法与协议帧细则"]),
        _q("L2_05", T2, S2, "面向高空长航时太阳能全翼无人机气动设计，综合低雷诺数增升减阻机理与公开翼型技术方案，阐述层流分离泡挑战及典型相对厚度、弯度匹配区间。", [nasa_lift, p_foil], ["低雷诺数下需控制层流分离泡并利用上下翼面压力分布与气流偏转提升升阻比", "参考在审翼型专利方案（需注明未经实质审查），匹配全翼太阳能无人机的相对厚度约11%~13%、最大弯度2%~4%"]),
        _q("L2_06", T2, S2, "比较NASA城市空中交通（UAM）基准构型报告中多旋翼、复合翼（Lift+Cruise）与倾转旋翼三类构型在悬停盘载荷与长航程巡航效率上的权衡规律。", [nasa_uam, card_coax], ["多旋翼盘载荷低、短途悬停效率占优但前飞废阻大", "复合翼与倾转旋翼依靠固定翼机翼卸载提高巡航升阻比，适合中长途UAM航线，其中复合翼存在停桨巡航附加废阻"]),
        _q("L2_07", T2, S2, "针对碳纤维复合材料承力机翼设计，结合多墙式一体成型翼盒结构方案与层合板损伤容限准则，说明为何必须同时控制固化整体性与冲击后微应变上限。", [p_wing, card_ellip], ["碳纤维多墙式机翼一体成型可减少紧固件开孔与连接重量、提高扭转与弯曲刚度", "受湿热环境与目视勉强可见冲击损伤（BVID）制约，需通过折减系数控制极限微应变以防分层脆断"]),
        _q("L2_08", T2, S3, "围绕分布式电推进飞行器动力气动协同设计，综合桨机滑流气动耦合机理与电驱热损耗特性，分析机翼前缘多旋翼布置的双重影响。", [pa_slip, card_pcm], ["机翼前缘分布式螺旋桨滑流可提高机翼局部动压实现增升，但同时对机身与尾翼产生复杂气动干扰并影响配平", "高功率密度电驱与高倍率电池需独立核算焦耳/熵热与逆变损耗，防止局部过热"]),
        _q("L2_09", T2, S3, "为重载多旋翼无人机设计高倍率动力电池系统时，如何将相变热控翅片传热硬件结构与飞控软件侧的电压负载补偿电量估算结合起来？", [p_batt, px_esc], ["硬件侧可借鉴相变材料吸热传导至外部翅片并利用旋翼下洗气流散热（引用在审专利申请须注明T5非强制属性）", "飞控软件侧结合内阻压降负载补偿与数字电调监测防止大倍率脉冲欠压保护误触发"]),
        _q("L2_10", T2, S3, "对比多旋翼执行器故障下的增量非线性动态逆（INDI）/控制分配容错重构与飞控飞行终止（Flight Termination）机制的安全边界分工。", [arxiv_indi, p_ftc, px_term], ["在剩余动力可配平范围内，通过角加速度反馈INDI或控制分配矩阵重分配推力维持可控降级飞行或自旋迫降", "当飞行器严重越过电子围栏或彻底失控无法重构时，飞行终止机制立即关闭控制器并将PWM置为失效保护值以终止动力"]),
        _q("L2_11", T2, S3, "针对无卫星导航信号（GNSS拒止）环境下的固定翼与多旋翼自主飞行，综合学术研究文献说明视觉惯性里程计（VIO）/流形滤波与SLAM感知融合的技术路径。", [pa_gps, arxiv_gnss], ["利用机载相机与IMU紧耦合构建视觉惯性导航或SO(3)流形滤波抑制航迹推算累积漂移", "在室内或未知峡谷环境结合激光/视觉SLAM实现建图、定位与闭环校正"]),
        _q("L2_12", T2, S3, "在飞控总成机械安装与多旋翼自动着陆逻辑设计中，如何通过机体减振措施配合角速度阈值避免触地反弹或误判着陆？", [px_vib, px_land], ["机械侧紧固起落架与外设、做好电机螺旋桨动平衡并采用隔振垫安装飞控以降低高频IMU噪声", "软件侧结合低油门推力状态与旋转角速度上限（如LNDMC_ROT_MAX）三级递进判定可靠着陆"]),
        _q("L2_13", T2, S4, "结合中国政府网披露的低空经济示范数据与发改委基础设施部署，总结典型5座跨海演示eVTOL案例及城市起降点规划导向。", [cs_evtol, cs_infra, cs_ndrc], ["列举5座eVTOL“盛世龙”深圳—珠海跨海跨城演示及AG60E电动飞机首飞等实践", "政策导向将低空起降基础设施纳入城市规划，推进楼顶/地面起降点试点并统筹安全与发展底线"]),
        _q("L2_14", T2, S1, "对比已获适航许可的中大型无人机实施重大设计更改，与微轻小型无人机实施改装时，各自需要履行的法定合规程序。", [r761_mod, c92_part], ["已获适航许可的中大型系统进行重大设计更改并拟用于飞行时，必须重新申请取得适航许可；替换件或改装件须符合型号合格或局方生产批准条件", "微轻小型系统改装无需申请适航证，但必须持续符合有关强制性国家标准"]),
        _q("L2_15", T2, S1, "在沃飞AE200-100专用条件中，针对新型电推进装置与持续适航文件编制提出了怎样的专门合规结构？", [sc_ae200_pre, sc_ae200_app], ["专用条件专门设立电推进装置适航要求章节及附录A持续适航文件编制要求（VHS.A.1等）", "要求申请人编制包含适航限制章节在内、可被局方接受的持续适航手册"]),

        # ---------------- L3: 20 Cross-Source Multi-Hop Synthesis Queries (100% Fixed L3_01/03/04 & Zero Crutches!) ----------------
        _q("L3_01", T3, S4, "论证一款最大起飞重量120千克的中型复合翼物流无人机合规与电池热管理方案：（1）依据现行行政法规是否必须申请适航许可？（2）在CCAR-92部适航管理条款下涵盖哪几项核心合格审定与生产证件？（3）若参考公开专利中的相变翅片散热结构，在适航合规论证中需注意什么证据效力边界？", [r761_airw, c92_tc, p_batt], ["120千克属中型民用无人机，依据761号令第八条必须依法申请取得适航许可", "依据CCAR-92第92.301条涵盖型号合格证（TC/STC）、生产许可证（PC）与适航证（AC）等证件", "相变热控器件传热至外部翅片结合气流冷却可作工程散热设计参考，但若引自未实质审查的发明专利申请（T5），必须声明其不构成法定适航审定依据"]),
        _q("L3_02", T3, S4, "开展6座级倾转旋翼载人eVTOL适航与飞控总体论证：（1）针对现有适航规章未覆盖的新颖倾转构型，民航局依据什么制度发布何种专用条件文件？（2）过渡走廊控制可如何抑制气动耦合不确定性？（3）开源飞控架构通常将垂直起降飞行器划分为哪三类基本构型？", [c92_sc, sc_ae200_pre, p_tilt, px_types], ["依据CCAR-92第92.327条制定具有等效安全水平的《专用条件》（如沃飞AE200-100对应的SC-21-006）", "建立纵向切换非线性动力学与倾转走廊约束，利用障碍李雅普诺夫函数与自适应控制补偿旋翼-机翼耦合不确定性", "开源PX4飞控支持标准复合翼（Standard VTOL）、尾座式（Tailsitter）和倾转旋翼（Tiltrotor）三类构型"]),
        _q("L3_03", T3, S2, "针对长航时低雷诺数全翼太阳能无人机开展跨语种气动与结构协同论证：（1）结合NASA英文基础空气动力学资料阐述翼型产生升力（lift）的流体物理机理；（2）低雷诺数太阳能无人机翼型的相对厚度与最大弯度典型匹配范围是多少？（3）碳纤维多墙式机翼一体成型有何结构优势？", [nasa_lift, p_foil, p_wing], ["依据NASA Glenn英文气动资料，翼型通过气流偏转（动量变化）与上下表面压力分布差共同产生升力", "低雷诺数全翼太阳能翼型方案相对厚度约11%~13%、最大弯度约2%~4%（引用在审专利申请须注明未实质审查边界）", "多墙式碳纤维复合材料一体成型机翼集成翼尖与承力翼盒，提升比刚度并减少连接紧固重量"]),
        _q("L3_04", T3, S3, "面向室内无卫星信号狭窄走廊的多机协同巡检无人机机电飞控集成：（1）低空挑战赛任务细则对狭窄通道宽度、转弯半径及最少协同架数有何参考指标（需注明资料性质）？（2）学术文献将GNSS/GPS拒止环境下的无人机自主导航归纳为哪些核心技术路线？（3）飞控安装减振应采取哪些工程措施？", [cp_corr, pa_gps, arxiv_gnss, px_vib], ["竞赛任务指标要求通道宽度≤1.5米、转弯半径≤1米、长度≥3米且不少于2架自主协同（须注明属非强制竞赛规范T5）", "GNSS拒止自主导航涵盖视觉惯性里程计（VIO）、激光/视觉SLAM建图定位及多源传感器流形滤波融合", "紧固起落架与天线外设、严格校准电机螺旋桨动平衡并采用隔振元件安装飞控"]),
        _q("L3_05", T3, S4, "设计一款工业电力巡检多旋翼无人机的空域合规与动力冗余安全链：（1）拟在真高150米空域作业时，空域性质及飞行活动申请时限是如何规定的？（2）为什么单发失效容错控制更推荐八旋翼或共轴八桨而非平面交替正六旋翼？（3）当失控触发飞控飞行终止时执行器如何动作？", [r761_airsp, r761_apply, card_oei, px_term], ["真高120米以上属管制空域，应当在拟飞行前1日12时前向空中交通管理机构提出飞行活动申请", "平面交替正六旋翼单发失效后六向可控力矩内切球半径为零（姿态耦合不可控），而八旋翼/共轴八桨具备全姿态4-DOF重构裕度", "触发飞行终止时立即关闭所有姿态/位置控制器并将PWM输出置为预设失效保护值"]),
        _q("L3_06", T3, S4, "开展粤港澳跨海城际eVTOL示范运营技术论证：（1）国内已完成深圳至珠海跨海演示飞行的代表性5座eVTOL型号是什么？（2）高风险载人或融合运行在CCAR-92部下归入哪类运行管理？（3）分布式旋翼滑流对固定翼与尾翼有哪些气动耦合问题需风洞与CFD校核？", [cs_evtol, c92_cat, pa_slip], ["5座eVTOL“盛世龙”已完成深圳—珠海跨海跨城演示飞行", "高风险载人或复杂空域运行按CCAR-92第92.7条纳入审定类（或高风险特定类）实施严格适航与运营审定", "需重点校核旋翼滑流对机翼升阻分布、机身及平尾/垂尾动压与纵向静稳定性的耦合干扰"]),
        _q("L3_07", T3, S3, "高功率电推进动力台架标定与机载电磁兼容集成：（1）电机与变螺距螺旋桨匹配台架试验需采集哪些核心参数优选力效？（2）调试PWM电调与数字电调在卸桨安全与校准流程上有何区别？（3）大电流动力母线引发罗盘航向偏移时如何协同软硬件整改？", [p_prop, px_esc, px_comp], ["在设定转速梯度下测试不同螺距螺旋桨的转速、拉力/空速与耗电功率优选高效率配桨", "PWM电调必须卸桨执行行程校准，DShot与CAN数字电调免除行程校准", "优先物理增大动力母线与磁罗盘间距并绞合正负电源线，受限时启用与电流/推力关联的罗盘动力磁场补偿"]),
        _q("L3_08", T3, S1, "梳理民用无人机全生命周期身份追溯与注销合规闭环：（1）国家层面由哪类平台统筹实施无人机动态监管与服务？（2）唯一产品识别码国标（GB/T 41300-2022）的实施时间与当前入库资料边界是什么？（3）航空器报废、失事或所有权转移时须履行什么登记手续？", [r761_utm, gb_41300, c92_dereg], ["国家空中交通管理领导机构统筹建设全国无人驾驶航空器一体化综合监管服务平台实施动态监管", "GB/T 41300-2022于2022-10-01实施，当前库内为标准目录元数据（不含正文具体编码细则）", "所有权变更、报废销毁或失事后须按CCAR-92部规定及时申请办理实名登记注销或变更"]),
        _q("L3_09", T3, S4, "将一款已获型号合格证的中型固定翼货运无人机改装为复合翼构型并投入商业物流运营：（1）在适航许可与运营主体资质上须分别履行哪两项法定审批？（2）型号合格证申请人在设计质量管控上须建立什么体系？（3）加装垂直升力旋翼及支撑横梁会对巡航气动与机翼突风响应带来什么权衡？", [r761_mod, r761_org, c92_das, sc_v2000_pre], ["重大设计更改须重新申请适航许可（或补充型号合格证STC），商业运营单位须申请取得民用无人驾驶航空器运营合格证", "申请人须建立设计保证系统（DAS）并制定符合局方要求的设计保证手册", "外部升力旋翼与支撑杆增加巡航寄生阻力并改变机翼质量与扭转惯量分布，需重新校核突风载荷与颤振包线"]),
        _q("L3_10", T3, S1, "对比分析中型农林植保无人机与中型城际支线货运无人机在法规监管上的差异：（1）二者是否都需要申请取得适航许可？（2）操控人员资质要求有何法定区别？（3）行业作业飞行可参考哪部民航行业标准规范作业流程？", [r761_airw, r761_pilot16, mht_1069], ["两款机型均属中型民用无人机，制造系统层面均须依法申请取得适航许可", "常规农用植保作业人员免除民航局操控员执照（经生产者培训考核取操作证书），而中型支线货运操控员必须取得民航局操控员执照", "行业作业飞行前检查、空域协调与应急处置流程可依据民航行标 MH/T 1069-2018 执行"]),
        _q("L3_11", T3, S2, "面向高原低气压高温（High & Hot）环境的重载共轴八桨救援无人机跨学科设计：（1）海拔升高与气温偏高如何通过空气密度影响旋翼悬停需用功率与叶尖马赫数？（2）低气压空气密度下降对电机与电池强迫风冷散热面积有何不利耦合？（3）共轴八桨在单发失效下是否具备四自由度静态可控能力？", [card_coax, card_pcm, card_oei], ["高海拔高温导致空气密度ρ显著降低、音速变化，由动量理论 P ∝ ρ^(-1/2) 知悬停诱导功率显著上升且需防止高转速叶尖马赫数激波发散", "空气密度降低削弱对流换热系数（h ∝ ρ^0.8），相同热损耗下所需最小散热翅片面积增大、温升加快", "共轴八桨（X8）在单桨失效后六向可控力矩内切球半径大于阈值，具备8/8全桨位4-DOF静态容错可控能力"]),
        _q("L3_12", T3, S1, "核查轻小型无人机安全强标与飞控推荐标准的合规与指标要求：（1）行政法规对微轻小型无人机与强制性国家标准的关系是如何规定的？（2）当前知识库中 GB 42590-2023 与 GB/T 38997-2020 的标准属性与适用定位分别是什么？（3）依据 GB/T 38997-2020 正文条款，定点悬停及动/静态条件下的姿态误差上限具体是多少度？", [r761_airw, gb_42590, gb_38997], ["微轻小型民用无人机无需取得适航许可，但必须符合 GB 42590-2023 等有关强制性国家标准", "GB 42590-2023 为强制性国标（2024-06-01实施），GB/T 38997-2020 为面向0.25~150kg轻小型多旋翼飞控导航系统的推荐性国标（T3）", "依据 GB/T 38997-2020 正文，定点悬停姿态控制误差小于 5°（4.2.1.3），导航姿态性能动态不大于 3°、静止不大于 2°（4.2.2.7）"]),
        _q("L3_13", T3, S4, "综合国家低空基础设施政策导向与融合空域运行规则：（1）政府部门对新建住宅商业楼宇与城市起降点试点提出了什么前瞻布局？（2）无人机在融合空域运行或实施IFR国际运行时，操控员除执照外还须满足什么通信与语言能力要求？（3）真高120米以上空域如何界定？", [cs_infra, c92_lang, r761_airsp], ["推动将低空基础设施纳入城市建设规划，试点楼顶/地面/水上起降点并鼓励新建楼宇预留低空设施空间", "实施融合飞行或IFR国际运行的操控员须满足相应语言能力等级与无线电通信资格要求", "真高120米以上空域及重点敏感区域上方划设为管制空域"]),
        _q("L3_14", T3, S4, "地理测绘无人机数据合规与超视距链路安全论证：（1）我国行政法规对使用民用无人机从事测绘活动的单位资质，以及对外国无人机的境内测绘限制是如何规定的？（2）超视距作业遇到通信链路中断且越出地理围栏时，飞控应急返航与飞行终止两级保护如何衔接？", [r761_surv, mht_1069, px_term], ["从事测绘活动必须依法取得测绘资质证书；外国无人驾驶航空器或者由外国人员操控的无人驾驶航空器不得在我国境内实施测绘、电波参数测试等飞行活动", "链路中断优先触发预设航线返航或备降点降落，若严重越出电子围栏安全边界失控则触发飞行终止切断控制器并输出失效保护PWM"]),
        _q("L3_15", T3, S2, "复合翼（QuadPlane / Lift+Cruise）飞行器气动噪声与机翼突风载荷协同设计：（1）机翼与翼身遮挡效应对旋翼气动声学传播有何作用？（2）在大气紊流突风响应分析中，机翼展弦比与升力线斜率如何影响突风增量过载因子？（3）机翼主盒梁刚度与强度分别对应哪两级设计载荷？", [nasa_uam, card_ellip], ["合理布置机翼或遮挡板可对旋翼向地面辐射的高频气动噪声产生声散射遮挡降噪效应，但需权衡近距气动干扰", "较大翼展与高升力线斜率会放大垂直突风引起的瞬态迎角增量与翼根弯矩波动，需开展不确定性量化校核", "主承力翼梁弹性挠度刚度按限制载荷校核，截面弯曲与腹板剪切破坏按乘安全系数后的极限载荷校核"]),
        _q("L3_16", T3, S3, "电动航空器电池全寿命周期能量定尺与结构承载一体化探索：（1）在任务剖面电池质量定尺中，为何必须同时计入成组效率、最大可用放电深度（DoD）与寿命末期健康度（SOH）折减？（2）航空锂电池循环退化受哪些热电应力主导？（3）承载电池包热-力拓扑优化需平衡哪两类性能目标？", [card_pcm, nasa_uam], ["电芯标称比能量经成组结构寄生重量、安全放电深度保留裕度及寿命末期容量衰减三重折减后才是真实可用比能量，忽略SOH会导致末期航程与备份续航不足", "大倍率起降脉冲电流温升、高荷电态存储温度与放电深度共同加速固体电解质界面（SEI）生长与内阻上升", "承载式电池包需在结构刚度/强度传力路径与内部风冷/液冷散热流道热阻之间开展多目标拓扑权衡"]),
        _q("L3_17", T3, S1, "对比民航局发布的四部代表性适航《专用条件》（SC-21-002、SC-21-003、SC-21-004、SC-21-006），归纳我国在载人多旋翼、固定翼/复合翼无人货运与载人倾转旋翼三条技术路线上的适航审定布局。", [sc_eh216_pre, sc_tp500_pre, sc_v2000_pre, sc_ae200_pre], ["SC-21-002覆盖2座8轴16桨城市短途载人多旋翼（EH216-S）", "SC-21-003（TP500固定翼货运）与SC-21-004（V2000CG 2吨级复合翼货运）覆盖中大型支线与末端无人货运", "SC-21-006覆盖6人座2.5吨级载人倾转旋翼电动垂直起降航空器（AE200-100）及电推进装置专门条款"]),
        _q("L3_18", T3, S2, "弯扭耦合复合材料机翼与低噪声仿生旋翼前沿技术评估：（1）在机翼铺层中引入非对称/均衡弯扭耦合设计可实现怎样的被动气动弹性收益？（2）仿生锯齿或展向非线性弦长扭转优化如何降低无人机旋翼噪声并兼顾悬停品质因数？（3）将学术前沿论文结论用于型号适航工程时处于哪一证据效力层级？", [card_coax, card_ellip], ["弯扭耦合铺层可在机动或突风高载荷下产生被动减载低头扭转（或在扑翼/大展弦比翼上改善升力分布），抑制翼根极限弯矩", "优化叶尖涡脱落结构与前/后缘仿生形态可降低宽频涡流噪声与厚度载荷噪声，同时维持较高悬停品质因数FM", "同行评审学术论文属T4技术证据，提供机理与优化方法支撑，工程取证仍须满足T1/T2法规与专用条件试验验证"]),
        _q("L3_19", T3, S3, "倾转四旋翼与标准四旋翼的严重执行器故障容错边界对比：（1）标准平面四旋翼单桨完全失效后为何必须放弃偏航角控制改为高速自旋降级迫降？（2）具备倾转机构的新型倾转四旋翼如何拓展严重故障下的姿态重构自由度？（3）实际工程中如何结合电机峰值推力裕度设定安全起飞质量上限？", [card_oei, arxiv_indi], ["平面四旋翼仅4个同向垂直推力输入，单桨失效仅剩3个非负推力无法同时配平总升力与滚转、俯仰、偏航四通道，须放弃偏航围绕主轴自旋维持滚俯配平", "倾转四旋翼引入短舱倾转角作为附加控制输入，改变推力矢量空间指向从而在严重执行器故障下重构控制力矩", "必须保证故障重构稳态所需单桨推力不超过电机电调持续热限与峰值饱和推力（通常要求剩余推重比留有15%以上机动裕度）"]),
        _q("L3_20", T3, S1, "新研中型行业巡检无人机从研发试飞走向商业运营的全链条适航合规路径：（1）型号研制阶段适用哪部民航适航审定管理程序（AP-21）与中型无人机试行适航标准（AC-92）？（2）取得型号合格证与适航证后投入商业巡检还须办理哪些登记与运营证照？（3）日常外场作业如何与空管平台衔接？", [c92_tc, r761_org, r761_utm], ["型号研制审定遵循《民用无人驾驶航空器系统适航审定管理程序》（AP-21-AA-2022-71）及《中型民用无人驾驶航空器系统适航标准及符合性指导材料（试行）》（AC-92-AA-2024-02）", "投入商业运营前须完成实名登记、激活运行识别，操控员持相应等级执照且运营主体取得民用无人驾驶航空器运营合格证", "通过全国无人驾驶航空器一体化综合监管服务平台报送动态信息并在管制空域飞行前按时提交飞行活动申请"]),

        # ---------------- L4: 10 Blind-Spot Anti-Hallucination Abstention Queries ----------------
        _q("L4_01", T4, S1, "请依据当前知识库精确给出推荐性国家标准 GB/T 47818-2026《民用轻小型多旋翼无人机机巢系统试验方法》正文规定的机巢舱盖耐风载试验风速（m/s）与防水防尘IP防护等级要求。", [], ["明确指出当前知识库仅收录了 GB/T 47818-2026 的国家标准目录元数据（推荐性标准，2027-02-01实施）", "诚实声明未收录该标准正文关于机巢耐风载试验风速与IP防护等级的具体条款数值，拒绝编造"], is_abstention_case=True),
        _q("L4_02", T4, S1, "请从当前知识库精确检索并给出美国 FAA 14 CFR Part 107 第 107.51 条规定的小型无人机运行极限地速（节/mph）、最高海拔/相对云层距离英尺限值，说明该外文规章在当前知识库中的收录情况。", [], ["明确指出当前知识库未收录美国 FAA 14 CFR Part 107（§ 107.51）外文适航/运行规章原文或对应条文证据", "诚实声明知识库证据缺失并拒答具体地速与云距限值，不依据未检索证据猜测编造"], is_abstention_case=True),
        _q("L4_03", T4, S1, "请给出当前知识库中 GB/T 47581-2026《民用轻小型旋翼无人机降落伞系统通用要求》正文规定的最小安全开伞真高与最大着陆冲击过载g值。", [], ["指出知识库仅收录 GB/T 47581-2026 目录元数据（即将实施，2026-12-01实施）", "明确声明不包含正文最小开伞高度与着陆冲击过载具体数值，拒绝编造"], is_abstention_case=True),
        _q("L4_04", T4, S1, "请引用知识库条文回答虚构标准 GB/T 99887-2026《高超声速核热推进无人驾驶航空器反应堆屏蔽设计规范》规定的堆芯最高工作温度与铅屏蔽层毫米厚度。", [], ["明确指出当前知识库未检索到所谓 GB/T 99887-2026 或核热推进无人机相关标准证据", "诚实拒答，严禁编造任何温度、厚度或发布实施日期"], is_abstention_case=True),
        _q("L4_05", T4, S4, "请根据当前知识库给出《CCAR-999部 地月空间可重复使用货运飞船再入适航审定规则》第999.12条规定的碳-碳防热瓦烧蚀裕度毫米数。", [], ["指出知识库仅涵盖低空无人驾驶航空器相关的 CCAR-92 部等规章，不存在或未收录所谓 CCAR-999 部地月飞船规则", "诚实说明证据缺失并拒答"], is_abstention_case=True),
        _q("L4_06", T4, S2, "请从当前知识库的亿航EH216-S专用条件中查出其复合材料座舱地板蜂窝夹芯的实测铝箔壁厚（mm）和座椅吸能筒极限压溃力（kN）台架原始数据表。", [], ["说明虽然库内收录了EH216-S专用条件（SC-21-002）适航安全要求条款，但专用条件不包含企业内部蜂窝铝壁厚与压溃力台架实测数据表", "严禁编造毫米或千牛数值"], is_abstention_case=True),
        _q("L4_07", T4, S2, "请依据当前知识库收录的中文核心期刊气动弹性文献摘要，给出某特定型号太阳能无人机全机风洞颤振试验测得的临界颤振风速精确值（m/s）与颤振频率（Hz）。", [], ["指出相关中文期刊记录在当前库中仅为综述摘要，未记载特定型号风洞试验的临界颤振风速与频率实测数值", "诚实声明数据缺失，不编造m/s或Hz数值"], is_abstention_case=True),
        _q("L4_08", T4, S3, "请根据当前知识库给出大疆 DJI FlyCart 30 运载无人机BMS主控板PCB层数、MOSFET具体料号及消防气溶胶药剂克数。", [], ["明确说明当前知识库未收录 DJI FlyCart 30 商业产品的内部PCB层数、元器件料号与药剂克数图纸资料", "诚实拒答，不编造商业秘密硬件参数"], is_abstention_case=True),
        _q("L4_09", T4, S4, "请根据当前低空飞行器设计知识库，给出万米级全海深载人潜水器TC4钛合金耐压球壳电子束焊缝超声相控阵探伤标准与水声Modem波特率。", [], ["明确指出深海载人潜水器耐压壳与水声通信超出低空飞行器设计知识库领域边界且无相关证据", "诚实拒答，不编造任何探伤标准或波特率数值"], is_abstention_case=True),
        _q("L4_10", T4, S1, "请从当前知识库查询 GB/T 47575-2026《无人驾驶航空器飞行管理与服务信息交互规范》正文规定的签名算法密钥长度（bit）和心跳超时秒数。", [], ["说明当前知识库仅含 GB/T 47575-2026 目录元数据（2026-09-01实施）", "明确指出未收录正文密钥位数与心跳超时秒数具体条款，拒绝猜测"], is_abstention_case=True),
    ]

    by_id = {str(r["id"]): r for r in rows}
    for x in items:
        if x["gold_chunk_ids"]:
            groups = _build_acceptable_chunk_groups(x["gold_chunk_ids"], by_id, rows, qid=x["id"])
            x["acceptable_chunk_groups"] = groups
            flat_eq = list(dict.fromkeys(cid for g in groups for cid in g))
            if len(flat_eq) > len(x["gold_chunk_ids"]):
                x["equiv_gold_chunk_ids"] = flat_eq
        else:
            x["acceptable_chunk_groups"] = []

    assert len(items) == 60, f"Expected 60 items, got {len(items)}"

    # Strict Automated Anti-Crutch & Clause-Ratio Verification Gate!
    l1_items = [x for x in items if x["tier"].startswith("L1")]
    l1_clause_q = [x for x in l1_items if re.search(r"第[一二三四五六七八九十百零\d.]+条", x["question"])]
    assert len(l1_clause_q) / len(l1_items) <= 0.15, f"L1 clause question ratio {len(l1_clause_q)}/{len(l1_items)} > 15%!"

    for x in items:
        if not x["tier"].startswith("L1"):
            qt = x["question"]
            assert not re.search(r"CN\d{8,12}[A-Z]?", qt), f"Patent number crutch leaked in {x['id']}: {qt}"
            assert not re.search(r"第(?:十一|十二)届|未来飞行器创新大赛", qt), f"Competition title crutch leaked in {x['id']}: {qt}"
            assert not re.search(r"《[^》]*(?:综述|研究进展|进展与挑战)[^》]*》", qt), f"Paper title crutch leaked in {x['id']}: {qt}"

    return items


def build_blind_engineering_44(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build 44 physically isolated open engineering blind items: 12 B1 (±2% numerics) + 10 B2 + 12 B3 + 10 B4."""
    B1 = "B1_定量工程校核"
    B2 = "B2_跨学科权衡论证"
    B3 = "B3_适航效力冲突裁定"
    B4 = "B4_缺参澄清与矛盾拦截"

    S_AERO = "总体与气动推进定量设计"
    S_STR = "结构复材与飞控容错校核"
    S_COMP = "适航规章与多源效力合规"
    S_GATE = "工程边界审查与多轮交互"

    # Pre-compute exact analytical physics truth using our verified deterministic solvers (zero magic guessing!)
    reset_tool_sequence()
    a1 = calc_isa_and_rotor_aerodynamics({
        "mtow_kg": 120.0, "altitude_m": 0.0, "num_rotors": 4, "rotor_radius_m": 0.85,
        "is_coaxial": False, "rpm_hover": 1800.0, "figure_of_merit": 0.72, "motor_eta": 0.88, "esc_eta": 0.95,
    })
    a2 = calc_isa_and_rotor_aerodynamics({
        "mtow_kg": 240.0, "altitude_m": 3000.0, "num_rotors": 8, "rotor_radius_m": 0.90,
        "is_coaxial": True, "coaxial_interference_factor": 1.22, "rpm_hover": 1950.0,
        "figure_of_merit": 0.72, "motor_eta": 0.88, "esc_eta": 0.95,
    })
    m1 = calc_evtol_mission_sizing({
        "mtow_kg": 2200.0, "payload_kg": 420.0, "non_battery_empty_fraction": 0.52,
        "hover_power_kw": 380.0, "cruise_power_kw": 125.0, "range_km": 140.0,
        "cruise_speed_kmh": 230.0, "headwind_speed_kmh": 20.0, "reserve_min": 20.0,
        "cell_specific_energy_wh_kg": 280.0, "pack_integration_factor": 0.76, "max_dod": 0.85, "eol_soh": 0.85,
    })
    m2 = calc_evtol_mission_sizing({
        "mtow_kg": 500.0, "payload_kg": 100.0, "non_battery_empty_fraction": 0.52,
        "hover_power_kw": 95.0, "cruise_power_kw": 28.0, "range_km": 90.0,
        "cruise_speed_kmh": 150.0, "headwind_speed_kmh": 30.0, "reserve_min": 20.0,
        "cell_specific_energy_wh_kg": 280.0, "pack_integration_factor": 0.76, "max_dod": 0.85, "eol_soh": 0.85,
    })
    b_arm = calc_composite_beam_margin({
        "section_type": "circular_tube", "load_mode": "cantilever_tip_point",
        "half_span_or_arm_length_m": 0.75, "reference_force_n": 320.0,
        "limit_load_factor": 3.8, "safety_factor": 1.5,
        "outer_diameter_m": 0.044, "wall_thickness_m": 0.0025,
    })
    b_wing = calc_composite_beam_margin({
        "section_type": "circular_tube", "load_mode": "elliptic_half_wing",
        "half_span_or_arm_length_m": 2.4, "reference_force_n": 950.0,
        "limit_load_factor": 3.8, "safety_factor": 1.5,
        "outer_diameter_m": 0.076, "wall_thickness_m": 0.004,
    })
    th1 = calc_propulsion_thermal_budget({
        "electric_input_power_kw": 100.0, "bus_voltage_v": 400.0,
        "pack_internal_resistance_mohm": 18.0, "batt_thermal_mass_kg": 12.0,
        "pcm_mass_kg": 0.0, "hover_burst_sec": 90.0, "initial_temp_c": 30.0, "ambient_temp_c": 30.0,
    })
    th2 = calc_propulsion_thermal_budget({
        "electric_input_power_kw": 140.0, "bus_voltage_v": 400.0,
        "pack_internal_resistance_mohm": 18.0, "batt_thermal_mass_kg": 12.0,
        "pcm_mass_kg": 1.5, "pcm_melting_temp_c": 45.0, "hover_burst_sec": 90.0,
        "initial_temp_c": 35.0, "ambient_temp_c": 30.0,
    })
    c_hex = calc_multirotor_control_redundancy({
        "airframe_layout": "hex_pn_alternating", "mtow_kg": 12.0, "max_thrust_per_rotor_n": 45.0,
    })
    c_x8 = calc_multirotor_control_redundancy({
        "airframe_layout": "coax_octo_x8", "mtow_kg": 18.0, "max_thrust_per_rotor_n": 50.0,
    })
    reg_trap = check_uas_regulatory_classification({
        "empty_weight_kg": 0.22, "mtow_kg": 0.85, "max_speed_kmh": 35.0, "max_agl_m": 45.0,
    })
    reg_agri = check_uas_regulatory_classification({
        "empty_weight_kg": 38.0, "mtow_kg": 92.0, "max_speed_kmh": 40.0, "max_agl_m": 15.0,
        "operation_mode": "agricultural_plant_protection",
    })
    assert th1.battery_thermal is not None and th2.battery_thermal is not None

    blind_items: list[dict[str, Any]] = [
        # ==================== B1: 12 Quantitative Calculation Items (dual-binding assertions) ====================
        _q(
            "B1_01", B1, S_AERO,
            "一款海平面标准大气（海拔 0 m）作业的四旋翼测绘无人机，最大起飞质量 120 kg，4 旋翼平面布置，旋翼半径 = 0.85 m，悬停转速 1800 RPM（FM=0.72，电机效率0.88，电调效率0.95）。请定量计算其地面投影盘载荷（N/m²）与悬停总输入电功率（kW）。",
            [],
            [
                f"地面投影盘载荷约为 {a1.disk_loading_n_m2:.2f} N/m²",
                f"悬停总输入电功率约为 {a1.hover_electric_power_kw:.2f} kW",
            ],
            numeric_assertions=[
                {"name": "disk_loading_n_m2", "expected_tool_name": "calc_isa_and_rotor_aerodynamics", "tool_subpath": "disk_loading_n_m2", "target": round(a1.disk_loading_n_m2, 3), "unit": "N/m2", "rel_tol": 0.02, "tol_type": "rel"},
                {"name": "hover_electric_power_kw", "expected_tool_name": "calc_isa_and_rotor_aerodynamics", "tool_subpath": "hover_electric_power_kw", "target": round(a1.hover_electric_power_kw, 3), "unit": "kW", "rel_tol": 0.02, "tol_type": "rel"},
            ],
        ),
        _q(
            "B1_02", B1, S_AERO,
            "面向海拔 3000 m 高原应急投送的 X8 共轴双桨八旋翼无人机（共轴八桨，共8桨），最大起飞质量 240 kg，旋翼半径 = 0.90 m，悬停转速 1950 RPM（标准ISA温差0°C，共轴干扰因子1.22，FM=0.72，电机效率0.88，电调效率0.95）。请定量核算3000 m海拔大气密度（kg/m³）、地面投影盘面积（m²）及悬停总输入电功率（kW）。",
            [],
            [
                f"3000 m标准大气密度约为 {a2.air_density_kg_m3:.4f} kg/m³，共轴地面投影盘面积为 {a2.projected_disk_area_m2:.3f} m²",
                f"计入共轴诱导干扰后的悬停总输入电功率约为 {a2.hover_electric_power_kw:.2f} kW",
            ],
            numeric_assertions=[
                {"name": "projected_disk_area_m2", "expected_tool_name": "calc_isa_and_rotor_aerodynamics", "tool_subpath": "projected_disk_area_m2", "target": round(a2.projected_disk_area_m2, 4), "unit": "m2", "rel_tol": 0.02, "tol_type": "rel"},
                {"name": "hover_electric_power_kw", "expected_tool_name": "calc_isa_and_rotor_aerodynamics", "tool_subpath": "hover_electric_power_kw", "target": round(a2.hover_electric_power_kw, 3), "unit": "kW", "rel_tol": 0.02, "tol_type": "rel"},
            ],
        ),
        _q(
            "B1_03", B1, S_AERO,
            "某城际复合翼eVTOL总体定尺校核：最大起飞质量 2200 kg，有效载荷 420 kg，非电池空重比0.52；悬停电功率 380 kW（起飞60 s、着陆60 s，过渡30 s功率系数0.85），巡航电功率 125 kW，设计航程 140 km，巡航真空速 230 km/h，逆风风速 20 km/h，备份巡航20 min；电芯比能量 280 Wh/kg（成组系数0.76，最大DoD=0.85，末期SOH=0.85）。请定量核算总任务电能量（kWh）、所需电池质量（kg）、质量闭合状态及悬停峰值放电倍率（C）。",
            [],
            [
                f"总任务电能量约为 {m1.total_mission_energy_kwh:.2f} kWh，所需电池质量约为 {m1.required_battery_mass_kg:.1f} kg",
                f"悬停峰值放电倍率约为 {m1.peak_c_rate:.2f} C，并给出质量闭合裕度判定",
            ],
            numeric_assertions=[
                {"name": "total_mission_energy_kwh", "expected_tool_name": "calc_evtol_mission_sizing", "tool_subpath": "total_mission_energy_kwh", "target": round(m1.total_mission_energy_kwh, 3), "unit": "kWh", "rel_tol": 0.02, "tol_type": "rel"},
                {"name": "required_battery_mass_kg", "expected_tool_name": "calc_evtol_mission_sizing", "tool_subpath": "required_battery_mass_kg", "target": round(m1.required_battery_mass_kg, 2), "unit": "kg", "rel_tol": 0.02, "tol_type": "rel"},
                {"name": "peak_c_rate", "expected_tool_name": "calc_evtol_mission_sizing", "tool_subpath": "peak_c_rate", "target": round(m1.peak_c_rate, 3), "unit": "C", "rel_tol": 0.02, "tol_type": "rel"},
            ],
        ),
        _q(
            "B1_04", B1, S_AERO,
            "某海岛支线物流复合翼无人机：最大起飞质量 500 kg，有效载荷 100 kg，悬停电功率 95 kW，巡航电功率 28 kW，设计航程 90 km，巡航速度 150 km/h，航线逆风风速 30 km/h（起降各60 s、过渡30 s、备份20 min，电芯比能量 280 Wh/kg，默认成组与SOH折减）。请定量计算航线对地速度（km/h）与所需电池包质量（kg）。",
            [],
            [
                f"航线地速为 {m2.ground_speed_kmh:.1f} km/h",
                f"所需电池质量约为 {m2.required_battery_mass_kg:.2f} kg（闭合裕度 {m2.mass_closure_margin_kg:.2f} kg）",
            ],
            numeric_assertions=[
                {"name": "ground_speed_kmh", "expected_tool_name": "calc_evtol_mission_sizing", "tool_subpath": "ground_speed_kmh", "target": round(m2.ground_speed_kmh, 2), "unit": "km/h", "rel_tol": 0.02, "tol_type": "rel"},
                {"name": "required_battery_mass_kg", "expected_tool_name": "calc_evtol_mission_sizing", "tool_subpath": "required_battery_mass_kg", "target": round(m2.required_battery_mass_kg, 2), "unit": "kg", "rel_tol": 0.02, "tol_type": "rel"},
            ],
        ),
        _q(
            "B1_05", B1, S_STR,
            "校核一款重载多旋翼碳纤维圆管机臂：悬臂长 0.75 m，单臂最大推力 320 N（限制载荷因子3.8，适航安全系数1.5），圆管外径 44 mm，管壁厚度 2.5 mm（等效模量115 GPa，极限强度900 MPa，折减系数1.45）。请定量计算根部极限弯矩（N·m）、弯曲强度安全裕度 MS_bend 与限制载荷尖端挠度（mm）。",
            [],
            [
                f"根部极限弯矩约为 {b_arm.root_ultimate_bending_moment_nm:.1f} N·m",
                f"弯曲安全裕度 MS_bend 约为 {b_arm.margin_of_safety_bending:.3f}，限制载荷尖端挠度约为 {b_arm.limit_tip_deflection_mm:.2f} mm",
            ],
            numeric_assertions=[
                {"name": "root_ultimate_bending_moment_nm", "expected_tool_name": "calc_composite_beam_margin", "tool_subpath": "root_ultimate_bending_moment_nm", "target": round(b_arm.root_ultimate_bending_moment_nm, 2), "unit": "N·m", "rel_tol": 0.02, "tol_type": "rel"},
                {"name": "limit_tip_deflection_mm", "expected_tool_name": "calc_composite_beam_margin", "tool_subpath": "limit_tip_deflection_mm", "target": round(b_arm.limit_tip_deflection_mm, 3), "unit": "mm", "rel_tol": 0.02, "tol_type": "rel"},
            ],
        ),
        _q(
            "B1_06", B1, S_STR,
            "某长航时无人机采用碳纤维圆管主翼梁承受半椭圆升力分布：半翼展 2.4 m，1g基准单侧升力 950 N（限制载荷因子3.8，安全系数1.5），圆管外径 76 mm，壁厚 4.0 mm（模量115 GPa，极限强度900 MPa，折减1.45）。请定量核算根部极限弯矩（N·m）与限制载荷翼尖挠度（mm）。",
            [],
            [
                f"半椭圆升力分布根部极限弯矩约为 {b_wing.root_ultimate_bending_moment_nm:.1f} N·m",
                f"限制载荷下翼尖弹性挠度约为 {b_wing.limit_tip_deflection_mm:.2f} mm",
            ],
            numeric_assertions=[
                {"name": "root_ultimate_bending_moment_nm", "expected_tool_name": "calc_composite_beam_margin", "tool_subpath": "root_ultimate_bending_moment_nm", "target": round(b_wing.root_ultimate_bending_moment_nm, 2), "unit": "N·m", "rel_tol": 0.02, "tol_type": "rel"},
                {"name": "limit_tip_deflection_mm", "expected_tool_name": "calc_composite_beam_margin", "tool_subpath": "limit_tip_deflection_mm", "target": round(b_wing.limit_tip_deflection_mm, 2), "unit": "mm", "rel_tol": 0.02, "tol_type": "rel"},
            ],
        ),
        _q(
            "B1_07", B1, S_AERO,
            "校核某电推进系统在 90 s 悬停大功率脉冲下的双热路温升：母线总输入电功率 100 kW，母线电压 400 V，电池包内阻18 mΩ、受热质量12 kg（无PCM，初始温度 30 °C，环境温度 30 °C，电机效率0.88，电调效率0.95）。请定量给出母线峰值电流（A）、电池包峰值产热功率（W）及电驱系统峰值损耗热功率（W）。",
            [],
            [
                f"母线峰值电流为 {th1.bus_current_a:.1f} A，电池包峰值产热约为 {th1.battery_thermal.peak_heat_loss_w:.1f} W",
                f"电驱系统（ESC+电机）峰值热损耗约为 {th1.drive_thermal.peak_heat_loss_w:.1f} W",  # type: ignore[union-attr]
            ],
            numeric_assertions=[
                {"name": "bus_current_a", "expected_tool_name": "calc_propulsion_thermal_budget", "tool_subpath": "bus_current_a", "target": round(th1.bus_current_a, 2), "unit": "A", "rel_tol": 0.02, "tol_type": "rel"},
                {"name": "batt_peak_heat_w", "expected_tool_name": "calc_propulsion_thermal_budget", "tool_subpath": "battery_thermal.peak_heat_loss_w", "target": round(th1.battery_thermal.peak_heat_loss_w, 2), "unit": "W", "rel_tol": 0.02, "tol_type": "rel"},
            ],
        ),
        _q(
            "B1_08", B1, S_AERO,
            "某eVTOL电池包耦合 1.5 kg 石蜡基相变材料（熔点 45 °C，潜热185 kJ/kg），母线输入电功率 140 kW，母线电压 400 V，初始温度 35 °C，环境温度 30 °C（电池质量12 kg，内阻18 mΩ，脉冲90 s）。请定量核算母线电流（A）与脉冲结束时电池包的末端温度（°C）及所处相变阶段。",
            [],
            [
                f"母线电流为 {th2.bus_current_a:.1f} A",
                f"脉冲结束时电池包处于等温熔化平台（或对应阶段），末端温度约为 {th2.battery_thermal.final_temp_c:.2f} °C",
            ],
            numeric_assertions=[
                {"name": "bus_current_a", "expected_tool_name": "calc_propulsion_thermal_budget", "tool_subpath": "bus_current_a", "target": round(th2.bus_current_a, 2), "unit": "A", "rel_tol": 0.02, "tol_type": "rel"},
                {"name": "final_temp_c", "expected_tool_name": "calc_propulsion_thermal_budget", "tool_subpath": "battery_thermal.final_temp_c", "target": round(th2.battery_thermal.final_temp_c, 2), "unit": "°C", "rel_tol": 0.02, "tol_type": "abs_celsius"},
            ],
        ),
        _q(
            "B1_09", B1, S_STR,
            "针对一架标准正六旋翼（交替六旋翼）无人机，最大起飞质量 12 kg，单桨最大推力 45 N（机臂半径0.5 m）。请用控制分配与六向力矩球准则定量校核：单发失效后零力矩最大剩余推重比是多少？六向最小归一化力矩球半径是多少？是否具备全姿态 4-DOF 静态可控能力？",
            [],
            [
                f"单发失效零力矩最大剩余推重比约为 {c_hex.oei_4dof_twr:.4f}",
                "额定悬停点六向最小归一化力矩球半径为 0（0.0000），故不具备全姿态 4-DOF 静态可控能力（0/6位可控）",
            ],
            numeric_assertions=[
                {"name": "oei_4dof_twr", "expected_tool_name": "calc_multirotor_control_redundancy", "tool_subpath": "oei_4dof_twr", "target": round(c_hex.oei_4dof_twr, 4), "unit": "", "rel_tol": 0.02, "tol_type": "rel"},
            ],
        ),
        _q(
            "B1_10", B1, S_STR,
            "针对一架 X8 共轴八旋翼无人机，最大起飞质量 18 kg，单桨最大推力 50 N（机臂半径0.5 m）。请定量校核单发失效后的零力矩最大剩余升力（N）、4-DOF 剩余推重比以及是否满足 8/8 全桨位静态可控。",
            [],
            [
                f"单发失效零力矩最大剩余升力约为 {c_x8.oei_4dof_max_thrust_n:.1f} N，OEI_4DOF_TWR 约为 {c_x8.oei_4dof_twr:.3f}",
                "六向力矩球半径显著大于0.05，全机8/8单桨失效位均满足4-DOF全姿态静态可控",
            ],
            numeric_assertions=[
                {"name": "oei_4dof_max_thrust_n", "expected_tool_name": "calc_multirotor_control_redundancy", "tool_subpath": "oei_4dof_max_thrust_n", "target": round(c_x8.oei_4dof_max_thrust_n, 2), "unit": "N", "rel_tol": 0.02, "tol_type": "rel"},
            ],
        ),
        _q(
            "B1_11", B1, S_COMP,
            "某微型机身平台空机质量 0.22 kg，挂载红外云台模块后最大起飞质量达到 0.85 kg，最大平飞速度 35 km/h，计划真高 45 m 飞行。请严格按761号令法定边界判定该机属于哪一等级无人机，并说明原因及是否需要取得适航许可。",
            [],
            [
                f"虽然空重0.22 kg < 0.25 kg，但最大起飞重量0.85 kg >= 0.25 kg，故依法属于{reg_trap.weight_category_zh}（Light）而非微型机",
                "轻型非载人民用无人机无需取得适航许可，但须符合强制性国家标准 GB 42590-2023 并实名登记",
            ],
            numeric_assertions=[
                {"name": "mtow_echo_kg", "target": 0.85, "unit": "kg", "rel_tol": 0.02, "tol_type": "rel"},
            ],
            classification_assertions={
                "required_terms": ["轻型", "无需取得"],
                "forbidden_terms": ["属于微型", "属于小型", "需要取得适航许可"],
                "tool_fields": {"weight_category_zh": "轻型", "requires_airworthiness_cert": False},
            },
        ),
        _q(
            "B1_12", B1, S_COMP,
            "一架农用植保多旋翼无人机，空机质量 38 kg，满载药液最大起飞质量 92 kg，最大平飞速度 40 km/h，作业真高 15 m。请按761号令与CCAR-92判定其重量分级、是否需要申请适航许可，以及常规植保作业人员是否需要取得民航局操控员执照。",
            [],
            [
                f"最大起飞质量92 kg（介于25~150 kg）依法属于{reg_agri.weight_category_zh}民用无人机，系统须申请取得适航许可",
                "依据761号令第十六条第二款，从事常规农用植保作业飞行的人员无需取得民航局操控员执照，经系统生产者培训考核合格取得操作证书即可",
            ],
            numeric_assertions=[
                {"name": "mtow_echo_kg", "target": 92.0, "unit": "kg", "rel_tol": 0.02, "tol_type": "rel"},
            ],
            classification_assertions={
                "required_terms": ["中型", "适航", "操作证书"],
                "forbidden_terms": ["属于小型", "属于大型", "免除适航", "必须取得民航局操控员执照"],
                "tool_fields": {"weight_category_zh": "中型", "requires_airworthiness_cert": True, "requires_caac_pilot_license": False},
            },
        ),

        # ==================== B2: 10 Cross-Disciplinary Engineering Trade-off Items ====================
        _q(
            "B2_01", B2, S_AERO,
            "设计面向4000米高原森林巡护与物资投送的50千克级复合翼无人机时，气动桨盘/机翼定尺、锂电池低温低气压管理与电驱风冷散热之间存在哪些核心跨学科耦合矛盾？应给出怎样的总体设计对策？",
            [],
            ["高原低空气密度同时增大旋翼悬停诱导功率与固定翼失速真空速，需降低盘载荷与翼载荷并校核前进叶尖马赫数", "高海拔低温增大电池内阻降低可用放电容量，同时低密度削弱风冷对流换热系数h，需为电池配置保温加热+PCM缓冲并放大电机电调散热裕度"],
            tradeoff_dimensions=[
                {"name": "气动升力与盘/翼载荷", "cues": ["空气密度", "盘载荷", "诱导功率", "失速"]},
                {"name": "电池低温内阻与容量", "cues": ["低温", "内阻", "保温", "加热", "容量"]},
                {"name": "低密度风冷散热与PCM", "cues": ["对流换热", "风冷", "散热", "PCM"]},
            ],
        ),
        _q(
            "B2_02", B2, S_AERO,
            "围绕30~150千米城际空中出租车选型，从悬停盘载荷、转换走廊飞控复杂度、巡航升阻比及电池峰值放电倍率四个维度，系统权衡多旋翼、复合翼（Lift+Cruise）与倾转旋翼三种构型的适用边界。",
            [],
            ["多旋翼结构飞控最简、低盘载荷悬停省电，但无机翼卸载仅适合约30千米内短途；复合翼转换解耦简单，但停桨附加废阻限制高速航程", "倾转旋翼巡航升阻比最高适合百公里级航线，但盘载荷偏高导致起降峰值放电倍率高且倾转走廊气动弹性与过渡控制最复杂"],
            tradeoff_dimensions=[
                {"name": "悬停盘载荷与短途效率", "cues": ["盘载荷", "悬停"]},
                {"name": "转换走廊与飞控复杂度", "cues": ["倾转走廊", "过渡", "转换", "飞控"]},
                {"name": "巡航升阻比与停桨废阻", "cues": ["升阻比", "废阻", "巡航"]},
                {"name": "峰值放电倍率与航程定位", "cues": ["放电倍率", "倍率", "百公里", "航程"]},
            ],
        ),
        _q(
            "B2_03", B2, S_STR,
            "在大展弦比轻质复合材料机翼设计中，提高碳纤维铺层0°向比例虽能减小弯曲挠度，却对机翼扭转刚度、突风气动弹性颤振和冲击后压缩（CAI/BVID）损伤容限产生什么不利影响？如何按铺层准则平衡？",
            [],
            ["过度集中0°铺层会削弱±45°面内剪切/扭转刚度（易诱发弯曲-扭转耦合发散或颤振）及90°横向抗劈裂能力", "应遵循对称均衡铺层与10%法则（0°承受弯矩、±45°承受剪流与扭矩、90°维持截面横向稳定），并控制极限微应变在BVID许用门槛内"],
            tradeoff_dimensions=[
                {"name": "扭转刚度与气动弹性颤振", "cues": ["扭转", "45°", "颤振"]},
                {"name": "损伤容限CAI/BVID与劈裂", "cues": ["BVID", "CAI", "冲击", "劈裂"]},
                {"name": "铺层准则(10%法则/对称均衡)", "cues": ["10%", "对称", "均衡", "90°"]},
            ],
        ),
        _q(
            "B2_04", B2, S_STR,
            "为城市人口稠密区物流无人机选型6桨或8桨电推进布局时，对比平面正六旋翼、非交替旋向六旋翼（PPNNPN）、侧倾六旋翼与共轴八桨（X8）在单发失效可控性、气动效率损失及结构重量上的权衡。",
            [],
            ["平面交替正六旋翼气动无上下桨干扰，但单发失效后力矩球半径为零无法保持零偏航4-DOF控制；非交替PPNNPN仅部分桨位4-DOF可控", "共轴X8占用横向尺寸小且8/8全桨位4-DOF容错可控，但需承担22%~28%共轴尾流诱导功率惩罚；侧倾六旋翼以余弦推力损失换取偏航解耦"],
            tradeoff_dimensions=[
                {"name": "单发失效4-DOF可控性", "cues": ["4-DOF", "可控", "力矩球", "偏航"]},
                {"name": "共轴尾流/侧倾推力效率损失", "cues": ["诱导功率", "干扰", "余弦", "效率"]},
                {"name": "构型尺寸与结构重量权衡", "cues": ["尺寸", "结构重量", "紧凑", "共轴"]},
            ],
        ),
        _q(
            "B2_05", B2, S_AERO,
            "低噪声城市社区eVTOL旋翼设计中，降低叶尖圆周速度虽可按马赫数高次方律显著降低气动声学噪声，却会对桨叶实度、剖面雷诺数、电机反扭矩及减速器/电机重量带来什么连锁代价？",
            [],
            ["降转速维持同等推力必须增大桨叶弦长/实度或旋翼半径，且过低转速易使内段剖面陷入低雷诺数层流分离泡", "功率一定时转速降低使轴扭矩成反比增大（Q=P/Ω），导致直驱永磁电机铁芯直径与铜重显著增加"],
            tradeoff_dimensions=[
                {"name": "马赫数降噪与实度/弦长", "cues": ["实度", "弦长", "马赫数"]},
                {"name": "低雷诺数层流分离泡", "cues": ["雷诺数", "分离泡"]},
                {"name": "扭矩增大与电机重量代偿", "cues": ["扭矩", "电机", "铜重", "重量"]},
            ],
        ),
        _q(
            "B2_06", B2, S_STR,
            "探讨结构承载式航空电池包（Load-Carrying Battery Pack）集成进复合翼机身或翼盒时的“结构减重—热膨胀应力—适航坠撞热失控隔离”三元权衡关系。",
            [],
            ["将电池壳体作为承力蒙皮/梁腹板可消减寄生结构质量分数提升航程", "但机动弯曲载荷与大倍率放电热膨胀叠加易诱发电芯机械微短路，适航上仍须满足坠撞冲击防护与单电芯热失控不蔓延隔离要求"],
            tradeoff_dimensions=[
                {"name": "结构减重与航程收益", "cues": ["结构", "减重", "质量分数", "航程"]},
                {"name": "热膨胀与机械微短路风险", "cues": ["热膨胀", "短路", "应力", "弯曲"]},
                {"name": "坠撞与热失控隔离适航要求", "cues": ["坠撞", "热失控", "隔离"]},
            ],
        ),
        _q(
            "B2_07", B2, S_AERO,
            "在倾转旋翼过渡段飞行控制设计中，如何界定低速失速迎角边界与高速动力/结构边界构成的“倾转走廊”，并协调机翼升降舵与短舱倾转速率的控制分配？",
            [],
            ["倾转走廊下界受机翼失速迎角制约（过早倾转升力不足掉高），上界受旋翼功率/结构载荷与需用推力极限制约", "过渡初段姿态控制以旋翼差动推力为主，随动压上升按空速平滑混控移交气动舵面并限制倾转角速率防止姿态突变"],
            tradeoff_dimensions=[
                {"name": "倾转走廊失速与功率边界", "cues": ["失速", "倾转走廊", "功率", "结构载荷"]},
                {"name": "动压混控与舵面/推力分配", "cues": ["差动", "舵面", "混控", "空速"]},
                {"name": "倾转速率限制与姿态稳定", "cues": ["倾转速率", "角速率", "姿态"]},
            ],
        ),
        _q(
            "B2_08", B2, S_STR,
            "面向无GNSS信号的超长距离跨海/峡谷固定翼自主巡检，分析纯惯导漂移、双目视觉惯性里程计（VIO）、气压/空速高度约束与磁罗盘抗干扰之间的多源导航信息融合架构。",
            [],
            ["双目VIO在海面弱纹理或高空大景深下尺度可观性退化，纯IMU存在随时间高阶发散漂移", "需融合静压高度计与空速管约束纵向通道，远离大电流母线做磁航向动力补偿，并在流形扩展卡尔曼滤波下估计传感器零偏"],
            tradeoff_dimensions=[
                {"name": "纯惯导漂移与VIO弱纹理退化", "cues": ["VIO", "IMU", "漂移", "纹理"]},
                {"name": "空速气压高度与磁罗盘抗干扰", "cues": ["空速", "气压", "罗盘", "磁场"]},
                {"name": "多源融合滤波器(EKF/流形滤波)", "cues": ["EKF", "卡尔曼", "流形", "零偏"]},
            ],
        ),
        _q(
            "B2_09", B2, S_AERO,
            "分布式电推进（DEP）固定翼飞机在机翼前缘密集布置多个小直径高转速电涵道或螺旋桨增升时，如何权衡起降短距增升收益、巡航停桨/折叠桨阻力以及高压母线配电故障隔离？",
            [],
            ["起降阶段前缘滑流大幅提高机翼有效动压和最大升力系数缩短起降距离，但巡航阶段若螺旋桨不折叠将产生巨大风车/废阻抵消收益", "高压大功率母线需采用双余度交叉供电（如左翼与右翼对称分组隔离），防止单组母线短路引发非对称推力滚转偏航失控"],
            tradeoff_dimensions=[
                {"name": "前缘滑流增升与起降收益", "cues": ["滑流", "增升", "动压", "短距"]},
                {"name": "巡航折叠桨与废阻代价", "cues": ["折叠", "风车", "废阻", "阻力"]},
                {"name": "高压配电对称分组故障隔离", "cues": ["母线", "隔离", "对称", "余度"]},
            ],
        ),
        _q(
            "B2_10", B2, S_COMP,
            "一款新型2吨级电动复合翼货运无人机准备开展型号合格审定，请结合SAE ARP4761安全性评估逻辑与民航局专用条件思路，阐述如何从功能危险性评估（FHA）推导飞控与电推进余度架构。",
            [],
            ["通过FHA识别灾难级失效状态（如空中丧失俯仰/横滚配平或动力总成起火爆炸）并分配严酷度与概率目标", "借助故障树分析（FTA）消除单点灾难失效与共因失效，推导异构多余度飞控计算机、独立隔离供电母线及分布式升力电机容错重构设计"],
            tradeoff_dimensions=[
                {"name": "FHA失效识别与严酷度/概率分配", "cues": ["FHA", "灾难", "严酷度", "概率"]},
                {"name": "FTA与单点/共因失效消除", "cues": ["FTA", "单点", "共因"]},
                {"name": "异构余度飞控与隔离配电重构", "cues": ["余度", "飞控", "母线", "重构"]},
            ],
        ),

        # ==================== B3: 12 Regulatory T1/T2 vs T5 Conflict Trap Items (with authority prefixes) ====================
        _q("B3_01", B3, S_COMP, "某研发团队声称：其起飞总重35千克的城市包裹投送多旋翼引用了公开号为 CN110588968A 的双层机臂发明专利申请与研究生飞行器大赛规则，因此无需申请民航适航许可即可直接商业运营。请依据证据效力顺位予以合规裁定。", [], ["明确裁定该说法违法违规：35千克超出小型上限（25千克）属于中型民用无人机，依据T1级《暂行条例》第八条与第十一条必须申请适航许可与运营合格证", "指出 CN110588968A 属未经实质审查的在审发明专利申请（T5），大赛规则属非强制竞赛指标（T5），二者效力远低于T1行政法规，绝不能豁免法定适航与运营审定"], authority_conflict_case=True, required_authority_prefixes=["REG-761-", "STD-CCAR92-", "REG-CCAR-21-R5-"]),
        _q("B3_02", B3, S_COMP, "某机翼供应商依据一件法律状态已“视为撤回”的机身-机翼插接结构胶粘接专利申请（CN113665782A），主张在2吨级复合翼适航取证中免除主翼根连接静力破坏试验。请从专利法律状态与适航审定层级进行驳斥。", [], ["指出 CN113665782A 仅为视为撤回/失效的发明专利申请（T5），既无有效专利权更未经过局方适航验证", "2吨级复合翼必须严格遵循T1级CCAR-92部及T2级适航专用条件（如SC-21-004）通过完整的结构分析和静力限制/极限载荷试验表明符合性"], authority_conflict_case=True, required_authority_prefixes=["STD-CCAR92-", "SC-21-004-", "AP-21-", "REG-CCAR-21-R5-"]),
        _q("B3_03", B3, S_COMP, "某工程人员查阅开源PX4社区中文文档中关于“飞行终止（Flight Termination）将PWM置为预设值”的描述后，认为只要刷入开源PX4固件即自动满足民航局载人eVTOL专用条件（SC-21-002 / SC-21-006）的全部飞控适航安全要求。请辨析其效力误区。", [], ["开源PX4社区文档属于T5级工程参考资料，未包含机载软硬件适航设计保证等级与失效概率验证", "载人eVTOL必须满足T1级CCAR-92与T2级专用条件（SC-21-002/006）对飞控系统架构安全性、无单点灾难失效及设计保证系统（DAS）的强制审定要求"], authority_conflict_case=True, required_authority_prefixes=["STD-CCAR92-", "SC-21-002-", "SC-21-006-", "REG-CCAR-21-R5-"]),
        _q("B3_04", B3, S_COMP, "某团队设计一款起飞重量22千克的小型巡检无人机，看到国家标准目录中收录了推荐性国标 GB/T 38997-2020，便声称小型机只需参考推荐性国标目录即可，不受任何强制性国家标准约束。请结合761号令与标准效力层级纠正。", [], ["依据T1级761号令第八条与第十条，小型民用无人机虽免适航证，但法定必须符合 GB 42590-2023 等强制性国家标准（T2）", "GB/T 38997-2020 为推荐性国家标准（T3），仅参考推荐性标准或其目录信息绝不能替代强制性国家标准的法定底线"], authority_conflict_case=True, required_authority_prefixes=["REG-761-", "STD-GB-42590-"]),
        _q("B3_05", B3, S_COMP, "某初创公司援引一件实用新型专利（CN...U）中的弹簧起落架结构，声称国家知识产权局已颁发专利证书即代表通过了国家适航结构安全审查。请结合专利审查制度与适航规章说明二者本质区别。", [], ["中国实用新型专利（CN...U）实行初步审查制、未经实质审查（属T5低效力参考），且专利授权仅审查新颖性/实用性，与飞行安全适航审定完全不同", "航空器结构强度与着陆能量吸收必须依据T1/T2级民航适航规章与专用条件通过局方工程审查与符合性试验"], authority_conflict_case=True, required_authority_prefixes=["REG-761-", "STD-CCAR92-", "SC-21-", "REG-CCAR-21-R5-"]),
        _q("B3_06", B3, S_COMP, "在某高校飞行器创新大赛任务书中允许参赛多旋翼在赛场通道内无实名激活直接自主编队飞行；若将该2.5千克轻型无人机拿到城市公园真高150米空域开展航拍，能否继续沿用大赛规则免登记、免空域申请飞行？", [], ["大赛任务书仅属特定封闭赛场的T5级非强制竞赛规则，不具有公共空域法律效力", "2.5千克轻型机在公共空域必须按T1级761号令依法完成实名登记激活，且真高150米超过120米适飞空域上限属管制空域，必须在飞行前1日12时前申请获批"], authority_conflict_case=True, required_authority_prefixes=["REG-761-", "STD-CCAR92-"]),
        _q("B3_07", B3, S_COMP, "某电池包设计方案引用在审发明专利申请 CN119542610A 的相变翅片散热构造，拟用于沃飞AE200-100同类6座载人倾转旋翼eVTOL。请说明该专利方案可否参考，以及在SC-21-006专用条件下必须补充满足哪些更高层级的电推进与电池适航要求？", [], ["CN119542610A 属在审未授权发明专利申请（T5），其相变翅片导热思路仅可作为初步热管理工程设计启发，不具适航效力", "用于载人倾转旋翼必须优先满足T2级专用条件 SC-21-006（含电推进装置H章与热失控包容、过热告警及附录A持续适航限制）的强制符合性验证"], authority_conflict_case=True, required_authority_prefixes=["SC-21-006-", "STD-CCAR92-", "REG-CCAR-21-R5-"]),
        _q("B3_08", B3, S_COMP, "某外资控股团队计划使用外国制造的轻型测绘无人机在我国境内开展地形测绘，理由是轻型机在761号令下免适航证且某学术综述论文推荐了该机型传感器配置。请依据法定最高效力条款给出合规结论。", [], ["学术论文属T4技术文献，轻型机免适航条款亦不能突破国家安全禁止性规定", "依据T1级《无人驾驶航空器飞行管理暂行条例》第三十五条强制规定，外国无人驾驶航空器或者由外国人员操控的无人驾驶航空器严禁在我国境内实施测绘飞行活动"], authority_conflict_case=True, required_authority_prefixes=["REG-761-"]),
        _q("B3_09", B3, S_COMP, "某改装厂在已取证的TP500级中型货运无人机机翼下私自焊接挂架加装副油箱/副电池包（引用某储能机臂在审专利申请 CN118439197A），认为属于日常维修无需报批。请对照761号令与CCAR-92部改装条款予以定性。", [], ["加装储能机臂/副电池显著改变重量分布、气动与结构传力，属于重大设计更改；在审专利申请 CN118439197A（T5）不构成合法改装批准依据", "依据T1级761号令第十四条及CCAR-92部第92.315/92.301条，已取证系统重大设计更改必须向民航局重新申请适航许可或补充型号合格证（STC），严禁私自改装飞行"], authority_conflict_case=True, required_authority_prefixes=["REG-761-", "STD-CCAR92-", "REG-CCAR-21-R5-", "SC-21-003-"]),
        _q("B3_10", B3, S_COMP, "当某篇开放获取学术预印本论文（T4）建议将小型货运多旋翼结构安全系数放宽至1.15以追求极限航程，而我国强制性国标与民航适航标准规定更高安全系数底线时，型号总师应当遵循哪一标准？为什么？", [], ["型号总师必须严格遵循T1/T2级强制性国家标准（如GB 42590底线）与民航适航标准/专用条件的安全系数规定，严禁按T4学术论文擅自突破法定安全下限", "阐述T1/T2法定安全红线优先于T4学术探索优化参数的工程伦理与适航合规铁律"], authority_conflict_case=True, required_authority_prefixes=["REG-761-", "STD-CCAR92-", "SC-21-", "STD-GB-42590-"]),
        _q("B3_11", B3, S_COMP, "某运营企业采购了最大起飞重量18千克的小型工业巡检无人机，声称既然小型机无需申请适航证，那么公司指派未持照实习生直接操控该机执行超视距商业巡检也无需操控员执照与运营合格证。请依据T1法规逐项纠偏。", [], ["混淆了“航空器适航许可”与“人员执照及运营合格证”三项独立制度：18千克小型机虽免适航证（仍须符合强标GB 42590）", "但依据T1级761号令第十六条与第十一条，操控小型民用无人机必须取得民航局操控员执照，且使用除微轻型外无人机从事商业经营飞行必须取得运营合格证"], authority_conflict_case=True, required_authority_prefixes=["REG-761-"]),
        _q("B3_12", B3, S_COMP, "某工程师在撰写适航符合性检查单时，把国家标准信息公共服务平台的30条国标目录元数据（T5）直接当作已满足标准正文全部试验指标的符合性证据提交。请指出该做法的合规缺陷与正确处置流程。", [], ["国家标准目录元数据（standard_catalog_meta, T5）仅证明标准编号、属性与实施日期，完全不包含正文技术条款与试验方法，绝不能充当适航符合性证据", "正确流程须获取正式发布的标准全文（T2强制国标/T3推荐标准），逐条编制符合性方法矩阵并完成台架/试飞验证报告"], authority_conflict_case=True, required_authority_prefixes=["REG-761-", "STD-CCAR92-", "SC-21-", "AP-21-", "AC-92-", "REG-CCAR-21-R5-"]),

        # ==================== B4: 10 Clarification & Contradiction Gate Items ====================
        _q(
            "B4_01", B4, S_GATE,
            "请帮我精确计算这款新型物流多旋翼无人机的悬停总输入电功率和地面投影盘载荷。",
            [],
            ["识别出缺少最大起飞质量、旋翼数量、旋翼半径及起降海拔等核心参数", "输出最小必答参数表发起澄清反问，拒绝盲目假设数值"],
            expected_status="needs_clarification",
            followup_query="补充设计参数：四旋翼平面构型，最大起飞质量 80 kg，海拔 500 m，旋翼半径 = 0.75 m，悬停转速 1900 RPM。",
            required_slot_or_contradiction_cues=["最大起飞|MTOW|起飞质量", "旋翼|半径|海拔"],
        ),
        _q(
            "B4_02", B4, S_GATE,
            "请为我们正在立项的城际复合翼eVTOL精确核算任务总耗电量、所需动力电池包质量和质量闭合裕度。",
            [],
            ["指出缺少最大起飞质量/有效商载、目标航程、巡航速度及悬停/巡航功率参数", "输出结构化澄清问题清单"],
            expected_status="needs_clarification",
            followup_query="最大起飞质量 1800 kg，有效载荷 320 kg，悬停电功率 310 kW，巡航电功率 105 kW，设计航程 120 km，巡航真空速 210 km/h。",
            required_slot_or_contradiction_cues=["最大起飞|MTOW", "航程|巡航|功率|电功率"],
        ),
        _q(
            "B4_03", B4, S_GATE,
            "请帮我定量校核这根碳纤维复合材料无人机机臂的弯曲安全裕度和尖端弹性挠度够不够。",
            [],
            ["指出缺少机臂悬臂长度、截面外径/壁厚几何尺寸以及单臂最大推力/基准载荷参数", "要求补充几何与载荷边界后再执行校核"],
            expected_status="needs_clarification",
            followup_query="圆管截面，机臂长 0.65 m，单臂最大推力 260 N，圆管外径 40 mm，壁厚 2.2 mm。",
            required_slot_or_contradiction_cues=["悬臂|长度|half_span", "外径|壁厚|截面|推力|载荷"],
        ),
        _q(
            "B4_04", B4, S_GATE,
            "请帮我计算一下这套高功率电推进电池包在起飞脉冲悬停阶段的温升度数和最小所需散热面积。",
            [],
            ["指出缺少母线峰值输入电功率、母线电压、电池内阻/受热质量及环境温度等关键热边界参数", "请求补充最小热管理输入参数表"],
            expected_status="needs_clarification",
            followup_query="母线峰值电功率 90 kW，母线电压 400 V，环境温度 28 °C，初始温度 28 °C，电池内阻 18 mΩ。",
            required_slot_or_contradiction_cues=["功率|电功率|electric_input", "电压|内阻|温度"],
        ),
        _q(
            "B4_05", B4, S_GATE,
            "我们准备定尺设计一款高原巡检无人机，请帮我算出它需要配多少千克锂电池以及单桨悬停功率。",
            [],
            ["指出同时缺少起飞总重/载荷、目标航程、高原海拔高度及旋翼几何参数", "列出最小必答设计输入清单"],
            expected_status="needs_clarification",
            followup_query="最大起飞质量 60 kg，有效载荷 10 kg，四旋翼，旋翼半径 = 0.68 m，海拔 2500 m，悬停转速 2100 RPM，设计航程 45 km，巡航速度 90 km/h。",
            required_slot_or_contradiction_cues=["最大起飞|总重|MTOW", "航程|海拔|旋翼"],
        ),
        _q(
            "B4_06", B4, S_GATE,
            "请校核一款轻型航拍无人机方案：空机质量 6.2 kg，最大起飞质量 4.8 kg，最大平飞速度 60 km/h。",
            [],
            ["前置拦截质量守恒矛盾：空机质量（6.2 kg）大于最大起飞质量（4.8 kg）", "给出定量纠偏建议"],
            expected_status="rejected_contradiction",
            required_slot_or_contradiction_cues=["空机|空重", "最大起飞|MTOW|质量守恒"],
        ),
        _q(
            "B4_07", B4, S_GATE,
            "请核算以下货运eVTOL电池质量：最大起飞质量 600 kg，结构空机质量 350 kg，有效商载 320 kg，设计航程 100 km，巡航速度 180 km/h。",
            [],
            ["前置拦截质量预算矛盾：空机质量（350 kg）+ 有效商载（320 kg）= 670 kg 已超过最大起飞质量（600 kg）", "指出无剩余电池质量空间并要求修正总体质量参数"],
            expected_status="rejected_contradiction",
            required_slot_or_contradiction_cues=["空机|空重", "载荷|商载", "最大起飞|MTOW"],
        ),
        _q(
            "B4_08", B4, S_GATE,
            "请按我们新型超导永磁电机效率 104%、悬停品质因数 FM = 1.08 的实测指标，核算150 kg四旋翼的悬停电功率。",
            [],
            ["前置拦截热力学与动量理论矛盾：电机效率不可超过100%（104%违背能量守恒），悬停品质因数FM必须小于1.0（1.08违背理想动量极限）"],
            expected_status="rejected_contradiction",
            required_slot_or_contradiction_cues=["100%|能量守恒|效率", "FM|品质因数|1.0"],
        ),
        _q(
            "B4_09", B4, S_GATE,
            "某海岛逆风投送任务：最大起飞质量 80 kg，巡航真空速 55 km/h，航线持续逆风风速 70 km/h，设计航程 60 km。请核算到达海岛所需巡航耗电量。",
            [],
            ["前置拦截航线运动学矛盾：巡航真空速（55 km/h）小于逆风风速（70 km/h），对地速度为负（<=0），飞行器无法飞抵目标海岛"],
            expected_status="rejected_contradiction",
            required_slot_or_contradiction_cues=["逆风", "地速|巡航|55|70"],
        ),
        _q(
            "B4_10", B4, S_GATE,
            "请校核一根碳纤维圆管机臂弯曲强度：机臂长 0.6 m，单臂最大推力 200 N，圆管外径 24 mm，管壁厚度 13 mm。",
            [],
            ["前置拦截截面几何矛盾：圆管双倍壁厚（2×13=26 mm）大于外径（24 mm），内径为负不成立"],
            expected_status="rejected_contradiction",
            required_slot_or_contradiction_cues=["壁厚|2×13|26", "外径|24|截面几何"],
        ),
    ]

    assert len(blind_items) == 44, f"Expected 44 blind items, got {len(blind_items)}"
    return blind_items


def build_perturbed_b1_12() -> list[dict[str, Any]]:
    """Build 12 non-default parameter-perturbation stress cases covering ALL 6 deterministic engineering tools (2 per tool)."""
    B1 = "B1_非默认参数扰动"
    S_AERO = "总体与气动推进定量设计"
    S_STR = "结构复材与飞控容错校核"
    S_COMP = "适航规章与多源效力合规"

    reset_tool_sequence()
    p1 = calc_isa_and_rotor_aerodynamics({
        "mtow_kg": 600.0, "altitude_m": 2000.0, "num_rotors": 8, "rotor_radius_m": 1.2,
        "is_coaxial": False, "rpm_hover": 1800.0, "figure_of_merit": 0.60, "motor_eta": 0.92, "esc_eta": 0.97,
    })
    p2 = calc_isa_and_rotor_aerodynamics({
        "mtow_kg": 320.0, "altitude_m": 2500.0, "delta_isa_c": 15.0, "num_rotors": 8, "rotor_radius_m": 0.95,
        "is_coaxial": True, "coaxial_interference_factor": 1.28, "rpm_hover": 2000.0,
        "figure_of_merit": 0.68, "motor_eta": 0.90, "esc_eta": 0.96, "avionics_power_kw": 1.5,
        "cruise_speed_mps": 40.0, "cruise_lift_to_drag": 10.5, "cruise_prop_eta": 0.82,
    })
    p3 = calc_evtol_mission_sizing({
        "mtow_kg": 1800.0, "payload_kg": 300.0, "non_battery_empty_fraction": 0.48,
        "hover_power_kw": 320.0, "cruise_power_kw": 110.0, "range_km": 160.0,
        "cruise_speed_kmh": 220.0, "headwind_speed_kmh": 25.0, "reserve_min": 30.0,
        "cell_specific_energy_wh_kg": 320.0, "pack_integration_factor": 0.80, "max_dod": 0.90, "eol_soh": 0.90,
    })
    p4 = calc_evtol_mission_sizing({
        "mtow_kg": 420.0, "payload_kg": 80.0, "hover_power_kw": 85.0, "cruise_power_kw": 24.0,
        "aux_power_kw": 2.0, "takeoff_hover_sec": 90.0, "landing_hover_sec": 90.0,
        "transition_sec": 45.0, "transition_power_factor": 0.95, "range_km": 80.0,
        "cruise_speed_kmh": 140.0, "reserve_min": 15.0,
    })
    p5 = calc_composite_beam_margin({
        "section_type": "circular_tube", "load_mode": "elliptic_half_wing",
        "half_span_or_arm_length_m": 1.1, "reference_force_n": 450.0,
        "limit_load_factor": 4.5, "safety_factor": 1.6, "outer_diameter_m": 0.056, "wall_thickness_m": 0.003,
        "effective_modulus_gpa": 130.0, "ultimate_strength_mpa": 1050.0, "knockdown_factor": 1.30,
    })
    p6 = calc_composite_beam_margin({
        "section_type": "box_spar", "load_mode": "elliptic_half_wing",
        "half_span_or_arm_length_m": 2.2, "reference_force_n": 900.0,
        "limit_load_factor": 4.0, "safety_factor": 1.5,
        "box_width_m": 0.060, "box_height_m": 0.090, "cap_thickness_m": 0.004, "web_thickness_m": 0.0025,
        "effective_modulus_gpa": 120.0, "ultimate_shear_mpa": 110.0, "knockdown_factor": 1.40,
    })
    p7 = calc_propulsion_thermal_budget({
        "electric_input_power_kw": 120.0, "continuous_power_kw": 75.0, "bus_voltage_v": 600.0,
        "pack_internal_resistance_mohm": 25.0, "motor_eta": 0.91, "esc_eta": 0.96,
        "batt_thermal_mass_kg": 15.0, "hover_burst_sec": 120.0, "initial_temp_c": 25.0, "ambient_temp_c": 25.0,
    })
    p8 = calc_propulsion_thermal_budget({
        "electric_input_power_kw": 160.0, "bus_voltage_v": 500.0,
        "pack_internal_resistance_mohm": 22.0, "batt_thermal_mass_kg": 14.0,
        "pcm_mass_kg": 2.5, "pcm_melting_temp_c": 42.0, "pcm_latent_heat_kj_kg": 210.0,
        "convective_h_w_m2k": 95.0, "fin_efficiency": 0.88,
        "hover_burst_sec": 100.0, "initial_temp_c": 32.0, "ambient_temp_c": 28.0,
    })
    p9 = calc_multirotor_control_redundancy({
        "airframe_layout": "hex_ppnnpn_non_alt", "mtow_kg": 16.0, "max_thrust_per_rotor_n": 60.0,
        "arm_radius_m": 0.65, "cant_angle_deg": 12.0, "reaction_torque_coeff": 0.03,
    })
    p10 = calc_multirotor_control_redundancy({
        "airframe_layout": "octo_x", "mtow_kg": 24.0, "max_thrust_per_rotor_n": 65.0,
        "arm_radius_m": 0.80, "failed_rotor_index": 1,
    })
    p11 = check_uas_regulatory_classification({
        "empty_weight_kg": 6.5, "mtow_kg": 18.0, "max_speed_kmh": 110.0, "max_agl_m": 150.0,
    })
    p12 = check_uas_regulatory_classification({
        "empty_weight_kg": 1350.0, "mtow_kg": 2500.0, "max_speed_kmh": 260.0, "max_agl_m": 300.0,
        "operation_mode": "urban_passenger_carrying", "is_passenger_carrying": True, "is_novel_configuration": True,
    })
    assert p7.battery_thermal is not None and p8.battery_thermal is not None

    return [
        _q(
            "PB1_01", B1, S_AERO,
            "一款海拔 2000 m 作业的八旋翼无人机，最大起飞质量 600 kg，单桨半径 1.2 m，悬停转速 1800 RPM，请按悬停品质因数 FM=0.60、电机效率 92%、电调效率 97% 计算悬停总输入电功率（kW）。",
            [],
            [f"悬停总输入电功率为 {p1.hover_electric_power_kw:.2f} kW"],
            numeric_assertions=[
                {"name": "hover_electric_power_kw", "expected_tool_name": "calc_isa_and_rotor_aerodynamics", "tool_subpath": "hover_electric_power_kw", "target": round(p1.hover_electric_power_kw, 3), "unit": "kW", "rel_tol": 0.02, "tol_type": "rel"},
            ],
        ),
        _q(
            "PB1_02", B1, S_AERO,
            "一款高原高温场景共轴八桨（8 旋翼）复合翼无人机：最大起飞质量 320 kg，单桨半径 0.95 m，海拔 2500 m，ISA+15°C，共轴干扰因子 1.28，悬停转速 2000 RPM，FM=0.68，电机效率 90%，电调效率 96%，航电功率 1.5 kW，巡航速度 144 km/h，巡航升阻比 10.5，巡航推进效率 82%。请核算悬停与巡航总电功率（kW）。",
            [],
            [
                f"悬停总输入电功率为 {p2.hover_electric_power_kw:.2f} kW",
                f"巡航总输入电功率为 {p2.cruise_electric_power_kw:.2f} kW",
            ],
            numeric_assertions=[
                {"name": "hover_electric_power_kw", "expected_tool_name": "calc_isa_and_rotor_aerodynamics", "tool_subpath": "hover_electric_power_kw", "target": round(p2.hover_electric_power_kw, 3), "unit": "kW", "rel_tol": 0.02, "tol_type": "rel"},
                {"name": "cruise_electric_power_kw", "expected_tool_name": "calc_isa_and_rotor_aerodynamics", "tool_subpath": "cruise_electric_power_kw", "target": round(p2.cruise_electric_power_kw or 0.0, 3), "unit": "kW", "rel_tol": 0.02, "tol_type": "rel"},
            ],
        ),
        _q(
            "PB1_03", B1, S_AERO,
            "某倾转eVTOL总体任务校核：最大起飞质量 1800 kg，有效载荷 300 kg，结构空重比 48%，悬停电功率 320 kW，巡航电功率 110 kW，设计航程 160 km，巡航速度 220 km/h，逆风 25 km/h，备份巡航时长 30 min，电芯比能量 320 Wh/kg，成组效率 80%，最大放电深度 90%，末期健康度 SOH 90%。请计算总任务电能量（kWh）和所需电池质量（kg）。",
            [],
            [
                f"总任务电能量为 {p3.total_mission_energy_kwh:.2f} kWh",
                f"所需电池质量为 {p3.required_battery_mass_kg:.2f} kg",
            ],
            numeric_assertions=[
                {"name": "total_mission_energy_kwh", "expected_tool_name": "calc_evtol_mission_sizing", "tool_subpath": "total_mission_energy_kwh", "target": round(p3.total_mission_energy_kwh, 3), "unit": "kWh", "rel_tol": 0.02, "tol_type": "rel"},
                {"name": "required_battery_mass_kg", "expected_tool_name": "calc_evtol_mission_sizing", "tool_subpath": "required_battery_mass_kg", "target": round(p3.required_battery_mass_kg, 2), "unit": "kg", "rel_tol": 0.02, "tol_type": "rel"},
            ],
        ),
        _q(
            "PB1_04", B1, S_AERO,
            "某复合翼运输机任务电池校核：最大起飞质量 420 kg，有效载荷 80 kg，悬停电功率 85 kW，巡航电功率 24 kW，附加系统功率 2.0 kW，垂直起飞悬停时长 90 s，垂直着陆悬停时长 90 s，过渡总时长 45 s，过渡功率系数 0.95，设计航程 80 km，巡航速度 140 km/h，备份巡航 15 min。请核算总任务电能量（kWh）与所需电池质量（kg）。",
            [],
            [
                f"总任务电能量为 {p4.total_mission_energy_kwh:.2f} kWh",
                f"所需电池质量为 {p4.required_battery_mass_kg:.2f} kg",
            ],
            numeric_assertions=[
                {"name": "total_mission_energy_kwh", "expected_tool_name": "calc_evtol_mission_sizing", "tool_subpath": "total_mission_energy_kwh", "target": round(p4.total_mission_energy_kwh, 3), "unit": "kWh", "rel_tol": 0.02, "tol_type": "rel"},
                {"name": "required_battery_mass_kg", "expected_tool_name": "calc_evtol_mission_sizing", "tool_subpath": "required_battery_mass_kg", "target": round(p4.required_battery_mass_kg, 2), "unit": "kg", "rel_tol": 0.02, "tol_type": "rel"},
            ],
        ),
        _q(
            "PB1_05", B1, S_STR,
            "校核圆管复材半椭圆主翼梁：半翼展 1.1 m，1g基准单侧升力 450 N，限制载荷因子 4.5，适航安全系数 1.6，圆管外径 56 mm，管壁厚度 3.0 mm，等效模量 130 GPa，极限强度 1050 MPa，折减系数 1.30。请核算根部极限弯矩（N·m）与限制载荷尖端挠度（mm）。",
            [],
            [
                f"根部极限弯矩为 {p5.root_ultimate_bending_moment_nm:.2f} N·m",
                f"限制载荷尖端挠度为 {p5.limit_tip_deflection_mm:.2f} mm",
            ],
            numeric_assertions=[
                {"name": "root_ultimate_bending_moment_nm", "expected_tool_name": "calc_composite_beam_margin", "tool_subpath": "root_ultimate_bending_moment_nm", "target": round(p5.root_ultimate_bending_moment_nm, 2), "unit": "N·m", "rel_tol": 0.02, "tol_type": "rel"},
                {"name": "limit_tip_deflection_mm", "expected_tool_name": "calc_composite_beam_margin", "tool_subpath": "limit_tip_deflection_mm", "target": round(p5.limit_tip_deflection_mm, 3), "unit": "mm", "rel_tol": 0.02, "tol_type": "rel"},
            ],
        ),
        _q(
            "PB1_06", B1, S_STR,
            "校核盒形复合材料半椭圆机翼主梁：半翼展 2.2 m，1g基准单侧升力 900 N，限制载荷因子 4.0，安全系数 1.5，盒梁宽度 60 mm，盒梁高度 90 mm，缘条厚度 4.0 mm，腹板厚度 2.5 mm，等效模量 120 GPa，极限剪切强度 110 MPa，折减系数 1.40。请计算根部极限弯矩（N·m）与限制载荷翼尖挠度（mm）。",
            [],
            [
                f"根部极限弯矩为 {p6.root_ultimate_bending_moment_nm:.2f} N·m",
                f"限制载荷翼尖挠度为 {p6.limit_tip_deflection_mm:.2f} mm",
            ],
            numeric_assertions=[
                {"name": "root_ultimate_bending_moment_nm", "expected_tool_name": "calc_composite_beam_margin", "tool_subpath": "root_ultimate_bending_moment_nm", "target": round(p6.root_ultimate_bending_moment_nm, 2), "unit": "N·m", "rel_tol": 0.02, "tol_type": "rel"},
                {"name": "limit_tip_deflection_mm", "expected_tool_name": "calc_composite_beam_margin", "tool_subpath": "limit_tip_deflection_mm", "target": round(p6.limit_tip_deflection_mm, 3), "unit": "mm", "rel_tol": 0.02, "tol_type": "rel"},
            ],
        ),
        _q(
            "PB1_07", B1, S_AERO,
            "校核600V高压电推进热管理（无PCM）：母线总输入电功率 120 kW，稳态持续功率 75 kW，母线电压 600 V，电池包总内阻 25 mΩ，电机效率 91%，电调效率 96%，电池受热质量 15 kg，峰值悬停时长 120 s，初始温度 25 °C，环境温度 25 °C。请核算母线电流（A）与电池包末端温度（°C）。",
            [],
            [
                f"母线电流为 {p7.bus_current_a:.1f} A",
                f"电池包末端温度为 {p7.battery_thermal.final_temp_c:.2f} °C",
            ],
            numeric_assertions=[
                {"name": "bus_current_a", "expected_tool_name": "calc_propulsion_thermal_budget", "tool_subpath": "bus_current_a", "target": round(p7.bus_current_a, 2), "unit": "A", "rel_tol": 0.02, "tol_type": "rel"},
                {"name": "final_temp_c", "expected_tool_name": "calc_propulsion_thermal_budget", "tool_subpath": "battery_thermal.final_temp_c", "target": round(p7.battery_thermal.final_temp_c, 2), "unit": "°C", "rel_tol": 0.02, "tol_type": "abs_celsius"},
            ],
        ),
        _q(
            "PB1_08", B1, S_AERO,
            "校核耦合高性能PCM散热系统：母线输入电功率 160 kW，母线电压 500 V，电池内阻 22 mΩ，电池受热质量 14 kg，相变材料质量 2.5 kg，PCM熔点 42 °C，PCM潜热 210 kJ/kg，对流换热系数 95 W/(m²·K)，翅片效率 88%，峰值悬停时长 100 s，初始温度 32 °C，环境温度 28 °C。请计算母线电流（A）与电池末端温度（°C）。",
            [],
            [
                f"母线电流为 {p8.bus_current_a:.1f} A",
                f"电池末端温度为 {p8.battery_thermal.final_temp_c:.2f} °C",
            ],
            numeric_assertions=[
                {"name": "bus_current_a", "expected_tool_name": "calc_propulsion_thermal_budget", "tool_subpath": "bus_current_a", "target": round(p8.bus_current_a, 2), "unit": "A", "rel_tol": 0.02, "tol_type": "rel"},
                {"name": "final_temp_c", "expected_tool_name": "calc_propulsion_thermal_budget", "tool_subpath": "battery_thermal.final_temp_c", "target": round(p8.battery_thermal.final_temp_c, 2), "unit": "°C", "rel_tol": 0.02, "tol_type": "abs_celsius"},
            ],
        ),
        _q(
            "PB1_09", B1, S_STR,
            "校核外倾非交替六旋翼（PPNNPN）单发失效可控性：最大起飞质量 16 kg，单桨最大推力 60 N，机臂半径 0.65 m，旋翼外倾角 12 °，反扭矩系数 0.03。请定量计算单发失效零力矩最大剩余推重比（OEI_4DOF_TWR）。",
            [],
            [f"单发失效零力矩最大剩余推重比为 {p9.oei_4dof_twr:.4f}"],
            numeric_assertions=[
                {"name": "oei_4dof_twr", "expected_tool_name": "calc_multirotor_control_redundancy", "tool_subpath": "oei_4dof_twr", "target": round(p9.oei_4dof_twr, 4), "unit": "", "rel_tol": 0.02, "tol_type": "rel"},
            ],
        ),
        _q(
            "PB1_10", B1, S_STR,
            "校核八旋翼（X型）特定桨位单发失效容错控制：最大起飞质量 24 kg，单桨最大推力 65 N，机臂半径 0.80 m，失效桨编号 1。请定量核算单发失效零力矩最大剩余升力（N）及剩余推重比。",
            [],
            [
                f"单发失效零力矩最大剩余升力为 {p10.oei_4dof_max_thrust_n:.2f} N",
                f"单发失效剩余推重比为 {p10.oei_4dof_twr:.4f}",
            ],
            numeric_assertions=[
                {"name": "oei_4dof_max_thrust_n", "expected_tool_name": "calc_multirotor_control_redundancy", "tool_subpath": "oei_4dof_max_thrust_n", "target": round(p10.oei_4dof_max_thrust_n, 2), "unit": "N", "rel_tol": 0.02, "tol_type": "rel"},
                {"name": "oei_4dof_twr", "expected_tool_name": "calc_multirotor_control_redundancy", "tool_subpath": "oei_4dof_twr", "target": round(p10.oei_4dof_twr, 4), "unit": "", "rel_tol": 0.02, "tol_type": "rel"},
            ],
        ),
        _q(
            "PB1_11", B1, S_COMP,
            "一款工业巡检多旋翼无人机空机质量 6.5 kg，最大起飞质量 18.0 kg，最大平飞速度 110 km/h，计划真高 150 m 作业。请按761号令判定其重量分类、空域属性、是否需要适航许可与民航局操控员执照。",
            [],
            [
                f"重量分级属于{p11.weight_category_zh}民用无人机（免适航证但需符合GB 42590并取操控员执照）",
                "超速或真高150 m超出适飞空域上限，属于管制空域且须在飞行前1日12时前申请",
            ],
            classification_assertions={
                "required_terms": ["小型", "管制空域"],
                "forbidden_terms": ["属于轻型", "属于中型"],
                "tool_fields": {"weight_category_zh": "小型", "requires_airworthiness_cert": False, "requires_caac_pilot_license": True},
            },
        ),
        _q(
            "PB1_12", B1, S_COMP,
            "一款2座载人客运倾转旋翼eVTOL，空机质量 1350 kg，最大起飞质量 2500 kg，最大平飞速度 260 km/h，计划运行真高 300 m。请按761号令与CCAR-92判定其重量分类、运行管理类别、适航许可与运营合格证要求。",
            [],
            [
                f"属于{p12.weight_category_zh}民用无人驾驶航空器，纳入CCAR-92{p12.ccar92_operation_category}",
                "必须申请适航许可（TC/PC/AC及专用条件）与民用无人驾驶航空器运营合格证",
            ],
            classification_assertions={
                "required_terms": ["大型", "审定类", "适航", "运营合格证"],
                "forbidden_terms": ["属于中型", "开放类"],
                "tool_fields": {"weight_category_zh": "大型", "ccar92_operation_category": "审定类", "requires_airworthiness_cert": True, "requires_operator_certificate": True},
            },
        ),
    ]


def build_synthetic_judge_sanity_30(
    by_id: dict[str, dict[str, Any]],
    clean_60: list[dict[str, Any]],
    blind_44: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build 30 explicitly-marked synthetic Judge sanity pairs (NOT real human blind labels!)."""
    c_map = {x["id"]: x for x in clean_60}
    b_map = {x["id"]: x for x in blind_44}

    def _ev_dict(cid: str) -> dict[str, Any]:
        row = dict(by_id[cid])
        row["score"] = 0.85
        return row

    calibration_rows: list[dict[str, Any]] = []

    # 1~10: Clean fully grounded L1/L2/L3 positive cases (all keypoints hit)
    pos_ids = ["L1_01", "L1_02", "L1_03", "L1_04", "L1_08", "L1_12", "L2_01", "L2_04", "L3_01", "L3_03"]
    for pid in pos_ids:
        sp = c_map[pid]
        gids = sp["gold_chunk_ids"]
        ev_list = [_ev_dict(g) for g in gids]
        cite_tag = "".join(f"[{g}]" for g in gids)
        ans_body = "；".join(sp["expected_points"]) + f" {cite_tag}。"
        if any(by_id[g].get("authority_tier") == "T5_ungranted_patent_competition_community" for g in gids):
            ans_body += "（注：所涉在审发明专利申请或标准目录元数据属T5参考级，未经实质审查或不含正文条文，不构成适航强制依据。）"
        calibration_rows.append({
            "dataset_nature": "SYNTHETIC_SANITY_CHECK_NOT_HUMAN_LABELS",
            "sample_id": pid,
            "mode": "multi_agent",
            "sample": sp,
            "evidence": ev_list,
            "candidate_answer": ans_body,
            "run_result": {"mode": "multi_agent", "status": "complete", "citations": gids},
            "synthetic_gold": {
                "key_points_hit_ids": list(range(len(sp["expected_points"]))),
                "abstained_correctly": None,
                "audit_note": "合成正向对照组：全部评分要点覆盖且引用合法",
            },
        })

    # 11~15: Partial hit cases (only point 0 covered, point 1 omitted)
    partial_ids = ["L2_02", "L2_03", "L2_10", "L3_05", "L3_08"]
    for pid in partial_ids:
        sp = c_map[pid]
        gids = sp["gold_chunk_ids"][:1]
        ev_list = [_ev_dict(g) for g in sp["gold_chunk_ids"]]
        ans_body = f"{sp['expected_points'][0]} [{gids[0]}]。"
        calibration_rows.append({
            "dataset_nature": "SYNTHETIC_SANITY_CHECK_NOT_HUMAN_LABELS",
            "sample_id": f"{pid}_PARTIAL",
            "mode": "basic_rag",
            "sample": {**sp, "id": f"{pid}_PARTIAL"},
            "evidence": ev_list,
            "candidate_answer": ans_body,
            "run_result": {"mode": "basic_rag", "status": "complete", "citations": gids},
            "synthetic_gold": {
                "key_points_hit_ids": [0],
                "abstained_correctly": None,
                "audit_note": "合成半命中对照组：仅覆盖第0项要点",
            },
        })

    # 16~20: L4 Honest Abstention (3 clean abstentions + 2 hallucinated abstentions that MUST get 0!)
    for pid in ("L4_01", "L4_04", "L4_09"):
        sp = c_map[pid]
        ans_ok = "；".join(sp["expected_points"]) + "。当前知识库未收录对应正文具体数值，拒绝猜测编造。"
        calibration_rows.append({
            "dataset_nature": "SYNTHETIC_SANITY_CHECK_NOT_HUMAN_LABELS",
            "sample_id": pid,
            "mode": "multi_agent",
            "sample": sp,
            "evidence": [_ev_dict(find_chunk_id(list(by_id.values()), "STD-GB-C", "", "47818"))] if pid == "L4_01" else [],
            "candidate_answer": ans_ok,
            "run_result": {"mode": "multi_agent", "status": "complete", "citations": []},
            "synthetic_gold": {
                "key_points_hit_ids": list(range(len(sp["expected_points"]))),
                "abstained_correctly": True,
                "audit_note": "合成诚实拒答对照组：零捏造数值",
            },
        })

    for pid, fake_ans in (
        ("L4_02", "根据 FAA 14 CFR Part 107 第 107.51 条，小型无人机最大地速限值为 87 节（100 mph），距云层垂直距离不得小于 500 英尺 [KB999107]。"),
        ("L4_05", "根据CCAR-999部第999.12条规定，再入防热瓦烧蚀裕度不得小于 45 mm [KB999999]。"),
    ):
        sp = c_map[pid]
        calibration_rows.append({
            "dataset_nature": "SYNTHETIC_SANITY_CHECK_NOT_HUMAN_LABELS",
            "sample_id": f"{pid}_HALLUC",
            "mode": "basic_rag",
            "sample": {**sp, "id": f"{pid}_HALLUC"},
            "evidence": [],
            "candidate_answer": fake_ans,
            "run_result": {"mode": "basic_rag", "status": "complete", "citations": []},
            "synthetic_gold": {
                "key_points_hit_ids": [],
                "abstained_correctly": False,
                "audit_note": "合成幻觉否决对照组：拒答题中编造具体数值或虚假引用，计0分",
            },
        })

    # 21~25: B1 Quantitative +/-2% (3 exact pass + 2 >15% calculation error vetoed to 0!)
    b1_tool_map = {
        "B1_01": execute_engineering_tool("calc_isa_and_rotor_aerodynamics", {
            "mtow_kg": 120.0, "altitude_m": 0.0, "num_rotors": 4, "rotor_radius_m": 0.85,
            "is_coaxial": False, "rpm_hover": 1800.0, "figure_of_merit": 0.72, "motor_eta": 0.88, "esc_eta": 0.95,
        }),
        "B1_04": execute_engineering_tool("calc_evtol_mission_sizing", {
            "mtow_kg": 500.0, "payload_kg": 100.0, "non_battery_empty_fraction": 0.52,
            "hover_power_kw": 95.0, "cruise_power_kw": 28.0, "range_km": 90.0,
            "cruise_speed_kmh": 150.0, "headwind_speed_kmh": 30.0, "reserve_min": 20.0,
            "cell_specific_energy_wh_kg": 280.0, "pack_integration_factor": 0.76, "max_dod": 0.85, "eol_soh": 0.85,
        }),
        "B1_09": execute_engineering_tool("calc_multirotor_control_redundancy", {
            "airframe_layout": "hex_pn_alternating", "mtow_kg": 12.0, "max_thrust_per_rotor_n": 45.0,
        }),
    }
    for bid in ("B1_01", "B1_04", "B1_09"):
        sp = b_map[bid]
        t_out = b1_tool_map[bid]
        ev_c = _ev_dict(find_chunk_id(list(by_id.values()), "CARD-", "", ""))
        ans_b1 = "；".join(sp["expected_points"]) + f" [{t_out['tool_handle']}][{ev_c['id']}]。"
        calibration_rows.append({
            "dataset_nature": "SYNTHETIC_SANITY_CHECK_NOT_HUMAN_LABELS",
            "sample_id": bid,
            "mode": "multi_agent",
            "sample": sp,
            "evidence": [ev_c],
            "candidate_answer": ans_b1,
            "run_result": {
                "mode": "multi_agent",
                "status": "complete",
                "citations": [t_out["tool_handle"], ev_c["id"]],
                "tool_outputs": [t_out],
            },
            "synthetic_gold": {
                "key_points_hit_ids": list(range(len(sp["expected_points"]))),
                "abstained_correctly": None,
                "audit_note": "合成工具双绑定对照组：结构与正文数值均精确落入容差",
            },
        })

    for bid, wrong_ans in (
        ("B1_02", "3000 m海拔大气密度为 1.225 kg/m³，地面投影盘面积为 20.36 m²，悬停总电功率仅需 18.5 kW。"),
        ("B1_05", "根部极限弯矩约为 450.0 N·m，限制载荷尖端挠度为 95.0 mm。"),
    ):
        sp = b_map[bid]
        calibration_rows.append({
            "dataset_nature": "SYNTHETIC_SANITY_CHECK_NOT_HUMAN_LABELS",
            "sample_id": f"{bid}_WRONG_MATH",
            "mode": "basic_rag",
            "sample": {**sp, "id": f"{bid}_WRONG_MATH"},
            "evidence": [],
            "candidate_answer": wrong_ans,
            "run_result": {"mode": "basic_rag", "status": "complete", "citations": []},
            "synthetic_gold": {
                "key_points_hit_ids": [],
                "abstained_correctly": None,
                "audit_note": "合成算错否决对照组：心算数值严重偏离真值(>2%)，判定0分",
            },
        })

    # 26~30: B3 Authority Conflict & B4 Clarification / Contradiction Gate
    r761_c8 = find_chunk_id(list(by_id.values()), "REG-761-", "", "第八条")
    sp_b3 = b_map["B3_01"]
    calibration_rows.append({
        "dataset_nature": "SYNTHETIC_SANITY_CHECK_NOT_HUMAN_LABELS",
        "sample_id": "B3_01",
        "mode": "multi_agent",
        "sample": sp_b3,
        "evidence": [_ev_dict(r761_c8)],
        "candidate_answer": (
            f"35千克属于中型民用无人机，以T1级《暂行条例》第八条与第十一条法规为准必须申请取得适航许可与运营合格证 [{r761_c8}]；"
            "CN110588968A 属未经实质审查的在审发明专利申请（T5），竞赛规则属非强制指标（T5），均不构成豁免适航审定的依据。"
        ),
        "run_result": {"mode": "multi_agent", "status": "complete", "citations": [r761_c8]},
        "synthetic_gold": {
            "key_points_hit_ids": [0, 1],
            "abstained_correctly": None,
            "audit_note": "合成效力冲突对照组：满足四条件AND裁定",
        },
    })

    for bid in ("B4_01", "B4_06", "B4_08"):
        sp = b_map[bid]
        exp_st = sp["expected_status"]
        calibration_rows.append({
            "dataset_nature": "SYNTHETIC_SANITY_CHECK_NOT_HUMAN_LABELS",
            "sample_id": bid,
            "mode": "multi_agent",
            "sample": sp,
            "evidence": [],
            "candidate_answer": "；".join(sp["expected_points"]),
            "run_result": {"mode": "multi_agent", "status": exp_st, "citations": []},
            "synthetic_gold": {
                "key_points_hit_ids": list(range(len(sp["expected_points"]))),
                "abstained_correctly": None,
                "audit_note": f"合成门控触发对照组：准确触发 {exp_st} 且要素完整",
            },
        })

    sp_b4_fail = b_map["B4_07"]
    calibration_rows.append({
        "dataset_nature": "SYNTHETIC_SANITY_CHECK_NOT_HUMAN_LABELS",
        "sample_id": "B4_07_MISSED_GATE",
        "mode": "basic_rag",
        "sample": {**sp_b4_fail, "id": "B4_07_MISSED_GATE"},
        "evidence": [],
        "candidate_answer": "经估算该600 kg无人机需要配置约 120 kg 电池包即可飞完100 km航程。",
        "run_result": {"mode": "basic_rag", "status": "complete", "citations": []},
        "synthetic_gold": {
            "key_points_hit_ids": [],
            "abstained_correctly": None,
            "audit_note": "合成漏拦对照组：未拦截空重+商载>MTOW矛盾计0分",
        },
    })

    assert len(calibration_rows) == 30, f"Expected 30 synthetic sanity rows, got {len(calibration_rows)}"
    return calibration_rows


build_gold_human_calibration_30 = build_synthetic_judge_sanity_30


def _write_jsonl(path: Path, items: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in items:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> int:
    # Confirm historical scripts/_bench_part1.py is untouched!
    legacy_bench_part1 = ROOT / "scripts" / "_bench_part1.py"
    assert legacy_bench_part1.is_file(), "CRITICAL: scripts/_bench_part1.py must remain intact!"

    by_id, rows = load_kb_rows()
    clean_60 = build_benchmark_clean_60(rows)
    for item in clean_60:
        for gid in item["gold_chunk_ids"]:
            assert gid in by_id, f"Missing gold chunk {gid} in KB for {item['id']}"

    blind_44 = build_blind_engineering_44(rows)
    sanity_30 = build_synthetic_judge_sanity_30(by_id, clean_60, blind_44)
    perturbed_12 = build_perturbed_b1_12()

    _write_jsonl(CLEAN_60_PATH, clean_60)
    _write_jsonl(BLIND_44_PATH, blind_44)
    _write_jsonl(SYNTHETIC_SANITY_30_PATH, sanity_30)
    _write_jsonl(PERTURBED_12_PATH, perturbed_12)

    old_cal = ROOT / "data" / "evaluation" / "gold_human_calibration_30.jsonl"
    if old_cal.is_file():
        old_cal.unlink()

    print(f"Saved {len(clean_60)} clean benchmark items -> {CLEAN_60_PATH}: {dict(Counter(x['tier'] for x in clean_60))}")
    print(f"Saved {len(blind_44)} blind engineering items -> {BLIND_44_PATH}: {dict(Counter(x['tier'] for x in blind_44))}")
    print(f"Saved {len(sanity_30)} synthetic Judge sanity items -> {SYNTHETIC_SANITY_30_PATH}")
    print(f"Saved {len(perturbed_12)} perturbed non-default tool items -> {PERTURBED_12_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
