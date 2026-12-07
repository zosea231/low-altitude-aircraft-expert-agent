from __future__ import annotations

from collections import Counter, defaultdict
import inspect
import json
import re
import threading
import time
import unicodedata
from typing import Annotated, Any, Literal, TypedDict

import jieba
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, TypeAdapter

from .config import ProviderName, Settings
from .engineering_tools import TOOL_INPUT_SCHEMAS, execute_engineering_tool
from .llm import DualBackendLLMClient, LLMError, ThinkingMode
from .retriever import HybridRetriever, extract_exact_codes, normalize_exact_code
from .schemas import (
    AUTHORITY_LABELS_ZH,
    AUTHORITY_RANK,
    CATEGORY_LABELS_ZH,
    DISCIPLINE_LABELS_ZH,
    DOC_TYPE_LABELS_ZH,
    Completion,
    Evidence,
    QueryPlanSchema,
    RequirementGateDecision,
    SessionRecord,
    SubQueryItem,
    ToolCallSpec,
    VALID_CATEGORIES,
    VALID_DISCIPLINES,
    VerificationSummary,
)


# ============================================================================
# 1. Citation, Standard Code, and 52+ Unit Physics Grounding Regexes
# ============================================================================

_CHUNK_ID_CORE = (
    r"(?:TOOL:[A-Z0-9_]+|CARD-[A-Z]{3}-\d{3,4}"
    r"|(?:REG|STD|POL|CASE|COMP|TECH|PAT|PAPER|SC|AP|AC|NASA|ARXIV|HDBK)-[\u4e00-\u9fffA-Za-z0-9_.-]+-C\d{4}"
    r"|(?:PAT|PAPER|CARD)-[\u4e00-\u9fffA-Za-z0-9_.-]+|KB\d{6})"
)
_BRACKETED_CITATION_RE = re.compile(
    rf"【\s*({_CHUNK_ID_CORE})\s*】"
    rf"|\(\s*\[\s*({_CHUNK_ID_CORE})\s*\]\s*\)"
    rf"|\[\[\s*({_CHUNK_ID_CORE})\s*\]\]"
    rf"|\[\s*({_CHUNK_ID_CORE})\s*\]"
    rf"|\(\s*({_CHUNK_ID_CORE})\s*\)"
)
_BARE_CHUNK_ID_RE = re.compile(
    rf"(?<![\w\[(-])(TOOL:[A-Z0-9_]+|CARD-[A-Z]{{3}}-\d{{3,4}}"
    rf"|(?:REG|STD|POL|CASE|COMP|TECH|PAT|PAPER|SC|AP|AC|NASA|ARXIV|HDBK)-[\u4e00-\u9fffA-Za-z0-9_.-]+-C\d{{4}}|KB\d{{6}})(?![\w\])-])"
)
_ISOLATED_NUM_CIT_RE = re.compile(r"(?<![A-Za-z0-9_-])\[(\d{1,2})\](?=[，。；：！？,.;!?\s]|$)")
_ACADEMIC_REF_BRACKET_RE = re.compile(r"(?<![A-Za-z0-9_-])\[\s*\d{1,3}(?:\s*[-–—,，]\s*\d{1,3})*\s*\](?!\s*\()")

_STD_AND_CLAUSE_CODE_RE = re.compile(
    r"(?:GB(?:/T)?\s*\d{3,6}(?:\.\d+)?(?:-\d{4})?|(?:HB|MH/T)\s*\d{3,5}(?:-\d{4})?"
    r"|CCAR-\d+(?:-R\d+)?(?:部)?|SC-21-\d{3}|(?:AP|AC)-\d{2}-AA-\d{4}-\d{2}[A-Z0-9]*"
    r"|PEU\.[A-Z]\d{3}[A-Za-z]?|AEC\.\d{4}[A-Za-z]?|VHS\.\d{4}[A-Za-z]?|VHS\.[A-Z]\.\d+"
    r"|(?:第\s*)?TP\.[A-Z]\d{3}[A-Za-z]?(?:\s*条)?|CN\d{8,12}[A-Z]?|第\s*\d+\.\d+[A-Za-z]?\s*条)"
)

_ABSTENTION_CUES = (
    "证据不足", "未收录", "未检索到", "无法确认", "未包含具体", "不包含具体", "缺乏相关",
    "未提供具体", "无法直接获取", "无法获取", "无法从该证据中获取", "未在提供的证据中出现", "未找到",
    "需查阅标准全文", "超出知识库范围", "超出收录范围", "超出当前知识库",
    "无法提供", "无法回答", "无相关", "拒绝编造",
)
_EXPLICIT_MISSING_KB_CUES = (
    "未收录", "未检索到", "证据不足", "无法确认", "未提供具体", "无法提供", "无法回答", "无法直接获取",
)
_TRAILING_DISCLAIMER_LINE_RE = re.compile(
    r"^(?:[-*•]\s*)?(?:\*\*)?(?:注|附注|说明|合规性与证据边界说明|证据边界说明|免责声明)[：:*]"
)


def _is_genuine_kb_abstention(text: str) -> bool:
    """Return True only when substantive answer body (excluding trailing T5/boundary disclaimers) states a KB gap."""
    kept_lines: list[str] = []
    for raw_ln in (text or "").splitlines():
        s_ln = raw_ln.strip()
        if not s_ln or s_ln.startswith("#") or re.fullmatch(r"[-*_]{3,}", s_ln):
            continue
        if _TRAILING_DISCLAIMER_LINE_RE.match(s_ln) or "未涉及未收录" in s_ln or "未引用任何" in s_ln:
            continue
        kept_lines.append(s_ln)
    body = "\n".join(kept_lines)
    return any(cue in body for cue in _ABSTENTION_CUES) or bool(re.search(r"未在.{0,10}找到", body))

_T5_DISCLAIMER_RE = re.compile(
    r"(?:未授权|未经实质审查|未实质审查|在审|发明专利申请|申请公布|公开号|实用新型|视为撤回|已撤回|失效|"
    r"非强制|竞赛|赛题|大赛|开源社区|工程参考|目录元数据|不含.*正文|未收录.*正文|不构成.*适航|不能作为.*适航|仅供参考)"
)
_AIRWORTHINESS_MANDATORY_CLAIM_RE = re.compile(
    r"(?:适航取证依据|法定强制标准|强制性适航要求|直接作为适航符合性依据|满足适航审定强制条款)"
)

# Unit conversion table: (unit_token, dimension_group, scale_to_si, offset_to_si)
# Note: Temperature is handled dynamically using the 28-char clause-bounded delta_temp_k window (RT-R3-P2-03)!
_RAW_UNIT_SPECS: tuple[tuple[str, str, float], ...] = (
    # Compound & multi-char units first (sorted strictly by length descending at compile time)
    ("瓦时每千克", "spec_energy_j_kg", 3600.0),
    ("瓦时/千克", "spec_energy_j_kg", 3600.0),
    ("W/(m²·K)", "htc_w_m2k", 1.0),
    ("W/(m2·K)", "htc_w_m2k", 1.0),
    ("W/(m²*K)", "htc_w_m2k", 1.0),
    ("W/(m2*K)", "htc_w_m2k", 1.0),
    ("W/m²·K", "htc_w_m2k", 1.0),
    ("W/m2·K", "htc_w_m2k", 1.0),
    ("W/(m·K)", "therm_cond_w_mk", 1.0),
    ("kJ/kg", "latent_j_kg", 1000.0),
    ("Wh/kg", "spec_energy_j_kg", 3600.0),
    ("kW/kg", "spec_power_w_kg", 1000.0),
    ("W/kg", "spec_power_w_kg", 1.0),
    ("kg/m³", "density_kg_m3", 1.0),
    ("kg/m3", "density_kg_m3", 1.0),
    ("kg/m²", "areal_kg_m2", 1.0),
    ("kg/m2", "areal_kg_m2", 1.0),
    ("N/m²", "pressure_pa", 1.0),
    ("N/m2", "pressure_pa", 1.0),
    ("km/h", "speed_mps", 1.0 / 3.6),
    ("m/s²", "accel_mps2", 1.0),
    ("m/s2", "accel_mps2", 1.0),
    ("rad/s", "ang_vel_rads", 1.0),
    ("r/min", "rot_rpm", 1.0),
    ("转/分钟", "rot_rpm", 1.0),
    ("转/分", "rot_rpm", 1.0),
    ("mV/K", "entropy_v_k", 1.0e-3),
    ("K/W", "therm_res_k_w", 1.0),
    ("℃/W", "therm_res_k_w", 1.0),
    ("°C/W", "therm_res_k_w", 1.0),
    ("K/s", "temp_rate_k_s", 1.0),
    ("°C/s", "temp_rate_k_s", 1.0),
    ("N·m", "moment_nm", 1.0),
    ("N*m", "moment_nm", 1.0),
    ("牛·米", "moment_nm", 1.0),
    ("牛米", "moment_nm", 1.0),
    ("Nm", "moment_nm", 1.0),
    ("立方米", "vol_m3", 1.0),
    ("平方米", "area_m2", 1.0),
    ("摄氏度", "TEMP_C", 1.0),
    ("开尔文", "TEMP_K", 1.0),
    ("MPa", "pressure_pa", 1.0e6),
    ("GPa", "pressure_pa", 1.0e9),
    ("kPa", "pressure_pa", 1.0e3),
    ("兆帕", "pressure_pa", 1.0e6),
    ("吉帕", "pressure_pa", 1.0e9),
    ("千帕", "pressure_pa", 1.0e3),
    ("kWh", "energy_j", 3.6e6),
    ("Wh", "energy_j", 3600.0),
    ("kJ", "energy_j", 1000.0),
    ("mAh", "charge_ah", 1.0e-3),
    ("Ah", "charge_ah", 1.0),
    ("MW", "power_w", 1.0e6),
    ("kW", "power_w", 1.0e3),
    ("兆瓦", "power_w", 1.0e6),
    ("千瓦", "power_w", 1.0e3),
    ("kN", "force_n", 1.0e3),
    ("千牛", "force_n", 1.0e3),
    ("Mach", "mach", 1.0),
    ("Ma", "mach", 1.0),
    ("RPM", "rot_rpm", 1.0),
    ("rpm", "rot_rpm", 1.0),
    ("MHz", "freq_hz", 1.0e6),
    ("kHz", "freq_hz", 1.0e3),
    ("Hz", "freq_hz", 1.0),
    ("赫兹", "freq_hz", 1.0),
    ("mΩ", "res_ohm", 1.0e-3),
    ("毫欧", "res_ohm", 1.0e-3),
    ("欧姆", "res_ohm", 1.0),
    ("dBA", "sound_db", 1.0),
    ("dB", "sound_db", 1.0),
    ("分贝", "sound_db", 1.0),
    ("με", "microstrain", 1.0),
    ("μɛ", "microstrain", 1.0),
    ("uε", "microstrain", 1.0),
    ("m⁴", "inertia_m4", 1.0),
    ("m4", "inertia_m4", 1.0),
    ("m³", "vol_m3", 1.0),
    ("m3", "vol_m3", 1.0),
    ("m²", "area_m2", 1.0),
    ("m2", "area_m2", 1.0),
    ("cm²", "area_m2", 1.0e-4),
    ("cm2", "area_m2", 1.0e-4),
    ("mm²", "area_m2", 1.0e-6),
    ("mm2", "area_m2", 1.0e-6),
    ("°C", "TEMP_C", 1.0),
    ("℃", "TEMP_C", 1.0),
    ("m/s", "speed_mps", 1.0),
    ("千克", "mass_kg", 1.0),
    ("公斤", "mass_kg", 1.0),
    ("毫克", "mass_kg", 1.0e-6),
    ("千米", "len_m", 1000.0),
    ("公里", "len_m", 1000.0),
    ("厘米", "len_m", 0.01),
    ("毫米", "len_m", 0.001),
    ("小时", "time_s", 3600.0),
    ("分钟", "time_s", 60.0),
    ("kg", "mass_kg", 1.0),
    ("mg", "mass_kg", 1.0e-6),
    ("km", "len_m", 1000.0),
    ("cm", "len_m", 0.01),
    ("mm", "len_m", 0.001),
    ("ms", "time_s", 0.001),
    ("min", "time_s", 60.0),
    ("Pa", "pressure_pa", 1.0),
    ("Ω", "res_ohm", 1.0),
    ("K", "TEMP_K", 1.0),
    ("W", "power_w", 1.0),
    ("N", "force_n", 1.0),
    ("J", "energy_j", 1.0),
    ("V", "voltage_v", 1.0),
    ("A", "current_a", 1.0),
    ("C", "c_rate", 1.0),
    ("t", "mass_kg", 1000.0),
    ("g", "mass_kg", 0.001),
    ("m", "len_m", 1.0),
    ("h", "time_s", 3600.0),
    ("s", "time_s", 1.0),
    ("%", "percent", 1.0),
    ("°", "angle_deg", 1.0),
    ("度", "angle_deg", 1.0),
    ("吨", "mass_kg", 1000.0),
    ("克", "mass_kg", 0.001),
    ("米", "len_m", 1.0),
    ("秒", "time_s", 1.0),
    ("帕", "pressure_pa", 1.0),
    ("瓦", "power_w", 1.0),
    ("牛", "force_n", 1.0),
    ("伏", "voltage_v", 1.0),
    ("安", "current_a", 1.0),
    ("座", "count_seat", 1.0),
    ("架", "count_airframe", 1.0),
    ("人", "count_person", 1.0),
    ("倍", "ratio_mult", 1.0),
)

UNIT_LOOKUP: dict[str, tuple[str, float]] = {u: (dim, sc) for u, dim, sc in _RAW_UNIT_SPECS}
_SORTED_UNITS = sorted(UNIT_LOOKUP.keys(), key=len, reverse=True)


def _unit_regex_fragment(u: str) -> str:
    esc = re.escape(u)
    if u in {"座", "架", "人", "倍"}:
        return esc + r"(?![舱椅构架次数增率频员民])"
    if u == "度":
        return esc + r"(?![量衡假])"
    if u == "克":
        return esc + r"(?![服])"
    if u == "米":
        return esc + r"(?![级])"
    if u[-1].isascii() and u[-1].isalpha():
        return esc + r"(?![A-Za-z0-9_/²³⁴])"
    if u[-1].isascii() and u[-1].isdigit():
        return esc + r"(?![A-Za-z0-9_])"
    return esc


_UNIT_ALT_PATTERN = "|".join(_unit_regex_fragment(u) for u in _SORTED_UNITS)

_INTERVAL_METRIC_RE = re.compile(
    rf"(?<![A-Za-z0-9_.^-])(?P<v1>\d+(?:\.\d+)?)\s*(?P<u1>{_UNIT_ALT_PATTERN})?\s*"
    rf"(?:~|～|—|–|-|至|到)\s*(?P<v2>\d+(?:\.\d+)?)\s*(?P<u2>{_UNIT_ALT_PATTERN})"
)
_SINGLE_METRIC_RE = re.compile(
    rf"(?<![A-Za-z0-9_.^-])(?P<sign>[+-])?(?P<val>\d+(?:\.\d+)?)\s*(?P<unit>{_UNIT_ALT_PATTERN})"
)
_LOAD_FACTOR_G_RE = re.compile(
    r"(?<![A-Za-z0-9_.-])(\d+(?:\.\d+)?)\s*g(?=\s*(?:过载|机动|载荷因子|突风|限制载荷|极限载荷)|[,，。；;）)])"
)
_DELTA_TEMP_CTX_RE = re.compile(
    r"(?:温升|温降|温差|升温|降温|过热度|散热温差|Δ\s*T|delta[_\s-]*t|ISA\s*[+-])",
    flags=re.IGNORECASE,
)


def _normalize_unit_surface(text: str) -> str:
    """Normalize LaTeX math wrappers, superscripts, and symbols without collapsing °C into plain C."""
    s = str(text or "")
    # Unwrap standard LaTeX math formatting (\text{ kg}, \mathrm{N}\cdot\mathrm{m}, 140{,}000, \, , ^\circ)
    s = re.sub(r"(\d)\{,\}(\d{3})(?!\d)", r"\1\2", s)
    s = re.sub(r"(\d),(\d{3})(?!\d)", r"\1\2", s)
    s = re.sub(r"\^\s*\{?\s*\\circ\s*\}?|\\circ\b", "°", s)
    s = re.sub(r"\\cdot\b", "·", s)
    s = re.sub(r"\\times\b", "×", s)
    for _ in range(2):
        s = re.sub(r"\\(?:text|mathrm|textbf|mathbf|mathit|mathsf|boxed)\s*\{([^{}]*)\}", r" \1 ", s)
    s = re.sub(r"\\[ ,;!:](?![A-Za-z])|\\quad\b|\\qquad\b", " ", s)
    s = s.replace("$", " ")
    s = re.sub(r"([A-Za-z])\s*\^\s*\{?\s*2\s*\}?", r"\1²", s)
    s = re.sub(r"([A-Za-z])\s*\^\s*\{?\s*3\s*\}?", r"\1³", s)
    s = re.sub(r"([A-Za-z])\s*\^\s*\{?\s*4\s*\}?", r"\1⁴", s)
    s = re.sub(r"°\s*([CFK])\b", r"°\1", s)
    s = re.sub(r"([A-Za-z°Ωμ])\s*·\s*([A-Za-z0-9°Ωμ])", r"\1·\2", s)
    s = re.sub(r"([A-Za-z°Ωμ²³⁴])\s*/\s*([A-Za-z°Ωμ])", r"\1/\2", s)
    s = s.replace("℃", "°C").replace("㎡", "m2").replace("㎥", "m3").replace("Ω", "Ω").replace("\u2126", "Ω")
    s = s.replace("\u00b5", "μ")
    # Apply NFKC selectively so fullwidth digits/letters become ASCII while keeping °C intact
    out_chars: list[str] = []
    for ch in s:
        if ch in {"°", "²", "³", "⁴", "μ", "Ω"}:
            out_chars.append(ch)
        else:
            out_chars.append(unicodedata.normalize("NFKC", ch))
    return re.sub(r"[ \t]{2,}", " ", "".join(out_chars))


def _classify_temp_dimension(clause: str, match_start: int, sign_str: str) -> str:
    """RT-R3-P2-03: Inspect up to 28 chars backward within the current sub-clause (bounded by ，,；;。)."""
    win_start = max(0, match_start - 28)
    window = clause[win_start:match_start]
    # Truncate at last sub-clause punctuation delimiter so prior sub-clause doesn't bleed across commas
    for delim in ("，", ",", "；", ";", "。"):
        pos = window.rfind(delim)
        if pos != -1:
            window = window[pos + 1 :]
    if _DELTA_TEMP_CTX_RE.search(window):
        return "delta_temp_k"
    if sign_str in {"+", "-"} and ("ISA" in window.upper() or "偏" in window or "差" in window):
        return "delta_temp_k"
    return "abs_temp_k"


def _decimals_count(num_str: str) -> int:
    if "." not in num_str:
        return 0
    return len(num_str.split(".", 1)[1])


def extract_physical_quantities(clause_raw: str) -> list[dict[str, Any]]:
    """Extract normalized (dimension, si_value, half_step_si, raw_label) tuples from a text span."""
    clause = _normalize_unit_surface(clause_raw)
    occupied: list[tuple[int, int]] = []
    items: list[dict[str, Any]] = []

    def _is_occupied(a: int, b: int) -> bool:
        return any(not (b <= s or a >= e) for s, e in occupied)

    # 1. Load factor g (e.g. "3.8g 过载") before mass grams!
    for m in _LOAD_FACTOR_G_RE.finditer(clause):
        a, b = m.span()
        occupied.append((a, b))
        v_str = m.group(1)
        val = float(v_str)
        d = _decimals_count(v_str)
        items.append({
            "dim": "load_factor_g",
            "si": val,
            "half_step_si": 0.55 * (10.0 ** (-d)),
            "raw": m.group(0).strip(),
        })

    def _add_quantity(v_str: str, unit_tok: str, match_pos: int, sign_str: str, raw_label: str) -> None:
        if unit_tok not in UNIT_LOOKUP:
            return
        dim_raw, scale = UNIT_LOOKUP[unit_tok]
        val = float(v_str)
        if sign_str == "-":
            val = -val
        d = _decimals_count(v_str)
        if dim_raw in {"TEMP_C", "TEMP_K"}:
            t_dim = _classify_temp_dimension(clause, match_pos, sign_str)
            if t_dim == "delta_temp_k":
                si_val = abs(val) if sign_str == "" else val
            else:
                si_val = (val + 273.15) if dim_raw == "TEMP_C" else val
            items.append({
                "dim": t_dim,
                "si": si_val,
                "half_step_si": 0.55 * (10.0 ** (-d)),
                "raw": raw_label,
            })
            return
        # Special guard: if unit is 'g' and preceded immediately by '3.8' in load context, already handled
        items.append({
            "dim": dim_raw,
            "si": val * scale,
            "half_step_si": 0.55 * (10.0 ** (-d)) * scale,
            "raw": raw_label,
        })

    # 2. Intervals: e.g. "11%~13%", "25~30%", "15 至 30 min"
    for m in _INTERVAL_METRIC_RE.finditer(clause):
        a, b = m.span()
        if _is_occupied(a, b):
            continue
        u2 = m.group("u2")
        u1 = m.group("u1") or u2
        v1, v2 = m.group("v1"), m.group("v2")
        occupied.append((a, b))
        _add_quantity(v1, u1, a, "", f"{v1} {u1}".strip())
        _add_quantity(v2, u2, a, "", f"{v2} {u2}".strip())

    # 3. Single quantities
    for m in _SINGLE_METRIC_RE.finditer(clause):
        a, b = m.span()
        if _is_occupied(a, b):
            continue
        # Guard: skip year ranges or date fragments like "2024-07-01" or "第1条"
        prefix_2 = clause[max(0, a - 2) : a]
        if prefix_2.endswith(("第", "C", "c", "v", "V", ".")):
            continue
        sign_s = m.group("sign") or ""
        v_str = m.group("val")
        u_tok = m.group("unit")
        occupied.append((a, b))
        _add_quantity(v_str, u_tok, a, sign_s, m.group(0).strip())

    return items


def _index_tool_quantities(tool_outputs: list[dict[str, Any]]) -> dict[str, dict[str, list[float]]]:
    """Map each tool_handle -> {dimension: [si_values]} from both structured fields and formatted summary."""
    by_handle: dict[str, dict[str, list[float]]] = {}
    field_dim_map: dict[str, tuple[str, float, float]] = {
        # (dim, scale, offset)
        "isa_temp_k": ("abs_temp_k", 1.0, 0.0),
        "ambient_temp_k": ("abs_temp_k", 1.0, 0.0),
        "ambient_temp_c": ("abs_temp_k", 1.0, 273.15),
        "initial_temp_c": ("abs_temp_k", 1.0, 273.15),
        "final_temp_c": ("abs_temp_k", 1.0, 273.15),
        "pcm_melting_temp_c": ("abs_temp_k", 1.0, 273.15),
        "temp_rise_k": ("delta_temp_k", 1.0, 0.0),
        "delta_isa_c": ("delta_temp_k", 1.0, 0.0),
        "pressure_pa": ("pressure_pa", 1.0, 0.0),
        "air_density_kg_m3": ("density_kg_m3", 1.0, 0.0),
        "speed_of_sound_mps": ("speed_mps", 1.0, 0.0),
        "tip_speed_mps": ("speed_mps", 1.0, 0.0),
        "hover_induced_vel_iso_mps": ("speed_mps", 1.0, 0.0),
        "ground_speed_kmh": ("speed_mps", 1.0 / 3.6, 0.0),
        "total_rotor_area_m2": ("area_m2", 1.0, 0.0),
        "projected_disk_area_m2": ("area_m2", 1.0, 0.0),
        "cross_section_area_m2": ("area_m2", 1.0, 0.0),
        "min_required_cooling_area_m2": ("area_m2", 1.0, 0.0),
        "disk_loading_n_m2": ("pressure_pa", 1.0, 0.0),
        "disk_loading_kg_m2": ("areal_kg_m2", 1.0, 0.0),
        "hover_ideal_power_kw": ("power_w", 1000.0, 0.0),
        "hover_shaft_power_kw": ("power_w", 1000.0, 0.0),
        "hover_electric_power_kw": ("power_w", 1000.0, 0.0),
        "cruise_electric_power_kw": ("power_w", 1000.0, 0.0),
        "peak_heat_loss_w": ("power_w", 1.0, 0.0),
        "continuous_heat_loss_w": ("power_w", 1.0, 0.0),
        "hover_tip_mach": ("mach", 1.0, 0.0),
        "advancing_tip_mach": ("mach", 1.0, 0.0),
        "cruise_time_min": ("time_s", 60.0, 0.0),
        "total_mission_time_min": ("time_s", 60.0, 0.0),
        "hover_energy_kwh": ("energy_j", 3.6e6, 0.0),
        "transition_energy_kwh": ("energy_j", 3.6e6, 0.0),
        "cruise_and_reserve_energy_kwh": ("energy_j", 3.6e6, 0.0),
        "aux_energy_kwh": ("energy_j", 3.6e6, 0.0),
        "total_mission_energy_kwh": ("energy_j", 3.6e6, 0.0),
        "pcm_latent_capacity_j": ("energy_j", 1.0, 0.0),
        "nominal_pack_wh_kg": ("spec_energy_j_kg", 3600.0, 0.0),
        "usable_pack_wh_kg": ("spec_energy_j_kg", 3600.0, 0.0),
        "required_battery_mass_kg": ("mass_kg", 1.0, 0.0),
        "available_battery_mass_kg": ("mass_kg", 1.0, 0.0),
        "mass_closure_margin_kg": ("mass_kg", 1.0, 0.0),
        "beam_mass_est_kg": ("mass_kg", 1.0, 0.0),
        "required_battery_fraction": ("percent", 100.0, 0.0),
        "hover_throttle_pct": ("percent", 1.0, 0.0),
        "peak_c_rate": ("c_rate", 1.0, 0.0),
        "limit_load_n": ("force_n", 1.0, 0.0),
        "ultimate_load_n": ("force_n", 1.0, 0.0),
        "oei_4dof_max_thrust_n": ("force_n", 1.0, 0.0),
        "root_ultimate_bending_moment_nm": ("moment_nm", 1.0, 0.0),
        "moment_of_inertia_m4": ("inertia_m4", 1.0, 0.0),
        "allowable_stress_mpa": ("pressure_pa", 1.0e6, 0.0),
        "allowable_shear_mpa": ("pressure_pa", 1.0e6, 0.0),
        "ultimate_bending_stress_mpa": ("pressure_pa", 1.0e6, 0.0),
        "ultimate_shear_stress_mpa": ("pressure_pa", 1.0e6, 0.0),
        "ultimate_microstrain": ("microstrain", 1.0, 0.0),
        "limit_tip_deflection_mm": ("len_m", 0.001, 0.0),
        "ultimate_tip_deflection_mm": ("len_m", 0.001, 0.0),
        "bus_current_a": ("current_a", 1.0, 0.0),
        "adiabatic_rate_k_per_s": ("temp_rate_k_s", 1.0, 0.0),
        "max_allowable_thermal_resistance_k_w": ("therm_res_k_w", 1.0, 0.0),
    }

    def _walk_dict(d: dict[str, Any], bucket: dict[str, list[float]]) -> None:
        for k, v in d.items():
            if isinstance(v, dict):
                _walk_dict(v, bucket)
            elif isinstance(v, (int, float)) and not isinstance(v, bool) and k in field_dim_map:
                dim, sc, off = field_dim_map[k]
                bucket.setdefault(dim, []).append(float(v) * sc + off)
            elif k == "rotor_thrust_allocation_n" and isinstance(v, list):
                for item in v:
                    if isinstance(item, (int, float)):
                        bucket.setdefault("force_n", []).append(float(item))

    for t_out in tool_outputs:
        handle = str(t_out.get("tool_handle", "")).strip()
        if not handle:
            continue
        bucket: dict[str, list[float]] = {}
        _walk_dict(t_out, bucket)
        raw_sum = str(t_out.get("formatted_summary", ""))
        summary_body = raw_sum.split("\n[输入参数溯源]", 1)[0]
        for q in extract_physical_quantities(summary_body):
            bucket.setdefault(q["dim"], []).append(q["si"])
        by_handle[handle] = bucket
    return by_handle


def _quantity_matches_pool(
    q_item: dict[str, Any],
    dim_pool: dict[str, list[float]],
    raw_compact_text: str,
) -> bool:
    dim = q_item["dim"]
    val_si = q_item["si"]
    half_step = q_item["half_step_si"]
    candidates = dim_pool.get(dim, [])
    for ref_si in candidates:
        tol = max(0.025 * max(abs(ref_si), 1e-9), half_step)
        if abs(val_si - ref_si) <= tol:
            return True
    # Fallback exact literal check inside prose text (never external_id!) for dimensionless ratios / seat counts
    if dim in {"count_seat", "count_airframe", "count_person", "ratio_mult", "load_factor_g"}:
        num_m = re.search(r"\d+(?:\.\d+)?", q_item["raw"])
        if num_m and num_m.group(0) in raw_compact_text:
            return True
    return False


# ============================================================================
# 2. GroundedPhysicsVerifier & SurgicalFallbackSanitizer
# ============================================================================


def _collapse_multiline_math_blocks(text: str) -> str:
    """Keep multiline $$ ... $$ display equations on a single logical line so sentence/line splitters never chop them."""
    return re.sub(
        r"\$\$([\s\S]*?)\$\$",
        lambda m: "$$ " + re.sub(r"\s+", " ", m.group(1)).strip() + " $$",
        text,
    )


def _extract_standalone_line_cits(s_line: str) -> list[str]:
    """Return citations if a line is standalone citation-only scaffolding (e.g. `$$ [TOOL:...] $$`)."""
    stripped = s_line.strip()
    if not stripped or stripped.startswith("#") or re.fullmatch(r"[-*_]{3,}", stripped):
        return []
    cits = [
        next(g for g in m.groups() if g is not None)
        for m in _BRACKETED_CITATION_RE.finditer(stripped)
    ]
    if not cits:
        return []
    rest = _BRACKETED_CITATION_RE.sub(" ", stripped).replace("[引用未检索到]", " ")
    if len(re.findall(r"[\u4e00-\u9fffA-Za-z0-9]", rest)) < 4:
        return cits
    return []


_ATTRIBUTION_NEXT_LINE_RE = re.compile(
    r"^(?:(?:该|此|上述|以上)(?:[\u4e00-\u9fff]{1,6})?(?:由|依据|来自|根据|系|为|通过|基于|出自|对应|即|表明|说明|表示|代表|采用|直接)"
    r"|由|依据|来自|根据|其中|式中|表示(?:所需|该|实际|计算))"
)


def _lookahead_line_citations(
    lines: list[str],
    idx: int,
    *,
    is_display_or_emphasis: bool,
) -> list[str]:
    """Inherit citations from an immediately following standalone citation line or attribution sentence."""
    j = idx + 1
    skipped_math = 0
    while j < len(lines):
        cand = lines[j].strip()
        if not cand:
            j += 1
            continue
        if is_display_or_emphasis and skipped_math < 1 and cand.startswith(("$$", "\\[")) and not _extract_standalone_line_cits(cand):
            skipped_math += 1
            j += 1
            continue
        break
    if j >= len(lines):
        return []
    nxt_ln = lines[j].strip()
    if nxt_ln.startswith("#") or re.fullmatch(r"[-*_]{3,}", nxt_ln):
        return []

    # 1. Next non-empty line is a standalone citation block like `$$ [TOOL:...] $$` or `[CARD-...]`
    standalone_cits = _extract_standalone_line_cits(nxt_ln)
    if standalone_cits:
        return standalone_cits

    # 2. Next non-empty line is an attribution sentence following a display formula / emphasized block
    if is_display_or_emphasis and _ATTRIBUTION_NEXT_LINE_RE.match(nxt_ln):
        nxt_cits = [
            next(g for g in m.groups() if g is not None)
            for m in _BRACKETED_CITATION_RE.finditer(nxt_ln)
        ]
        if nxt_cits:
            return nxt_cits
        # Check one step further in case attribution sentence itself precedes a standalone `$$ [TOOL:...] $$`
        k = j + 1
        while k < len(lines) and not lines[k].strip():
            k += 1
        if k < len(lines):
            return _extract_standalone_line_cits(lines[k].strip())
    return []


_LEAD_IN_PREFIX_RE = re.compile(
    r"^(?:[-*•]\s*)?(?:根据|依据|由|按|结合|综合|通过|对照)[^，,：:\n]{0,48}[，,：:]"
)


def _analyze_semicolon_sentence(sent: str) -> tuple[bool, list[str], list[str], list[str]]:
    """Analyze a sentence for semicolon sub-clause splitting and shared tool/lead-in/trailing citations."""
    semi_parts = [p.strip() for p in re.split(r"[；;]", sent) if p.strip()]
    should_split = len(semi_parts) >= 2 and any(
        _BRACKETED_CITATION_RE.search(p) or "[引用未检索到]" in p
        for p in semi_parts[:-1]
    )
    if not should_split:
        return False, [sent], [], []

    head = semi_parts[0]
    head_cits = [
        next(g for g in m.groups() if g is not None)
        for m in _BRACKETED_CITATION_RE.finditer(head)
    ]
    lead_head_cits: list[str] = [c for c in head_cits if str(c).startswith("TOOL:")]
    m_lead = _LEAD_IN_PREFIX_RE.match(head)
    if m_lead:
        for m_c in _BRACKETED_CITATION_RE.finditer(m_lead.group(0)):
            cid = next(g for g in m_c.groups() if g is not None)
            if cid not in lead_head_cits:
                lead_head_cits.append(cid)

    trailing_cits = [
        next(g for g in m.groups() if g is not None)
        for m in _BRACKETED_CITATION_RE.finditer(semi_parts[-1])
    ]
    return True, semi_parts, lead_head_cits, trailing_cits


def _split_into_verification_clauses(normalized_text: str) -> list[dict[str, Any]]:
    """Split answer into clause-scoped verification units supporting `;` scopes, display math, and Markdown tables."""
    collapsed = _collapse_multiline_math_blocks(normalized_text)
    lines = collapsed.splitlines()
    units: list[dict[str, Any]] = []
    active_lead_cits: list[str] = []

    i = 0
    while i < len(lines):
        s_line = lines[i].strip()
        if not s_line:
            i += 1
            continue
        if s_line.startswith("#") or re.fullmatch(r"[-*_]{3,}", s_line):
            active_lead_cits = []
            i += 1
            continue

        # Lead-in line ending with colon (e.g. "根据 [TOOL:COMP_BEAM_005] 校核结果，根部极限弯矩为：")
        if s_line.endswith(("：", ":")):
            lead_cits = [
                next(g for g in m.groups() if g is not None)
                for m in _BRACKETED_CITATION_RE.finditer(s_line)
            ]
            if lead_cits:
                active_lead_cits = lead_cits
            i += 1
            continue

        # Handle contiguous Markdown table block
        if s_line.startswith("|") and s_line.count("|") >= 2:
            tbl_lines: list[str] = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i].strip())
                i += 1
            footnote_line = ""
            if i < len(lines) and re.match(r"^(?:表注|注|数据来源|来源|依据)[：:\s]", lines[i].strip()):
                footnote_line = lines[i].strip()
                i += 1
            table_level_cits = [
                next(g for g in m.groups() if g is not None)
                for m in _BRACKETED_CITATION_RE.finditer(footnote_line)
            ]
            all_tbl_cits = list(table_level_cits)
            for r_txt in tbl_lines:
                if re.fullmatch(r"[\|\s:-]+", r_txt):
                    continue
                row_cits = [
                    next(g for g in m.groups() if g is not None)
                    for m in _BRACKETED_CITATION_RE.finditer(r_txt)
                ]
                all_tbl_cits.extend(row_cits)
            for r_idx, r_txt in enumerate(tbl_lines):
                if re.fullmatch(r"[\|\s:-]+", r_txt):
                    continue
                if r_idx == 0 and not extract_physical_quantities(r_txt):
                    continue
                units.append({
                    "raw": r_txt,
                    "is_table_row": True,
                    "inherited_cits": table_level_cits or all_tbl_cits or active_lead_cits,
                })
            continue

        is_math_or_bullet = (
            s_line.startswith(("$$", "\\[", "**", "-", "*", "•"))
            or bool(re.match(r"^\d+[.)、]\s", s_line))
        )
        lookahead_cits = _lookahead_line_citations(
            lines,
            i,
            is_display_or_emphasis=s_line.startswith(("$$", "\\[", "**")),
        )

        inherited_for_line = (
            list(dict.fromkeys(active_lead_cits + lookahead_cits))
            if (is_math_or_bullet or active_lead_cits or lookahead_cits)
            else []
        )
        if not s_line.startswith(("-", "*", "•")) and not re.match(r"^\d+[.)、]\s", s_line):
            active_lead_cits = []

        # Regular paragraph: split by sentence terminators
        sentences = [seg.strip() for seg in re.split(r"(?<=[。！？])", s_line) if seg.strip()]
        for sent in sentences:
            should_split, semi_parts, lead_head_cits, trailing_cits = _analyze_semicolon_sentence(sent)
            if should_split:
                for p_idx, p in enumerate(semi_parts):
                    has_own = bool(_BRACKETED_CITATION_RE.search(p)) or ("[引用未检索到]" in p)
                    if has_own:
                        base = list(inherited_for_line) if (p_idx == 0 and inherited_for_line) else []
                        inh = list(dict.fromkeys(base + (lead_head_cits if p_idx > 0 else [])))
                    else:
                        inh = list(dict.fromkeys(trailing_cits + lead_head_cits + inherited_for_line))
                    units.append({
                        "raw": p,
                        "is_table_row": False,
                        "inherited_cits": inh,
                    })
            else:
                units.append({"raw": sent, "is_table_row": False, "inherited_cits": inherited_for_line})
        i += 1

    return units


def verify_grounded_physics_and_authority(
    raw_answer: str,
    evidence: list[Evidence],
    *,
    query: str = "",
    tool_outputs: list[dict[str, Any]] | None = None,
    design_slots: dict[str, Any] | None = None,
) -> tuple[str, VerificationSummary]:
    """Clause-scoped physical unit, temperature/delta-T, standard-code, citation, and T1~T5 authority verifier."""
    tool_list = tool_outputs or []
    valid_ev_map: dict[str, KnowledgeEntry] = {item.id: item.entry for item in evidence}
    valid_tool_map: dict[str, dict[str, Any]] = {
        str(t["tool_handle"]): t for t in tool_list if t.get("tool_handle")
    }
    valid_ids = set(valid_ev_map.keys()) | set(valid_tool_map.keys())

    # Unique prefix alias resolution (e.g. PAT-CN103482054A -> PAT-CN103482054A-C0001)
    aliases: dict[str, str] = {}
    prefix_buckets: dict[str, list[str]] = {}
    for vid in valid_ev_map:
        if "-C" in vid:
            prefix = vid.rsplit("-C", 1)[0]
            prefix_buckets.setdefault(prefix, []).append(vid)
    for prefix, bucket in prefix_buckets.items():
        if len(bucket) == 1:
            aliases[prefix] = bucket[0]

    def resolve_id(cid: str) -> str:
        c = cid.strip()
        if c in aliases:
            return aliases[c]
        if c.startswith("SC-21-001-C") and c not in valid_ev_map:
            alt = "SC-CAAC-21-001-C" + c.split("SC-21-001-C", 1)[1]
            if alt in valid_ev_map:
                return alt
        return c

    observed_raw: list[str] = []

    def _replace_bracketed(match: re.Match[str]) -> str:
        raw_cid = next(g for g in match.groups() if g is not None)
        resolved = resolve_id(raw_cid)
        observed_raw.append(resolved)
        return f"[{resolved}]" if resolved in valid_ids else "[引用未检索到]"

    sanitized_raw = re.sub(r"\[\\TOOL:", "[TOOL:", raw_answer or "")
    normalized = _BRACKETED_CITATION_RE.sub(_replace_bracketed, sanitized_raw)

    def _replace_bare(match: re.Match[str]) -> str:
        raw_cid = match.group(1)
        resolved = resolve_id(raw_cid)
        observed_raw.append(resolved)
        return f"[{resolved}]" if resolved in valid_ids else "[引用未检索到]"

    normalized = _BARE_CHUNK_ID_RE.sub(_replace_bare, normalized)

    for num_match in _ISOLATED_NUM_CIT_RE.finditer(normalized):
        observed_raw.append(num_match.group(1))
    normalized = _ISOLATED_NUM_CIT_RE.sub("[引用未检索到]", normalized)

    valid_used = sorted({cid for cid in observed_raw if cid in valid_ids})
    invalid_used_set = {cid for cid in observed_raw if cid not in valid_ids}
    if "[引用未检索到]" in normalized and not invalid_used_set:
        invalid_used_set.add("[引用未检索到]")
    invalid_used = sorted(invalid_used_set)

    # Pre-index query & design_slots whitelist (allowed echo of user's own input conditions!)
    slots_text = " ".join(f"{k}={v}" for k, v in (design_slots or {}).items() if v is not None)
    user_input_text = f"{query} {slots_text}".strip()
    query_codes = {normalize_exact_code(m.group(0)) for m in _STD_AND_CLAUSE_CODE_RE.finditer(user_input_text)}
    user_dim_pool: dict[str, list[float]] = defaultdict(list)
    for q_in in extract_physical_quantities(user_input_text):
        user_dim_pool[q_in["dim"]].append(q_in["si"])
    # Also map numeric design_slots directly
    slot_dim_hints = {
        "mtow_kg": ("mass_kg", 1.0),
        "empty_weight_kg": ("mass_kg", 1.0),
        "payload_kg": ("mass_kg", 1.0),
        "range_km": ("len_m", 1000.0),
        "max_agl_m": ("len_m", 1.0),
        "altitude_m": ("len_m", 1.0),
        "rotor_radius_m": ("len_m", 1.0),
        "cruise_speed_kmh": ("speed_mps", 1.0 / 3.6),
        "cruise_speed_mps": ("speed_mps", 1.0),
        "headwind_speed_kmh": ("speed_mps", 1.0 / 3.6),
    }
    for sk, sv in (design_slots or {}).items():
        if sk in slot_dim_hints and isinstance(sv, (int, float)):
            d_name, d_sc = slot_dim_hints[sk]
            user_dim_pool[d_name].append(float(sv) * d_sc)

    user_compact = re.sub(r"\s+", "", user_input_text).upper()

    # Pre-index per-evidence and per-tool quantities & standard codes
    ev_dim_pools: dict[str, dict[str, list[float]]] = {}
    ev_prose_compact: dict[str, str] = {}
    ev_code_sets: dict[str, set[str]] = {}
    for eid, entry in valid_ev_map.items():
        # Numerics ONLY from section + text (exclude external_id so patent numbers can't lend digits!)
        prose_src = f"{entry.section} {entry.text}"
        pool: dict[str, list[float]] = defaultdict(list)
        for q_ev in extract_physical_quantities(prose_src):
            pool[q_ev["dim"]].append(q_ev["si"])
        ev_dim_pools[eid] = pool
        ev_prose_compact[eid] = re.sub(r"\s+", "", prose_src).upper()

        # Standard/clause codes from external_id + title + version + section + text
        meta_src = f"{entry.external_id} {entry.title} {entry.version} {entry.section} {entry.text}"
        codes = {normalize_exact_code(m.group(0)) for m in _STD_AND_CLAUSE_CODE_RE.finditer(meta_src)}
        # Also add year-less GB prefix if full code exists
        for c in list(codes):
            if c.startswith("GB") and "-" in c:
                codes.add(c.split("-", 1)[0])
        ev_code_sets[eid] = codes

    tool_dim_pools = _index_tool_quantities(tool_list)
    tool_code_sets: dict[str, set[str]] = {}
    tool_compact: dict[str, str] = {}
    for th, tout in valid_tool_map.items():
        tsum = str(tout.get("formatted_summary", ""))
        tool_compact[th] = re.sub(r"\s+", "", tsum).upper()
        tool_code_sets[th] = {normalize_exact_code(m.group(0)) for m in _STD_AND_CLAUSE_CODE_RE.finditer(tsum)}

    clause_units = _split_into_verification_clauses(normalized)
    is_overall_abstention = _is_genuine_kb_abstention(normalized)

    factual_count = 0
    cited_count = 0
    unverified_numbers: list[str] = []
    authority_violations: list[str] = []
    parameter_adoption_violations: list[str] = []
    uncited_clauses: list[str] = []

    query_cfg_params = _extract_configurable_params_from_text(query)

    for unit in clause_units:
        raw_clause = unit["raw"]
        has_unretrieved_marker = "[引用未检索到]" in raw_clause

        # Extract inline valid citations BEFORE stripping citation tags
        inline_cits = [
            next(g for g in m.groups() if g is not None)
            for m in _BRACKETED_CITATION_RE.finditer(raw_clause)
        ]
        # Combine inline citations with lead-in/table inherited citations when inherited came from a colon lead-in or table
        combined_cits = list(dict.fromkeys(inline_cits + list(unit["inherited_cits"]))) if (unit.get("is_table_row") or (unit["inherited_cits"] and not inline_cits)) else (
            list(dict.fromkeys(inline_cits + [c for c in unit["inherited_cits"] if str(c).startswith("TOOL:")]))
            if inline_cits
            else list(unit["inherited_cits"])
        )
        effective_cits = [c for c in combined_cits if c in valid_ids]

        # Strip all citation tags & [引用未检索到] to spaces -> prose_clause!
        prose_clause = _BRACKETED_CITATION_RE.sub(" ", raw_clause)
        prose_clause = prose_clause.replace("[引用未检索到]", " ")
        prose_clean = re.sub(r"\s+", " ", prose_clause).strip()

        if (len(prose_clean) < 6 or not re.search(r"[\u4e00-\u9fffA-Za-z0-9]", prose_clean)) and not has_unretrieved_marker:
            continue
        if prose_clean.startswith("#") or prose_clean.endswith(("：", ":")):
            continue

        quantities = extract_physical_quantities(prose_clean)
        std_codes = [m.group(0) for m in _STD_AND_CLAUSE_CODE_RE.finditer(prose_clean)]

        # Abstention clause handling: verify it doesn't smuggle hallucinated physical numbers!
        has_cited_tool = any(c in valid_tool_map for c in effective_cits)
        has_cited_catalog_meta = any(
            c in valid_ev_map and valid_ev_map[c].doc_type == "standard_catalog_meta"
            for c in effective_cits
        )
        has_explicit_missing_kb = any(cue in prose_clean for cue in _EXPLICIT_MISSING_KB_CUES)
        if (
            _is_genuine_kb_abstention(prose_clean)
            and (not has_cited_tool or has_explicit_missing_kb)
            and not has_cited_catalog_meta
        ):
            if has_unretrieved_marker:
                invalid_used_set.add("[引用未检索到]")
            # Build global pool for any legitimate metadata or tool metrics mentioned alongside abstention
            global_pool: dict[str, list[float]] = defaultdict(list)
            for d, vals in user_dim_pool.items():
                global_pool[d].extend(vals)
            for ep in ev_dim_pools.values():
                for d, vals in ep.items():
                    global_pool[d].extend(vals)
            for tp in tool_dim_pools.values():
                for d, vals in tp.items():
                    global_pool[d].extend(vals)
            global_compact = (
                user_compact
                + " "
                + " ".join(ev_prose_compact.values())
                + " "
                + " ".join(tool_compact.values())
            )
            for q_item in quantities:
                if not _quantity_matches_pool(q_item, global_pool, global_compact):
                    unverified_numbers.append(q_item["raw"])
            continue

        # Exempt pure structural lead-in / transitional sentences or trailing T5 boundary disclaimers (only when factual_count >= 1 for disclaimers)
        if not quantities and not std_codes and not effective_cits and not has_unretrieved_marker:
            if (
                len(prose_clean) <= 42
                or any(
                    kw in prose_clean
                    for kw in ("分析如下", "综述如下", "如下表", "具体如下", "分述如下", "以下从", "综合上述", "总结如下")
                )
                or (
                    factual_count >= 1
                    and (_T5_DISCLAIMER_RE.search(prose_clean) or "不包含标准正文" in prose_clean or "目录级" in prose_clean)
                )
            ):
                continue

        factual_count += 1
        if effective_cits:
            cited_count += 1
        elif (evidence or tool_list) and not is_overall_abstention:
            uncited_clauses.append(prose_clean[:60])

        # Anti-False-Adoption Guard on [TOOL:...] clauses (GT2-P0-01)
        clause_cfg_params = _extract_configurable_params_from_text(prose_clean)
        cited_tool_handles = [c for c in effective_cits if c in valid_tool_map]
        for th in cited_tool_handles:
            t_out = valid_tool_map[th]
            def_inputs = t_out.get("defaulted_inputs") or {}
            app_inputs = t_out.get("applied_user_inputs") or {}
            if not def_inputs and not app_inputs:
                continue
            # Rule 1: Silent-Drop Check (query explicitly gave p != defaulted_inputs[p])
            for p_name, q_val in query_cfg_params.items():
                if p_name in def_inputs and isinstance(def_inputs[p_name], (int, float)):
                    d_val = float(def_inputs[p_name])
                    tol = max(0.01 * abs(d_val), 1e-4)
                    if abs(float(q_val) - d_val) > tol:
                        parameter_adoption_violations.append(
                            f"{th}: 题干显式指定 {p_name}={q_val} 被静默回退为默认值 {d_val}"
                        )
            # Rule 2: Anti-False-Claim on [TOOL:...] Clauses (never let query echo whitelist excuse lying about tool inputs!)
            for p_name, c_val in clause_cfg_params.items():
                if p_name in def_inputs and isinstance(def_inputs[p_name], (int, float)):
                    d_val = float(def_inputs[p_name])
                    tol = max(0.01 * abs(d_val), 1e-4)
                    if abs(float(c_val) - d_val) > tol:
                        parameter_adoption_violations.append(
                            f"{th}: 结论句声称采用 {p_name}={c_val}，但工具实际按默认假设 {d_val} 计算"
                        )
                elif p_name in app_inputs and isinstance(app_inputs[p_name], (int, float)):
                    a_val = float(app_inputs[p_name])
                    tol = max(0.01 * abs(a_val), 1e-4)
                    if abs(float(c_val) - a_val) > tol:
                        parameter_adoption_violations.append(
                            f"{th}: 结论句声称参数 {p_name}={c_val} 与工具实参 {a_val} 不一致"
                        )

        # Rule 3: Regulatory weight-class contradiction check against valid check_uas_regulatory_classification output
        for reg_th, t_out in valid_tool_map.items():
            if t_out.get("tool_name") != "check_uas_regulatory_classification" or not t_out.get("valid_input"):
                continue
            expected_cls = str(t_out.get("weight_category_zh", "")).strip()
            if expected_cls not in {"微型", "轻型", "小型", "中型", "大型"}:
                continue
            for m_cls in re.finditer(
                r"(?:判定为|应划为|划为|定为|属于|归类为|分类为|分级\s*[为=＝:：]\s*)(?:民用)?(微型|轻型|小型|中型|大型)(?:民用)?(?:无人(?:驾驶航空)?机|无人机|机)?",
                prose_clean,
            ):
                claimed_cls = m_cls.group(1)
                prefix_12 = prose_clean[max(0, m_cls.start() - 12) : m_cls.start()]
                suffix_10 = prose_clean[m_cls.end() : m_cls.end() + 10]
                if any(neg in prefix_12 for neg in ("非", "不", "未", "无", "若", "如", "假设", "假如", "否", "满足")):
                    continue
                if suffix_10.startswith(("需", "须", "应满足", "条件", "定义", "标准")):
                    continue
                if claimed_cls != expected_cls:
                    parameter_adoption_violations.append(
                        f"{reg_th}: 结论句判定为{claimed_cls}，与法定分类工具核算结论 {expected_cls} 矛盾"
                    )

        # Build local clause verification scope (ONLY from locally cited IDs + user query/slots!)
        scope_dim_pool: dict[str, list[float]] = defaultdict(list)
        for d, vals in user_dim_pool.items():
            scope_dim_pool[d].extend(vals)
        scope_codes: set[str] = set()
        scope_compact_parts = [user_compact]

        # If clause has valid local citations, bind strictly to those citations!
        # Only when NO citations are on the clause (already flagged in uncited_clauses), check against evidence to distinguish uncited vs fabricated number
        target_cits = effective_cits if effective_cits else list(valid_ids)
        for cid in target_cits:
            if cid in ev_dim_pools:
                for d, vals in ev_dim_pools[cid].items():
                    scope_dim_pool[d].extend(vals)
                scope_codes |= ev_code_sets[cid]
                scope_compact_parts.append(ev_prose_compact[cid])
            elif cid in tool_dim_pools:
                for d, vals in tool_dim_pools[cid].items():
                    scope_dim_pool[d].extend(vals)
                scope_codes |= tool_code_sets[cid]
                scope_compact_parts.append(tool_compact[cid])

        scope_compact = " ".join(scope_compact_parts)

        # Verify standard / regulation / clause codes
        for raw_code in std_codes:
            norm_c = normalize_exact_code(raw_code)
            if norm_c in query_codes and is_overall_abstention:
                continue
            if norm_c in query_codes or norm_c in scope_codes or norm_c in scope_compact:
                continue
            unverified_numbers.append(raw_code.strip())

        # Verify physical quantities + units
        for q_item in quantities:
            if not _quantity_matches_pool(q_item, scope_dim_pool, scope_compact):
                unverified_numbers.append(q_item["raw"])

        # Focused T5 authority guardrail (per Sec 4.2.2 Rule 5)
        for cid in effective_cits:
            entry = valid_ev_map.get(cid)
            if entry is None or entry.authority_tier != "T5_ungranted_patent_competition_community":
                continue
            needs_caveat = False
            if entry.doc_type == "patent_document":
                needs_caveat = True
            elif entry.doc_type in {"competition_spec", "standard_catalog_meta"}:
                needs_caveat = True
            elif _AIRWORTHINESS_MANDATORY_CLAIM_RE.search(prose_clean):
                needs_caveat = True

            if needs_caveat:
                # Check local clause OR overall answer near this citation for T5 disclaimer
                if not (_T5_DISCLAIMER_RE.search(prose_clean) or _T5_DISCLAIMER_RE.search(normalized)):
                    authority_violations.append(f"{cid}({entry.doc_type})")

    invalid_final = sorted(invalid_used_set)
    unverified_unique = sorted(set(unverified_numbers))
    auth_unique = sorted(set(authority_violations))
    param_viol_unique = sorted(set(parameter_adoption_violations))
    missing_citations = len(uncited_clauses) > 0

    passed = (
        len(invalid_final) == 0
        and len(unverified_unique) == 0
        and len(auth_unique) == 0
        and len(param_viol_unique) == 0
        and not missing_citations
    )

    notes_parts: list[str] = []
    if invalid_final:
        notes_parts.append(f"检测到无效或未检索到的引用编号: {', '.join(invalid_final[:5])}")
    if missing_citations:
        notes_parts.append(f"存在 {len(uncited_clauses)} 处事实断言缺少合法引用编号")
    if unverified_unique:
        notes_parts.append(f"以下数值/单位或标准号未在所引证据/工具结果中核实: {', '.join(unverified_unique[:6])}")
    if auth_unique:
        notes_parts.append(f"引用低效力T5来源缺少非强制/未授权边界声明: {', '.join(auth_unique[:4])}")
    if param_viol_unique:
        notes_parts.append(f"检测到工具参数静默丢弃或虚假参数采用: {'; '.join(param_viol_unique[:3])}")

    summary = VerificationSummary(
        valid_citations=valid_used,
        invalid_citations=invalid_final,
        unverified_numbers=unverified_unique,
        authority_violations=auth_unique,
        parameter_adoption_violations=param_viol_unique,
        uncited_factual_clauses=uncited_clauses,
        cited_sentence_count=cited_count,
        factual_sentence_count=factual_count,
        repaired=False,
        sanitized_by_fallback=False,
        passed=passed,
        notes="；".join(notes_parts) if notes_parts else "全部引用编号、物理量纲数值、工具实参溯源与证据效力边界均通过核验",
    )
    return normalized, summary


def verify_and_normalize_citations(
    raw_answer: str,
    evidence: list[Evidence],
    query: str = "",
    *,
    tool_outputs: list[dict[str, Any]] | None = None,
    design_slots: dict[str, Any] | None = None,
) -> tuple[str, VerificationSummary]:
    """Backward-compatible entry point delegating to GroundedPhysicsVerifier."""
    return verify_grounded_physics_and_authority(
        raw_answer,
        evidence,
        query=query,
        tool_outputs=tool_outputs,
        design_slots=design_slots,
    )


def _count_substantive_prose_chars(text: str) -> int:
    stripped = _BRACKETED_CITATION_RE.sub(" ", text or "")
    stripped = stripped.replace("[引用未检索到]", " ")
    stripped = re.sub(r"[#*_`|>\-]+", " ", stripped)
    return len(re.findall(r"[\u4e00-\u9fffA-Za-z0-9]", stripped))


_REPAIR_PROMPT_LEAK_MARKERS = (
    "物理量纲与引用核验器",
    "违规项修正",
    "核验器检出",
    "物理量纲与引用核验器检出的违规项",
    "【唯一合法工程工具计算结果】",
    "【唯一合法检索证据列表】",
    "待修正草稿：",
)


def _clean_empty_shells_and_renumber(text: str) -> str:
    """Remove bare citation-only lines, prompt leaks, orphaned lead-ins, and empty headings, then renumber ordered lists."""
    lines = (text or "").splitlines()
    filtered: list[str] = []
    skipping_leak_section = False
    for line in lines:
        s_line = line.strip()
        if not s_line:
            continue
        is_md_heading = bool(re.match(r"^#{1,6}\s+", s_line))
        is_bold_heading = bool(re.fullmatch(r"\*\*[^*]{2,80}\*\*[：:]?", s_line))
        if any(marker in s_line for marker in _REPAIR_PROMPT_LEAK_MARKERS):
            if is_md_heading or is_bold_heading or "违规项" in s_line or "检出" in s_line:
                skipping_leak_section = True
            continue
        if skipping_leak_section:
            if is_md_heading:
                skipping_leak_section = False
            else:
                continue
        if s_line.startswith("#") or re.fullmatch(r"[-*_]{3,}", s_line):
            filtered.append(s_line)
            continue
        if s_line.startswith("|") or re.match(r"^(?:表注|注|数据来源|来源|依据)[：:]", s_line):
            filtered.append(s_line)
            continue
        # Strip citation tags, list prefixes, and punctuation to measure substantive content
        no_cit = _BRACKETED_CITATION_RE.sub(" ", s_line).replace("[引用未检索到]", " ")
        no_prefix = re.sub(r"^(?:[-*•]+|\d+[.)、]|[（(]\d+[）)])\s*", "", no_cit.strip())
        sub_chars = re.findall(r"[\u4e00-\u9fffA-Za-z0-9]", no_prefix)
        if len(sub_chars) < 8:
            continue
        filtered.append(s_line)

    # Remove dangling colon-ending lead-in lines before empty-heading pruning
    no_dangling_leadins: list[str] = []
    for i, s_line in enumerate(filtered):
        if s_line.endswith(("：", ":")) and not s_line.startswith("#"):
            has_body = False
            first_non_colon_nxt = ""
            for j in range(i + 1, len(filtered)):
                nxt = filtered[j]
                if re.match(r"^#{1,6}\s+", nxt) or re.fullmatch(r"[-*_]{3,}", nxt):
                    break
                if not nxt.endswith(("：", ":")):
                    first_non_colon_nxt = nxt
                    has_body = True
                    break
            if not has_body:
                continue
            if re.search(r"(?:为|是|如下|结果如下|计算如下)[：:]$", s_line):
                is_structured_or_numeric = (
                    first_non_colon_nxt.startswith(("-", "*", "•", "|", "$$", "\\["))
                    or bool(re.match(r"^\d+[.)、]\s", first_non_colon_nxt))
                    or bool(re.search(r"\d", first_non_colon_nxt))
                )
                if not is_structured_or_numeric:
                    continue
        no_dangling_leadins.append(s_line)

    # Remove empty headings that have no substantive content lines before the next heading or EOF
    no_empty_headings: list[str] = []
    for i, s_line in enumerate(no_dangling_leadins):
        h_m = re.match(r"^(#{1,6})\s+(.+)$", s_line)
        if h_m:
            has_body = False
            for j in range(i + 1, len(no_dangling_leadins)):
                nxt = no_dangling_leadins[j]
                if re.match(r"^#{1,6}\s+", nxt):
                    break
                if not re.fullmatch(r"[-*_]{3,}", nxt):
                    has_body = True
                    break
            if not has_body:
                continue
        no_empty_headings.append(s_line)

    # Collapse consecutive horizontal rules and trim leading/trailing horizontal rules
    collapsed_rules: list[str] = []
    for s_line in no_empty_headings:
        is_rule = bool(re.fullmatch(r"[-*_]{3,}", s_line))
        if is_rule and (not collapsed_rules or bool(re.fullmatch(r"[-*_]{3,}", collapsed_rules[-1]))):
            continue
        collapsed_rules.append(s_line)
    while collapsed_rules and re.fullmatch(r"[-*_]{3,}", collapsed_rules[-1]):
        collapsed_rules.pop()

    # Renumber contiguous ordered lists starting from 1
    renumbered: list[str] = []
    num_seq = 0
    paren_seq = 0
    for s_line in collapsed_rules:
        if s_line.startswith("#") or re.fullmatch(r"[-*_]{3,}", s_line):
            num_seq = 0
            paren_seq = 0
            renumbered.append(s_line)
            continue
        m_num = re.match(r"^(\d+)([.)、]\s+)(.+)$", s_line)
        m_par = re.match(r"^([（(])(\d+)([）)]\s*)(.+)$", s_line)
        if m_num:
            num_seq += 1
            paren_seq = 0
            renumbered.append(f"{num_seq}{m_num.group(2)}{m_num.group(3)}")
        elif m_par:
            paren_seq += 1
            num_seq = 0
            renumbered.append(f"{m_par.group(1)}{paren_seq}{m_par.group(3)}{m_par.group(4)}")
        else:
            if not s_line.startswith(("-", "*", "•", "|")):
                num_seq = 0
                paren_seq = 0
            renumbered.append(s_line)
    return "\n".join(renumbered).strip()


def _build_deterministic_extractive_card(
    evidence: list[Evidence],
    tool_outputs: list[dict[str, Any]],
) -> str:
    """Assemble zero-hallucination deterministic evidence summary card when generation/rewrite cannot be verified."""
    blocks: list[str] = []
    if tool_outputs:
        for t in tool_outputs:
            raw_sum = str(t.get("formatted_summary", "")).split("\n[输入参数溯源]", 1)[0].strip()
            if raw_sum:
                t_handle = str(t.get("tool_handle", "")).strip()
                clean_sum = re.sub(r"^\[TOOL:[^\]]+\]\s*", "", raw_sum)
                clean_sum = re.sub(r"[；;。！？]+", "，", clean_sum).rstrip("，。 ")
                if t_handle:
                    blocks.append(f"- {clean_sum} [{t_handle}]。")
                else:
                    blocks.append(f"- {raw_sum}")
    if evidence:
        top_sorted = sorted(
            evidence,
            key=lambda ev: (-ev.entry.authority_rank, -ev.score, ev.id),
        )[:3]
        for ev in top_sorted:
            ent = ev.entry
            raw_sec = ent.section or ent.doc_type
            clean_sec = _ACADEMIC_REF_BRACKET_RE.sub("", _ISOLATED_NUM_CIT_RE.sub("", raw_sec))
            clean_sec = re.sub(r"\s+", " ", clean_sec).strip() or ent.doc_type
            clean_body = _ACADEMIC_REF_BRACKET_RE.sub("", _ISOLATED_NUM_CIT_RE.sub("", ent.text))
            clean_body = re.sub(r"\s+", " ", clean_body).strip()
            snippet = clean_body[:220]
            m_end = re.search(r"^.{40,220}?[。！？]", clean_body)
            if m_end:
                snippet = m_end.group(0)
            if snippet.count("$$") % 2 == 1:
                last_dd = snippet.rfind("$$")
                snippet = snippet[:last_dd].rstrip(" ：:，,") if last_dd >= 12 else snippet.replace("$$", " ")
            if snippet.count("$") % 2 == 1:
                last_d = snippet.rfind("$")
                snippet = snippet[:last_d].rstrip(" ：:，,") if last_d >= 12 else snippet.replace("$", " ")
            snippet = re.sub(r"[；;。！？]+", "，", snippet).rstrip("，。 ")
            t5_note = ""
            if ent.authority_tier == "T5_ungranted_patent_competition_community":
                t5_note = "（注：该引用属T5参考级来源/未经实质审查或不含标准正文，不构成适航审定强制依据）"
            blocks.append(f"- 《{ent.title}》({clean_sec})：{snippet} [{ent.id}]{t5_note}。")
    if blocks:
        return "【受控证据摘要卡片（原文直采，零外推）】\n" + "\n".join(blocks)
    return "当前知识库中未检索到支持该问题的有效法规、标准或航空工程技术证据，无法确认具体参数。"


def surgical_fallback_sanitize(
    text: str,
    initial_summary: VerificationSummary,
    evidence: list[Evidence],
    *,
    query: str = "",
    tool_outputs: list[dict[str, Any]] | None = None,
    design_slots: dict[str, Any] | None = None,
) -> tuple[str, VerificationSummary]:
    """Surgically excise unverified/hallucinated clauses, clean empty shells, inject T5 disclaimers, and re-verify."""
    initial_issues = [initial_summary.notes] if initial_summary.notes else []
    valid_ev_map = {e.id: e.entry for e in evidence}

    # Collapse multiline $$ ... $$ blocks first, then split by sentence/line & semicolon sub-clauses
    collapsed_text = _collapse_multiline_math_blocks(text)
    coarse_segments = [seg.strip() for seg in re.split(r"(?<=[。！？\n])", collapsed_text) if seg.strip()]
    raw_segments: list[str] = []
    for c_seg in coarse_segments:
        should_split, semi_parts, lead_head_cits, trailing_cits = _analyze_semicolon_sentence(c_seg)
        if should_split:
            for p_idx, p in enumerate(semi_parts):
                has_own = bool(_BRACKETED_CITATION_RE.search(p)) or ("[引用未检索到]" in p)
                extra_cits = list(lead_head_cits) if (p_idx > 0 and lead_head_cits) else []
                if not has_own:
                    extra_cits = list(dict.fromkeys(trailing_cits + lead_head_cits))
                tag_suffix = "".join(f"[{c}]" for c in extra_cits if f"[{c}]" not in p)
                if tag_suffix:
                    base_p = p.rstrip("。！？ ")
                    end_p = p[-1] if p.endswith(("。", "！", "？")) else "。"
                    raw_segments.append(f"{base_p} {tag_suffix}{end_p}")
                else:
                    raw_segments.append(p if p.endswith(("。", "！", "？")) else p + "。")
        else:
            raw_segments.append(c_seg)
    kept_segments: list[str] = []
    lead_cits_tag = ""

    for seg_idx, seg in enumerate(raw_segments):
        if seg.startswith("#") or re.fullmatch(r"[-*_]{3,}", seg):
            lead_cits_tag = ""
            kept_segments.append(seg)
            continue
        if seg.endswith(("：", ":")):
            l_cits = [
                next(g for g in m.groups() if g is not None)
                for m in _BRACKETED_CITATION_RE.finditer(seg)
            ]
            lead_cits_tag = "".join(f"[{c}]" for c in l_cits) if l_cits else ""
            kept_segments.append(seg)
            continue

        is_math_or_bullet = (
            seg.startswith(("$$", "\\[", "**", "-", "*", "•"))
            or bool(re.match(r"^\d+[.)、]\s", seg))
        )
        la_cits = _lookahead_line_citations(
            raw_segments,
            seg_idx,
            is_display_or_emphasis=seg.startswith(("$$", "\\[", "**")),
        )
        lookahead_tag = "".join(f"[{c}]" for c in la_cits) if la_cits else ""

        eff_lead_tag = lead_cits_tag or lookahead_tag
        if not seg.startswith(("-", "*", "•")) and not re.match(r"^\d+[.)、]\s", seg):
            lead_cits_tag = ""
        probe_seg = (
            f"{seg} {eff_lead_tag}"
            if (eff_lead_tag and (is_math_or_bullet or lookahead_tag or not _BRACKETED_CITATION_RE.search(seg)))
            else seg
        )

        # Test each segment individually
        seg_norm, seg_ver = verify_grounded_physics_and_authority(
            probe_seg,
            evidence,
            query=query,
            tool_outputs=tool_outputs,
            design_slots=design_slots,
        )
        if (
            seg_ver.invalid_citations
            or seg_ver.unverified_numbers
            or seg_ver.uncited_factual_clauses
            or seg_ver.parameter_adoption_violations
        ):
            continue
        if seg_ver.authority_violations:
            # Inject explicit T5 caveat rather than discarding valid engineering content
            caveat_labels: list[str] = []
            for cid in seg_ver.valid_citations:
                ent = valid_ev_map.get(cid)
                if ent and ent.authority_tier == "T5_ungranted_patent_competition_community":
                    if ent.legal_status == "withdrawn_or_invalid":
                        caveat_labels.append(f"{cid} 属视为撤回/失效专利")
                    elif ent.legal_status == "utility_model_U":
                        caveat_labels.append(f"{cid} 属未经实质审查的实用新型专利")
                    elif ent.legal_status == "pending_application_A":
                        caveat_labels.append(f"{cid} 属在审发明专利申请")
                    elif ent.doc_type == "competition_spec":
                        caveat_labels.append(f"{cid} 属非强制竞赛任务指标")
                    elif ent.doc_type == "standard_catalog_meta":
                        caveat_labels.append(f"{cid} 仅为标准目录元数据（不含正文条文）")
                    else:
                        caveat_labels.append(f"{cid} 属开源工程参考文档")
            suffix_note = (
                f"（注：{'；'.join(caveat_labels) or '所引T5资料属低效力参考来源'}，仅供参考，不构成法定强制适航审定依据。）"
            )
            seg_norm = seg_norm.rstrip("。！？ ") + suffix_note
        kept_segments.append(seg_norm)

    cleaned_body = _clean_empty_shells_and_renumber("\n".join(kept_segments)) if kept_segments else ""
    used_degraded_card = False
    if cleaned_body:
        sanitized_text = cleaned_body
    else:
        # Clean honest fallback if all draft sentences were hallucinated or stripped as empty shells
        used_degraded_card = True
        if tool_outputs or evidence:
            if evidence and not tool_outputs and evidence[0].entry.doc_type == "standard_catalog_meta":
                top_e = evidence[0].entry
                sanitized_text = (
                    f"根据检索证据，当前知识库仅收录了《{top_e.title}》的标准目录元数据 [{top_e.id}]，"
                    "未收录该标准正文的具体技术指标条文，无法提供未经核实的正文数值。"
                )
            else:
                sanitized_text = _build_deterministic_extractive_card(evidence, tool_outputs or [])
        else:
            sanitized_text = "当前知识库中未检索到支持该问题的有效法规、标准或航空工程技术证据，无法确认具体参数。"

    # MANDATORY second-pass re-verification to refresh clean VerificationSummary (closes RT-R2-P0-03!)
    final_text, final_summary = verify_grounded_physics_and_authority(
        sanitized_text,
        evidence,
        query=query,
        tool_outputs=tool_outputs,
        design_slots=design_slots,
    )
    prose_len = _count_substantive_prose_chars(final_text)
    is_abstention = _is_genuine_kb_abstention(final_text)
    if (final_summary.factual_sentence_count == 0 or prose_len < 40) and not is_abstention:
        if evidence or tool_outputs:
            card_text = _build_deterministic_extractive_card(evidence, tool_outputs or [])
            final_text, final_summary = verify_grounded_physics_and_authority(
                card_text,
                evidence,
                query=query,
                tool_outputs=tool_outputs,
                design_slots=design_slots,
            )
        final_summary.passed = False
        final_summary.notes = (
            (final_summary.notes + "；" if final_summary.notes else "")
            + "原始草稿经清洗后有效事实不足，已降级为受控原文摘要卡片"
        )
    elif used_degraded_card and not is_abstention and (evidence or tool_outputs):
        final_summary.passed = False

    final_summary.repaired = True
    final_summary.sanitized_by_fallback = True
    final_summary.initial_issues = initial_issues
    return final_text, final_summary


# ============================================================================
# 3. SessionManager & Deterministic RequirementGate / Contradiction / Slot Parser
# ============================================================================


class SessionManager:
    """Thread-safe multi-turn session store tracking design slots and clarification state."""

    def __init__(self, max_sessions: int = 512):
        self._lock = threading.Lock()
        self._sessions: dict[str, SessionRecord] = {}
        self._max_sessions = max_sessions

    def get_or_create(self, session_id: str | None) -> SessionRecord | None:
        if not session_id or not session_id.strip():
            return None
        sid = session_id.strip()
        with self._lock:
            rec = self._sessions.get(sid)
            if rec is None:
                if len(self._sessions) >= self._max_sessions:
                    oldest_key = min(self._sessions, key=lambda k: self._sessions[k].updated_at)
                    self._sessions.pop(oldest_key, None)
                rec = SessionRecord(session_id=sid, updated_at=time.time())
                self._sessions[sid] = rec
            return rec

    def update(
        self,
        session_id: str | None,
        *,
        user_query: str,
        assistant_answer: str,
        merged_slots: dict[str, Any],
        explicit_slot_keys: list[str] | None = None,
        pending_clarification: bool = False,
        pending_original_query: str = "",
        missing_slots: list[str] | None = None,
    ) -> None:
        if not session_id or not session_id.strip():
            return
        with self._lock:
            rec = self._sessions.get(session_id.strip())
            if rec is None:
                rec = SessionRecord(session_id=session_id.strip())
                self._sessions[session_id.strip()] = rec
            rec.design_slots = dict(merged_slots)
            if explicit_slot_keys is not None:
                rec.explicit_slot_keys = sorted({str(k) for k in explicit_slot_keys if str(k).strip()})
            rec.history.append({"role": "user", "content": user_query})
            rec.history.append({"role": "assistant", "content": assistant_answer[:1200]})
            rec.history = rec.history[-12:]
            rec.pending_clarification = pending_clarification
            rec.pending_original_query = pending_original_query
            rec.missing_slots = list(missing_slots or [])
            rec.updated_at = time.time()


_NUM_CONN = r"(?:达到|高达|达|约为|约|为|是|=|:|：)?\s*"
_CFG_CONN = r"(?:取为|设为|设定为|达到|高达|按|取|达|约为|约|为|是|=|:|：)?\s*"

_UNIT_INTERVAL_FIELDS: frozenset[str] = frozenset({
    "figure_of_merit",
    "motor_eta",
    "esc_eta",
    "cruise_prop_eta",
    "non_battery_empty_fraction",
    "transition_power_factor",
    "pack_integration_factor",
    "max_dod",
    "eol_soh",
    "fin_efficiency",
})
_UNIT_INTERVAL_LE_ONE_FIELDS: frozenset[str] = _UNIT_INTERVAL_FIELDS - {"transition_power_factor"}
_NON_DEFAULTED_INFO_SLOTS: frozenset[str] = frozenset({
    "num_rotors",
    "is_coaxial",
    "operation_mode",
    "is_passenger_carrying",
    "airframe_layout",
})

_SLOT_PATTERNS: tuple[tuple[str, re.Pattern[str], float], ...] = (
    ("mtow_kg", re.compile(rf"(?:最大起飞(?:重量|质量)|起飞总重|总重|全重|MTOW)\s*{_NUM_CONN}(?P<val>\d+(?:\.\d+)?)\s*(?:kg|千克|公斤)", re.I), 1.0),
    ("mtow_kg", re.compile(rf"(?:最大起飞(?:重量|质量)|起飞总重|MTOW)\s*{_NUM_CONN}(?P<val>\d+(?:\.\d+)?)\s*(?:g|克)(?![A-Za-z])", re.I), 0.001),
    ("empty_weight_kg", re.compile(rf"(?:空机(?:重量|质量)|空重|结构空重)\s*{_NUM_CONN}(?P<val>\d+(?:\.\d+)?)\s*(?:kg|千克|公斤)", re.I), 1.0),
    ("empty_weight_kg", re.compile(rf"(?:空机(?:重量|质量)|空重)\s*{_NUM_CONN}(?P<val>\d+(?:\.\d+)?)\s*(?:g|克)(?![A-Za-z])", re.I), 0.001),
    ("payload_kg", re.compile(rf"(?:有效载荷|任务载荷|商载|载重|载荷(?:质量|重量)?)\s*{_NUM_CONN}(?P<val>\d+(?:\.\d+)?)\s*(?:kg|千克|公斤)", re.I), 1.0),
    ("non_battery_empty_fraction", re.compile(rf"(?:除电池外(?:空机|结构)(?:质量|重量)?(?:分数|比|占比)|结构空重(?:比|比例|占比)|结构(?:质量|重量)(?:分数|比|占比)|非电池空重(?:分数|比|占比)|非电池空机分数|非电池结构占比|空机(?:重量|质量)分数|空重比例)\s*(?:[（(]?\s*f_?empty(?:,non_?batt)?\s*[）)]?)?\s*{_CFG_CONN}(?P<val>\d+(?:\.\d+)?)\s*(?P<pct>%)?", re.I), 1.0),
    ("range_km", re.compile(rf"(?:设计航程|巡航航程|(?:单程|往返|总|目标)?航程|巡航距离|飞行距离|作战半径|配送距离)\s*{_CFG_CONN}(?P<val>\d+(?:\.\d+)?)\s*(?:km|千米|公里)", re.I), 1.0),
    ("max_speed_kmh", re.compile(rf"(?:最大(?:设计)?(?:平飞)?速度|最大飞行速度|最大空速)\s*{_CFG_CONN}(?P<val>\d+(?:\.\d+)?)\s*km/h", re.I), 1.0),
    ("max_speed_kmh", re.compile(rf"(?:最大(?:设计)?(?:平飞)?速度|最大飞行速度|最大空速)\s*{_CFG_CONN}(?P<val>\d+(?:\.\d+)?)\s*m/s", re.I), 3.6),
    ("cruise_speed_kmh", re.compile(rf"(?:(?:经济)?巡航(?:空速|速度|真空速|飞行速度)|平飞速度|V_cruise)\s*{_CFG_CONN}(?P<val>\d+(?:\.\d+)?)\s*km/h", re.I), 1.0),
    ("cruise_speed_mps", re.compile(rf"(?:(?:经济)?巡航(?:空速|速度|真空速|飞行速度)|前飞速度|V_cruise)\s*{_CFG_CONN}(?P<val>\d+(?:\.\d+)?)\s*m/s", re.I), 1.0),
    ("headwind_speed_kmh", re.compile(rf"(?:逆风(?:风速|速度)?|顶风(?:风速)?)\s*{_CFG_CONN}(?P<val>\d+(?:\.\d+)?)\s*km/h", re.I), 1.0),
    ("headwind_speed_mps", re.compile(rf"(?:逆风(?:风速|速度)?|顶风(?:风速)?)\s*{_CFG_CONN}(?P<val>\d+(?:\.\d+)?)\s*m/s", re.I), 1.0),
    ("altitude_m", re.compile(rf"(?:海拔(?:高度)?|起降海拔|高原海拔)\s*{_CFG_CONN}(?P<val>\d+(?:\.\d+)?)\s*km(?![a-zA-Z])", re.I), 1000.0),
    ("altitude_m", re.compile(rf"(?:海拔(?:高度)?|起降海拔|高原海拔)\s*{_CFG_CONN}(?P<val>\d+(?:\.\d+)?)\s*(?:m|米)(?![/²³⁴a-zA-Z])", re.I), 1.0),
    ("delta_isa_c", re.compile(rf"(?:ISA\s*(?P<val>[+-]\s*\d+(?:\.\d+)?)\s*(?:°C|℃|K)?|(?:相对ISA(?:标准大气)?温差|ISA温差|大气温差|温度偏差)\s*(?:[（(]?\s*ΔT\s*[）)]?)?\s*{_CFG_CONN}(?P<val2>[+-]?\s*\d+(?:\.\d+)?)\s*(?:°C|℃|K)?)", re.I), 1.0),
    ("max_agl_m", re.compile(rf"(?:真高|作业高度|飞行真高|离地高度|AGL)\s*{_CFG_CONN}(?P<val>\d+(?:\.\d+)?)\s*(?:m|米)(?![/²³⁴a-zA-Z])", re.I), 1.0),
    ("rotor_radius_m", re.compile(rf"(?:(?:单?旋翼|单桨|桨盘|螺旋桨|转子)半径\s*{_CFG_CONN}|R\s*[=:：]\s*)(?P<val>\d+(?:\.\d+)?)\s*(?:m|米)(?![m/²³⁴a-zA-Z])", re.I), 1.0),
    ("rotor_radius_m", re.compile(rf"(?:(?:单?旋翼|单桨|桨盘|螺旋桨|转子)半径\s*{_CFG_CONN}|R\s*[=:：]\s*)(?P<val>\d+(?:\.\d+)?)\s*mm(?![a-zA-Z])", re.I), 0.001),
    ("rotor_diameter_m", re.compile(rf"(?:(?:单?旋翼|单桨|桨盘|螺旋桨|桨叶|风轮)直径|旋翼外径|桨径|D_?rotor)\s*{_CFG_CONN}(?P<val>\d+(?:\.\d+)?)\s*(?:m|米)(?![m/²³⁴a-zA-Z])", re.I), 1.0),
    ("rotor_diameter_m", re.compile(rf"(?:(?:单?旋翼|单桨|桨盘|螺旋桨|桨叶|风轮)直径|旋翼外径|桨径|D_?rotor)\s*{_CFG_CONN}(?P<val>\d+(?:\.\d+)?)\s*mm(?![a-zA-Z])", re.I), 0.001),
    ("coaxial_interference_factor", re.compile(rf"(?:共轴(?:上下旋翼)?(?:诱导功率)?干扰因子|共轴干扰系数)\s*(?:[（(]?\s*(?:κ_?coax|kappa_?coax)\s*[）)]?)?\s*{_CFG_CONN}(?P<val>\d+(?:\.\d+)?)", re.I), 1.0),
    ("num_rotors", re.compile(r"(?:(\d+)\s*(?:旋翼|桨|轴(?!承))|旋翼(?:总数|数量)\s*[=:：]?\s*(\d+))", re.I), 1.0),
    ("rpm_hover", re.compile(rf"(?:悬停工作转速|悬停转速|工作转速|转速)\s*{_CFG_CONN}(?P<val>\d+(?:\.\d+)?)\s*(?:RPM|r/min|转/分)", re.I), 1.0),
    ("chord_75_m", re.compile(rf"(?:(?:75%?\s*半径(?:处)?(?:桨叶)?弦长|桨叶(?:75%|平均)?弦长|75%弦长)\s*(?:c_?0\.?75)?\s*{_CFG_CONN})(?P<val>\d+(?:\.\d+)?)\s*(?:m|米)(?![m/²³⁴a-zA-Z])", re.I), 1.0),
    ("chord_75_m", re.compile(rf"(?:(?:75%?\s*半径(?:处)?(?:桨叶)?弦长|桨叶(?:75%|平均)?弦长|75%弦长)\s*(?:c_?0\.?75)?\s*{_CFG_CONN})(?P<val>\d+(?:\.\d+)?)\s*mm(?![a-zA-Z])", re.I), 0.001),
    ("figure_of_merit", re.compile(rf"(?:(?:单?旋翼)?(?:悬停)?品质因数|(?<![A-Za-z])FM(?![A-Za-z]))\s*{_CFG_CONN}(?P<val>\d+(?:\.\d+)?)\s*(?P<pct>%)?", re.I), 1.0),
    ("motor_eta", re.compile(rf"(?:(?:驱动)?电机(?:总)?效率|电动机效率)\s*(?:[（(]?\s*η_?motor\s*[）)]?)?\s*{_CFG_CONN}(?P<val>\d+(?:\.\d+)?)\s*(?P<pct>%)?", re.I), 1.0),
    ("esc_eta", re.compile(rf"(?:电调效率|ESC效率|逆变器效率|控制器效率)\s*(?:[（(]?\s*η_?esc\s*[）)]?)?\s*{_CFG_CONN}(?P<val>\d+(?:\.\d+)?)\s*(?P<pct>%)?", re.I), 1.0),
    ("avionics_power_kw", re.compile(rf"(?:机载航电(?:与任务载荷)?(?:常驻)?(?:电)?功率|航电(?:常驻)?(?:电)?功率|任务载荷(?:常驻)?(?:电)?功率)\s*(?:P_?avionics)?\s*{_CFG_CONN}(?P<val>\d+(?:\.\d+)?)\s*(?:kW|千瓦)", re.I), 1.0),
    ("avionics_power_kw", re.compile(rf"(?:机载航电(?:与任务载荷)?(?:常驻)?(?:电)?功率|航电(?:常驻)?(?:电)?功率)\s*(?:P_?avionics)?\s*{_CFG_CONN}(?P<val>\d+(?:\.\d+)?)\s*(?:W|瓦)(?![a-zA-Z/])", re.I), 0.001),
    ("cruise_lift_to_drag", re.compile(rf"(?:(?:固定翼|复合翼|倾转旋翼|巡航)?升阻比|(?<![A-Za-z])L/D(?![A-Za-z]))\s*(?:\(L/D\)[_a-z]*)?\s*{_CFG_CONN}(?P<val>\d+(?:\.\d+)?)", re.I), 1.0),
    ("cruise_prop_eta", re.compile(rf"(?:巡航推进(?:器)?效率|平飞推进效率|推进器效率|螺旋桨效率)\s*(?:[（(]?\s*η_?prop(?:,cruise)?\s*[）)]?)?\s*{_CFG_CONN}(?P<val>\d+(?:\.\d+)?)\s*(?P<pct>%)?", re.I), 1.0),
    ("hover_power_kw", re.compile(rf"(?:悬停(?:总|需用)?(?:电)?功率)\s*{_CFG_CONN}(?P<val>\d+(?:\.\d+)?)\s*(?:kW|千瓦)", re.I), 1.0),
    ("cruise_power_kw", re.compile(rf"(?:(?:巡航|平飞)(?:总|需用)?(?:电)?功率)\s*{_CFG_CONN}(?P<val>\d+(?:\.\d+)?)\s*(?:kW|千瓦)", re.I), 1.0),
    ("aux_power_kw", re.compile(rf"(?:附加(?:系统)?(?:常驻)?(?:电)?功率|辅助(?:系统)?(?:电)?功率)\s*(?:P_?aux)?\s*{_CFG_CONN}(?P<val>\d+(?:\.\d+)?)\s*(?:kW|千瓦)", re.I), 1.0),
    ("aux_power_kw", re.compile(rf"(?:附加(?:系统)?(?:常驻)?(?:电)?功率|辅助(?:系统)?(?:电)?功率)\s*(?:P_?aux)?\s*{_CFG_CONN}(?P<val>\d+(?:\.\d+)?)\s*(?:W|瓦)(?![a-zA-Z/])", re.I), 0.001),
    ("takeoff_hover_sec", re.compile(rf"(?:(?:垂直)?起飞(?:悬停)?(?:时长|时间)?)\s*(?:t_?to)?\s*{_CFG_CONN}(?P<val>\d+(?:\.\d+)?)\s*(?:s|sec|秒)", re.I), 1.0),
    ("takeoff_hover_sec", re.compile(rf"(?:(?:垂直)?起飞(?:悬停)?(?:时长|时间)?)\s*(?:t_?to)?\s*{_CFG_CONN}(?P<val>\d+(?:\.\d+)?)\s*(?:min|分钟)", re.I), 60.0),
    ("landing_hover_sec", re.compile(rf"(?:(?:垂直)?(?:着陆|降落)(?:悬停)?(?:时长|时间)?)\s*(?:t_?land)?\s*{_CFG_CONN}(?P<val>\d+(?:\.\d+)?)\s*(?:s|sec|秒)", re.I), 1.0),
    ("landing_hover_sec", re.compile(rf"(?:(?:垂直)?(?:着陆|降落)(?:悬停)?(?:时长|时间)?)\s*(?:t_?land)?\s*{_CFG_CONN}(?P<val>\d+(?:\.\d+)?)\s*(?:min|分钟)", re.I), 60.0),
    ("transition_sec", re.compile(rf"(?:(?:倾转|转换)?过渡(?:段)?(?:总)?(?:时长|时间)?)\s*(?:t_?trans)?\s*{_CFG_CONN}(?P<val>\d+(?:\.\d+)?)\s*(?:s|sec|秒)", re.I), 1.0),
    ("transition_sec", re.compile(rf"(?:(?:倾转|转换)?过渡(?:段)?(?:总)?(?:时长|时间)?)\s*(?:t_?trans)?\s*{_CFG_CONN}(?P<val>\d+(?:\.\d+)?)\s*(?:min|分钟)", re.I), 60.0),
    ("transition_power_factor", re.compile(rf"(?:过渡(?:段)?(?:相对)?(?:悬停)?功率(?:系数|因子)|过渡(?:段)?(?:\d+\s*(?:s|sec|秒)\s*)?功率(?:系数|因子))\s*(?:α_?trans)?\s*{_CFG_CONN}(?P<val>\d+(?:\.\d+)?)\s*(?P<pct>%)?", re.I), 1.0),
    ("reserve_min", re.compile(rf"(?:适航)?(?:备份|备用|余度)(?:巡航)?(?:时长|时间|航时)?\s*(?:t_?res)?\s*{_CFG_CONN}(?P<val>\d+(?:\.\d+)?)\s*(?:min|分钟)", re.I), 1.0),
    ("reserve_min", re.compile(rf"(?:适航)?(?:备份|备用|余度)(?:巡航)?(?:时长|时间|航时)?\s*(?:t_?res)?\s*{_CFG_CONN}(?P<val>\d+(?:\.\d+)?)\s*(?:s|sec|秒)", re.I), 1.0 / 60.0),
    ("cell_specific_energy_wh_kg", re.compile(rf"(?:电芯(?:级)?(?:标称)?比能量|电芯(?:质量)?能量密度|(?<!可用)(?<!电池包)(?<!包级)(?<!系统)(?:比能量|能量密度))\s*(?:[（(]?\s*e_?cell\s*[）)]?)?\s*{_CFG_CONN}(?P<val>\d+(?:\.\d+)?)\s*(?:Wh/kg|瓦时/千克)", re.I), 1.0),
    ("pack_integration_factor", re.compile(rf"(?:(?:电芯到电池包|系统|电池|CTP|Pack)?成组效率(?:系数)?|(?:电池|系统|电池包|CTP|Pack)?成组系数|成组率)\s*(?:[（(]?\s*κ_?pack\s*[）)]?)?\s*{_CFG_CONN}(?P<val>\d+(?:\.\d+)?)\s*(?P<pct>%)?", re.I), 1.0),
    ("max_dod", re.compile(rf"(?:最大(?:可用)?放电深度|放电深度|(?<![A-Za-z])DoD(?:_max)?(?![A-Za-z]))\s*{_CFG_CONN}(?P<val>\d+(?:\.\d+)?)\s*(?P<pct>%)?", re.I), 1.0),
    ("eol_soh", re.compile(rf"(?:寿命末期健康度(?:系数)?|电池健康度|(?<![A-Za-z])SOH(?:_EOL)?(?![A-Za-z]))\s*{_CFG_CONN}(?P<val>\d+(?:\.\d+)?)\s*(?P<pct>%)?", re.I), 1.0),
    ("electric_input_power_kw", re.compile(rf"(?:(?:悬停|爬升|峰值)?脉冲(?:输入)?电功率|(?:直流)?(?:母线|总线|峰值|脉冲|系统|输入|电池(?:输出)?|电源(?:输出)?|放电|电驱动?(?:输入)?|热脉冲)\s*(?:总)?(?:输入|输出|放电)?(?:电)?功率|总电功率|P_?elec)\s*(?:[（(]?\s*P_?elec\s*[）)]?)?\s*{_CFG_CONN}(?P<val>\d+(?:\.\d+)?)\s*(?:kW|千瓦)", re.I), 1.0),
    ("continuous_power_kw", re.compile(rf"(?:稳态(?:持续)?(?:工况|巡航)?(?:电)?功率|持续(?:稳态|工况)?(?:电)?功率)\s*{_CFG_CONN}(?P<val>\d+(?:\.\d+)?)\s*(?:kW|千瓦)", re.I), 1.0),
    ("bus_voltage_v", re.compile(rf"(?:(?:直流)?(?:母线|总线)(?:工作|额定)?电压|(?:系统|工作|额定|标称)电压|电池(?:包|组)?(?:工作|额定|标称)?电压)\s*(?:[（(]?\s*V_?bus\s*[）)]?)?\s*{_CFG_CONN}(?P<val>\d+(?:\.\d+)?)\s*(?:V|伏)", re.I), 1.0),
    ("pack_internal_resistance_mohm", re.compile(rf"(?:电池包)?(?:等效)?(?:总)?内阻\s*(?:R_?int)?\s*{_CFG_CONN}(?P<val>\d+(?:\.\d+)?)\s*(?:mΩ|毫欧|mohm)", re.I), 1.0),
    ("pack_internal_resistance_mohm", re.compile(rf"(?:电池包)?(?:等效)?(?:总)?内阻\s*(?:R_?int)?\s*{_CFG_CONN}(?P<val>\d+(?:\.\d+)?)\s*(?<![ma-zA-Z])(?:Ω|欧)", re.I), 1000.0),
    ("entropy_coeff_mv_per_k", re.compile(rf"(?:可逆熵热系数|熵热系数)\s*{_CFG_CONN}(?P<val>\d+(?:\.\d+)?)\s*mV/K", re.I), 1.0),
    ("batt_thermal_mass_kg", re.compile(rf"(?:电池(?:包)?(?:有效)?(?:受热)?(?:总)?质量|电池包?热质量)\s*{_CFG_CONN}(?P<val>\d+(?:\.\d+)?)\s*(?:kg|千克|公斤)", re.I), 1.0),
    ("batt_cp_j_kg_k", re.compile(rf"(?:电池(?:包)?(?:等效)?比热容?)\s*(?:c_?p(?:,batt)?)?\s*{_CFG_CONN}(?P<val>\d+(?:\.\d+)?)\s*(?:J/\(kg[·*]K\)|J/kg/K|J/kgK|J/\(kgK\))", re.I), 1.0),
    ("pcm_mass_kg", re.compile(rf"(?:(?:耦合|配置|加入|添加|填充|装填)\s*(?P<val>\d+(?:\.\d+)?)\s*(?:kg|千克|公斤)\s*[^\d，。；\n]{{0,12}}(?:相变材料|PCM)|(?:(?:耦合)?相变材料(?:质量)?|PCM(?:质量)?)\s*(?:m_?pcm)?\s*{_CFG_CONN}(?P<val2>\d+(?:\.\d+)?)\s*(?:kg|千克|公斤))", re.I), 1.0),
    ("pcm_mass_kg", re.compile(rf"(?:(?:耦合|配置|加入|添加|填充|装填)\s*(?P<val>\d+(?:\.\d+)?)\s*(?:g|克)(?![A-Za-z])\s*[^\d，。；\n]{{0,12}}(?:相变材料|PCM)|(?:(?:耦合)?相变材料(?:质量)?|PCM(?:质量)?)\s*(?:m_?pcm)?\s*{_CFG_CONN}(?P<val2>\d+(?:\.\d+)?)\s*(?:g|克)(?![A-Za-z]))", re.I), 0.001),
    ("pcm_melting_temp_c", re.compile(rf"(?:(?:PCM|相变(?:材料)?)(?:的)?(?:相变)?)?(?:熔点|相变温度|熔化温度)\s*(?:T_?melt)?\s*{_CFG_CONN}(?P<val>[+-]?\d+(?:\.\d+)?)\s*(?:°C|℃|摄氏度)", re.I), 1.0),
    ("pcm_latent_heat_kj_kg", re.compile(rf"(?:(?:PCM|相变(?:材料)?)(?:的)?(?:相变)?)?潜热\s*(?:L_?pcm)?\s*{_CFG_CONN}(?P<val>\d+(?:\.\d+)?)\s*(?:kJ/kg|千焦/千克|J/g)", re.I), 1.0),
    ("drive_thermal_mass_kg", re.compile(rf"(?:(?:电机\+电调|电机电调|电驱)(?:有效)?受热(?:总)?质量|电驱热质量)\s*{_CFG_CONN}(?P<val>\d+(?:\.\d+)?)\s*(?:kg|千克|公斤)", re.I), 1.0),
    ("drive_cp_j_kg_k", re.compile(rf"(?:电驱|电机电调)(?:等效)?比热容?\s*{_CFG_CONN}(?P<val>\d+(?:\.\d+)?)\s*(?:J/\(kg[·*]K\)|J/kg/K|J/kgK|J/\(kgK\))", re.I), 1.0),
    ("hover_burst_sec", re.compile(rf"(?:(?P<val>\d+(?:\.\d+)?)\s*(?:s|sec|秒)\s*(?:(?:悬停|大功率|高功率|峰值|突发|爆发|热)\s*){{0,3}}脉冲|(?:(?:峰值|突发|高功率|大功率|爆发|热)?悬停(?:脉冲)?|悬停脉冲|脉冲悬停|脉冲|持续高功率|持续工作|持续)\s*(?:时长|时间)?\s*{_CFG_CONN}(?P<val2>\d+(?:\.\d+)?)\s*(?:s|sec|秒))", re.I), 1.0),
    ("hover_burst_sec", re.compile(rf"(?:(?:峰值|突发|高功率|大功率|爆发|热)?悬停(?:脉冲)?|悬停脉冲|脉冲悬停|脉冲|持续高功率)\s*(?:时长|时间)?\s*{_CFG_CONN}(?P<val>\d+(?:\.\d+)?)\s*(?:min|分钟)", re.I), 60.0),
    ("ambient_temp_c", re.compile(rf"(?:环境温度|外界气温|大气温度)\s*{_CFG_CONN}(?P<val>[+-]?\d+(?:\.\d+)?)\s*(?:°C|℃|摄氏度)", re.I), 1.0),
    ("initial_temp_c", re.compile(rf"(?:初始温度|起始温度)\s*{_CFG_CONN}(?P<val>[+-]?\d+(?:\.\d+)?)\s*(?:°C|℃|摄氏度)", re.I), 1.0),
    ("batt_max_allowable_temp_c", re.compile(rf"(?:电池(?:包)?(?:最高)?许用温度|最高允许温度|热失控安全温度上限)\s*{_CFG_CONN}(?P<val>\d+(?:\.\d+)?)\s*(?:°C|℃|摄氏度)", re.I), 1.0),
    ("drive_max_allowable_temp_c", re.compile(rf"(?:(?:电机|电调|电驱)(?:最高)?许用温度|(?:电驱|绕组)最高允许温度)\s*{_CFG_CONN}(?P<val>\d+(?:\.\d+)?)\s*(?:°C|℃|摄氏度)", re.I), 1.0),
    ("convective_h_w_m2k", re.compile(rf"(?:对流换热系数|表面传热系数|换热系数)\s*(?:h)?\s*{_CFG_CONN}(?P<val>\d+(?:\.\d+)?)\s*(?:W/\(m[²2][·*]K\)|W/m[²2]/K|W/\(m[²2]K\)|W/m[²2]K)", re.I), 1.0),
    ("fin_efficiency", re.compile(rf"(?:散热)?(?:翅片|肋片)效率\s*(?:η_?fin)?\s*{_CFG_CONN}(?P<val>\d+(?:\.\d+)?)\s*(?P<pct>%)?", re.I), 1.0),
    ("outer_diameter_m", re.compile(rf"(?:圆管(?:截面)?外径|外径|机臂外径|管外径)\s*{_CFG_CONN}(?P<val>\d+(?:\.\d+)?)\s*mm", re.I), 0.001),
    ("wall_thickness_m", re.compile(rf"(?:圆管壁厚|管壁厚度|壁厚|管壁厚|截面壁厚)\s*{_CFG_CONN}(?P<val>\d+(?:\.\d+)?)\s*mm", re.I), 0.001),
    ("box_width_m", re.compile(rf"(?:盒形?梁宽度?|箱梁宽度?|梁宽)\s*(?:b)?\s*{_CFG_CONN}(?P<val>\d+(?:\.\d+)?)\s*mm", re.I), 0.001),
    ("box_height_m", re.compile(rf"(?:盒形?梁高度?|箱梁高度?|梁高)\s*(?:h)?\s*{_CFG_CONN}(?P<val>\d+(?:\.\d+)?)\s*mm", re.I), 0.001),
    ("cap_thickness_m", re.compile(rf"(?:缘条厚度?|翼缘厚度?|上下缘条厚)\s*(?:t_?cap)?\s*{_CFG_CONN}(?P<val>\d+(?:\.\d+)?)\s*mm", re.I), 0.001),
    ("web_thickness_m", re.compile(rf"(?:腹板厚度?|腹板壁厚)\s*(?:t_?web)?\s*{_CFG_CONN}(?P<val>\d+(?:\.\d+)?)\s*mm", re.I), 0.001),
    ("limit_load_factor", re.compile(rf"(?:(?:设计)?限制载荷(?:因子|系数|倍数)|限制过载(?:系数|倍数)?|过载(?:系数|倍数)|设计过载)\s*(?:[（(]?\s*n_?limit\s*[）)]?)?\s*{_CFG_CONN}(?P<val>\d+(?:\.\d+)?)\s*g?", re.I), 1.0),
    ("safety_factor", re.compile(rf"(?:适航)?(?:结构|极限)?安全系数\s*(?:[（(]?\s*f_?s\s*[）)]?)?\s*{_CFG_CONN}(?P<val>\d+(?:\.\d+)?)", re.I), 1.0),
    ("effective_modulus_gpa", re.compile(rf"(?:(?:等效|复合|弯曲|拉伸|弹性|杨氏)?模量|等效弯曲模量)\s*(?:[（(]?\s*E_?eff\s*[）)]?)?\s*{_CFG_CONN}(?P<val>\d+(?:\.\d+)?)\s*(?:GPa|吉帕)", re.I), 1.0),
    ("ultimate_shear_mpa", re.compile(rf"(?:极限剪切强度|抗剪极限强度|剪切强度)\s*(?:[（(]?\s*τ_?ult\s*[）)]?)?\s*{_CFG_CONN}(?P<val>\d+(?:\.\d+)?)\s*(?:MPa|兆帕)", re.I), 1.0),
    ("ultimate_strength_mpa", re.compile(rf"(?:极限(?:拉伸|压缩|弯曲)?强度|抗弯极限强度|(?!剪切)(?:层压板|基准)?极限强度|(?:复合)?许用强度)\s*(?:[（(]?\s*σ_?ult\s*[）)]?)?\s*{_CFG_CONN}(?P<val>\d+(?:\.\d+)?)\s*(?:MPa|兆帕)", re.I), 1.0),
    ("knockdown_factor", re.compile(rf"(?:(?:湿热(?:[×*]|\s*与\s*)?(?:BVID|损伤)|BVID|环境(?:与损伤)?|综合|许用值)?折减(?:系数|因子))\s*(?:[（(]?\s*K_?kd\s*[）)]?)?\s*{_CFG_CONN}(?P<val>\d+(?:\.\d+)?)", re.I), 1.0),
    ("material_density_kg_m3", re.compile(rf"(?:(?:碳纤维)?复材(?:材料)?密度|材料密度)\s*(?:ρ_?mat)?\s*{_CFG_CONN}(?P<val>\d+(?:\.\d+)?)\s*(?:kg/m[³3]|kg·m\^-3)", re.I), 1.0),
    ("half_span_or_arm_length_m", re.compile(rf"(?:半翼展|机臂(?:悬臂)?长(?:度)?|悬臂长)\s*{_CFG_CONN}(?P<val>\d+(?:\.\d+)?)\s*(?:m|米)(?![m/²³⁴a-zA-Z])", re.I), 1.0),
    ("half_span_or_arm_length_m", re.compile(rf"(?:半翼展|机臂(?:悬臂)?长(?:度)?|悬臂长)\s*{_CFG_CONN}(?P<val>\d+(?:\.\d+)?)\s*mm(?![a-zA-Z])", re.I), 0.001),
    ("reference_force_n", re.compile(rf"(?:1g基准(?:单侧)?升力|单侧(?:1g)?(?:基准)?升力|单翼1g升力|单臂最大推力|基准(?:升|载)力|基准载荷)\s*{_CFG_CONN}(?P<val>\d+(?:\.\d+)?)\s*(?:N|牛)(?![·*m])", re.I), 1.0),
    ("max_thrust_per_rotor_n", re.compile(rf"(?:单(?:个)?(?:桨|旋翼|轴|螺旋桨|电机)最大(?:拉|推)力|最大单(?:桨|旋翼|轴)(?:拉|推)力|单(?:桨|轴)峰值(?:拉|推)力|单桨(?:推|拉)力上限|T_?max)\s*{_CFG_CONN}(?P<val>\d+(?:\.\d+)?)\s*(?:N|牛)(?![·*m])", re.I), 1.0),
    ("arm_radius_m", re.compile(rf"(?:(?:机臂|电机|旋翼)(?:圆周|分布|布局)半径|机臂中心距|机臂半径|布局半径)\s*(?:[（(]?\s*R_?arm\s*[）)]?)?\s*{_CFG_CONN}(?P<val>\d+(?:\.\d+)?)\s*(?:m|米)(?![m/²³⁴a-zA-Z])", re.I), 1.0),
    ("arm_radius_m", re.compile(rf"(?:(?:机臂|电机|旋翼)(?:圆周|分布|布局)半径|机臂中心距|机臂半径|布局半径)\s*(?:[（(]?\s*R_?arm\s*[）)]?)?\s*{_CFG_CONN}(?P<val>\d+(?:\.\d+)?)\s*mm(?![a-zA-Z])", re.I), 0.001),
    ("reaction_torque_coeff", re.compile(rf"(?:(?:(?:偏航|气动|桨叶)?反扭矩系数|反扭系数|(?:气动)?(?:反?力矩|扭矩|反扭)(?:与|/|-)?推力比)\s*(?:[（(]?\s*(?:c_?q|c_?tau|c_?τ|k_?[qMτ]|k_?tau|κ_?q)\s*[）)]?)?\s*{_CFG_CONN}(?P<val>\d+(?:\.\d+)?)|(?<![A-Za-z])(?:c_?tau|k_?tau|c_?τ|k_?τ|c_?q|k_?M)(?![A-Za-z0-9_])\s*{_CFG_CONN}(?P<val2>\d+(?:\.\d+)?))", re.I), 1.0),
    ("cant_angle_deg", re.compile(rf"(?:旋翼(?:外|内)?倾角|斜置角|斜装角|切向侧倾安装角|侧倾角)\s*(?:[（(]?\s*(?:γ|cant)\s*[）)]?)?\s*{_CFG_CONN}(?P<val>[+-]?\d+(?:\.\d+)?)\s*(?:°|度|deg)", re.I), 1.0),
    ("failed_rotor_index", re.compile(rf"(?:失效(?:桨|旋翼|电机)(?:编号|索引)|failed_rotor_index)\s*{_CFG_CONN}(?P<val>\d+)|第(?P<val2>\d+)号(?:桨|旋翼|电机)失效", re.I), 1.0),
    ("min_norm_torque_margin", re.compile(rf"(?:最小归一化力矩裕度|期望力矩裕度)\s*(?:ε_?τ)?\s*{_CFG_CONN}(?P<val>\d+(?:\.\d+)?)", re.I), 1.0),
)

_CN_NUM_MAP = {"四": 4, "六": 6, "八": 8, "十二": 12, "十六": 16}
_SHORTHAND_HOVER_PAIR_RE = re.compile(rf"(?:起降|起飞(?:与|和)?着陆)(?:悬停)?(?:各|均为)?\s*{_CFG_CONN}(\d+(?:\.\d+)?)\s*(?:s|sec|秒)")

_EFFICIENCY_OVER_ONE_RE = re.compile(
    r"(?:电机效率|电动机效率|电调效率|ESC效率|推进(?:器)?效率|螺旋桨效率|成组效率|成组率|放电深度|悬停品质因数|品质因数|(?<![A-Za-z])FM(?![A-Za-z]))\s*(?:η[a-z_]*)?\s*[约为=:：]?\s*(\d+(?:\.\d+)?)\s*%"
)
_FM_OVER_ONE_RE = re.compile(
    r"(?:悬停品质因数|品质因数|(?<![A-Za-z])FM(?![A-Za-z]))\s*[约为=:：]\s*(\d+(?:\.\d+)?)(?!\s*%)"
)

_CUSTOM_SIZING_CALC_INTENT_RE = re.compile(
    r"(?:请|帮我|为我们?|替我)[^。！？\n]{0,30}?(?:精确|定量)?(?:计算|核算|定尺|校核|算出|算一下)"
)
_KB_FACT_OR_PRINCIPLE_CUE_RE = re.compile(
    r"(?:暂行条例|761号令|CCAR|GB|MH/T|HB|SC-21|AP-21|AC-92|PEU\.|AEC\.|VHS\.|TP\.|CN\d{8}|专利|综述|论文|文献|"
    r"大赛|赛题|PX4|MAVLink|NASA|盛世龙|AG60E|目录|区别|对比|哪些|何种|什么|为什么|如何|机理|原则|体系|传感器|架构)"
)


def _extract_scaled_slot_value(key: str, m: re.Match[str], scale: float) -> float | None:
    gd = m.groupdict()
    raw_val = gd.get("val") or gd.get("val2")
    if raw_val is None:
        raw_val = next((g for g in m.groups() if g is not None and g != "%"), None)
    if raw_val is None:
        return None
    val = float(raw_val.replace(" ", "")) * scale
    has_pct = gd.get("pct") == "%"
    if has_pct or (key in _UNIT_INTERVAL_LE_ONE_FIELDS and scale == 1.0 and 1.0 < val <= 100.0):
        # Never scale FM if >= 1.0 without '%', since FM >= 1.0 without '%' is a physical contradiction
        if has_pct or key != "figure_of_merit":
            val *= 0.01
    return val


_ROTOR_CONTEXT_KEYS = ("旋翼", "螺旋桨", "共轴", "轴8桨", "桨盘", "桨径")
_CONTEXTUAL_ROTOR_DIAM_M_RE = re.compile(
    rf"(?<![内外管轴孔])(?<!圆管)(?<!机臂)直径\s*{_CFG_CONN}(?P<val>\d+(?:\.\d+)?)\s*(?:m|米)(?![m/²³⁴a-zA-Z])",
    re.I,
)
_CONTEXTUAL_ROTOR_DIAM_MM_RE = re.compile(
    rf"(?<![内外管轴孔])(?<!圆管)(?<!机臂)直径\s*{_CFG_CONN}(?P<val>\d+(?:\.\d+)?)\s*mm(?![a-zA-Z])",
    re.I,
)


def _apply_rotor_diameter_fallback(
    norm_q: str,
    target: dict[str, Any],
    explicit_keys: set[str] | None = None,
) -> None:
    """Infer rotor_diameter_m from bare '直径' in rotor contexts and derive rotor_radius_m."""
    if (
        "rotor_diameter_m" not in target
        and "rotor_radius_m" not in target
        and any(k in norm_q for k in _ROTOR_CONTEXT_KEYS)
    ):
        m_m = list(_CONTEXTUAL_ROTOR_DIAM_M_RE.finditer(norm_q))
        m_mm = list(_CONTEXTUAL_ROTOR_DIAM_MM_RE.finditer(norm_q))
        if m_m:
            target["rotor_diameter_m"] = float(m_m[-1].group("val"))
            if explicit_keys is not None:
                explicit_keys.add("rotor_diameter_m")
        elif m_mm:
            target["rotor_diameter_m"] = float(m_mm[-1].group("val")) * 0.001
            if explicit_keys is not None:
                explicit_keys.add("rotor_diameter_m")
    if "rotor_diameter_m" in target and "rotor_radius_m" not in target:
        target["rotor_radius_m"] = float(target["rotor_diameter_m"]) / 2.0
        if explicit_keys is not None and "rotor_diameter_m" in explicit_keys:
            explicit_keys.add("rotor_radius_m")


def _extract_configurable_params_from_text(text: str) -> dict[str, float]:
    """Extract explicit numeric configurable tool parameters from query or [TOOL] clause prose."""
    if not text or not text.strip():
        return {}
    clean_text = text.split("[输入参数溯源]", 1)[0]
    norm_q = _normalize_unit_surface(clean_text)
    out: dict[str, float] = {}
    for key, pat, scale in _SLOT_PATTERNS:
        if key in _NON_DEFAULTED_INFO_SLOTS:
            continue
        matches = list(pat.finditer(norm_q))
        if not matches:
            continue
        # Prefer the last match if the first occurrence was citing a baseline default ("默认0.88改用0.92")
        chosen_m = matches[-1]
        val = _extract_scaled_slot_value(key, chosen_m, scale)
        if val is not None:
            out[key] = val
    m_pair = _SHORTHAND_HOVER_PAIR_RE.search(norm_q)
    if m_pair:
        sec_v = float(m_pair.group(1))
        out.setdefault("takeoff_hover_sec", sec_v)
        out.setdefault("landing_hover_sec", sec_v)
    _apply_rotor_diameter_fallback(norm_q, out)
    return out


def extract_design_slots_with_provenance(
    query: str,
    prior_slots: dict[str, Any] | None = None,
    *,
    prior_explicit_keys: set[str] | list[str] | None = None,
    external_slots: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], set[str]]:
    slots: dict[str, Any] = dict(prior_slots or {})
    explicit_keys: set[str] = {str(k) for k in (prior_explicit_keys or ()) if str(k).strip()}

    if external_slots:
        for k, v in external_slots.items():
            if v is not None:
                slots[k] = v
                explicit_keys.add(str(k))

    norm_q = _normalize_unit_surface(query)

    for key, pat, scale in _SLOT_PATTERNS:
        matches = list(pat.finditer(norm_q))
        if matches:
            val = _extract_scaled_slot_value(key, matches[-1], scale)
            if val is not None:
                slots[key] = int(round(val)) if key in {"num_rotors", "failed_rotor_index"} else val
                explicit_keys.add(key)

    m_pair = _SHORTHAND_HOVER_PAIR_RE.search(norm_q)
    if m_pair:
        sec_v = float(m_pair.group(1))
        if "takeoff_hover_sec" not in explicit_keys:
            slots["takeoff_hover_sec"] = sec_v
            explicit_keys.add("takeoff_hover_sec")
        if "landing_hover_sec" not in explicit_keys:
            slots["landing_hover_sec"] = sec_v
            explicit_keys.add("landing_hover_sec")

    _apply_rotor_diameter_fallback(norm_q, slots, explicit_keys)

    if "num_rotors" not in slots:
        cn_m = re.search(r"(四|六|八|十六)旋翼", norm_q)
        if cn_m:
            slots["num_rotors"] = _CN_NUM_MAP[cn_m.group(1)]
            explicit_keys.add("num_rotors")
        elif "X8" in norm_q.upper() or "共轴八桨" in norm_q or "四轴八桨" in norm_q:
            slots["num_rotors"] = 8
            explicit_keys.add("num_rotors")

    if any(k in norm_q for k in ("共轴双桨", "共轴八桨", "上下共轴", "X8共轴", "4轴8桨", "8轴16桨")):
        slots["is_coaxial"] = True
        explicit_keys.add("is_coaxial")
    if any(k in norm_q for k in ("农用", "植保", "农林牧渔", "喷洒农药")):
        slots["operation_mode"] = "agricultural_plant_protection"
        explicit_keys.add("operation_mode")
    elif any(k in norm_q for k in ("载人", "客运", "空中出租车", "6座", "5座", "2座载人")):
        slots["operation_mode"] = "urban_passenger_carrying"
        slots["is_passenger_carrying"] = True
        explicit_keys.update({"operation_mode", "is_passenger_carrying"})
    elif any(k in norm_q for k in ("超视距", "BVLOS", "物流配送", "跨海", "货运")):
        slots["operation_mode"] = "bvlos_cargo_or_inspection"
        explicit_keys.add("operation_mode")

    if "PPNNPN" in norm_q.upper() or "PNPPNN" in norm_q.upper() or "非交替六旋翼" in norm_q:
        slots["airframe_layout"] = "hex_ppnnpn_non_alt"
        explicit_keys.add("airframe_layout")
    elif "交替六旋翼" in norm_q or "标准正六旋翼" in norm_q or ("六旋翼" in norm_q and "airframe_layout" not in slots):
        slots["airframe_layout"] = "hex_pn_alternating"
        explicit_keys.add("airframe_layout")
    elif "X8" in norm_q.upper() or "共轴八" in norm_q:
        slots["airframe_layout"] = "coax_octo_x8"
        explicit_keys.add("airframe_layout")
    elif "八旋翼" in norm_q:
        slots["airframe_layout"] = "octo_x"
        explicit_keys.add("airframe_layout")
    elif "四旋翼" in norm_q and "复合" not in norm_q and "倾转" not in norm_q:
        slots["airframe_layout"] = "quad_x"
        explicit_keys.add("airframe_layout")

    return slots, explicit_keys


def extract_design_slots(query: str, prior_slots: dict[str, Any] | None = None) -> dict[str, Any]:
    slots, _ = extract_design_slots_with_provenance(query, prior_slots)
    return slots


def evaluate_requirement_gate(
    query: str,
    merged_slots: dict[str, Any],
    *,
    external_slots: dict[str, Any] | None = None,
) -> RequirementGateDecision:
    """Fast deterministic physics/regulatory contradiction & missing-parameter gate."""
    norm_q = _normalize_unit_surface(query)
    contradictions: list[str] = []

    mtow = merged_slots.get("mtow_kg")
    empty_w = merged_slots.get("empty_weight_kg")
    payload_w = merged_slots.get("payload_kg")

    if empty_w is not None and mtow is not None and float(empty_w) > float(mtow):
        contradictions.append(
            f"质量守恒违背：给定空机质量 ({empty_w} kg) 大于最大起飞质量 MTOW ({mtow} kg)。"
        )
    if payload_w is not None and mtow is not None and float(payload_w) >= float(mtow):
        contradictions.append(
            f"质量预算违背：给定有效载荷 ({payload_w} kg) 大于或等于最大起飞质量 MTOW ({mtow} kg)，无空机结构与动力电池质量空间。"
        )
    if (
        empty_w is not None
        and payload_w is not None
        and mtow is not None
        and (float(empty_w) + float(payload_w)) > float(mtow) + 1e-6
    ):
        contradictions.append(
            f"质量守恒违背：空机质量 ({empty_w} kg) + 有效载荷 ({payload_w} kg) = {float(empty_w)+float(payload_w):.2f} kg > 最大起飞质量 ({mtow} kg)。"
        )

    for eff_m in _EFFICIENCY_OVER_ONE_RE.finditer(norm_q):
        pct = float(eff_m.group(1))
        if pct >= 100.0:
            contradictions.append(
                f"热力学第一/第二定律违背：能量转换效率或放电深度不可达到或超过 100%（输入为 {pct}%）。"
            )

    for fm_m in _FM_OVER_ONE_RE.finditer(norm_q):
        fm_v = float(fm_m.group(1))
        if fm_v >= 1.0:
            contradictions.append(
                f"动量理论极限违背：实际旋翼悬停品质因数 FM 必须小于 1.0（航空工程典型上限约 0.82~0.85，输入为 {fm_v}）。"
            )

    v_cr_kmh = merged_slots.get("cruise_speed_kmh") or (
        float(merged_slots["cruise_speed_mps"]) * 3.6 if "cruise_speed_mps" in merged_slots else None
    )
    v_hw_kmh = merged_slots.get("headwind_speed_kmh") or (
        float(merged_slots["headwind_speed_mps"]) * 3.6 if "headwind_speed_mps" in merged_slots else None
    )
    if v_cr_kmh is not None and v_hw_kmh is not None and float(v_cr_kmh) <= float(v_hw_kmh):
        contradictions.append(
            f"航线运动学矛盾：巡航真空速 ({v_cr_kmh:.1f} km/h) <= 逆风风速 ({v_hw_kmh:.1f} km/h)，对地速度 <= 0 km/h，飞行器无法向目标点前进。"
        )

    d_out = merged_slots.get("outer_diameter_m")
    t_wall = merged_slots.get("wall_thickness_m")
    if d_out is not None and t_wall is not None and 2.0 * float(t_wall) >= float(d_out):
        contradictions.append(
            f"截面几何矛盾：圆管双倍壁厚 (2×{float(t_wall)*1000:.1f} mm) >= 外径 ({float(d_out)*1000:.1f} mm)，无法构成空心管梁。"
        )

    # Regulatory self-contradiction: insisting a heavy (>7kg / passenger) aircraft needs NO certification/registration under Micro rules
    if mtow is not None and float(mtow) > 25.0 and re.search(r"(?:按微型无人机免适航|作为微型机免实名免执照直接商业载客)", norm_q):
        contradictions.append(
            f"法定分级矛盾：最大起飞重量 {mtow} kg 远超 761 号令第六十二条微型机上限 (<0.25 kg) 及小型机上限 (<=25 kg)，依法属于中/大型无人机，严禁按微型机豁免适航与执照。"
        )

    if contradictions:
        return RequirementGateDecision(
            status="rejected_contradiction",
            extracted_slots=merged_slots,
            contradiction_reasons=contradictions,
        )

    # Check if query is an underspecified quantitative sizing request requiring clarification
    quantities_in_q = extract_physical_quantities(norm_q)
    has_kb_cue = bool(_KB_FACT_OR_PRINCIPLE_CUE_RE.search(norm_q))
    is_custom_calc = bool(_CUSTOM_SIZING_CALC_INTENT_RE.search(norm_q)) or (
        not has_kb_cue
        and any(w in norm_q for w in ("精确算出", "定量计算出", "定尺设计一款", "算一下所需电池重量", "校核机臂壁厚够不够"))
    )

    # Invariant: if extracted slots already suffice to invoke >=1 deterministic solver, never ask for clarification!
    ready_tools = build_deterministic_tool_calls(norm_q, merged_slots)
    if is_custom_calc and not has_kb_cue and not ready_tools:
        missing: list[str] = []
        questions: list[str] = []
        is_beam_check = ("翼梁" in norm_q) or (
            "机臂" in norm_q and any(w in norm_q for w in ("弯曲", "挠度", "刚度", "强度", "应力", "壁厚", "外径", "截面"))
        )
        if is_beam_check:
            if "half_span_or_arm_length_m" not in merged_slots:
                missing.append("half_span_or_arm_length_m (半翼展或机臂悬臂长 L, m)")
            if "reference_force_n" not in merged_slots and "mtow_kg" not in merged_slots:
                missing.append("reference_force_n / mtow_kg (基准升力/单臂推力 N 或整机 MTOW kg)")
            if "outer_diameter_m" not in merged_slots and "box_height_m" not in merged_slots:
                missing.append("section_geometry (圆管外径/壁厚 mm 或盒梁宽高壁厚 mm)")
            if len(missing) >= 2:
                questions = [
                    "请补充承力构件的悬臂长度（半翼展或机臂长，单位 m）及截面几何尺寸（外径/壁厚或盒梁尺寸，单位 mm）；",
                    "请给出单侧基准气动升力/单桨最大推力（N）或整机最大起飞质量 MTOW（kg）及设计过载因子。",
                ]
        elif "散热" in norm_q or "温升" in norm_q or "热阻" in norm_q:
            if "electric_input_power_kw" not in merged_slots and "hover_power_kw" not in merged_slots:
                missing.append("electric_input_power_kw (峰值输入电功率, kW)")
            if "bus_voltage_v" not in merged_slots:
                missing.append("bus_voltage_v (母线工作电压, V)")
            if len(missing) >= 2 and len(quantities_in_q) < 2:
                questions = [
                    "请提供电推进母线峰值输入电功率（kW）与母线电压（V）；",
                    "请说明电池包内阻（mΩ）、受热质量（kg）、环境温度及脉冲悬停持续时间（s）。",
                ]
        else:
            # Mission / rotor power sizing
            if "mtow_kg" not in merged_slots and "payload_kg" not in merged_slots:
                missing.append("mtow_kg / payload_kg (最大起飞质量或任务商载, kg)")
            if any(w in norm_q for w in ("航程", "电池质量", "定尺", "续航")) and "range_km" not in merged_slots:
                missing.append("range_km (设计巡航航程, km)")
            if any(w in norm_q for w in ("悬停功率", "盘载荷", "桨尖马赫")) and "rotor_radius_m" not in merged_slots:
                missing.append("rotor_radius_m & num_rotors (旋翼半径 m 与旋翼数量)")
            if missing and len(quantities_in_q) < 2 and not external_slots:
                questions = [
                    "请明确飞行器的最大起飞质量 MTOW（kg）或有效商载质量（kg）以及气动构型（多旋翼/复合翼/倾转旋翼）；",
                    "请给出目标巡航航程（km）、巡航速度（km/h）、起降海拔高度（m）或旋翼数量与桨盘半径（m）。",
                ]

        if missing and questions:
            return RequirementGateDecision(
                status="needs_clarification",
                extracted_slots=merged_slots,
                missing_slots=missing,
                clarification_questions=questions,
            )

    # Check if clean single-hop direct query (skip Planner LLM call so llm_calls == 1!)
    multi_hop_markers = ("（1）", "(1)", "（2）", "(2)", "对比", "比较", "同时", "结合", "综合", "分别", "协同", "权衡", "兼顾")
    has_coord_list = ("、" in norm_q and any(conj in norm_q for conj in ("与", "和", "及", "以及")))
    multi_q = (norm_q.count("？") + norm_q.count("?")) >= 2
    codes_found = extract_exact_codes(norm_q)
    is_multi = (
        any(mk in norm_q for mk in multi_hop_markers)
        or has_coord_list
        or multi_q
        or len(set(codes_found)) >= 2
        or len(quantities_in_q) >= 2
    )
    if not is_multi and len(norm_q) <= 95:
        return RequirementGateDecision(
            status="pass_single_hop",
            extracted_slots=merged_slots,
            direct_code_query=bool(codes_found),
        )

    return RequirementGateDecision(
        status="pass_ready",
        extracted_slots=merged_slots,
        direct_code_query=bool(codes_found),
    )


_TOOL_INPUT_ALIAS_MAP: dict[str, str] = {
    "cruise_speed": "cruise_speed_kmh",
    "headwind_speed": "headwind_speed_kmh",
}

_TOOL_EXEC_PRIORITY: dict[str, int] = {
    "calc_isa_and_rotor_aerodynamics": 1,
    "calc_evtol_mission_sizing": 2,
    "calc_composite_beam_margin": 3,
    "calc_propulsion_thermal_budget": 4,
    "calc_multirotor_control_redundancy": 5,
    "check_uas_regulatory_classification": 6,
}


def _coerce_llm_field_value(tool_name: str, field_name: str, raw_val: Any) -> Any:
    canon_k = _TOOL_INPUT_ALIAS_MAP.get(field_name, field_name)
    if raw_val is None:
        return None
    if isinstance(raw_val, str):
        s = raw_val.strip()
        if s.endswith("%"):
            try:
                num = float(s[:-1].strip())
                return num * 0.01
            except ValueError:
                return raw_val
        if canon_k in _UNIT_INTERVAL_FIELDS:
            try:
                num = float(s)
                if canon_k == "transition_power_factor":
                    return num * 0.01 if num > 1.35 else num
                return num * 0.01 if (1.0 < num <= 100.0 and canon_k != "figure_of_merit") else num
            except ValueError:
                return raw_val
        return raw_val
    if isinstance(raw_val, (int, float)) and not isinstance(raw_val, bool):
        num_v = float(raw_val)
        if canon_k in _UNIT_INTERVAL_LE_ONE_FIELDS and 1.0 < num_v <= 100.0:
            if canon_k != "figure_of_merit":
                return num_v * 0.01
        elif canon_k == "transition_power_factor" and num_v > 1.35 and num_v <= 135.0:
            return num_v * 0.01
    return raw_val


def _is_valid_single_field(tool_name: str, field_name: str, value: Any) -> bool:
    schema_cls = TOOL_INPUT_SCHEMAS.get(tool_name)
    if schema_cls is None:
        return False
    canon_k = _TOOL_INPUT_ALIAS_MAP.get(field_name, field_name)
    f_info = schema_cls.model_fields.get(canon_k)
    if f_info is None:
        return False
    try:
        ann = f_info.annotation
        if f_info.metadata:
            adapter = TypeAdapter(Annotated[(ann, *f_info.metadata)])
        else:
            adapter = TypeAdapter(ann)
        adapter.validate_python(value)
        return True
    except Exception:
        return False


def merge_tool_arguments(
    tool_name: str,
    det_args: dict[str, Any],
    llm_args: dict[str, Any] | None,
    explicit_regex_keys: set[str] | frozenset[str] | list[str],
) -> dict[str, Any]:
    """Field-level merge implementing priority: explicit_regex_slot > validated_llm_arg > schema_default."""
    schema_cls = TOOL_INPUT_SCHEMAS.get(tool_name)
    if schema_cls is None:
        return dict(det_args)

    canon_explicit = {_TOOL_INPUT_ALIAS_MAP.get(str(k), str(k)) for k in explicit_regex_keys}
    merged: dict[str, Any] = {}
    for k, v in det_args.items():
        canon_k = _TOOL_INPUT_ALIAS_MAP.get(k, k)
        if canon_k in schema_cls.model_fields and v is not None:
            merged[canon_k] = v

    if not llm_args:
        return merged

    for raw_k, raw_v in llm_args.items():
        canon_k = _TOOL_INPUT_ALIAS_MAP.get(str(raw_k), str(raw_k))
        if (
            canon_k == "rotor_diameter_m"
            and "rotor_radius_m" in schema_cls.model_fields
            and raw_v is not None
        ):
            parsed_d = _coerce_llm_field_value(tool_name, "rotor_radius_m", raw_v)
            if not isinstance(parsed_d, (int, float)) or isinstance(parsed_d, bool):
                continue
            canon_k = "rotor_radius_m"
            raw_v = float(parsed_d) / 2.0
        if canon_k not in schema_cls.model_fields or raw_v is None:
            continue
        # Explicit regex/session slots take strict priority over LLM guesses
        if canon_k in canon_explicit and canon_k in merged:
            continue
        coerced = _coerce_llm_field_value(tool_name, canon_k, raw_v)
        if not _is_valid_single_field(tool_name, canon_k, coerced):
            continue
        candidate = dict(merged)
        candidate[canon_k] = coerced
        # If candidate already holds required fields, ensure cross-field model validators also pass
        req_missing = [
            fn for fn, fi in schema_cls.model_fields.items()
            if fi.is_required() and fn not in candidate
        ]
        if not req_missing:
            try:
                schema_cls.model_validate(candidate)
            except Exception:
                continue
        merged[canon_k] = coerced

    return merged


def build_deterministic_tool_calls(query: str, slots: dict[str, Any]) -> list[ToolCallSpec]:
    """Deterministically synthesize exact tool calls from extracted physical/regulatory slots when applicable."""
    calls: list[ToolCallSpec] = []
    norm_q = _normalize_unit_surface(query)

    # 1. Rotor aerodynamics tool
    if (
        "mtow_kg" in slots
        and "num_rotors" in slots
        and "rotor_radius_m" in slots
        and any(k in norm_q for k in ("悬停", "功率", "盘载荷", "马赫", "雷诺数", "海拔", "ISA", "共轴", "定尺", "品质因数", "FM", "电机效率", "旋翼"))
    ):
        args_aero: dict[str, Any] = {
            "mtow_kg": slots["mtow_kg"],
            "altitude_m": slots.get("altitude_m", 0.0),
            "num_rotors": int(slots["num_rotors"]),
            "rotor_radius_m": slots["rotor_radius_m"],
            "is_coaxial": bool(slots.get("is_coaxial", False)),
            "rpm_hover": slots.get("rpm_hover", 1800.0),
        }
        for opt_k in ("delta_isa_c", "coaxial_interference_factor", "chord_75_m", "figure_of_merit", "motor_eta", "esc_eta", "avionics_power_kw", "cruise_lift_to_drag", "cruise_prop_eta"):
            if opt_k in slots:
                args_aero[opt_k] = slots[opt_k]
        if "cruise_speed_mps" in slots:
            args_aero["cruise_speed_mps"] = slots["cruise_speed_mps"]
        elif "cruise_speed_kmh" in slots:
            args_aero["cruise_speed_mps"] = float(slots["cruise_speed_kmh"]) / 3.6
        calls.append(ToolCallSpec(tool_name="calc_isa_and_rotor_aerodynamics", arguments=args_aero, rationale="定量校核ISA大气与旋翼悬停/巡航功率"))

    # 2. Mission sizing tool
    if (
        "mtow_kg" in slots
        and "range_km" in slots
        and ("hover_power_kw" in slots or any(c.tool_name == "calc_isa_and_rotor_aerodynamics" for c in calls))
        and ("cruise_speed_kmh" in slots or "cruise_speed_mps" in slots)
        and any(k in norm_q for k in ("电池", "航程", "能量", "闭合", "定尺", "放电倍率", "kWh"))
    ):
        v_kmh = slots.get("cruise_speed_kmh") or (float(slots["cruise_speed_mps"]) * 3.6)
        hw_kmh = slots.get("headwind_speed_kmh") or (float(slots.get("headwind_speed_mps", 0.0)) * 3.6)
        args_mis: dict[str, Any] = {
            "mtow_kg": slots["mtow_kg"],
            "payload_kg": slots.get("payload_kg", 0.15 * float(slots["mtow_kg"])),
            "range_km": slots["range_km"],
            "cruise_speed_kmh": v_kmh,
            "headwind_speed_kmh": hw_kmh,
        }
        for opt_k in (
            "non_battery_empty_fraction", "hover_power_kw", "cruise_power_kw", "aux_power_kw",
            "takeoff_hover_sec", "landing_hover_sec", "transition_sec", "transition_power_factor",
            "reserve_min", "cell_specific_energy_wh_kg", "pack_integration_factor", "max_dod", "eol_soh",
        ):
            if opt_k in slots:
                args_mis[opt_k] = slots[opt_k]
        calls.append(ToolCallSpec(tool_name="calc_evtol_mission_sizing", arguments=args_mis, rationale="定量积分多阶段任务能量与质量闭合裕度"))

    # 3. Composite beam margin tool
    if (
        "half_span_or_arm_length_m" in slots
        and "reference_force_n" in slots
        and (
            ("outer_diameter_m" in slots and "wall_thickness_m" in slots)
            or all(k in slots for k in ("box_width_m", "box_height_m", "cap_thickness_m", "web_thickness_m"))
        )
    ):
        sec_type = "circular_tube" if ("outer_diameter_m" in slots and "wall_thickness_m" in slots) else "box_spar"
        load_mode = "elliptic_half_wing" if ("椭圆" in norm_q or "机翼" in norm_q or "半翼展" in norm_q) else "cantilever_tip_point"
        args_beam: dict[str, Any] = {
            "section_type": sec_type,
            "load_mode": load_mode,
            "half_span_or_arm_length_m": slots["half_span_or_arm_length_m"],
            "reference_force_n": slots["reference_force_n"],
        }
        for opt_k in (
            "limit_load_factor", "safety_factor", "outer_diameter_m", "wall_thickness_m",
            "box_width_m", "box_height_m", "cap_thickness_m", "web_thickness_m",
            "effective_modulus_gpa", "ultimate_strength_mpa", "ultimate_shear_mpa", "knockdown_factor", "material_density_kg_m3",
        ):
            if opt_k in slots:
                args_beam[opt_k] = slots[opt_k]
        calls.append(ToolCallSpec(tool_name="calc_composite_beam_margin", arguments=args_beam, rationale="定量校核复材梁限制载荷挠度与极限载荷强度裕度"))

    # 4. Thermal budget tool
    if (
        "electric_input_power_kw" in slots
        and "bus_voltage_v" in slots
        and any(k in norm_q for k in ("温升", "热管理", "相变", "PCM", "散热", "内阻", "热阻", "温度"))
    ):
        args_th: dict[str, Any] = {
            "electric_input_power_kw": slots["electric_input_power_kw"],
            "bus_voltage_v": slots["bus_voltage_v"],
        }
        for opt_k in (
            "target_subsystem", "continuous_power_kw", "pack_internal_resistance_mohm", "entropy_coeff_mv_per_k",
            "motor_eta", "esc_eta", "batt_thermal_mass_kg", "batt_cp_j_kg_k", "pcm_mass_kg",
            "pcm_melting_temp_c", "pcm_latent_heat_kj_kg", "drive_thermal_mass_kg", "drive_cp_j_kg_k",
            "hover_burst_sec", "initial_temp_c", "ambient_temp_c", "batt_max_allowable_temp_c",
            "drive_max_allowable_temp_c", "convective_h_w_m2k", "fin_efficiency",
        ):
            if opt_k in slots:
                args_th[opt_k] = slots[opt_k]
        calls.append(ToolCallSpec(tool_name="calc_propulsion_thermal_budget", arguments=args_th, rationale="定量核算电池包与电驱双热路及PCM三阶段温升"))

    # 5. Multirotor OEI control redundancy tool
    if (
        "airframe_layout" in slots
        and "mtow_kg" in slots
        and "max_thrust_per_rotor_n" in slots
        and any(k in norm_q for k in ("单发失效", "单桨失效", "失效", "可控", "冗余", "OEI", "力矩", "推重比", "六向", "四自由度", "4DoF"))
    ):
        args_ctrl: dict[str, Any] = {
            "airframe_layout": slots["airframe_layout"],
            "mtow_kg": slots["mtow_kg"],
            "max_thrust_per_rotor_n": slots["max_thrust_per_rotor_n"],
        }
        for opt_k in ("arm_radius_m", "reaction_torque_coeff", "cant_angle_deg", "failed_rotor_index", "min_norm_torque_margin"):
            if opt_k in slots:
                args_ctrl[opt_k] = slots[opt_k]
        calls.append(ToolCallSpec(tool_name="calc_multirotor_control_redundancy", arguments=args_ctrl, rationale="LP求解单发失效零力矩升力与六向可控力矩球半径"))

    # 6. Regulatory classification tool
    if (
        "mtow_kg" in slots
        and any(k in norm_q for k in (
            "分级", "分类", "哪一类", "等级", "类别", "微型", "轻型", "小型", "中型", "大型",
            "适航", "执照", "植保", "761", "CCAR-92", "空域", "适飞", "管制", "运行类别", "开放类", "特定类", "审定类",
        ))
    ):
        args_reg: dict[str, Any] = {
            "empty_weight_kg": slots.get("empty_weight_kg", 0.65 * float(slots["mtow_kg"])),
            "mtow_kg": slots["mtow_kg"],
            "max_speed_kmh": slots.get("max_speed_kmh") or slots.get("cruise_speed_kmh", 70.0),
            "max_agl_m": slots.get("max_agl_m", 100.0),
            "operation_mode": slots.get("operation_mode", "vlos_industrial"),
            "is_passenger_carrying": bool(slots.get("is_passenger_carrying", False)),
            "is_novel_configuration": any(k in norm_q for k in ("倾转", "复合翼", "eVTOL", "多旋翼载人", "新颖")),
        }
        calls.append(ToolCallSpec(tool_name="check_uas_regulatory_classification", arguments=args_reg, rationale="761号令与CCAR-92全边界法定分类校核"))

    return calls


# ============================================================================
# 4. Grounding Prompts & Bilingual Expansion Helpers
# ============================================================================

_CHINESE_ONLY_DOMAIN_RE = re.compile(
    r"(?:暂行条例|761号令|CCAR-|GB/T|GB\s*\d|SC-21-|AP-21-|AC-92-|中国政府网|发改委|大赛|赛题|CN1\d{7,}|专利)"
)
_ASCII_TECH_TERM_RE = re.compile(
    r"\b(?:PX4|VTOL|eVTOL|MAVLink|EKF\d*|INDI|VIO|SLAM|CAN|PWM|ESC|GPS|GNSS|IFR|UAVCAN|Pixhawk|FW_|LNDMC|BAT\d|PCM|BVID|SORA|ISA)\b",
    re.I,
)
_EN_NOISE_STOPWORDS = {
    "the", "of", "for", "and", "in", "on", "to", "with", "vs", "a", "an",
    "requirements", "requirement", "measures", "prerequisites", "comparison",
    "attributes", "implementation", "date", "review", "design", "system", "systems",
    "drone", "drones", "uav", "uavs", "aircraft", "china", "chinese", "government",
    "rules", "conditions", "procedures", "table", "contents", "layout",
    "low", "altitude", "economy", "case", "cases", "safety", "standard", "standards",
    "regulation", "regulations", "provisional", "mandatory", "national",
}

BILINGUAL_AERO_GLOSSARY: dict[str, str] = {
    "倾转旋翼": "tiltrotor transition corridor",
    "复合翼": "lift plus cruise quadplane VTOL",
    "尾座式": "tailsitter VTOL",
    "垂直起降": "eVTOL VTOL sizing",
    "盘载荷": "disk loading momentum theory hover power",
    "共轴": "coaxial rotor interference factor",
    "叶尖马赫": "advancing tip Mach number compressibility",
    "气动噪声": "aeroacoustic rotor noise shielding",
    "低雷诺数": "low Reynolds number airfoil laminar separation bubble",
    "升力": "lift aerodynamic airfoil pressure deflection",
    "升阻比": "lift to drag ratio aerodynamic",
    "复合材料": "laminated composite beam damage SHM BVID",
    "突风": "gust response wing load factor",
    "热管理": "battery thermal management PCM internal resistance",
    "电池退化": "battery degradation SOH specific energy",
    "容错控制": "fault tolerant control INDI control allocation OEI",
    "单发失效": "rotor failure fault tolerant control allocation",
    "拒止": "GNSS denied GPS denied visual inertial navigation SLAM",
    "组合导航": "EKF2 visual inertial navigation sensor fusion",
    "减振": "vibration isolation mounting IMU",
    "空速": "airspeed sensor FW_ARSP_MODE",
    "电子围栏": "geofence GF_ACTION flight termination",
}

SYSTEM_GROUNDING_PROMPT = (
    "你是低空飞行器设计领域的首席总师与适航合规专家智能体。请严格遵守以下工程铁律：\n"
    "1. **言必有据与定量精确**：只能依据提供的【确定性工程工具校核结果】与【统一检索证据】作答，严禁凭记忆编造任何未在证据或工具结果中出现的数值、公式、标准条款、飞控参数或结论。若提供了 `[TOOL:...]` 确定性计算结果，涉及物理数值必须严格采用工具输出数值与标准单位，严禁自行心算篡改！\n"
    "2. **分句精确引用**：每个关键事实、物理数值断言或法规结论后，必须紧跟直接支持该分句的完整方括号编号（例如 `[REG-761-C0008]`、`[SC-21-002-C0005]`、`[CARD-AER-002]`、`[TOOL:ROTOR_AERO_001]`）；若长句用分号 `；` 连接来自不同证据的事实，必须在每个分号前各自附上对应的 `[证据ID]`！严禁改写为 `[1]` 序号，严禁自造编号，严禁附挂未直接支持该句的无关证据 ID。\n"
    "3. **五级证据效力顺位（T1 > T2 > T3 > T4 > T5）**：\n"
    "   - `T1`（行政法规761号令、部门规章CCAR-92）与 `T2`（民航局适航《专用条件》SC-21、适航程序AP/标准AC、强制国标GB）具有法定/适航审定优先效力；\n"
    "   - `T3` 为推荐性标准（GB/T、MH/T、HB）、NASA权威技术报告与工程设计公式卡；`T4` 为同行评审学术论文与实质审查授权发明专利（`CN...B`）；\n"
    "   - `T5` 包含**未审发明专利申请（`CN...A`）、未经实质审查实用新型（`CN...U`）、视为撤回专利、竞赛任务书（`competition_spec`）、标准目录元数据（`standard_catalog_meta`）与开源社区文档**。引用专利/竞赛/目录类 `T5` 证据时，必须在句中显式注明其法律/资料边界（如“在审发明专利申请，未经实质审查”、“实用新型专利”、“非强制竞赛任务指标”或“仅为国家标准目录元数据，不包含正文具体技术条款”），当 `T5` 方案与 `T1/T2` 适航规章冲突时，必须明确裁定以 `T1/T2` 法规/专用条件为准！\n"
    "4. **诚实边界与抗幻觉拒答**：当检索证据完全未收录所问标准正文条文、特定型号内部秘密参数或超纲领域信息时，必须先客观说明已有证据边界（如目录元数据已有的实施日期与推荐/强制属性），再明确声明知识库未收录该具体正文数值，绝不猜测或外推编造。\n"
    "5. **工具参数诚实溯源**：若调用了确定性工程工具，必须依据 `[输入参数溯源]` 严格区分**用户显式指定的实参**与**未指定而采用的系统默认工程假设**；绝不可将默认参数说成用户给定值，更不可声称采用了未传递给工具的数值。"
)


def infer_en_keywords(text: str) -> str:
    matched = [en for zh, en in BILINGUAL_AERO_GLOSSARY.items() if zh in text]
    return " ".join(matched[:3])


def _sanitize_en_keywords(query: str, raw_en: str) -> str:
    if _CHINESE_ONLY_DOMAIN_RE.search(query) and not _ASCII_TECH_TERM_RE.search(query):
        return ""
    tokens = [tok.strip() for tok in re.split(r"[\s,;]+", raw_en or "") if tok.strip()]
    kept: list[str] = []
    seen: set[str] = set()
    for tok in tokens:
        low = tok.casefold()
        if low in _EN_NOISE_STOPWORDS or low in seen:
            continue
        seen.add(low)
        kept.append(tok)
        if len(kept) >= 5:
            break
    if kept:
        return " ".join(kept)
    return infer_en_keywords(query)


def format_evidence_blocks(evidence: list[Evidence]) -> str:
    blocks: list[str] = []
    for item in evidence:
        e = item.entry
        disc_zh = DISCIPLINE_LABELS_ZH.get(e.discipline, e.discipline)
        doc_zh = DOC_TYPE_LABELS_ZH.get(e.doc_type, e.doc_type)
        tier_zh = AUTHORITY_LABELS_ZH.get(e.authority_tier, e.authority_tier)
        meta_parts = [
            f"学科:{disc_zh}({e.discipline})",
            f"类型:{doc_zh}({e.doc_type})",
            f"效力等级:{tier_zh}",
        ]
        if e.legal_status and e.legal_status != "not_applicable":
            meta_parts.append(f"专利法律状态:{e.legal_status}")
        if e.external_id:
            meta_parts.append(f"文号/编号:{e.external_id}")
        if e.publisher:
            meta_parts.append(f"来源机构:{e.publisher}")
        if e.section:
            meta_parts.append(f"章节:{e.section}")
        if e.page:
            meta_parts.append(f"页码:P{e.page}")
        blocks.append(f"[{e.id}] 《{e.title}》 | " + " | ".join(meta_parts) + f"\n{e.text}")
    return "\n\n".join(blocks)


def _call_llm_complete(
    llm: Any,
    messages: list[dict[str, str]],
    *,
    temperature: float = 0.1,
    max_tokens: int = 1200,
    thinking_mode: ThinkingMode = "off",
    provider_override: ProviderName | None = None,
) -> Completion:
    """Invoke LLM complete safely across both DualBackendLLMClient and lightweight test mocks."""
    sig = inspect.signature(llm.complete)
    kwargs: dict[str, Any] = {
        "temperature": temperature,
        "max_tokens": max_tokens,
        "provider_override": provider_override,
    }
    if "thinking_mode" in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    ):
        kwargs["thinking_mode"] = thinking_mode
    return llm.complete(messages, **kwargs)


def _call_llm_complete_json(
    llm: Any,
    messages: list[dict[str, str]],
    *,
    max_tokens: int = 800,
    thinking_mode: ThinkingMode = "off",
    provider_override: ProviderName | None = None,
) -> tuple[dict[str, Any], Completion]:
    sig = inspect.signature(llm.complete_json)
    kwargs: dict[str, Any] = {
        "max_tokens": max_tokens,
        "provider_override": provider_override,
    }
    if "thinking_mode" in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    ):
        kwargs["thinking_mode"] = thinking_mode
    return llm.complete_json(messages, **kwargs)


# ============================================================================
# 5. Stateful Closed-Loop LangGraph Multi-Agent Architecture
# ============================================================================


class AgentGraphState(TypedDict, total=False):
    query: str
    effective_query: str
    session_id: str | None
    design_slots: dict[str, Any]
    explicit_slot_keys: list[str]
    gate_status: str
    missing_slots: list[str]
    clarification_questions: list[str]
    contradiction_reasons: list[str]
    provider_override: ProviderName | None
    complexity: Literal["single_hop", "multi_hop"]
    thinking_mode: ThinkingMode
    subqueries: list[dict[str, Any]]
    planned_tool_calls: list[dict[str, Any]]
    tool_outputs: list[dict[str, Any]]
    accumulated_subquery_hits: dict[int, dict[str, Evidence]]
    evidence: list[Evidence]
    subquery_hit_map: list[dict[str, Any]]
    uncovered_indices: list[int]
    retry_count: int
    repair_count: int
    initial_factual_count: int
    degraded_delivery: bool
    raw_draft_answer: str
    draft_answer: str
    final_answer: str
    reasoning_trace: list[dict[str, str]]
    verification: VerificationSummary
    trace: list[dict[str, Any]]
    llm_calls: int
    prompt_tokens: int
    completion_tokens: int
    active_provider: str
    active_model: str
    error_detail: str


class RAGService:
    """Unified service executing Basic RAG and Stateful Closed-Loop LangGraph Expert Agent."""

    def __init__(
        self,
        retriever: HybridRetriever,
        llm: DualBackendLLMClient,
        settings: Settings | None = None,
    ):
        self.retriever = retriever
        self.llm = llm
        self.settings = settings or Settings.from_env()
        self.evidence_top_k = self.settings.evidence_top_k
        self.coverage_threshold = self.settings.coverage_score_threshold
        self.sessions = SessionManager()
        self._multi_agent_graph = self._compile_multi_agent_graph()

    def _parse_query_plan(
        self, raw_obj: dict[str, Any], original_query: str
    ) -> tuple[Literal["single_hop", "multi_hop"], ThinkingMode, list[SubQueryItem], list[ToolCallSpec]]:
        try:
            validated = QueryPlanSchema.model_validate(raw_obj)
            complexity = validated.complexity
            t_mode: ThinkingMode = validated.thinking_mode
            items: list[SubQueryItem] = []
            seen: set[str] = set()
            valid_cat_set = set(VALID_CATEGORIES)
            valid_disc_set = set(VALID_DISCIPLINES)

            for sq in validated.subqueries:
                q_str = sq.query.strip()
                if not q_str:
                    continue
                key = " ".join(q_str.casefold().split())
                if key in seen:
                    continue
                seen.add(key)
                clean_cats = [c for c in sq.categories if c in valid_cat_set]
                clean_discs = [d for d in sq.disciplines if d in valid_disc_set]
                en_kw = _sanitize_en_keywords(q_str, sq.en_keywords)
                items.append(
                    SubQueryItem(
                        query=q_str,
                        en_keywords=en_kw,
                        disciplines=clean_discs,
                        categories=clean_cats,
                        aspect=(sq.aspect.strip() or "专业检索")[:30],
                    )
                )
                if len(items) >= 6:  # Up to 6 orthogonal disciplines!
                    break

            if not items:
                return "single_hop", "off", [SubQueryItem(query=original_query, en_keywords=infer_en_keywords(original_query), aspect="核心检索")], validated.tool_calls
            if len(items) == 1 and not validated.tool_calls:
                items[0] = SubQueryItem(
                    query=original_query,
                    en_keywords=_sanitize_en_keywords(original_query, items[0].en_keywords),
                    disciplines=items[0].disciplines,
                    categories=items[0].categories,
                    aspect=items[0].aspect,
                )
                complexity = "single_hop"
            return complexity, t_mode, items, validated.tool_calls
        except Exception:
            return "single_hop", "light", [SubQueryItem(query=original_query, en_keywords=infer_en_keywords(original_query), aspect="核心检索")], []

    def _is_subquery_covered(self, sq_info: dict[str, Any], hits: list[Evidence]) -> bool:
        """Calibrated G0 (low-df heading) + G1~G3 CoverageEvaluator (v2.1)."""
        if not hits:
            return False

        # Rule G0: Exact code match in Top-3 ONLY when hitting a low-df heading/metadata chunk!
        q_codes = extract_exact_codes(sq_info.get("query", ""))
        if q_codes:
            for code in q_codes:
                if hasattr(self.retriever, "is_low_df_heading_match"):
                    if any(self.retriever.is_low_df_heading_match(code, h.id, max_df=8) for h in hits[:3]):
                        return True
                elif any(self.retriever.matches_exact_code(code, h.id) for h in hits[:3]):
                    return True

        # Rule G1: Calibrated BGE-M3 [0,1] noise floor (0.620 in prod, or settings override in lightweight tests)
        top_raw = hits[0].raw_rerank_score if hits[0].raw_rerank_score > 0.0 else hits[0].score
        if top_raw < self.coverage_threshold:
            return False

        # Rule G3: Target discipline miss when single explicit discipline was requested
        req_discs = [d for d in sq_info.get("disciplines", []) if d in VALID_DISCIPLINES]
        if len(req_discs) == 1:
            target_d = req_discs[0]
            if not any(h.entry.discipline == target_d for h in hits[:5]):
                return False

        # Rule G2: Technical content term lexical overlap check when semantic score < 0.700
        if top_raw < 0.700:
            q_str = sq_info.get("query", "")
            ascii_terms = [t.casefold() for t in re.findall(r"[A-Za-z0-9._-]{2,}", q_str)]
            zh_terms: list[str] = []
            for seg in re.findall(r"[\u4e00-\u9fff]+", q_str):
                for w in jieba.cut_for_search(seg):
                    if len(w) >= 2:
                        zh_terms.append(w.casefold())
            stop_q = {"无人机", "飞行器", "低空", "设计", "什么", "如何", "哪些", "要求", "规定", "方法", "系统", "以及", "多少", "进行", "分析"}
            q_terms = list(dict.fromkeys(t for t in (ascii_terms + zh_terms) if t not in stop_q))
            if len(q_terms) >= 2:
                top3_blob = " ".join(
                    f"{h.entry.title} {h.entry.section} {h.entry.text}" for h in hits[:3]
                ).casefold()
                matched_terms = sum(1 for t in q_terms if t in top3_blob)
                if (matched_terms / len(q_terms)) < 0.50:
                    return False

        return True

    def _merge_with_guaranteed_quota(
        self,
        original_query: str,
        per_subquery_results: list[tuple[dict[str, Any], list[Evidence]]],
        *,
        budget_override: int | None = None,
    ) -> tuple[list[Evidence], list[dict[str, Any]], list[int]]:
        """Merge subquery union pools with anchor consensus, rank-1 guarantees, authority weighting, and MRR order."""
        num_sq = max(1, len(per_subquery_results))
        top_k = max(budget_override or self.evidence_top_k, min(8, num_sq + 2)) if num_sq > 3 else (budget_override or self.evidence_top_k)

        uncovered_indices: list[int] = [
            idx
            for idx, (sq_info, hits) in enumerate(per_subquery_results)
            if not self._is_subquery_covered(sq_info, hits)
        ]

        if num_sq == 1:
            sq_info, hits = per_subquery_results[0]
            final_evidence = list(hits[:top_k])
            subquery_hit_map = [
                {
                    "subquery_index": 1,
                    "aspect": sq_info["aspect"],
                    "query": sq_info["query"],
                    "en_keywords": sq_info.get("en_keywords", ""),
                    "disciplines": sq_info.get("disciplines", []),
                    "categories": sq_info.get("categories", []),
                    "top_score": round(hits[0].score, 4) if hits else 0.0,
                    "retained_evidence_ids": [h.id for h in final_evidence],
                }
            ]
            return final_evidence, subquery_hit_map, uncovered_indices

        anchor_hits = self.retriever.search(
            original_query,
            top_k=top_k,
            matched_subquery="原问题全局锚点",
        )

        best_evidence: dict[str, Evidence] = {}

        def _record_evidence(ev: Evidence) -> None:
            prev = best_evidence.get(ev.id)
            if prev is None or ev.score > prev.score:
                best_evidence[ev.id] = ev

        sq_rank1_ids: set[str] = set()
        anchor_rank_map: dict[str, int] = {}
        appearances: dict[str, int] = defaultdict(int)
        rrf_pool: dict[str, float] = defaultdict(float)

        seen_anchor: set[str] = set()
        for rank, hit in enumerate(anchor_hits, 1):
            _record_evidence(hit)
            anchor_rank_map[hit.id] = rank
            rrf_pool[hit.id] += 1.15 / (12.0 + rank)
            if hit.id not in seen_anchor:
                appearances[hit.id] += 1
                seen_anchor.add(hit.id)

        for _, hits in per_subquery_results:
            if hits:
                sq_rank1_ids.add(hits[0].id)
            seen_sq: set[str] = set()
            for rank, hit in enumerate(hits, 1):
                _record_evidence(hit)
                rrf_pool[hit.id] += 1.0 / (12.0 + rank)
                if rank <= 4 and hit.id not in seen_sq:
                    appearances[hit.id] += 1
                    seen_sq.add(hit.id)

        selected_by_id: dict[str, Evidence] = {}

        # Pass 1: Strict Subquery Rank-1 + Anchor Rank-1/2 Guarantee
        for _, hits in per_subquery_results:
            for hit in hits:
                if hit.id not in selected_by_id:
                    selected_by_id[hit.id] = best_evidence[hit.id]
                    break
            if len(selected_by_id) >= top_k:
                break

        if len(selected_by_id) < top_k and anchor_hits:
            for hit in anchor_hits[:2]:
                if hit.id not in selected_by_id:
                    selected_by_id[hit.id] = best_evidence[hit.id]
                    if len(selected_by_id) >= top_k:
                        break

        # Pass 2: RRF + Authority + Source Diversity Fill
        if len(selected_by_id) < top_k:
            ranked_candidates = sorted(
                (eid for eid in best_evidence if eid not in selected_by_id),
                key=lambda eid: (
                    -(rrf_pool[eid] + 0.15 * best_evidence[eid].score + 0.008 * best_evidence[eid].entry.authority_rank),
                    -best_evidence[eid].score,
                    eid,
                ),
            )
            source_counts: Counter[str] = Counter(ev.entry.source_id for ev in selected_by_id.values())

            for eid in ranked_candidates:
                if len(selected_by_id) >= top_k:
                    break
                ev = best_evidence[eid]
                if source_counts[ev.entry.source_id] >= 2:
                    continue
                selected_by_id[eid] = ev
                source_counts[ev.entry.source_id] += 1

            if len(selected_by_id) < top_k:
                for eid in ranked_candidates:
                    if eid in selected_by_id:
                        continue
                    selected_by_id[eid] = best_evidence[eid]
                    if len(selected_by_id) >= top_k:
                        break

        def _priority(ev: Evidence) -> float:
            anchor_rank = anchor_rank_map.get(ev.id, 99)
            anchor_bonus = (0.20 / anchor_rank) if anchor_rank <= 3 else 0.0
            sq1_bonus = 0.12 if ev.id in sq_rank1_ids else 0.0
            consensus_bonus = 0.05 * max(0, appearances.get(ev.id, 1) - 1)
            return ev.score + anchor_bonus + sq1_bonus + consensus_bonus

        final_evidence = sorted(
            selected_by_id.values(),
            key=lambda ev: (-_priority(ev), -ev.score, ev.id),
        )[:top_k]
        surviving_ids = {ev.id for ev in final_evidence}

        subquery_hit_map = []
        for idx, (sq_info, hits) in enumerate(per_subquery_results, 1):
            retained_ids = [h.id for h in hits if h.id in surviving_ids]
            subquery_hit_map.append({
                "subquery_index": idx,
                "aspect": sq_info["aspect"],
                "query": sq_info["query"],
                "en_keywords": sq_info.get("en_keywords", ""),
                "disciplines": sq_info.get("disciplines", []),
                "categories": sq_info.get("categories", []),
                "top_score": round(hits[0].score, 4) if hits else 0.0,
                "retained_evidence_ids": retained_ids,
            })

        return final_evidence, subquery_hit_map, uncovered_indices

    def _compile_multi_agent_graph(self) -> Any:
        graph = StateGraph(AgentGraphState)

        def requirement_gate(state: AgentGraphState) -> dict[str, Any]:
            raw_query = state["query"]
            session_rec = self.sessions.get_or_create(state.get("session_id"))
            prior_slots = dict(session_rec.design_slots) if session_rec else {}
            prior_explicit = list(session_rec.explicit_slot_keys) if session_rec else []
            ext_slots = dict(state.get("design_slots") or {})

            effective_query = raw_query
            if session_rec and session_rec.pending_clarification and session_rec.pending_original_query:
                effective_query = f"{session_rec.pending_original_query}\n补充参数条件：{raw_query}"

            merged_slots, explicit_keys = extract_design_slots_with_provenance(
                effective_query,
                prior_slots,
                prior_explicit_keys=prior_explicit + list(state.get("explicit_slot_keys") or []),
                external_slots=ext_slots,
            )
            decision = evaluate_requirement_gate(
                effective_query,
                merged_slots,
                external_slots=ext_slots or None,
            )
            trace = list(state.get("trace", []))
            trace.append({
                "node": "RequirementGateNode",
                "status": decision.status,
                "extracted_slots": merged_slots,
                "explicit_slot_keys": sorted(explicit_keys),
                "missing_slots": decision.missing_slots,
                "contradictions": decision.contradiction_reasons,
            })

            updates: dict[str, Any] = {
                "effective_query": effective_query,
                "design_slots": merged_slots,
                "explicit_slot_keys": sorted(explicit_keys),
                "gate_status": decision.status,
                "missing_slots": decision.missing_slots,
                "clarification_questions": decision.clarification_questions,
                "contradiction_reasons": decision.contradiction_reasons,
                "trace": trace,
            }

            if decision.status == "pass_single_hop":
                updates["complexity"] = "single_hop"
                updates["thinking_mode"] = "off"
                updates["subqueries"] = [{
                    "aspect": "单跳精确检索",
                    "query": effective_query,
                    "en_keywords": _sanitize_en_keywords(effective_query, infer_en_keywords(effective_query)),
                    "disciplines": [],
                    "categories": [],
                }]
                updates["planned_tool_calls"] = []
            return updates

        def route_after_gate(state: AgentGraphState) -> str:
            g_status = state.get("gate_status", "pass_ready")
            if g_status == "rejected_contradiction":
                return "contradiction_reject"
            if g_status == "needs_clarification":
                return "clarification_prompt"
            if g_status == "pass_single_hop":
                return "quota_retrieve"
            return "plan_and_route"

        def contradiction_reject(state: AgentGraphState) -> dict[str, Any]:
            reasons = state.get("contradiction_reasons", [])
            bullet_str = "\n".join(f"- {r}" for r in reasons)
            msg = (
                "【前置物理与法规一致性审查未通过（已拦截自相矛盾参数）】\n"
                f"{bullet_str}\n"
                "纠偏建议：请核对并修正上述违背质量守恒、能量效率上限、航线地速正定性或法定分级边界的输入条件后重新提交定量校核。"
            )
            trace = list(state.get("trace", []))
            trace.append({"node": "ContradictionRejectNode", "status": "rejected_contradiction", "reasons": reasons})
            return {
                "final_answer": msg,
                "verification": VerificationSummary(passed=True, notes="前置物理/法规矛盾已精确拦截"),
                "trace": trace,
            }

        def clarification_prompt(state: AgentGraphState) -> dict[str, Any]:
            missing = state.get("missing_slots", [])
            qs = state.get("clarification_questions", [])
            known = state.get("design_slots", {})
            known_str = (
                "；".join(f"{k}={v}" for k, v in known.items())
                if known
                else "尚未提供定量参数"
            )
            q_lines = "\n".join(f"{i}. {q}" for i, q in enumerate(qs, 1))
            msg = (
                "当前工程定量设计/校核请求缺少关键边界参数，为避免盲目假设导致定尺失真，请补充以下最小必答参数表：\n"
                f"- 已识别参数：{known_str}\n"
                f"- 缺失核心槽位：{', '.join(missing)}\n"
                f"{q_lines}\n"
                "补充后系统将自动合并本会话上下文并调用确定性物理工具完成闭环校核。"
            )
            trace = list(state.get("trace", []))
            trace.append({"node": "ClarificationPromptNode", "status": "needs_clarification", "missing_slots": missing})
            return {
                "final_answer": msg,
                "verification": VerificationSummary(passed=True, notes="已输出结构化缺参澄清提示"),
                "trace": trace,
            }

        def plan_and_route(state: AgentGraphState) -> dict[str, Any]:
            query = state.get("effective_query") or state["query"]
            slots = state.get("design_slots", {})
            provider = state.get("provider_override")
            trace = list(state.get("trace", []))
            r_traces = list(state.get("reasoning_trace", []))

            plan_system = (
                "你是低空飞行器总体与六大学科总师规划Agent。请分析工程问题复杂度、拆解正交检索子问题并按需选择确定性计算工具。\n"
                "可用确定性工具（tool_name 必须严格从以下 6 项中选择）：\n"
                "- calc_isa_and_rotor_aerodynamics：ISA大气、旋翼盘载荷、悬停/巡航功率（直径须折算为半径 rotor_radius_m=直径/2）\n"
                "- calc_evtol_mission_sizing：eVTOL 多阶段任务能量、电池包质量与质量闭合裕度\n"
                "- calc_composite_beam_margin：复材圆管/盒形梁刚度挠度与湿热×BVID折减后强度裕度\n"
                "- calc_propulsion_thermal_budget：电池包与电驱双热路+PCM三阶段脉冲温升与散热量\n"
                "- calc_multirotor_control_redundancy：多旋翼单发失效零力矩平衡与六向可控力矩球LP求解\n"
                "- check_uas_regulatory_classification：761号令五级分类与CCAR-92运行/空域边界校核\n"
                "规则：\n"
                "1. 若问题仅查询单一法规条款、单一标准编号、单一专利或单一技术概念且无需定量计算，设 complexity='single_hop'，thinking_mode='off'，subqueries 仅保留 1 项。\n"
                "2. 若问题涉及跨源多约束对比、适航效力冲突或跨学科综合论证，设 complexity='multi_hop'，thinking_mode='light'（深度跨学科工程论证设 'deep'），可拆解为 2 至 6 个正交子问题（覆盖 overall_design, aerodynamics, structure_materials, propulsion_energy, flight_control_nav, airworthiness_compliance）。\n"
                "3. en_keywords：中文法规/国标/中国专利/国内政策子问题填 \"\"；空气动力、复合材料、电池热管理、容错控制/导航或跨语种问题补充 2~4 个英文专业检索词。\n"
                "4. disciplines 可从 ['overall_design','aerodynamics','structure_materials','propulsion_energy','flight_control_nav','airworthiness_compliance'] 选填 1~2 项作为软偏好；categories 兼容旧类别软提示，不确定留 []。\n"
                "5. 若题干给出了具体物理数值需定量计算，必须在 tool_calls 中输出 {\"tool_name\":\"<工具名>\",\"arguments\":{...}}（Channel-2 JSON 回退）；尽量填全显式参数（如 rotor_radius_m、figure_of_merit、motor_eta、esc_eta、delta_isa_c、coaxial_interference_factor、electric_input_power_kw、bus_voltage_v、pack_internal_resistance_mohm、pcm_mass_kg、non_battery_empty_fraction、knockdown_factor、max_thrust_per_rotor_n、reaction_torque_coeff、cant_angle_deg 等），百分数须换算为小数。\n"
                "严格只输出 JSON：{\"complexity\":\"single_hop|multi_hop\",\"thinking_mode\":\"off|light|deep\",\"subqueries\":[{\"aspect\":\"...\",\"query\":\"...\",\"en_keywords\":\"...\",\"disciplines\":[],\"categories\":[]}],\"tool_calls\":[{\"tool_name\":\"...\",\"arguments\":{},\"rationale\":\"...\"}]}"
            )
            try:
                raw_plan, comp = _call_llm_complete_json(
                    self.llm,
                    [
                        {"role": "system", "content": plan_system},
                        {"role": "user", "content": f"用户问题：{query}\n已提取参数槽位：{json.dumps(slots, ensure_ascii=False)}"},
                    ],
                    max_tokens=700,
                    thinking_mode="off",
                    provider_override=provider,
                )
                if comp.reasoning:
                    r_traces.append({"node": "PlannerRouterNode", "reasoning": comp.reasoning})
                complexity, t_mode, items, llm_tools = self._parse_query_plan(raw_plan, query)
                # Upgrade thinking mode automatically on multi-part L3 / tradeoff engineering queries
                if complexity == "multi_hop" and len(items) >= 3 and t_mode == "off":
                    t_mode = "light"
                if any(k in query for k in ("跨学科", "综合论证", "总体定尺", "权衡分析")) and len(items) >= 3:
                    t_mode = "deep"

                sq_dicts = [item.model_dump() for item in items]
                tool_dicts = [tc.model_dump() for tc in llm_tools]
                trace.append({
                    "node": "PlannerRouterNode",
                    "status": "complete",
                    "complexity": complexity,
                    "thinking_mode": t_mode,
                    "subqueries": sq_dicts,
                    "planned_tools": [t["tool_name"] for t in tool_dicts],
                    "prompt_tokens": comp.prompt_tokens,
                    "completion_tokens": comp.completion_tokens,
                })
                return {
                    "complexity": complexity,
                    "thinking_mode": t_mode,
                    "subqueries": sq_dicts,
                    "planned_tool_calls": tool_dicts,
                    "reasoning_trace": r_traces,
                    "trace": trace,
                    "llm_calls": state.get("llm_calls", 0) + 1,
                    "prompt_tokens": state.get("prompt_tokens", 0) + comp.prompt_tokens,
                    "completion_tokens": state.get("completion_tokens", 0) + comp.completion_tokens,
                    "active_provider": comp.provider,
                    "active_model": comp.model,
                }
            except LLMError as exc:
                # RT-R1-P2-02: Immediate <50ms short-circuit when LLM endpoint is down!
                trace.append({"node": "PlannerRouterNode", "status": "unavailable", "detail": str(exc)})
                return {
                    "trace": trace,
                    "error_detail": str(exc),
                }
            except Exception:
                fallback_sq = [{
                    "aspect": "核心检索",
                    "query": query,
                    "en_keywords": _sanitize_en_keywords(query, infer_en_keywords(query)),
                    "disciplines": [],
                    "categories": [],
                }]
                trace.append({"node": "PlannerRouterNode", "status": "fallback_single_query", "subqueries": fallback_sq})
                return {
                    "complexity": "single_hop",
                    "thinking_mode": "light",
                    "subqueries": fallback_sq,
                    "planned_tool_calls": [],
                    "trace": trace,
                    "llm_calls": state.get("llm_calls", 0) + 1,
                }

        def route_after_planner(state: AgentGraphState) -> str:
            if state.get("error_detail"):
                return "abort_error"
            return "deterministic_tools"

        def abort_error(state: AgentGraphState) -> dict[str, Any]:
            err = state.get("error_detail", "推理后端不可用")
            trace = list(state.get("trace", []))
            trace.append({"node": "AbortErrorNode", "status": "model_unavailable", "detail": err})
            return {
                "final_answer": "",
                "verification": VerificationSummary(passed=False, notes=err),
                "trace": trace,
            }

        def deterministic_tools(state: AgentGraphState) -> dict[str, Any]:
            query = state.get("effective_query") or state["query"]
            slots = dict(state.get("design_slots", {}))
            explicit_keys = {str(k) for k in (state.get("explicit_slot_keys") or ())}
            planned = state.get("planned_tool_calls", [])
            trace = list(state.get("trace", []))

            det_specs = build_deterministic_tool_calls(query, slots)
            llm_by_tool: dict[str, dict[str, Any]] = {}
            for p_item in planned:
                t_name = str(p_item.get("tool_name", ""))
                if not t_name:
                    continue
                p_args = dict(p_item.get("arguments") or {})
                if t_name in llm_by_tool:
                    llm_by_tool[t_name].update({k: v for k, v in p_args.items() if v is not None})
                else:
                    llm_by_tool[t_name] = p_args

            candidates: list[tuple[str, dict[str, Any], dict[str, Any] | None, bool]] = []
            seen_tools: set[str] = set()
            for spec in det_specs:
                candidates.append((spec.tool_name, dict(spec.arguments), llm_by_tool.get(spec.tool_name), True))
                seen_tools.add(spec.tool_name)
            for t_name, p_args in llm_by_tool.items():
                if t_name not in seen_tools:
                    schema_cls = TOOL_INPUT_SCHEMAS.get(t_name)
                    s_fields = set(schema_cls.model_fields.keys()) if schema_cls else set()
                    base_det = {k: slots[k] for k in explicit_keys if k in slots and k in s_fields}
                    candidates.append((t_name, base_det, p_args, False))
                    seen_tools.add(t_name)

            # Topological order guarantees RotorAero (1) feeds MissionSizing (2)
            candidates.sort(key=lambda item: _TOOL_EXEC_PRIORITY.get(item[0], 99))

            outputs: list[dict[str, Any]] = []
            errors: list[str] = []
            computed_hover_kw: float | None = None
            computed_cruise_kw: float | None = None

            for t_name, base_det_args, llm_args, has_det in candidates:
                merged_args = merge_tool_arguments(t_name, base_det_args, llm_args, explicit_keys)
                chained_keys: set[str] = set()
                if t_name == "calc_evtol_mission_sizing":
                    if "hover_power_kw" not in merged_args and computed_hover_kw is not None:
                        merged_args["hover_power_kw"] = computed_hover_kw
                        chained_keys.add("hover_power_kw")
                    if "cruise_power_kw" not in merged_args:
                        if computed_cruise_kw is not None:
                            merged_args["cruise_power_kw"] = computed_cruise_kw
                            chained_keys.add("cruise_power_kw")
                        elif "hover_power_kw" in merged_args:
                            merged_args["cruise_power_kw"] = round(0.32 * float(merged_args["hover_power_kw"]), 4)

                schema_cls = TOOL_INPUT_SCHEMAS.get(t_name)
                schema_fields = set(schema_cls.model_fields.keys()) if schema_cls else set()
                t_exp_keys = (explicit_keys & schema_fields) | chained_keys
                if t_name == "calc_isa_and_rotor_aerodynamics" and "cruise_speed_kmh" in explicit_keys and "cruise_speed_mps" in merged_args:
                    t_exp_keys.add("cruise_speed_mps")
                if t_name == "check_uas_regulatory_classification" and "cruise_speed_kmh" in explicit_keys and "max_speed_kmh" in merged_args:
                    t_exp_keys.add("max_speed_kmh")
                if t_name == "calc_composite_beam_margin" and has_det:
                    t_exp_keys.update({"section_type", "load_mode"})
                if schema_cls and llm_args:
                    for raw_k in llm_args:
                        ck = _TOOL_INPUT_ALIAS_MAP.get(str(raw_k), str(raw_k))
                        if ck in merged_args and ck in schema_cls.model_fields:
                            f_def = schema_cls.model_fields[ck].default
                            if (
                                (not has_det)
                                or (ck not in base_det_args and merged_args[ck] != f_def)
                                or (merged_args[ck] != base_det_args.get(ck) and merged_args[ck] != f_def)
                            ):
                                t_exp_keys.add(ck)

                try:
                    out = execute_engineering_tool(t_name, merged_args, explicit_keys=t_exp_keys)
                    outputs.append(out)
                    if t_name == "calc_isa_and_rotor_aerodynamics":
                        computed_hover_kw = float(out["hover_electric_power_kw"])
                        if out.get("cruise_electric_power_kw") is not None:
                            computed_cruise_kw = float(out["cruise_electric_power_kw"])
                except Exception as exc:
                    errors.append(f"{t_name}: {exc}")

            if outputs or errors:
                trace.append({
                    "node": "DeterministicToolNode",
                    "status": "complete",
                    "executed_tools": [o["tool_handle"] for o in outputs],
                    "skipped_errors": errors,
                })
            return {"tool_outputs": outputs, "trace": trace}

        def quota_retrieve(state: AgentGraphState) -> dict[str, Any]:
            query = state.get("effective_query") or state["query"]
            subqueries = state.get("subqueries", [])
            acc_hits: dict[int, dict[str, Evidence]] = {
                k: dict(v) for k, v in (state.get("accumulated_subquery_hits") or {}).items()
            }
            uncovered_prev = state.get("uncovered_indices")
            retry_cnt = state.get("retry_count", 0)
            trace = list(state.get("trace", []))

            per_sq: list[tuple[dict[str, Any], list[Evidence]]] = []
            for idx, sq in enumerate(subqueries):
                # On retry rounds, only re-query uncovered subqueries and union with accumulated hits!
                should_run_search = (retry_cnt == 0) or (uncovered_prev is None) or (idx in uncovered_prev)
                pool_for_idx = acc_hits.setdefault(idx, {})
                if should_run_search:
                    fresh_hits = self.retriever.search(
                        sq["query"],
                        top_k=max(self.evidence_top_k, 8),
                        preferred_categories=sq.get("categories") or None,
                        preferred_disciplines=sq.get("disciplines") or None,
                        en_keywords=sq.get("en_keywords", ""),
                        matched_subquery=sq.get("aspect", sq["query"]),
                    )
                    # Incremental Union Pool: keep max(prev.score, fresh.score) per chunk_id (never drop Round-0 gold hits!)
                    for h in fresh_hits:
                        prev_ev = pool_for_idx.get(h.id)
                        if prev_ev is None or h.score > prev_ev.score:
                            pool_for_idx[h.id] = h

                union_sorted = sorted(
                    pool_for_idx.values(),
                    key=lambda ev: (-ev.score, -ev.entry.authority_rank, ev.id),
                )
                per_sq.append((sq, union_sorted))

            evidence, sq_map, uncovered = self._merge_with_guaranteed_quota(query, per_sq)
            trace.append({
                "node": "AuthorityAwareRetrieverNode",
                "round": retry_cnt,
                "status": "complete",
                "subquery_results": sq_map,
                "selected_count": len(evidence),
                "uncovered_indices": uncovered,
            })
            return {
                "accumulated_subquery_hits": acc_hits,
                "evidence": evidence,
                "subquery_hit_map": sq_map,
                "uncovered_indices": uncovered,
                "trace": trace,
            }

        def should_rewrite(state: AgentGraphState) -> str:
            if state.get("error_detail"):
                return "abort_error"
            uncovered = state.get("uncovered_indices", [])
            retries = state.get("retry_count", 0)
            if uncovered and retries < 2:
                return "query_rewriter"
            return "synthesize"

        def query_rewriter(state: AgentGraphState) -> dict[str, Any]:
            """CyclicQueryRewriterNode: expand bilingual domain synonyms & relax filters for uncovered subqueries."""
            query = state.get("effective_query") or state["query"]
            subqueries = [dict(sq) for sq in state.get("subqueries", [])]
            uncovered = set(state.get("uncovered_indices", []))
            next_retry = state.get("retry_count", 0) + 1
            trace = list(state.get("trace", []))

            rewritten_aspects: list[str] = []
            for idx in sorted(uncovered):
                if idx >= len(subqueries):
                    continue
                sq = subqueries[idx]
                sq["categories"] = []
                sq["disciplines"] = []
                extra_en = _sanitize_en_keywords(
                    f"{query} {sq['query']}",
                    infer_en_keywords(f"{query} {sq['query']}"),
                )
                if extra_en and extra_en not in sq.get("en_keywords", ""):
                    sq["en_keywords"] = f"{sq.get('en_keywords', '')} {extra_en}".strip()
                if next_retry == 1:
                    if query[:32] not in sq["query"]:
                        sq["query"] = f"{sq['query']} {query[:42]}".strip()
                else:
                    # Round 2 deeper lexical relaxation: extract key domain nouns + codes
                    core_tokens = re.findall(r"[A-Za-z0-9._-]{2,}|[\u4e00-\u9fff]{2,6}", f"{sq['query']} {query}")
                    dedup_toks = list(dict.fromkeys(core_tokens))[:10]
                    sq["query"] = " ".join(dedup_toks)
                rewritten_aspects.append(sq.get("aspect", f"子问题{idx+1}"))

            trace.append({
                "node": "CyclicQueryRewriterNode",
                "round": next_retry,
                "status": "rewritten",
                "rewritten_subqueries": rewritten_aspects,
            })
            return {
                "subqueries": subqueries,
                "retry_count": next_retry,
                "trace": trace,
            }

        def synthesize(state: AgentGraphState) -> dict[str, Any]:
            query = state.get("effective_query") or state["query"]
            evidence = state.get("evidence", [])
            tool_outputs = state.get("tool_outputs", [])
            sq_map = state.get("subquery_hit_map", [])
            provider = state.get("provider_override")
            t_mode: ThinkingMode = state.get("thinking_mode", "off")
            trace = list(state.get("trace", []))
            r_traces = list(state.get("reasoning_trace", []))

            if not evidence and not tool_outputs:
                msg = "当前知识库中未检索到与该问题相关的低空飞行器设计法规、标准或技术证据，无法给出可靠结论。"
                trace.append({"node": "AdaptiveSynthesizerNode", "status": "abstained_empty_evidence"})
                return {"raw_draft_answer": msg, "draft_answer": msg, "trace": trace}

            # Adaptive thinking budget: keep single-hop & 2-subquery synthesis crisp ("off"),
            # enable "light"/"deep" thinking only on complex >=3-subquery cross-disciplinary synthesis
            if len(sq_map) <= 2 and len(tool_outputs) <= 1 and t_mode != "deep":
                t_mode = "off"
            elif len(sq_map) >= 3 and t_mode == "off":
                t_mode = "light"

            has_adiabatic_invalid = any(
                bool(t.get("adiabatic_approximation_invalid"))
                or any(
                    bool((t.get(sub) or {}).get("adiabatic_approximation_invalid"))
                    for sub in ("battery_thermal", "drive_thermal")
                )
                for t in tool_outputs
                if isinstance(t, dict)
            )
            adiabatic_bullet = (
                "- 因工具输出提示绝热温升超过200°C（`adiabatic_approximation_invalid=True`），"
                "必须明确指出绝热/常规风冷假设失效，并建议采用强制液冷或相变散热及三维 CFD 热仿真校核；\n"
                if has_adiabatic_invalid
                else ""
            )

            tool_section = ""
            if tool_outputs:
                tool_lines = "\n".join(str(t["formatted_summary"]) for t in tool_outputs)
                tool_section = (
                    f"【确定性航空工程工具校核结果】（涉及物理计算数值必须严格引用下列 `[TOOL:...]` 精确结果与单位，严禁心算更改）：\n"
                    f"{tool_lines}\n\n"
                )

            if state.get("complexity") == "single_hop" and len(sq_map) <= 1 and not tool_outputs:
                user_prompt = (
                    f"【问题】\n{query}\n\n"
                    f"【统一检索证据】（回答及引用严格限于以下 {len(evidence)} 条证据，仅引用直接支持结论的 `[证据ID]`）：\n"
                    f"{format_evidence_blocks(evidence)}"
                )
            else:
                subtask_brief = "\n".join(
                    f"- 子问题 {item['subquery_index']}（{item['aspect']}）：{item['query']} "
                    f"→ 候选证据：{item['retained_evidence_ids'][:3] or '无直接命中，请勿强行编造'}"
                    for item in sq_map
                )
                user_prompt = (
                    f"【工程问题】\n{query}\n\n"
                    f"{tool_section}"
                    f"【子问题拆解与证据映射】\n{subtask_brief}\n\n"
                    f"【统一检索证据】（共 {len(evidence)} 条，注意核查每条证据的 `效力等级:T1~T5` 与 `专利法律状态`）：\n"
                    f"{format_evidence_blocks(evidence)}\n\n"
                    "请紧扣问题逐点严谨作答：\n"
                    "- 每个分句结论或数值后紧跟直接支持它的 `[证据ID]` 或 `[TOOL:...]`；若用分号 `；` 连接不同来源内容，每个分号前须各自标注对应 `[ID]`；\n"
                    "- 若调用了 `[TOOL:...]` 工程工具，必须对照 `[输入参数溯源]` 诚实区分已生效的用户实参与系统默认假设，严禁将默认参数冒充为用户指定值；\n"
                    f"{adiabatic_bullet}"
                    "- 若引用 `T5` 来源（在审专利申请 `CN...A`、实用新型 `CN...U`、撤回专利、竞赛指标、目录元数据），必须显式点明其非强制/未实质审查/仅含目录无正文属性；与 `T1/T2` 适航规章冲突时明确以 `T1/T2` 为准。"
                )

            max_gen_tokens = 900 if t_mode == "off" else (2200 if t_mode == "light" else 3800)
            try:
                comp = _call_llm_complete(
                    self.llm,
                    [
                        {"role": "system", "content": SYSTEM_GROUNDING_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=0.1,
                    max_tokens=max_gen_tokens,
                    thinking_mode=t_mode,
                    provider_override=provider,
                )
                if comp.reasoning:
                    r_traces.append({"node": "AdaptiveSynthesizerNode", "reasoning": comp.reasoning})
                trace.append({
                    "node": "AdaptiveSynthesizerNode",
                    "status": "complete",
                    "thinking_mode": t_mode,
                    "prompt_tokens": comp.prompt_tokens,
                    "completion_tokens": comp.completion_tokens,
                })
                return {
                    "raw_draft_answer": comp.text,
                    "draft_answer": comp.text,
                    "reasoning_trace": r_traces,
                    "trace": trace,
                    "llm_calls": state.get("llm_calls", 0) + 1,
                    "prompt_tokens": state.get("prompt_tokens", 0) + comp.prompt_tokens,
                    "completion_tokens": state.get("completion_tokens", 0) + comp.completion_tokens,
                    "active_provider": comp.provider,
                    "active_model": comp.model,
                }
            except LLMError as exc:
                trace.append({"node": "AdaptiveSynthesizerNode", "status": "unavailable", "detail": str(exc)})
                return {"raw_draft_answer": "", "draft_answer": "", "trace": trace, "error_detail": str(exc)}

        def verify_node(state: AgentGraphState) -> dict[str, Any]:
            draft = state.get("draft_answer", "")
            evidence = state.get("evidence", [])
            tool_outputs = state.get("tool_outputs", [])
            slots = state.get("design_slots", {})
            query = state.get("effective_query") or state["query"]
            trace = list(state.get("trace", []))

            if state.get("error_detail") or not draft:
                return {
                    "final_answer": "",
                    "verification": VerificationSummary(passed=False, notes=state.get("error_detail", "生成为空")),
                    "trace": trace,
                }

            cleaned, summary = verify_grounded_physics_and_authority(
                draft,
                evidence,
                query=query,
                tool_outputs=tool_outputs,
                design_slots=slots,
            )
            if state.get("repair_count", 0) > 0:
                summary.repaired = True

            trace.append({
                "node": "GroundedPhysicsVerifier",
                "round": state.get("repair_count", 0),
                "status": "passed" if summary.passed else "failed",
                "valid_citations": len(summary.valid_citations),
                "invalid_citations": summary.invalid_citations,
                "unverified_numbers": summary.unverified_numbers,
                "authority_violations": summary.authority_violations,
                "parameter_adoption_violations": summary.parameter_adoption_violations,
                "notes": summary.notes,
            })
            ret_up: dict[str, Any] = {
                "final_answer": cleaned,
                "verification": summary,
                "trace": trace,
            }
            if state.get("repair_count", 0) == 0:
                ret_up["initial_factual_count"] = summary.factual_sentence_count
            return ret_up

        def route_after_verify(state: AgentGraphState) -> str:
            if state.get("error_detail"):
                return END
            ver = state.get("verification")
            if ver is None or ver.passed:
                return END
            if state.get("repair_count", 0) == 0:
                return "targeted_repair"
            return "surgical_sanitizer"

        def targeted_repair(state: AgentGraphState) -> dict[str, Any]:
            query = state.get("effective_query") or state["query"]
            draft = state.get("final_answer") or state.get("draft_answer", "")
            ver = state.get("verification", VerificationSummary())
            evidence = state.get("evidence", [])
            tool_outputs = state.get("tool_outputs", [])
            provider = state.get("provider_override")
            trace = list(state.get("trace", []))

            tool_txt = (
                "【唯一合法工程工具计算结果】\n"
                + "\n".join(str(t["formatted_summary"]) for t in tool_outputs)
                + "\n\n"
                if tool_outputs
                else ""
            )
            repair_prompt = (
                f"原问题：{query}\n\n"
                f"待修正草稿：\n{draft}\n\n"
                f"物理量纲与引用核验器检出的违规项：{ver.notes}\n\n"
                f"{tool_txt}"
                f"【唯一合法检索证据列表】\n{format_evidence_blocks(evidence)}\n\n"
                "请严格执行定向修复：\n"
                "1. 删除任何在证据原文或 `[TOOL:...]` 结果中找不到的数值、单位或标准号；\n"
                "2. 将所有 `[引用未检索到]` 或漏标引用的事实分句修正为准确的合法 `[证据ID]` / `[TOOL:...]`（注意分号 `；` 前后来自不同证据时须各自标注引用）；\n"
                "3. 若引用了在审专利申请(`CN...A`)、实用新型(`CN...U`)、竞赛指标或标准目录元数据，补充明确的非强制/未实质审查/不含正文免责说明。\n"
                "直接输出修正后的最终回答正文。"
            )
            try:
                comp = _call_llm_complete(
                    self.llm,
                    [
                        {"role": "system", "content": SYSTEM_GROUNDING_PROMPT},
                        {"role": "user", "content": repair_prompt},
                    ],
                    temperature=0.0,
                    max_tokens=1400,
                    thinking_mode="off",
                    provider_override=provider,
                )
                trace.append({
                    "node": "TargetedRepairNode",
                    "status": "repaired_draft",
                    "initial_issue": ver.notes,
                    "prompt_tokens": comp.prompt_tokens,
                    "completion_tokens": comp.completion_tokens,
                })
                return {
                    "draft_answer": comp.text,
                    "repair_count": state.get("repair_count", 0) + 1,
                    "trace": trace,
                    "llm_calls": state.get("llm_calls", 0) + 1,
                    "prompt_tokens": state.get("prompt_tokens", 0) + comp.prompt_tokens,
                    "completion_tokens": state.get("completion_tokens", 0) + comp.completion_tokens,
                }
            except LLMError:
                trace.append({"node": "TargetedRepairNode", "status": "repair_skipped_error", "notes": ver.notes})
                return {
                    "repair_count": state.get("repair_count", 0) + 1,
                    "trace": trace,
                }

        def surgical_sanitizer(state: AgentGraphState) -> dict[str, Any]:
            current_text = state.get("final_answer") or state.get("draft_answer", "")
            ver = state.get("verification", VerificationSummary())
            evidence = state.get("evidence", [])
            tool_outputs = state.get("tool_outputs", [])
            slots = state.get("design_slots", {})
            query = state.get("effective_query") or state["query"]
            provider = state.get("provider_override")
            trace = list(state.get("trace", []))

            clean_text, clean_ver = surgical_fallback_sanitize(
                current_text,
                ver,
                evidence,
                query=query,
                tool_outputs=tool_outputs,
                design_slots=slots,
            )

            n_before = max(int(state.get("initial_factual_count") or ver.factual_sentence_count or 0), int(ver.factual_sentence_count or 0))
            n_after = clean_ver.factual_sentence_count
            drop_ratio = (n_before - n_after) / n_before if n_before > 0 else 0.0
            char_drop_ratio = 1.0 - (len(clean_text) / max(len(current_text), 1))
            has_repair_leak = any(m in clean_text for m in _REPAIR_PROMPT_LEAK_MARKERS)
            prose_len = _count_substantive_prose_chars(clean_text)
            is_abstention = _is_genuine_kb_abstention(clean_text) and not tool_outputs

            severe_loss = bool(evidence or tool_outputs) and (
                (n_before >= 2 and n_after < 2)
                or (n_before >= 1 and n_after == 0)
                or (prose_len < 25)
                or (len(current_text) > 120 and char_drop_ratio > 0.72 and n_after < 4)
            )
            controlled_clean_ok = (
                clean_ver.passed
                and not is_abstention
                and prose_len >= 40
                and (not tool_outputs or n_after >= 2)
                and (
                    (n_after >= 3 and drop_ratio <= 0.30 and char_drop_ratio <= 0.55)
                    or (n_after >= 5 and prose_len >= 120 and drop_ratio <= 0.72 and char_drop_ratio <= 0.72)
                    or (n_after >= 3 and n_before <= 4 and prose_len >= 80)
                )
            )
            tripped_breaker = (
                has_repair_leak
                or severe_loss
                or (
                    not is_abstention
                    and bool(evidence or tool_outputs)
                    and not controlled_clean_ok
                    and (
                        (n_before > 0 and drop_ratio > 0.30)
                        or (len(current_text) > 120 and char_drop_ratio > 0.50)
                        or (n_after < 3 and (n_before >= 3 or n_after == 0 or not clean_ver.passed))
                        or (bool(tool_outputs) and n_after < 2)
                        or prose_len < 40
                        or not clean_ver.passed
                    )
                )
            )

            llm_calls_delta = 0
            p_tok_delta = 0
            c_tok_delta = 0

            if tripped_breaker:
                # 1-shot constrained extractive rewrite before degrading to deterministic card
                rewritten_ok = False
                if evidence or tool_outputs:
                    tool_blk = (
                        "【确定性工程工具结果】\n" + "\n".join(str(t["formatted_summary"]) for t in tool_outputs) + "\n\n"
                        if tool_outputs
                        else ""
                    )
                    ev_blk = format_evidence_blocks(evidence[:6]) if evidence else "（无检索证据）"
                    rewrite_prompt = (
                        f"问题：{query}\n\n"
                        f"{tool_blk}"
                        f"【合法检索证据】\n{ev_blk}\n\n"
                        "此前草稿存在事实越界或清洗后内容残缺（触发熔断）。请仅根据以上真实工具结果与证据原文，"
                        "重新精炼输出 3 至 5 句紧凑、零外推、信息密度高的工程结论。\n"
                        "硬性要求：每个分句末尾必须紧跟准确 `[证据ID]` 或 `[TOOL:...]`；"
                        "若引用工具结果须如实区分用户实参与默认假设；严禁编造任何未出现数字；严禁输出无正文纯标签标题。"
                    )
                    try:
                        comp = _call_llm_complete(
                            self.llm,
                            [
                                {"role": "system", "content": SYSTEM_GROUNDING_PROMPT},
                                {"role": "user", "content": rewrite_prompt},
                            ],
                            temperature=0.0,
                            max_tokens=900,
                            thinking_mode="off",
                            provider_override=provider,
                        )
                        llm_calls_delta = 1
                        p_tok_delta = comp.prompt_tokens
                        c_tok_delta = comp.completion_tokens
                        rw_clean, rw_ver = verify_grounded_physics_and_authority(
                            _clean_empty_shells_and_renumber(comp.text),
                            evidence,
                            query=query,
                            tool_outputs=tool_outputs,
                            design_slots=slots,
                        )
                        rw_prose = _count_substantive_prose_chars(rw_clean)
                        rw_abstain = _is_genuine_kb_abstention(rw_clean) and not tool_outputs
                        rw_has_leak = any(m in rw_clean for m in _REPAIR_PROMPT_LEAK_MARKERS)
                        min_req_sents = min(2, max(1, len(evidence) + len(tool_outputs)))
                        if (
                            rw_ver.passed
                            and not rw_has_leak
                            and (
                                (rw_abstain and rw_prose >= 25)
                                or (rw_prose >= 40 and rw_ver.factual_sentence_count >= min_req_sents)
                            )
                        ):
                            rw_ver.repaired = True
                            rw_ver.sanitized_by_fallback = True
                            rw_ver.initial_issues = clean_ver.initial_issues
                            clean_text = rw_clean
                            clean_ver = rw_ver
                            is_abstention = rw_abstain
                            rewritten_ok = True
                    except LLMError:
                        rewritten_ok = False

                if not rewritten_ok:
                    card_text = _build_deterministic_extractive_card(evidence, tool_outputs)
                    card_text, card_ver = verify_grounded_physics_and_authority(
                        card_text,
                        evidence,
                        query=query,
                        tool_outputs=tool_outputs,
                        design_slots=slots,
                    )
                    card_ver.passed = False
                    card_ver.repaired = True
                    card_ver.sanitized_by_fallback = True
                    card_ver.initial_issues = clean_ver.initial_issues
                    card_ver.notes = (
                        (card_ver.notes + "；" if card_ver.notes else "")
                        + f"触发防空壳熔断(n_before={n_before},n_after={n_after},drop={drop_ratio:.2f})，已降级为受控原文摘要卡片"
                    )
                    trace.append({
                        "node": "SurgicalFallbackSanitizer",
                        "status": "degraded_extractive_summary",
                        "passed_after_sanitize": False,
                        "drop_ratio": round(drop_ratio, 3),
                        "notes": card_ver.notes,
                    })
                    return {
                        "final_answer": card_text,
                        "verification": card_ver,
                        "degraded_delivery": True,
                        "llm_calls": state.get("llm_calls", 0) + llm_calls_delta,
                        "prompt_tokens": state.get("prompt_tokens", 0) + p_tok_delta,
                        "completion_tokens": state.get("completion_tokens", 0) + c_tok_delta,
                        "trace": trace,
                    }

            degraded_flag = (not clean_ver.passed) and (not is_abstention)
            trace.append({
                "node": "SurgicalFallbackSanitizer",
                "status": "degraded_extractive_summary" if degraded_flag else ("rewritten_grounded" if tripped_breaker else "sanitized_and_reverified"),
                "passed_after_sanitize": clean_ver.passed,
                "drop_ratio": round(drop_ratio, 3),
                "notes": clean_ver.notes,
            })
            return {
                "final_answer": clean_text,
                "verification": clean_ver,
                "degraded_delivery": degraded_flag,
                "llm_calls": state.get("llm_calls", 0) + llm_calls_delta,
                "prompt_tokens": state.get("prompt_tokens", 0) + p_tok_delta,
                "completion_tokens": state.get("completion_tokens", 0) + c_tok_delta,
                "trace": trace,
            }

        graph.add_node("requirement_gate", requirement_gate)
        graph.add_node("contradiction_reject", contradiction_reject)
        graph.add_node("clarification_prompt", clarification_prompt)
        graph.add_node("plan_and_route", plan_and_route)
        graph.add_node("abort_error", abort_error)
        graph.add_node("deterministic_tools", deterministic_tools)
        graph.add_node("quota_retrieve", quota_retrieve)
        graph.add_node("query_rewriter", query_rewriter)
        graph.add_node("synthesize", synthesize)
        graph.add_node("verify_node", verify_node)
        graph.add_node("targeted_repair", targeted_repair)
        graph.add_node("surgical_sanitizer", surgical_sanitizer)

        graph.add_edge(START, "requirement_gate")
        graph.add_conditional_edges(
            "requirement_gate",
            route_after_gate,
            {
                "contradiction_reject": "contradiction_reject",
                "clarification_prompt": "clarification_prompt",
                "quota_retrieve": "quota_retrieve",
                "plan_and_route": "plan_and_route",
            },
        )
        graph.add_edge("contradiction_reject", END)
        graph.add_edge("clarification_prompt", END)
        graph.add_conditional_edges(
            "plan_and_route",
            route_after_planner,
            {
                "abort_error": "abort_error",
                "deterministic_tools": "deterministic_tools",
            },
        )
        graph.add_edge("abort_error", END)
        graph.add_edge("deterministic_tools", "quota_retrieve")
        graph.add_conditional_edges(
            "quota_retrieve",
            should_rewrite,
            {
                "abort_error": "abort_error",
                "query_rewriter": "query_rewriter",
                "synthesize": "synthesize",
            },
        )
        graph.add_edge("query_rewriter", "quota_retrieve")
        graph.add_edge("synthesize", "verify_node")
        graph.add_conditional_edges(
            "verify_node",
            route_after_verify,
            {
                "targeted_repair": "targeted_repair",
                "surgical_sanitizer": "surgical_sanitizer",
                END: END,
            },
        )
        graph.add_edge("targeted_repair", "verify_node")
        graph.add_edge("surgical_sanitizer", END)

        return graph.compile()

    def answer(
        self,
        query: str,
        mode: Literal["basic_rag", "multi_agent"] = "basic_rag",
        *,
        provider_override: ProviderName | None = None,
        session_id: str | None = None,
        design_slots: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        clean_q = query.strip()
        if not clean_q:
            raise ValueError("问题不能为空")
        if mode not in {"basic_rag", "multi_agent"}:
            raise ValueError("mode 必须为 basic_rag 或 multi_agent")

        started = time.perf_counter()
        ep = self.llm.active_endpoint(provider_override)

        if mode == "basic_rag":
            evidence = self.retriever.search(clean_q, top_k=self.evidence_top_k)
            trace: list[dict[str, Any]] = [
                {
                    "node": "Hybrid Retriever (BGE-M3 + ColBERT)",
                    "status": "complete",
                    "selected_count": len(evidence),
                }
            ]
            user_content = f"【问题】\n{clean_q}\n\n【统一检索证据】\n{format_evidence_blocks(evidence)}"
            reasoning_trace: list[dict[str, str]] = []
            raw_draft = ""
            try:
                comp: Completion = _call_llm_complete(
                    self.llm,
                    [
                        {"role": "system", "content": SYSTEM_GROUNDING_PROMPT},
                        {"role": "user", "content": user_content},
                    ],
                    temperature=0.1,
                    max_tokens=950,
                    thinking_mode="off",
                    provider_override=provider_override,
                )
                raw_draft = comp.text
                if comp.reasoning:
                    reasoning_trace.append({"node": "Basic RAG Generator", "reasoning": comp.reasoning})
                final_answer, ver = verify_grounded_physics_and_authority(comp.text, evidence, query=clean_q)
                trace.append({
                    "node": "Basic RAG Generator",
                    "status": "complete",
                    "prompt_tokens": comp.prompt_tokens,
                    "completion_tokens": comp.completion_tokens,
                })
                status = "complete"
                calls = 1
                p_tok, c_tok = comp.prompt_tokens, comp.completion_tokens
                active_prov, active_mod = comp.provider, comp.model
            except LLMError as exc:
                final_answer = ""
                ver = VerificationSummary(passed=False, notes=str(exc))
                status = "model_unavailable"
                calls = 0
                p_tok, c_tok = 0, 0
                active_prov, active_mod = ep.provider, ep.model
                trace.append({"node": "Basic RAG Generator", "status": "unavailable", "detail": str(exc)})

            subqueries_out: list[dict[str, Any]] = []
            tool_outputs: list[dict[str, Any]] = []
            merged_slots: dict[str, Any] = dict(design_slots or {})
            complexity_out = "single_hop"
            supplemented = False
            clarification_qs_out: list[str] = []
            missing_slots_out: list[str] = []
            contradictions_out: list[str] = []
        else:
            final_state: AgentGraphState = self._multi_agent_graph.invoke({
                "query": clean_q,
                "session_id": session_id,
                "design_slots": dict(design_slots or {}),
                "explicit_slot_keys": sorted(design_slots.keys()) if design_slots else [],
                "initial_factual_count": 0,
                "degraded_delivery": False,
                "provider_override": provider_override,
                "retry_count": 0,
                "repair_count": 0,
                "accumulated_subquery_hits": {},
                "reasoning_trace": [],
                "trace": [],
                "llm_calls": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "active_provider": ep.provider,
                "active_model": ep.model,
            })
            evidence = final_state.get("evidence", [])
            tool_outputs = final_state.get("tool_outputs", [])
            merged_slots = final_state.get("design_slots", {})
            raw_draft = final_state.get("raw_draft_answer", "")
            final_answer = final_state.get("final_answer", "")
            ver = final_state.get("verification", VerificationSummary())
            trace = final_state.get("trace", [])
            reasoning_trace = final_state.get("reasoning_trace", [])

            gate_status = final_state.get("gate_status", "pass_ready")
            if final_state.get("error_detail"):
                status = "model_unavailable"
            elif gate_status in {"needs_clarification", "rejected_contradiction"}:
                status = gate_status
            elif final_state.get("degraded_delivery"):
                status = "degraded_extractive_summary"
            else:
                status = "complete"

            calls = final_state.get("llm_calls", 0)
            p_tok = final_state.get("prompt_tokens", 0)
            c_tok = final_state.get("completion_tokens", 0)
            active_prov = final_state.get("active_provider", ep.provider)
            active_mod = final_state.get("active_model", ep.model)
            subqueries_out = final_state.get("subquery_hit_map", [])
            complexity_out = final_state.get("complexity", "single_hop")
            supplemented = final_state.get("retry_count", 0) > 0
            clarification_qs_out = list(final_state.get("clarification_questions", []))
            missing_slots_out = list(final_state.get("missing_slots", []))
            contradictions_out = list(final_state.get("contradiction_reasons", []))

            if session_id:
                self.sessions.update(
                    session_id,
                    user_query=clean_q,
                    assistant_answer=final_answer,
                    merged_slots=merged_slots,
                    explicit_slot_keys=final_state.get("explicit_slot_keys", []),
                    pending_clarification=(status == "needs_clarification"),
                    pending_original_query=(final_state.get("effective_query", clean_q) if status == "needs_clarification" else ""),
                    missing_slots=final_state.get("missing_slots", []),
                )

        elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
        return {
            "mode": mode,
            "status": status,
            "session_id": session_id,
            "design_slots": merged_slots,
            "clarification_questions": clarification_qs_out,
            "missing_slots": missing_slots_out,
            "contradiction_reasons": contradictions_out,
            "provider": active_prov,
            "model": active_mod,
            "complexity": complexity_out,
            "supplemented": supplemented,
            "subqueries": subqueries_out,
            "tool_outputs": tool_outputs,
            "raw_draft": raw_draft,
            "answer": final_answer,
            "reasoning_trace": reasoning_trace,
            "citations": ver.valid_citations,
            "invalid_citations": ver.invalid_citations,
            "verification": {
                "passed": ver.passed,
                "repaired": ver.repaired,
                "sanitized_by_fallback": ver.sanitized_by_fallback,
                "cited_sentence_count": ver.cited_sentence_count,
                "factual_sentence_count": ver.factual_sentence_count,
                "unverified_numbers": ver.unverified_numbers,
                "authority_violations": ver.authority_violations,
                "parameter_adoption_violations": ver.parameter_adoption_violations,
                "uncited_factual_clauses": ver.uncited_factual_clauses,
                "initial_issues": ver.initial_issues,
                "notes": ver.notes,
            },
            "evidence": [self._serialize_evidence(item) for item in evidence],
            "trace": trace,
            "metrics": {
                "latency_ms": elapsed_ms,
                "llm_calls": calls,
                "prompt_tokens": p_tok,
                "completion_tokens": c_tok,
                "total_tokens": p_tok + c_tok,
                "evidence_count": len(evidence),
                "tool_call_count": len(tool_outputs),
                "evidence_budget": self.evidence_top_k,
            },
        }

    @staticmethod
    def _serialize_evidence(item: Evidence) -> dict[str, Any]:
        e = item.entry
        return {
            "id": e.id,
            "source_id": e.source_id,
            "title": e.title,
            "category": e.category,
            "category_label": CATEGORY_LABELS_ZH.get(e.category, e.category),
            "discipline": e.discipline,
            "discipline_label": DISCIPLINE_LABELS_ZH.get(e.discipline, e.discipline),
            "doc_type": e.doc_type,
            "doc_type_label": DOC_TYPE_LABELS_ZH.get(e.doc_type, e.doc_type),
            "authority_tier": e.authority_tier,
            "authority_label": AUTHORITY_LABELS_ZH.get(e.authority_tier, e.authority_tier),
            "legal_status": e.legal_status,
            "topic": e.topic,
            "publisher": e.publisher,
            "external_id": e.external_id,
            "published_at": e.published_at,
            "implemented_at": e.implemented_at,
            "version": e.version,
            "section": e.section,
            "page": e.page,
            "record_kind": e.record_kind,
            "language": e.language,
            "source_url": e.source_url,
            "text": e.text,
            "score": round(item.score, 4),
            "raw_rerank_score": round(item.raw_rerank_score, 4),
            "dense_score": round(item.dense_score, 4),
            "sparse_score": round(item.sparse_score, 4),
            "colbert_score": round(item.colbert_score, 4),
            "matched_subquery": item.matched_subquery,
        }
