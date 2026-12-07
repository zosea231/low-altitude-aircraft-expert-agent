from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field


DisciplineType = Literal[
    "overall_design",            # 总体设计与构型权衡
    "aerodynamics",              # 空气动力学与旋翼气动声学
    "structure_materials",       # 结构强度与先进复合材料
    "propulsion_energy",         # 电推进、高比能电池与热管理
    "flight_control_nav",        # 飞行控制、容错控制与组合导航
    "airworthiness_compliance",  # 适航审定、法规规章与安全标准
]

VALID_DISCIPLINES: tuple[DisciplineType, ...] = (
    "overall_design",
    "aerodynamics",
    "structure_materials",
    "propulsion_energy",
    "flight_control_nav",
    "airworthiness_compliance",
)

DISCIPLINE_LABELS_ZH: dict[str, str] = {
    "overall_design": "总体设计与构型权衡",
    "aerodynamics": "空气动力学与旋翼气动声学",
    "structure_materials": "结构强度与先进复合材料",
    "propulsion_energy": "电推进、高比能电池与热管理",
    "flight_control_nav": "飞行控制、容错控制与组合导航",
    "airworthiness_compliance": "适航审定、法规规章与安全标准",
}

DocType = Literal[
    "law_regulation",            # 法律、行政法规、部委规章全文（761号令、CCAR-92/21）
    "special_condition",         # 民航局适航《专用条件》全文、适航程序与审定标准（SC-21-002/003/004/006、AP-21、AC-92）
    "technical_standard",        # 强制/推荐性国标、航标、民航行标、国际适航标准正文
    "standard_catalog_meta",     # 仅含目录元数据的未公开受版权标准记录（与正文严格物理隔离）
    "design_handbook_card",      # 六大学科航空工程设计准则与标准 LaTeX 公式卡（>= 120 条）
    "academic_paper",            # 同行评审学术期刊论文与综述
    "patent_document",           # 专利文献（细分 B / A / U / 撤回）
    "engineering_manual",        # 权威机构技术报告与精选飞控工程手册（NASA NTRS/Glenn、PX4 精选）
    "policy_industry_case",      # 国家部委政策与真实商业/行业运行案例
    "competition_spec",          # 研究生飞行器设计大赛低空赛道指标（严格标记非强制属性）
]

VALID_DOC_TYPES: tuple[DocType, ...] = (
    "law_regulation",
    "special_condition",
    "technical_standard",
    "standard_catalog_meta",
    "design_handbook_card",
    "academic_paper",
    "patent_document",
    "engineering_manual",
    "policy_industry_case",
    "competition_spec",
)

DOC_TYPE_LABELS_ZH: dict[str, str] = {
    "law_regulation": "行政法规与部门规章全文",
    "special_condition": "适航专用条件与审定程序全文",
    "technical_standard": "国家/行业/适航技术标准正文",
    "standard_catalog_meta": "国家标准目录元数据（无正文）",
    "design_handbook_card": "航空工程设计准则与公式卡",
    "academic_paper": "同行评审学术论文与综述",
    "patent_document": "专利文献",
    "engineering_manual": "权威技术报告与工程手册",
    "policy_industry_case": "部委低空政策与行业案例",
    "competition_spec": "飞行器设计竞赛任务指标",
}

AuthorityTier = Literal[
    "T1_mandatory_law_reg",                       # T1: 法律、行政法规(761号令)、部门规章(CCAR-92/21)
    "T2_airworthiness_sc_mandatory_gb",           # T2: 民航局适航《专用条件》(SC)、适航程序/标准(AP/AC)、强制性国标正文(GB)
    "T3_recommended_std_handbook",                # T3: 推荐性国标/行标正文(GB/T,HB,MH/T)、NASA报告、经典手册与公式准则卡、部委政策
    "T4_peer_reviewed_paper_granted_patent",      # T4: 同行评审学术论文、经实质审查授权发明专利(CN...B)
    "T5_ungranted_patent_competition_community",  # T5: 未审发明申请(CN...A)、实用新型(CN...U)、撤回专利、竞赛规则、开源社区文档、目录元数据
]

VALID_AUTHORITY_TIERS: tuple[AuthorityTier, ...] = (
    "T1_mandatory_law_reg",
    "T2_airworthiness_sc_mandatory_gb",
    "T3_recommended_std_handbook",
    "T4_peer_reviewed_paper_granted_patent",
    "T5_ungranted_patent_competition_community",
)

AUTHORITY_RANK: dict[AuthorityTier, int] = {
    "T1_mandatory_law_reg": 5,
    "T2_airworthiness_sc_mandatory_gb": 4,
    "T3_recommended_std_handbook": 3,
    "T4_peer_reviewed_paper_granted_patent": 2,
    "T5_ungranted_patent_competition_community": 1,
}

AUTHORITY_LABELS_ZH: dict[str, str] = {
    "T1_mandatory_law_reg": "T1-法定强制法规规章",
    "T2_airworthiness_sc_mandatory_gb": "T2-适航专用条件与强制国标",
    "T3_recommended_std_handbook": "T3-推荐标准/权威报告/准则公式",
    "T4_peer_reviewed_paper_granted_patent": "T4-评审论文与授权发明专利",
    "T5_ungranted_patent_competition_community": "T5-未审专利/赛事/社区/目录元数据",
}

PatentLegalStatus = Literal[
    "not_applicable",
    "granted_invention_B",
    "pending_application_A",
    "utility_model_U",
    "withdrawn_or_invalid",
]

VALID_PATENT_STATUSES: tuple[PatentLegalStatus, ...] = (
    "not_applicable",
    "granted_invention_B",
    "pending_application_A",
    "utility_model_U",
    "withdrawn_or_invalid",
)

# Backward-compatible category constants retained for legacy UI/tests
VALID_CATEGORIES: tuple[str, ...] = (
    "policy_regulation",
    "standard",
    "industry_case",
    "competition",
    "patent",
    "overall_design",
    "aerodynamics",
    "structure_materials",
    "propulsion_energy",
    "avionics_software",
    "flight_control_nav",
    "airworthiness_compliance",
    "research_paper",
)

CATEGORY_LABELS_ZH: dict[str, str] = {
    "policy_regulation": "国家法规与低空政策",
    "standard": "适航规章与技术标准",
    "industry_case": "产业需求与应用案例",
    "competition": "飞行器竞赛任务指标",
    "patent": "中国专利技术方案",
    "overall_design": "总体设计与构型权衡",
    "aerodynamics": "空气动力学与旋翼声学",
    "structure_materials": "机体结构与复合材料",
    "propulsion_energy": "电推进与电池热管理",
    "avionics_software": "飞控导航与系统安全",
    "flight_control_nav": "飞行控制与组合导航",
    "airworthiness_compliance": "适航审定与法规合规",
    "research_paper": "领域综述与学术文献",
}

_LATEX_MATH_STRIP_RE = re.compile(
    r"\$\$[\s\S]*?\$\$|\$[^$\n]+\$|\\\[[\s\S]*?\\\]|\\\([\s\S]*?\\\)"
)
_URI_STRIP_RE = re.compile(r"(?:https?|local)://\S+", flags=re.IGNORECASE)


def detect_actual_language(text: str) -> Literal["zh", "en"]:
    """Compute true content language after stripping LaTeX formulas and URIs (never trust caller labels)."""
    cleaned = _LATEX_MATH_STRIP_RE.sub(" ", str(text or ""))
    cleaned = _URI_STRIP_RE.sub(" ", cleaned)
    cjk_count = sum(
        1
        for ch in cleaned
        if ("\u4e00" <= ch <= "\u9fff") or ("\u3400" <= ch <= "\u4dbf")
    )
    latin_count = sum(1 for ch in cleaned if "a" <= ch.lower() <= "z")
    if cjk_count == 0:
        return "en"
    if latin_count == 0:
        return "zh"
    # 1 CJK ideograph carries roughly ~3.2 Latin letters of lexical weight
    if cjk_count >= 4 and (cjk_count * 3.2) >= (latin_count * 0.45):
        return "zh"
    if cjk_count >= 1 and latin_count <= 3:
        return "zh"
    return "en"


def _infer_axes_from_legacy(
    category: str,
    record_kind: str,
    external_id: str,
    title: str,
    text: str,
) -> tuple[DisciplineType, DocType, AuthorityTier, PatentLegalStatus]:
    """Provide deterministic 3-axis defaults when legacy test fixtures omit v2.0 fields."""
    ext_up = external_id.strip().upper()
    kind = record_kind.strip().lower()

    # Patent legal status inference (suffix takes priority over incidental text mentions)
    legal_status: PatentLegalStatus = "not_applicable"
    if category == "patent" or kind.startswith("patent") or re.match(r"^CN\d{8,12}[A-Z]$", ext_up):
        if "撤回" in text or "失效" in text:
            legal_status = "withdrawn_or_invalid"
        elif ext_up.endswith("B"):
            legal_status = "granted_invention_B"
        elif ext_up.endswith("A"):
            legal_status = "pending_application_A"
        elif ext_up.endswith(("U", "Y")):
            legal_status = "utility_model_U"
        elif "实用新型" in text:
            legal_status = "utility_model_U"
        else:
            legal_status = "pending_application_A"

    # DocType & AuthorityTier inference
    if kind == "standard_metadata" or "目录元数据" in text:
        doc_type: DocType = "standard_catalog_meta"
        tier: AuthorityTier = "T5_ungranted_patent_competition_community"
    elif category == "policy_regulation" and ("761" in ext_up or "暂行条例" in title):
        doc_type = "law_regulation"
        tier = "T1_mandatory_law_reg"
    elif "CCAR-" in ext_up or kind == "regulation_fulltext":
        doc_type = "law_regulation"
        tier = "T1_mandatory_law_reg"
    elif ext_up.startswith(("SC-21", "AP-21", "AC-92", "AC-21")) or "专用条件" in title:
        doc_type = "special_condition"
        tier = "T2_airworthiness_sc_mandatory_gb"
    elif category == "standard":
        doc_type = "technical_standard"
        if ext_up.startswith("GB") and not ext_up.startswith("GB/T"):
            tier = "T2_airworthiness_sc_mandatory_gb"
        else:
            tier = "T3_recommended_std_handbook"
    elif kind == "design_formula_card":
        doc_type = "design_handbook_card"
        tier = "T3_recommended_std_handbook"
    elif category == "patent" or legal_status != "not_applicable":
        doc_type = "patent_document"
        tier = (
            "T4_peer_reviewed_paper_granted_patent"
            if legal_status == "granted_invention_B"
            else "T5_ungranted_patent_competition_community"
        )
    elif category == "research_paper" or kind.startswith("review"):
        doc_type = "academic_paper"
        tier = "T4_peer_reviewed_paper_granted_patent"
    elif category == "competition" or kind == "competition_requirement":
        doc_type = "competition_spec"
        tier = "T5_ungranted_patent_competition_community"
    elif category in {"policy_regulation", "industry_case"}:
        doc_type = "policy_industry_case"
        tier = "T3_recommended_std_handbook"
    else:
        doc_type = "engineering_manual"
        tier = (
            "T3_recommended_std_handbook"
            if "NASA" in ext_up or "NASA" in title.upper()
            else "T5_ungranted_patent_competition_community"
        )

    # Discipline inference
    disc_map: dict[str, DisciplineType] = {
        "overall_design": "overall_design",
        "aerodynamics": "aerodynamics",
        "structure_materials": "structure_materials",
        "propulsion_energy": "propulsion_energy",
        "flight_control_nav": "flight_control_nav",
        "avionics_software": "flight_control_nav",
        "airworthiness_compliance": "airworthiness_compliance",
        "policy_regulation": "airworthiness_compliance",
        "standard": "airworthiness_compliance",
        "industry_case": "overall_design",
        "competition": "overall_design",
    }
    discipline: DisciplineType = disc_map.get(category, "overall_design")
    combined = f"{title} {text[:300]}".lower()
    if category in {"patent", "research_paper", "industry_case", "competition"}:
        if any(k in combined for k in ("热管理", "相变", "电池", "电推进", "电机", "电调", "配桨", "battery", "thermal", "propulsion")):
            discipline = "propulsion_energy"
        elif any(k in combined for k in ("复合材料", "碳纤维", "机臂", "多墙式", "粘接", "疲劳", "强度", "composite", "structural", "shm")):
            discipline = "structure_materials"
        elif any(k in combined for k in ("飞控", "控制分配", "容错", "导航", "倾转走廊", "过渡段", "slam", "gnss", "gps", "fault", "control")):
            discipline = "flight_control_nav"
        elif any(k in combined for k in ("翼型", "雷诺数", "升阻", "气动", "滑流", "扑翼", "噪声", "airfoil", "aerodynamic", "lift", "rotor noise")):
            discipline = "aerodynamics"
        elif any(k in combined for k in ("适航", "专用条件", "围栏", "识别码", "ccar", "airworthiness")):
            discipline = "airworthiness_compliance"
    return discipline, doc_type, tier, legal_status


@dataclass(frozen=True)
class KnowledgeEntry:
    id: str
    source_id: str
    title: str
    category: str
    topic: str
    publisher: str
    section: str
    source_url: str
    text: str
    discipline: DisciplineType = "overall_design"
    doc_type: DocType = "engineering_manual"
    authority_tier: AuthorityTier = "T3_recommended_std_handbook"
    legal_status: PatentLegalStatus = "not_applicable"
    published_at: str = ""
    implemented_at: str = ""
    version: str = ""
    page: str = ""
    retrieved_at: str = ""
    license_note: str = ""
    record_kind: str = ""
    external_id: str = ""
    language: str = "zh"

    def __post_init__(self) -> None:
        # Unconditionally compute true language after stripping formulas & URIs
        computed_lang = detect_actual_language(self.text)
        object.__setattr__(self, "language", computed_lang)

    @property
    def authority_rank(self) -> int:
        return AUTHORITY_RANK.get(self.authority_tier, 1)

    @classmethod
    def from_dict(cls, item: dict[str, Any]) -> "KnowledgeEntry":
        text = str(item.get("text", "")).strip()
        title = str(item.get("title", "")).strip()
        source_id = str(item.get("source_id", "")).strip()
        source_url = str(item.get("source_url", "")).strip()
        entry_id = str(item.get("id", "")).strip()
        if not all((entry_id, source_id, title, source_url, text)):
            missing = [
                k
                for k, v in (
                    ("id", entry_id),
                    ("source_id", source_id),
                    ("title", title),
                    ("source_url", source_url),
                    ("text", text),
                )
                if not v
            ]
            raise ValueError("missing required fields: " + ", ".join(missing))

        raw_cat = str(item.get("category", "")).strip()
        raw_disc = str(item.get("discipline", "")).strip()
        raw_doc = str(item.get("doc_type", "")).strip()
        raw_tier = str(item.get("authority_tier", "")).strip()
        raw_legal = str(item.get("legal_status", "")).strip()
        rec_kind = str(item.get("record_kind", "")).strip()
        ext_id = str(item.get("external_id", "")).strip()

        inf_disc, inf_doc, inf_tier, inf_legal = _infer_axes_from_legacy(
            raw_cat or raw_disc, rec_kind, ext_id, title, text
        )

        discipline: DisciplineType = raw_disc if raw_disc in VALID_DISCIPLINES else inf_disc  # type: ignore[assignment]
        doc_type: DocType = raw_doc if raw_doc in VALID_DOC_TYPES else inf_doc  # type: ignore[assignment]
        authority_tier: AuthorityTier = raw_tier if raw_tier in VALID_AUTHORITY_TIERS else inf_tier  # type: ignore[assignment]
        legal_status: PatentLegalStatus = raw_legal if raw_legal in VALID_PATENT_STATUSES else inf_legal  # type: ignore[assignment]

        category = raw_cat if raw_cat in VALID_CATEGORIES else discipline
        topic = str(item.get("topic") or discipline).strip()
        actual_lang = detect_actual_language(text)

        return cls(
            id=entry_id,
            source_id=source_id,
            title=title,
            category=category,
            topic=topic,
            publisher=str(item.get("publisher", "")).strip(),
            section=str(item.get("section", "")).strip(),
            source_url=source_url,
            text=text,
            discipline=discipline,
            doc_type=doc_type,
            authority_tier=authority_tier,
            legal_status=legal_status,
            published_at=str(item.get("published_at", "")).strip(),
            implemented_at=str(item.get("implemented_at", "")).strip(),
            version=str(item.get("version", "")).strip(),
            page=str(item.get("page", "")).strip(),
            retrieved_at=str(item.get("retrieved_at", "")).strip(),
            license_note=str(item.get("license_note", "")).strip(),
            record_kind=rec_kind,
            external_id=ext_id,
            language=actual_lang,
        )

    def build_index_text(self) -> str:
        disc_label = DISCIPLINE_LABELS_ZH.get(self.discipline, self.discipline)
        doc_label = DOC_TYPE_LABELS_ZH.get(self.doc_type, self.doc_type)
        tier_short = self.authority_tier.split("_", 1)[0]
        header_parts = [
            f"学科:{disc_label}({self.discipline})",
            f"类型:{doc_label}",
            f"效力:{tier_short}",
            f"标题:{self.title}",
        ]
        if self.external_id:
            header_parts.append(f"编号:{self.external_id}")
        elif self.version:
            header_parts.append(f"版本:{self.version}")
        if self.section:
            header_parts.append(f"章节:{self.section}")
        if self.page:
            header_parts.append(f"页码:P{self.page}")
        return "[" + " | ".join(header_parts) + "]\n" + self.text

    def as_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass(frozen=True)
class Evidence:
    entry: KnowledgeEntry
    score: float
    raw_rerank_score: float = 0.0
    dense_score: float = 0.0
    sparse_score: float = 0.0
    colbert_score: float = 0.0
    matched_subquery: str = ""

    @property
    def id(self) -> str:
        return self.entry.id


@dataclass(frozen=True)
class Completion:
    text: str
    reasoning: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    provider: str = "local"
    model: str = ""


class ToolCallSpec(BaseModel):
    tool_name: Literal[
        "calc_isa_and_rotor_aerodynamics",
        "calc_evtol_mission_sizing",
        "calc_composite_beam_margin",
        "calc_propulsion_thermal_budget",
        "calc_multirotor_control_redundancy",
        "check_uas_regulatory_classification",
    ]
    arguments: dict[str, Any] = Field(default_factory=dict)
    rationale: str = Field(default="", description="调用该确定性物理/法规校核工具的原因")


class SubQueryItem(BaseModel):
    query: str = Field(description="针对单一专业维度的精准检索子问题（中文）")
    en_keywords: str = Field(default="", description="对应的英文专业术语或参数名，用于跨语种检索补充")
    disciplines: list[str] = Field(default_factory=list, description="可选优先学科列表（6大学科代码）")
    categories: list[str] = Field(default_factory=list, description="兼容旧版类别软提示列表")
    aspect: str = Field(default="综合设计", description="该子问题对应的专业方面简称")


class QueryPlanSchema(BaseModel):
    complexity: Literal["single_hop", "multi_hop"] = Field(
        default="single_hop",
        description="单跳直接事实/单条款查询标为 single_hop；跨专业/多约束/定量设计论证标为 multi_hop",
    )
    thinking_mode: Literal["off", "light", "deep"] = Field(
        default="light",
        description="合成回答推荐的思考深度档位",
    )
    subqueries: list[SubQueryItem] = Field(default_factory=list)
    tool_calls: list[ToolCallSpec] = Field(default_factory=list)


class RequirementGateDecision(BaseModel):
    status: Literal[
        "pass_single_hop",
        "pass_ready",
        "needs_clarification",
        "rejected_contradiction",
    ] = "pass_ready"
    extracted_slots: dict[str, Any] = Field(default_factory=dict)
    missing_slots: list[str] = Field(default_factory=list)
    contradiction_reasons: list[str] = Field(default_factory=list)
    clarification_questions: list[str] = Field(default_factory=list)
    direct_code_query: bool = False


@dataclass
class SessionRecord:
    session_id: str
    design_slots: dict[str, Any] = field(default_factory=dict)
    explicit_slot_keys: list[str] = field(default_factory=list)
    history: list[dict[str, str]] = field(default_factory=list)
    pending_clarification: bool = False
    pending_original_query: str = ""
    missing_slots: list[str] = field(default_factory=list)
    updated_at: float = 0.0


@dataclass
class VerificationSummary:
    valid_citations: list[str] = field(default_factory=list)
    invalid_citations: list[str] = field(default_factory=list)
    unverified_numbers: list[str] = field(default_factory=list)
    authority_violations: list[str] = field(default_factory=list)
    parameter_adoption_violations: list[str] = field(default_factory=list)
    uncited_factual_clauses: list[str] = field(default_factory=list)
    cited_sentence_count: int = 0
    factual_sentence_count: int = 0
    repaired: bool = False
    sanitized_by_fallback: bool = False
    passed: bool = True
    initial_issues: list[str] = field(default_factory=list)
    notes: str = ""


def load_knowledge(path: Path) -> list[KnowledgeEntry]:
    if not path.exists():
        raise FileNotFoundError(f"Knowledge base file not found: {path}")
    entries: list[KnowledgeEntry] = []
    seen_ids: set[str] = set()
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
                entry = KnowledgeEntry.from_dict(raw)
            except (json.JSONDecodeError, ValueError) as exc:
                raise ValueError(f"Invalid knowledge record at {path}:{line_no}: {exc}") from exc
            if entry.id in seen_ids:
                raise ValueError(f"Duplicate knowledge entry id '{entry.id}' at {path}:{line_no}")
            seen_ids.add(entry.id)
            entries.append(entry)
    if not entries:
        raise ValueError(f"Knowledge base is empty: {path}")
    return entries
