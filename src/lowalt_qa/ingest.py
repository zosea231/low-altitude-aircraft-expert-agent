from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from typing import Any
import unicodedata
import xml.etree.ElementTree as ET
import zipfile

from bs4 import BeautifulSoup
import httpx
import pymupdf as fitz

from .schemas import (
    AuthorityTier,
    DisciplineType,
    DocType,
    KnowledgeEntry,
    PatentLegalStatus,
    VALID_AUTHORITY_TIERS,
    VALID_DISCIPLINES,
    VALID_DOC_TYPES,
    VALID_PATENT_STATUSES,
    detect_actual_language,
)


HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "LowAltitudeDesignKB/2.0 (Course Academic Research)"
    ),
    "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
}

SOURCE_MANIFEST_FIELDS = [
    "source_id",
    "discipline",
    "doc_type",
    "authority_tier",
    "category",
    "title",
    "source_url",
    "access_type",
    "record_count",
    "language",
    "external_id",
    "status",
    "notes",
]

FRAGMENT_SUFFIXES = frozenset({".wxdownload", ".part", ".crdownload", ".tmp", ".miss"})

# PUA & broken math font codepoints (RT-R1-P0-01)
_PUA_CHAR_RE = re.compile(r"[\u0700-\u0dff\ue000-\uf8ff\ufffd]")

_REF_HEADING_RE = re.compile(
    r"(?im)^(?:#{1,4}\s*)?(?:\d+(?:\.\d+)*\.?\s*|[IVX]+\.\s*)?"
    r"(?:references|bibliography|literature\s+cited|works\s+cited|"
    r"acknowledg(?:e)?ments?|author\s+contributions?|conflicts?\s+of\s+interest|"
    r"data\s+availability|funding|参\s*考\s*文\s*献(?:\s*[（(]references[）)])?|致\s*谢)\s*$"
)
_COMP_ADMIN_RE = re.compile(
    r"(报名方式|大赛日程|奖项设置|奖金|住宿|交通指南|汇款|发票|联系方式|组委会秘书处|"
    r"参赛费用|盖章|查重率|学术不端|申诉与仲裁|评审纪律)"
)
_SEC_HEADING_LINE_RE = re.compile(
    r"^(?:第[一二三四五六七八九十百]+章\s*\S*|[一二三四五六七八九十]+[、.．]\s*\S+|"
    r"（[一二三四五六七八九十]+）\s*\S+|\d+(?:\.\d+){0,2}\.?\s+[A-Z\u4e00-\u9fff]\S*)"
)
_SECTION_NUM_CIT_RE = re.compile(r"(?<![A-Za-z0-9_-])\[\s*\d{1,3}(?:\s*[-–—,，]\s*\d{1,3})*\s*\]")
_SECTION_TOC_TAIL_RE = re.compile(r"(?:\s*(?:\.{3,}|…{2,}|·{3,})\s*\d{1,3}|\s+\d{1,3})\s*$")
_SEC_BAD_UNIT_START_RE = re.compile(
    r"^(?:座|个|款|辆|架|台|套|倍|次|项|名|位|年|月|日|天|公斤|千克|克|吨|米|公里|千米|厘米|毫米|小时|分钟|秒|"
    r"kW|MW|Wh|kg|mm|cm|m/|km|MPa|GPa|Hz|V|A/|°C|℃|%|RR-|E\d|M\s*\+)"
)


def clean_section_title(sec: str, fallback: str = "正文") -> str:
    """Strip isolated academic bracket citations, URLs, and trailing TOC page numbers from section metadata."""
    raw = str(sec or "").strip()
    if not raw:
        return fallback
    cleaned_parts: list[str] = []
    for part in raw.split(" > "):
        p = _SECTION_NUM_CIT_RE.sub("", part)
        p = re.sub(r"\[EB/OL\]", "", p, flags=re.IGNORECASE)
        p = re.sub(r"https?[:：]\S+", "", p, flags=re.IGNORECASE)
        p = re.sub(r"\s+", " ", p).strip(" .。，,；;:：")
        if re.search(r"(?:\.{3,}|…{2,}|·{3,})\s*\d{1,3}$", p):
            p = re.sub(r"\s*(?:\.{3,}|…{2,}|·{3,})\s*\d{1,3}$", "", p).strip()
        # Strip trailing bare TOC page number (e.g. "5.17 使用说明书 26" -> "5.17 使用说明书") without hurting years/codes
        if re.search(r"[\u4e00-\u9fffA-Za-z]\s+\d{1,3}$", p) and not re.search(
            r"(?:GB|HB|MH|SC|CCAR|PART|PHASE|STEP|LEVEL|CHAPTER|SECTION|APPENDIX|VOL|NO|SCENARIO|表|图|第)\s*[-./]?\s*\d{1,3}$",
            p,
            re.IGNORECASE,
        ):
            p = re.sub(r"\s+\d{1,3}$", "", p).strip()
        if p:
            cleaned_parts.append(p)
    return " > ".join(cleaned_parts) if cleaned_parts else fallback


def _is_valid_sec_heading(line: str, *, is_toc_page: bool = False) -> bool:
    """Guard against promoting prose sentences, citations, equations, or TOC lines into section headings."""
    if is_toc_page or not line or len(line) > 56 or not _SEC_HEADING_LINE_RE.match(line):
        return False
    if line.endswith(("。", "！", "？", ".", "；", ";", "，", ",", "：", ":", "‐", "-")):
        return False
    if _SECTION_NUM_CIT_RE.search(line) or "[EB/OL]" in line.upper():
        return False
    if re.search(r"(?:https?[:：/]|www\.|[=≤≥±]|所示|如图|Scenario|School\s+of|University)", line, re.IGNORECASE):
        return False
    if "，" in line or "。" in line:
        return False
    m = re.match(r"^(\d+)(?:\.\d+){0,2}\.?\s+(\S.*)$", line)
    if m:
        top_num = int(m.group(1))
        rest = m.group(2).strip()
        if top_num < 1 or top_num > 25:
            return False
        if _SEC_BAD_UNIT_START_RE.match(rest):
            return False
        if len(re.findall(r"\b\d+\.\d+", rest)) >= 1 and re.search(r"\s+\d{1,3}$", rest):
            return False
    return True

# ============================================================================
# LegalClauseASTParser Regexes (incorporating RT-R3-P2-01 & RT-R3-P2-02)
# ============================================================================

_TOC_NOISE_LINE_RE = re.compile(
    r"^(?:目\s*录|contents)\s*$|(?:\.{3,}|…{2,}|·{4,}|\t)\s*(?:[ivxlcdmIVXLCDM]+|\d{1,3})\s*$",
    re.IGNORECASE,
)
_CAAC_PAGE_HEADER_RE = re.compile(r"第\s*\d+\s*页\s*/?\s*共\s*\d+\s*页")
_CAAC_PAGE_HEADER_LINE_RE = re.compile(r"^\s*第\s*\d+\s*页\s*/?\s*共\s*\d+\s*页\s*$")
# RT-R3-P2-01: Triggered strictly on HTML sources only!
_HTML_TAIL_STOP_RE = re.compile(
    r"^(?:#{1,4}\s*)?(?:相关文档|相关链接|相关解读|附件[：:\s]|附：)"
)
_LEGAL_CHAPTER_RE = re.compile(
    r"^(?:第[一二三四五六七八九十百]+章|[A-Z]\s*章|附录\s*[A-Z0-9]+|"
    r"[A-Z]\d+\s+(?=总则|一般规定|飞行|结构|设计|动力|电推进|系统|设备|机组|安全|附则))\s*([^\n]{0,40})$"
)
_LEGAL_SECTION_RE = re.compile(
    r"^(?:第[一二三四五六七八九十百\d]+节|[A-Z]\.\d+\s+\S+)\s*([^\n]{0,40})$"
)
# RT-R3-P2-02: Negative lookahead on PEU/AEC/VHS to block mid-sentence cross-references + VHS.A.x appendix support
_LEGAL_ARTICLE_RE = re.compile(
    r"^(?P<art_no>"
    r"第[一二三四五六七八九十百零]+条(?![件款目例])"
    r"|第\s*\d+\.\d+[A-Za-z]?\s*条"
    r"|第\s*TP\.[A-Z]\d{3}[A-Za-z]?\s*条"
    r"|(?:PEU\.[A-Z]\d{3}[A-Za-z]?|AEC\.\d{4}[A-Za-z]?|VHS\.\d{4}[A-Za-z]?|VHS\.[A-Z]\.\d+)(?!\s*(?:的|中|条|所|规定))"
    r"|SC-\d+\.\d+"
    r")(?=\s|$|[\u4e00-\u9fff（(：:])(?P<rest>.*)$"
)
_PRIMARY_SUBCLAUSE_RE = re.compile(r"^(?:\([a-z]\)|[（(][一二三四五六七八九十百]+[）)])")

# Blacklisted noisy legacy URLs/titles (RT-R1-P0-03 / P2-01)
_BLACKLIST_NOISE_RE = re.compile(
    r"(?:ardupilot\.org.*(?:building|build|sitl|store|merchandise|donate|donation|partner|sponsor|wiki-editing)|"
    r"mavlink\.io.*(?:serialization|c_library|ftp|signing|routing|packet|ping|heartbeat)|"
    r"flight-of-a-water-rocket|model-rocket-engine|SRC00553\.pdf)",
    flags=re.IGNORECASE,
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sanitize_unicode_and_formulas(raw: Any) -> str:
    """Eliminate Private Use Area (PUA) garbled glyphs and normalize whitespace cleanly."""
    text = str(raw or "").replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    clean_lines: list[str] = []
    for ln in text.split("\n"):
        pua_cnt = len(_PUA_CHAR_RE.findall(ln))
        if pua_cnt >= 4 and len(ln.strip()) < pua_cnt * 4:
            # Drop severely garbled math-font dump lines
            continue
        if pua_cnt > 0:
            ln = _PUA_CHAR_RE.sub("", ln)
        clean_lines.append(ln)
    return "\n".join(clean_lines)


def clean_text(value: Any, *, preserve_tables: bool = True) -> str:
    s = sanitize_unicode_and_formulas(value)
    # Normalize while preserving °, ², ³, ⁴, μ, Ω
    norm_chars: list[str] = []
    for ch in s:
        if ch in {"°", "²", "³", "⁴", "μ", "Ω"}:
            norm_chars.append(ch)
        else:
            norm_chars.append(unicodedata.normalize("NFKC", ch))
    text = "".join(norm_chars)
    lines: list[str] = []
    for raw_line in text.split("\n"):
        raw_line = raw_line.lstrip("\u3000")
        if preserve_tables and "|" in raw_line and raw_line.strip().startswith("|"):
            lines.append(re.sub(r"[ \t]+", " ", raw_line).strip())
        else:
            lines.append(re.sub(r"[ \t\f\v]+", " ", raw_line).strip())
    joined = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", joined).strip()


def normalize_standard_key(code: str) -> str:
    return re.sub(r"[\s/_—–:：.-]+", "", str(code or "")).upper()


def normalize_title_key(title: str) -> str:
    return re.sub(r"[\W_]+", "", str(title or "")).casefold()


def normalize_doi_key(doi_or_text: str) -> str:
    m = re.search(r"10\.\d{4,9}/[-._;()/:A-Za-z0-9]+", str(doi_or_text or ""))
    if not m:
        return ""
    return m.group(0).rstrip(".,;)").lower()


def is_bibliography_garbage(text: str) -> bool:
    """Detect reference-list / citation-dump blocks extracted from academic PDFs."""
    lower = text.lower()
    bracket_refs = len(re.findall(r"\[\d{1,3}\]", text))
    bib_markers = len(
        re.findall(
            r"(?:\bet\s+al\.|\bdoi\s*:|\bvol\.\s*\d+|\bpp\.\s*\d+|\bieee\s+trans|\bproc\.\s+of|\barxiv:\d)",
            lower,
        )
    )
    year_parens = len(re.findall(r"\b(?:19|20)\d{2}[a-z]?\b", lower))
    if bracket_refs >= 4 and bib_markers >= 2:
        return True
    if bib_markers >= 5 and year_parens >= 5:
        return True
    if lower.startswith(("references\n", "bibliography\n")):
        return True
    return False


def strip_markdown_backmatter(md_text: str) -> str:
    """Truncate academic Markdown before References / Acknowledgments sections."""
    match = _REF_HEADING_RE.search(md_text)
    if match and (match.group(0).lstrip().startswith("#") or match.start() > len(md_text) * 0.25):
        return md_text[: match.start()].strip()
    return md_text


# ============================================================================
# Engine 1: SourceHealthInspector & Registry Loader
# ============================================================================


@dataclass
class HealthAuditTracker:
    rejected_fragments: list[dict[str, str]] = field(default_factory=list)
    rejected_corrupt_or_empty: list[dict[str, str]] = field(default_factory=list)
    rejected_scan_no_text: list[dict[str, str]] = field(default_factory=list)
    isolated_duplicates: list[dict[str, str]] = field(default_factory=list)
    skipped_blank_forms: list[dict[str, str]] = field(default_factory=list)
    blacklisted_sources: list[dict[str, str]] = field(default_factory=list)
    accepted_files: list[dict[str, Any]] = field(default_factory=list)

    def to_report(self) -> dict[str, Any]:
        return {
            "generated_at": _now_iso(),
            "counts": {
                "accepted_files": len(self.accepted_files),
                "rejected_fragments": len(self.rejected_fragments),
                "rejected_corrupt_or_empty": len(self.rejected_corrupt_or_empty),
                "rejected_scan_no_text": len(self.rejected_scan_no_text),
                "isolated_duplicates": len(self.isolated_duplicates),
                "skipped_blank_forms": len(self.skipped_blank_forms),
                "blacklisted_sources": len(self.blacklisted_sources),
            },
            "rejected_fragments": self.rejected_fragments,
            "rejected_corrupt_or_empty": self.rejected_corrupt_or_empty,
            "rejected_scan_no_text": self.rejected_scan_no_text,
            "isolated_duplicates": self.isolated_duplicates,
            "skipped_blank_forms": self.skipped_blank_forms,
            "blacklisted_sources": self.blacklisted_sources,
            "accepted_files": self.accepted_files,
        }


class SourceHealthInspector:
    """Inspects file health, enforces SHA256 + DOI + Title triple deduplication, and logs audit trail."""

    def __init__(self, audit: HealthAuditTracker):
        self.audit = audit
        self._seen_sha256: dict[str, str] = {}
        self._seen_doi: dict[str, str] = {}
        self._seen_title: dict[str, str] = {}

    def register_known_paper(self, canonical_name: str, doi: str = "", title: str = "") -> None:
        d_key = normalize_doi_key(doi)
        if d_key and d_key not in self._seen_doi:
            self._seen_doi[d_key] = canonical_name
        t_key = normalize_title_key(title)
        if len(t_key) >= 16 and t_key not in self._seen_title:
            self._seen_title[t_key] = canonical_name

    def inspect_pdf(
        self,
        pdf_path: Path,
        *,
        known_doi: str = "",
        known_title: str = "",
    ) -> tuple[bool, dict[str, Any]]:
        name = pdf_path.name
        if any(name.lower().endswith(sfx) for sfx in FRAGMENT_SUFFIXES) or pdf_path.suffix.lower() in FRAGMENT_SUFFIXES:
            self.audit.rejected_fragments.append({"file": name, "reason": "incomplete_download_fragment"})
            return False, {}

        if _BLACKLIST_NOISE_RE.search(name):
            self.audit.blacklisted_sources.append({"file": name, "reason": "out_of_scope_blacklisted_pdf"})
            return False, {}

        if not pdf_path.is_file() or pdf_path.stat().st_size < 200:
            self.audit.rejected_corrupt_or_empty.append({"file": name, "reason": "missing_or_tiny_file"})
            return False, {}

        raw_bytes = pdf_path.read_bytes()
        if not raw_bytes.startswith(b"%PDF-"):
            self.audit.rejected_corrupt_or_empty.append({"file": name, "reason": "invalid_pdf_magic"})
            return False, {}

        sha = hashlib.sha256(raw_bytes).hexdigest()
        if sha in self._seen_sha256:
            self.audit.isolated_duplicates.append({
                "file": name,
                "duplicate_of": self._seen_sha256[sha],
                "match_type": "sha256",
            })
            return False, {}

        try:
            with fitz.open(stream=raw_bytes, filetype="pdf") as doc:
                page_count = len(doc)
                if page_count == 0:
                    self.audit.rejected_corrupt_or_empty.append({"file": name, "reason": "zero_page_corrupt_pdf"})
                    return False, {}
                total_chars = 0
                head_text_parts: list[str] = []
                inferred_pdf_title = str(doc.metadata.get("title") or "").strip()
                for p_i, pg in enumerate(doc):
                    ptxt = pg.get_text("text").strip()
                    total_chars += len(ptxt)
                    if p_i < 2:
                        head_text_parts.append(ptxt)
                avg_chars = total_chars / max(1, page_count)
                if avg_chars < 80.0:
                    self.audit.rejected_scan_no_text.append({
                        "file": name,
                        "pages": str(page_count),
                        "avg_chars_per_page": f"{avg_chars:.1f}",
                        "reason": "scan_pdf_without_text_layer",
                    })
                    return False, {}
        except Exception as exc:
            self.audit.rejected_corrupt_or_empty.append({"file": name, "reason": f"mupdf_open_error: {exc}"})
            return False, {}

        head_joined = "\n".join(head_text_parts)
        doi_key = normalize_doi_key(known_doi) or normalize_doi_key(head_joined)
        if doi_key and doi_key in self._seen_doi and self._seen_doi[doi_key] != name:
            self.audit.isolated_duplicates.append({
                "file": name,
                "duplicate_of": self._seen_doi[doi_key],
                "match_type": f"doi:{doi_key}",
            })
            return False, {}

        # Extract candidate title for title-level dedup
        cand_title = known_title.strip()
        if not cand_title:
            if inferred_pdf_title and len(inferred_pdf_title) >= 15 and "untitled" not in inferred_pdf_title.lower():
                cand_title = inferred_pdf_title
            else:
                # Heuristic from page 1 lines
                for ln in head_joined.splitlines()[:12]:
                    s_ln = ln.strip()
                    if 18 <= len(s_ln) <= 160 and not re.search(r"(?:journal|issn|volume|http|©|copyright|doi)", s_ln, re.I):
                        cand_title = s_ln
                        break
        title_key = normalize_title_key(cand_title)
        if len(title_key) >= 18 and title_key in self._seen_title and self._seen_title[title_key] != name:
            self.audit.isolated_duplicates.append({
                "file": name,
                "duplicate_of": self._seen_title[title_key],
                "match_type": f"title:{cand_title[:50]}",
            })
            return False, {}

        self._seen_sha256[sha] = name
        if doi_key:
            self._seen_doi[doi_key] = name
        if len(title_key) >= 18:
            self._seen_title[title_key] = name

        meta = {
            "file": name,
            "sha256": sha[:16],
            "pages": page_count,
            "avg_chars_per_page": round(avg_chars, 1),
            "doi": doi_key,
            "title": cand_title,
        }
        self.audit.accepted_files.append(meta)
        return True, meta


def load_expansion_registry(project_root: Path) -> dict[str, Any]:
    reg_path = project_root / "data" / "curated" / "expansion_registry.json"
    if not reg_path.is_file():
        return {"exact_files": {}, "prefix_rules": [], "gb_catalog_fixes": {}}
    data = json.loads(reg_path.read_text(encoding="utf-8"))
    # Build normalized whitespace-insensitive lookup for exact_files
    exact_raw = data.get("exact_files", {})
    norm_exact: dict[str, Any] = {}
    if isinstance(exact_raw, dict):
        for fname, info in exact_raw.items():
            norm_exact[fname] = info
            norm_exact[re.sub(r"\s+", " ", fname).strip()] = info
    data["_norm_exact"] = norm_exact
    return data


def lookup_registry_file(registry: dict[str, Any], filename: str) -> dict[str, Any] | None:
    norm_map = registry.get("_norm_exact", {})
    if filename in norm_map:
        return dict(norm_map[filename])
    collapsed = re.sub(r"\s+", " ", filename).strip()
    if collapsed in norm_map:
        return dict(norm_map[collapsed])
    return None


def match_registry_prefix_rule(registry: dict[str, Any], filename: str) -> dict[str, Any] | None:
    rules = registry.get("prefix_rules", [])
    if not isinstance(rules, list):
        return None
    for rule in rules:
        if not isinstance(rule, dict):
            continue
        pat = rule.get("regex")
        if pat and re.search(str(pat), filename, re.I):
            return dict(rule)
    return None


# ============================================================================
# PDF, DOCX, and HTML Structured Extractors
# ============================================================================


def extract_pdf_pages_markdown(pdf_path: Path, *, extract_tables: bool = True) -> list[tuple[int, str]]:
    """Fast PyMuPDF coordinate-sorted block + find_tables() Markdown extractor with real 1-based page numbers."""
    pages_out: list[tuple[int, str]] = []
    with fitz.open(pdf_path) as doc:
        for page_idx, page in enumerate(doc, 1):
            rect = page.rect
            header_y = rect.height * 0.05
            footer_y = rect.height * 0.95

            table_rects: list[fitz.Rect] = []
            md_items: list[tuple[float, str]] = []
            raw_page_txt = page.get_text("text")
            if (
                "AAC-267" in raw_page_txt or "颁发专用条件/批准豁免反馈意见表" in raw_page_txt
            ) and len(raw_page_txt.strip()) < 450:
                continue
            toc_dot_lines = len(
                re.findall(r"(?:\.{3,}|…{2,}|·{3,}|\t)\s*(?:[ivxlcdmIVXLCDM]+|\d{1,3})\s*$", raw_page_txt, re.M)
            )
            toc_num_lines = sum(
                1
                for ln in raw_page_txt.splitlines()
                if re.search(r"\s+\d{1,3}\s*$", ln.strip())
                and re.match(r"^(?:\d+(?:\.\d+)*|[A-Z]\.\d+|附录)", ln.strip())
            )
            is_toc_page = page_idx <= 6 and (
                bool(re.search(r"^(?:目\s*[次录]|contents)\b", raw_page_txt, re.M | re.I))
                or toc_dot_lines >= 2
                or toc_num_lines >= 3
            )
            n_draw = len(page.get_drawings()) if extract_tables else 0
            has_table_hint = bool(re.search(r"(?:表\s*\d|table\s*[0-9ivx]|符合性方法|项目\s+要求)", raw_page_txt, re.I))
            if extract_tables and 4 <= n_draw <= 220 and (n_draw <= 90 or has_table_hint):
                try:
                    tabs = page.find_tables()
                    for tab in tabs.tables:
                        t_rect = fitz.Rect(tab.bbox)
                        md_tab = clean_text(_CAAC_PAGE_HEADER_RE.sub("", tab.to_markdown()), preserve_tables=True)
                        if md_tab and md_tab.count("|") >= 6 and not re.search(r"\.{5,}", md_tab):
                            table_rects.append(t_rect)
                            md_items.append((t_rect.y0, md_tab))
                except Exception:
                    pass

            for blk in page.get_text("blocks", sort=True):
                x0, y0, x1, y1, raw_txt, *_ = blk
                if y1 < header_y or y0 > footer_y:
                    continue
                b_rect = fitz.Rect(x0, y0, x1, y1)
                if any(b_rect.intersects(tr) for tr in table_rects):
                    continue
                kept_blk_lines: list[str] = []
                for raw_bln in str(raw_txt).splitlines():
                    s_bln = _CAAC_PAGE_HEADER_RE.sub("", raw_bln).strip()
                    if not s_bln or _TOC_NOISE_LINE_RE.search(s_bln) or _CAAC_PAGE_HEADER_LINE_RE.match(s_bln):
                        continue
                    if re.search(r"(?:\.{4,}|…{2,}|·{4,})\s*(?:[ivxlcdmIVXLCDM]+|\d{1,3})\s*$", s_bln):
                        continue
                    kept_blk_lines.append(s_bln)
                if not kept_blk_lines:
                    continue
                repaired = re.sub(r"([a-zA-Z])-\n([a-zA-Z])", r"\1\2", "\n".join(kept_blk_lines))
                repaired = re.sub(r"\s*\n\s*", " ", repaired).strip()
                repaired = clean_text(repaired, preserve_tables=False)
                if not repaired or re.fullmatch(r"[-—–\s]*\d+[-—–\s]*", repaired):
                    continue
                if _is_valid_sec_heading(repaired, is_toc_page=is_toc_page):
                    md_items.append((y0, f"## {repaired}"))
                elif _REF_HEADING_RE.match(repaired):
                    md_items.append((y0, f"## {repaired}"))
                else:
                    md_items.append((y0, repaired))

            md_items.sort(key=lambda item: item[0])
            page_md = "\n\n".join(txt for _, txt in md_items).strip()
            if page_md:
                pages_out.append((page_idx, page_md))
    return pages_out


def chunk_paged_markdown(
    pages: list[tuple[int, str]],
    *,
    default_section: str = "正文",
    target_chars: int = 980,
    max_chars: int = 1480,
    min_chars: int = 120,
    strip_references: bool = True,
) -> list[tuple[str, str, str]]:
    """Chunk multi-page PDF Markdown while preserving exact page numbers ('5' or '5-6') and intact tables."""
    heading_stack: list[str] = []
    # Collect (section, page_no, paragraph_text)
    units: list[tuple[str, int, str]] = []
    stop_refs = False

    def cur_sec() -> str:
        return " > ".join(heading_stack[-2:]) if heading_stack else default_section

    for page_no, raw_md in pages:
        if stop_refs:
            break
        cleaned = clean_text(raw_md, preserve_tables=True)
        if not cleaned:
            continue
        cur_lines: list[str] = []

        def flush_lines(pno: int) -> None:
            nonlocal cur_lines
            if not cur_lines:
                return
            body = "\n".join(cur_lines).strip()
            cur_lines = []
            if body:
                for para in re.split(r"\n{2,}", body):
                    p = para.strip()
                    if p:
                        units.append((cur_sec(), pno, p))

        for line in cleaned.split("\n"):
            s_ln = line.strip()
            if strip_references and _REF_HEADING_RE.match(s_ln) and page_no >= max(2, int(len(pages) * 0.4)):
                flush_lines(page_no)
                stop_refs = True
                break
            h_m = re.match(r"^(#{1,4})\s+(.+)$", s_ln)
            if h_m:
                flush_lines(page_no)
                lvl = len(h_m.group(1))
                h_title = clean_section_title(re.sub(r"[*_`#]+", "", h_m.group(2)).strip(), fallback="")
                if strip_references and _REF_HEADING_RE.match(h_title) and page_no >= max(2, int(len(pages) * 0.4)):
                    stop_refs = True
                    break
                if h_title and not _SECTION_NUM_CIT_RE.search(h_title):
                    heading_stack = heading_stack[: lvl - 1]
                    heading_stack.append(h_title[:65])
            else:
                cur_lines.append(line)
        flush_lines(page_no)

    chunks: list[tuple[str, str, str]] = []
    buf_sec = ""
    buf_pages: list[int] = []
    buf_parts: list[str] = []
    buf_len = 0

    def flush_chunk() -> None:
        nonlocal buf_sec, buf_pages, buf_parts, buf_len
        text = "\n\n".join(p for p in buf_parts if p.strip()).strip()
        pages_snap = sorted(set(buf_pages))
        sec_snap = clean_section_title(buf_sec or default_section, fallback=default_section)
        buf_parts = []
        buf_pages = []
        buf_len = 0
        if len(text) >= min_chars and not is_bibliography_garbage(text):
            page_label = (
                f"{pages_snap[0]}"
                if len(pages_snap) == 1
                else (f"{pages_snap[0]}-{pages_snap[-1]}" if pages_snap else "1")
            )
            chunks.append((sec_snap, page_label, text))

    for sec, pno, para in units:
        is_table = para.startswith("|") and "\n|" in para
        if is_table and len(para) <= int(max_chars * 1.6):
            if buf_parts and (buf_len + len(para) > max_chars):
                flush_chunk()
            if not buf_parts:
                buf_sec = sec
            buf_parts.append(para)
            buf_pages.append(pno)
            buf_len += len(para)
            continue

        sents = re.split(r"(?<=[。！？.!?；;])\s*", para) if len(para) > max_chars else [para]
        for sent in sents:
            sent = sent.strip()
            if not sent:
                continue
            while len(sent) > max_chars:
                if buf_parts:
                    flush_chunk()
                buf_sec = sec
                buf_pages = [pno]
                buf_parts = [sent[:target_chars]]
                flush_chunk()
                sent = sent[target_chars:].strip()
            if buf_parts and (sec != buf_sec or buf_len + len(sent) > target_chars):
                flush_chunk()
            if not buf_parts:
                buf_sec = sec
            buf_parts.append(sent)
            buf_pages.append(pno)
            buf_len += len(sent)

    if buf_parts:
        flush_chunk()
    return chunks


def chunk_markdown_sections(
    md_text: str,
    *,
    default_section: str = "正文",
    target_chars: int = 850,
    max_chars: int = 1350,
    min_chars: int = 105,
) -> list[tuple[str, str]]:
    paged = chunk_paged_markdown(
        [(1, md_text)],
        default_section=default_section,
        target_chars=target_chars,
        max_chars=max_chars,
        min_chars=min_chars,
        strip_references=False,
    )
    return [(sec, txt) for sec, _, txt in paged]


def extract_docx_ordered_elements(docx_path: Path) -> tuple[list[str], bool]:
    """Zero-dependency stdlib zipfile+XML DOCX paragraph & Markdown table extractor (with AAC-267 blank form detection)."""
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    w_val_key = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}val"

    with zipfile.ZipFile(docx_path) as zf:
        xml_bytes = zf.read("word/document.xml")
    root = ET.fromstring(xml_bytes)
    body = root.find("w:body", ns)
    if body is None:
        return [], False

    out_lines: list[str] = []
    non_table_paragraphs: list[str] = []

    for child in body:
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            p_style = child.find("./w:pPr/w:pStyle", ns)
            style_val = p_style.attrib.get(w_val_key, "") if p_style is not None else ""
            if style_val.lower().startswith("toc"):
                continue
            parts: list[str] = []
            for elem in child.iter():
                etag = elem.tag.rsplit("}", 1)[-1]
                if etag == "t" and elem.text:
                    parts.append(elem.text)
                elif etag == "tab":
                    parts.append("\t")
                elif etag in {"br", "cr"}:
                    parts.append("\n")
            raw_p = "".join(parts).lstrip("\u3000").strip()
            if not raw_p or _TOC_NOISE_LINE_RE.search(raw_p):
                continue
            cleaned_p = clean_text(raw_p, preserve_tables=False)
            if cleaned_p:
                out_lines.append(cleaned_p)
                non_table_paragraphs.append(cleaned_p)
        elif tag == "tbl":
            rows_md: list[str] = []
            for tr in child.findall(".//w:tr", ns):
                cells: list[str] = []
                for tc in tr.findall("./w:tc", ns):
                    c_txt = "".join(
                        e.text for e in tc.iter() if e.tag.rsplit("}", 1)[-1] == "t" and e.text
                    )
                    cells.append(clean_text(c_txt, preserve_tables=False).replace("|", "/"))
                if any(cells):
                    rows_md.append("| " + " | ".join(cells) + " |")
            if len(rows_md) >= 2:
                col_cnt = max(1, rows_md[0].count("|") - 1)
                sep = "| " + " | ".join(["---"] * col_cnt) + " |"
                out_lines.append("\n".join([rows_md[0], sep] + rows_md[1:]))

    # RT-R3-P2-02: Detect CAAC Form AAC-267 blank feedback table attachment
    joined_head = " ".join(non_table_paragraphs[:6])
    is_blank_feedback_form = (
        ("AAC-267" in joined_head or "反馈意见表" in joined_head)
        and len(non_table_paragraphs) <= 6
    )
    return out_lines, is_blank_feedback_form


# ============================================================================
# Engine 3: Lossless LegalClauseASTParser (Decree 761 + CCAR-92 + 4 CAAC SCs)
# ============================================================================


@dataclass
class LegalArticleNode:
    chapter: str
    section: str
    article_no: str
    lines: list[str]
    page: str = ""


class LegalClauseASTParser:
    """Lossless state-machine parser for Chinese aviation laws, CCAR regulations, and CAAC Special Conditions."""

    @staticmethod
    def extract_html_lines(html: str) -> tuple[str, list[str]]:
        # RT-R3-P2-01: MUST strictly use "html.parser" (NEVER "lxml"!) to preserve Decree 761 body!
        soup = BeautifulSoup(html, "html.parser")
        title = ""
        h1 = soup.find("h1")
        if h1 and h1.get_text(" ", strip=True):
            title = clean_text(h1.get_text(" ", strip=True))
        elif soup.title:
            title = clean_text(soup.title.get_text(" ", strip=True))

        for tag in soup.select("script, style, noscript, nav, footer, header, aside, form, .sidebar"):
            tag.decompose()

        selectors = ("#UCAP-CONTENT", ".TRS_Editor", ".pages_content", "article", "main", ".content")
        candidates = [soup.select_one(sel) for sel in selectors if soup.select_one(sel) is not None]
        container = max(candidates or [soup.body or soup], key=lambda n: len(n.get_text(" ", strip=True)))

        lines: list[str] = []
        for raw_ln in container.get_text("\n").splitlines():
            # RT-R3-P2-01: lstrip fullwidth space \u3000 and truncate at HTML tail links/interpretations
            ln = raw_ln.lstrip("\u3000").strip()
            if not ln:
                continue
            if _HTML_TAIL_STOP_RE.match(ln):
                break
            norm_ln = clean_text(ln, preserve_tables=False)
            if norm_ln and not _TOC_NOISE_LINE_RE.search(norm_ln):
                lines.append(norm_ln)
        return title, lines

    @staticmethod
    def parse_lines(
        lines: list[str],
        *,
        preserve_preamble: bool = False,
        page_by_line: list[int] | None = None,
    ) -> list[LegalArticleNode]:
        chapter = ""
        section = ""
        preamble_lines: list[str] = []
        preamble_pages: list[int] = []
        nodes: list[LegalArticleNode] = []
        cur_node: LegalArticleNode | None = None
        cur_pages: list[int] = []
        seen_first_structure = False

        def flush_cur() -> None:
            nonlocal cur_node, cur_pages
            if cur_node is not None:
                if cur_pages:
                    p_sorted = sorted(set(cur_pages))
                    cur_node.page = str(p_sorted[0]) if len(p_sorted) == 1 else f"{p_sorted[0]}-{p_sorted[-1]}"
                nodes.append(cur_node)
                cur_node = None
                cur_pages = []

        def flush_preamble() -> None:
            nonlocal preamble_lines, preamble_pages
            if preserve_preamble and preamble_lines:
                body_joined = "\n".join(preamble_lines).strip()
                if len(body_joined) >= 25:
                    p_str = ""
                    if preamble_pages:
                        ps = sorted(set(preamble_pages))
                        p_str = str(ps[0]) if len(ps) == 1 else f"{ps[0]}-{ps[-1]}"
                    nodes.append(
                        LegalArticleNode(
                            chapter="编制背景与型号特征",
                            section="",
                            article_no="总述",
                            lines=list(preamble_lines),
                            page=p_str,
                        )
                    )
            preamble_lines = []
            preamble_pages = []

        for idx, raw_ln in enumerate(lines):
            ln = raw_ln.lstrip("\u3000").strip()
            if not ln or _TOC_NOISE_LINE_RE.search(ln):
                continue
            p_no = page_by_line[idx] if (page_by_line and idx < len(page_by_line)) else 0

            chap_m = _LEGAL_CHAPTER_RE.match(ln)
            if chap_m and len(ln) <= 65:
                if not seen_first_structure:
                    flush_preamble()
                    seen_first_structure = True
                flush_cur()
                chapter = re.sub(r"\s+", " ", ln).strip()
                section = ""
                continue

            sec_m = _LEGAL_SECTION_RE.match(ln)
            if sec_m and len(ln) <= 65:
                if not seen_first_structure:
                    flush_preamble()
                    seen_first_structure = True
                flush_cur()
                section = re.sub(r"\s+", " ", ln).strip()
                continue

            art_m = _LEGAL_ARTICLE_RE.match(ln)
            if art_m:
                if not seen_first_structure:
                    flush_preamble()
                    seen_first_structure = True
                flush_cur()
                art_no = re.sub(r"\s+", "", art_m.group("art_no"))
                cur_node = LegalArticleNode(
                    chapter=chapter,
                    section=section,
                    article_no=art_no,
                    lines=[ln],
                )
                if p_no > 0:
                    cur_pages.append(p_no)
                continue

            if cur_node is not None:
                cur_node.lines.append(ln)
                if p_no > 0:
                    cur_pages.append(p_no)
            elif not seen_first_structure:
                preamble_lines.append(ln)
                if p_no > 0:
                    preamble_pages.append(p_no)

        if not seen_first_structure:
            flush_preamble()
        flush_cur()
        return nodes

    @staticmethod
    def nodes_to_chunks(nodes: list[LegalArticleNode], *, max_chars: int = 1100) -> list[tuple[str, str, str, str]]:
        """Convert AST nodes into (section_path, article_no, page, text) chunks with primary-subclause-only splitting."""
        out: list[tuple[str, str, str, str]] = []
        for node in nodes:
            # Zero double-arrow path join!
            sec_path = " > ".join(part for part in (node.chapter, node.section, node.article_no) if part.strip())
            full_text = "\n".join(node.lines).strip()
            if len(full_text) <= max_chars or len(node.lines) <= 2:
                out.append((sec_path, node.article_no, node.page, full_text))
                continue

            # Split ONLY on primary subclauses ((a) or （一）), keeping secondary (1)(2) attached to parent!
            intro_line = node.lines[0]
            blocks: list[list[str]] = []
            cur_blk: list[str] = []
            for ln in node.lines[1:]:
                if _PRIMARY_SUBCLAUSE_RE.match(ln) and cur_blk:
                    blocks.append(cur_blk)
                    cur_blk = [ln]
                else:
                    cur_blk.append(ln)
            if cur_blk:
                blocks.append(cur_blk)

            if len(blocks) <= 1:
                out.append((sec_path, node.article_no, node.page, full_text))
                continue

            part_idx = 0
            acc_lines: list[str] = []
            for blk in blocks:
                blk_txt = "\n".join(blk)
                cur_txt = "\n".join(acc_lines)
                if acc_lines and (len(intro_line) + len(cur_txt) + len(blk_txt) > max_chars):
                    part_idx += 1
                    header = intro_line if part_idx == 1 else f"{intro_line}（续{part_idx - 1}）"
                    sub_sec = sec_path if part_idx == 1 else f"{sec_path}（续{part_idx - 1}）"
                    out.append((sub_sec, node.article_no, node.page, f"{header}\n{cur_txt}".strip()))
                    acc_lines = list(blk)
                else:
                    acc_lines.extend(blk)
            if acc_lines:
                part_idx += 1
                header = intro_line if part_idx == 1 else f"{intro_line}（续{part_idx - 1}）"
                sub_sec = sec_path if part_idx == 1 else f"{sec_path}（续{part_idx - 1}）"
                out.append((sub_sec, node.article_no, node.page, f"{header}\n" + "\n".join(acc_lines).strip()))
        return out


# ============================================================================
# Domain Discipline Classifier (6 Orthogonal Disciplines)
# ============================================================================


def classify_six_discipline(
    title: str,
    section: str,
    text: str,
    default: DisciplineType = "overall_design",
) -> DisciplineType:
    header = f"{title} {section}".lower()
    body = text[:600].lower()

    terms_map: dict[DisciplineType, tuple[str, ...]] = {
        "overall_design": (
            "总体设计", "概念设计", "构型权衡", "起飞总重", "质量分解", "空机重量分数", "任务剖面", "航程", "翼载荷",
            "尾容量", "复合翼", "uam", "concept vehicle", "sizing", "multidisciplinary design", "mdo", "air taxi",
        ),
        "aerodynamics": (
            "空气动力", "气动", "翼型", "雷诺数", "升阻比", "升力", "阻力", "滑流", "旋翼耦合", "气动噪声", "声学",
            "叶尖马赫", "分离泡", "风洞", "扑翼", "aerodynamic", "airfoil", "reynolds", "lift", "drag",
            "aeroacoustic", "noise", "propeller optimization", "vortex", "wind tunnel",
        ),
        "structure_materials": (
            "复合材料", "碳纤维", "玻璃纤维", "层合板", "机体结构", "多墙式机翼", "翼梁", "盒梁", "机臂", "疲劳",
            "静强度", "屈曲", "突风响应", "结构健康监测", "损伤容限", "粘接", "共固化",
            "composite", "laminated", "structural health monitoring", "shm", "fibre optic", "gust response", "fatigue", "damage",
        ),
        "propulsion_energy": (
            "电推进", "分布式电推进", "电池", "锂离子", "热管理", "热失控", "相变", "散热", "电机", "电调",
            "配桨", "电源模块", "放电倍率", "比能量", "退化", "内阻",
            "battery", "thermal", "propulsion", "powertrain", "electric power", "degradation", "motor", "esc", "dronecan",
        ),
        "flight_control_nav": (
            "飞行控制", "飞控", "控制分配", "容错控制", "故障诊断", "倾转走廊", "过渡段", "组合导航", "视觉惯性",
            "拒止", "着陆探测", "空速传感器", "罗盘", "振动隔离", "减振", "地理围栏", "飞行终止",
            "fault-tolerant", "fault diagnosis", "indi", "navigation", "gnss-denied", "gps-denied", "slam", "ekf", "px4", "vtol",
        ),
        "airworthiness_compliance": (
            "适航", "专用条件", "型号合格证", "生产许可证", "运营合格证", "安全评估", "实名登记", "识别码",
            "暂行条例", "ccar", "sc-21", "gb 42590", "airworthiness", "certification", "sora",
        ),
    }

    scores: dict[DisciplineType, int] = {
        disc: sum(3 for k in kws if k in header) + sum(1 for k in kws if k in body)
        for disc, kws in terms_map.items()
    }
    best_disc, best_score = max(scores.items(), key=lambda item: item[1])
    return best_disc if best_score >= 2 else default


# ============================================================================
# 11-Directory Corpus Ingestion Functions
# ============================================================================


def _fetch_gov_html_direct(url: str, cache_path: Path) -> str:
    if cache_path.is_file() and cache_path.stat().st_size > 1500:
        return cache_path.read_text(encoding="utf-8", errors="replace")
    for use_proxy in (False, True):
        try:
            with httpx.Client(trust_env=use_proxy, follow_redirects=True, timeout=30.0, headers=HEADERS) as client:
                resp = client.get(url)
                resp.raise_for_status()
                enc = resp.encoding
                if not enc or enc.lower() in {"iso-8859-1", "latin-1"}:
                    enc = "utf-8"
                html = resp.content.decode(enc, errors="replace")
                if len(html) >= 1500:
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    cache_path.write_text(html, encoding="utf-8")
                    return html
        except Exception:
            continue
    raise RuntimeError(f"Failed to fetch HTML from {url}")


def ingest_lossless_regulations(raw_root: Path) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Dir 1: Lossless Decree 761 (all 63 articles from reg_761.html) & CCAR-92 (all 189 articles)."""
    records: list[dict[str, Any]] = []
    manifests: list[dict[str, str]] = []

    # 1. State Council Decree 761 (strictly from reg_761.html, abandoning truncated SRC00419.txt!)
    url_761 = "https://www.gov.cn/zhengce/content/202306/content_6888799.htm"
    html_761 = _fetch_gov_html_direct(url_761, raw_root / "gov" / "reg_761.html")
    _, lines_761 = LegalClauseASTParser.extract_html_lines(html_761)
    nodes_761 = LegalClauseASTParser.parse_lines(lines_761, preserve_preamble=False)
    chunks_761 = LegalClauseASTParser.nodes_to_chunks(nodes_761, max_chars=1100)

    for idx, (sec_path, art_no, _, txt) in enumerate(chunks_761, 1):
        records.append({
            "id": f"REG-761-C{idx:04d}",
            "source_id": "REG-SC-761",
            "external_id": "国务院令第761号",
            "title": "无人驾驶航空器飞行管理暂行条例",
            "discipline": "airworthiness_compliance",
            "doc_type": "law_regulation",
            "authority_tier": "T1_mandatory_law_reg",
            "legal_status": "not_applicable",
            "category": "policy_regulation",
            "topic": "design_regulation",
            "publisher": "中华人民共和国国务院、中央军事委员会",
            "published_at": "2023-05-31",
            "implemented_at": "2024-01-01",
            "version": "国务院、中央军委令第761号（全63条）",
            "section": sec_path,
            "page": "",
            "source_url": url_761,
            "retrieved_at": _now_iso(),
            "license_note": "中国政府网公开发布行政法规全文（100%无损条款树）",
            "record_kind": "regulation_fulltext",
            "language": "zh",
            "text": txt,
        })

    manifests.append({
        "source_id": "REG-SC-761",
        "discipline": "airworthiness_compliance",
        "doc_type": "law_regulation",
        "authority_tier": "T1_mandatory_law_reg",
        "category": "policy_regulation",
        "title": "无人驾驶航空器飞行管理暂行条例（国务院令第761号）",
        "source_url": url_761,
        "access_type": "official_fulltext_html",
        "record_count": str(len(chunks_761)),
        "language": "zh",
        "external_id": "国务院令第761号",
        "status": "collected",
        "notes": f"无损解析全6章共 {len(nodes_761)} 条正文（生成 {len(chunks_761)} 条自包含切片，含第10条与第62条全15项定义）",
    })

    # 2. CCAR-92 (all 189 articles including 92.301(b) and tail-cleaned 92.1103)
    url_ccar = "https://xxgk.mot.gov.cn/2020/jigou/fgs/202401/t20240103_3980642.html"
    html_ccar = _fetch_gov_html_direct(url_ccar, raw_root / "gov" / "CCAR_92_2024.html")
    _, lines_ccar = LegalClauseASTParser.extract_html_lines(html_ccar)
    nodes_ccar = LegalClauseASTParser.parse_lines(lines_ccar, preserve_preamble=False)
    chunks_ccar = LegalClauseASTParser.nodes_to_chunks(nodes_ccar, max_chars=1100)

    for idx, (sec_path, art_no, _, txt) in enumerate(chunks_ccar, 1):
        records.append({
            "id": f"STD-CCAR92-C{idx:04d}",
            "source_id": "STD-CCAR-92",
            "external_id": "CCAR-92",
            "title": "民用无人驾驶航空器运行安全管理规则（CCAR-92部）",
            "discipline": "airworthiness_compliance",
            "doc_type": "law_regulation",
            "authority_tier": "T1_mandatory_law_reg",
            "legal_status": "not_applicable",
            "category": "standard",
            "topic": "airworthiness_standard",
            "publisher": "中华人民共和国交通运输部 / 中国民用航空局",
            "published_at": "2024-01-01",
            "implemented_at": "2024-01-01",
            "version": "交通运输部令2024年第1号（全189条）",
            "section": sec_path,
            "page": "",
            "source_url": url_ccar,
            "retrieved_at": _now_iso(),
            "license_note": "交通运输部公开发布部门规章全文（100%无损条款树）",
            "record_kind": "regulation_fulltext",
            "language": "zh",
            "text": txt,
        })

    manifests.append({
        "source_id": "STD-CCAR-92",
        "discipline": "airworthiness_compliance",
        "doc_type": "law_regulation",
        "authority_tier": "T1_mandatory_law_reg",
        "category": "standard",
        "title": "民用无人驾驶航空器运行安全管理规则（CCAR-92部）",
        "source_url": url_ccar,
        "access_type": "official_fulltext_html",
        "record_count": str(len(chunks_ccar)),
        "language": "zh",
        "external_id": "CCAR-92",
        "status": "collected",
        "notes": f"无损解析A~K章共 {len(nodes_ccar)} 条正文（含第92.301(b)生产许可证，截断尾部相关文档噪声）",
    })
    return records, manifests


def extract_clean_html_markdown(html: str) -> tuple[str, str]:
    soup = BeautifulSoup(html, "html.parser")
    title = ""
    h1 = soup.find("h1")
    if h1 and h1.get_text(" ", strip=True):
        title = h1.get_text(" ", strip=True)
    elif soup.title:
        title = soup.title.get_text(" ", strip=True)

    for tag in soup.select("script, style, noscript, nav, footer, header, aside, form, .sidebar, .md-nav, .toc"):
        tag.decompose()

    selectors = ("#UCAP-CONTENT", ".TRS_Editor", ".pages_content", ".vp-doc", "article", "main", ".md-content__inner", ".content")
    candidates = [soup.select_one(sel) for sel in selectors if soup.select_one(sel) is not None]
    container = max(candidates or [soup.body or soup], key=lambda n: len(n.get_text(" ", strip=True)))

    md_lines: list[str] = []
    for node in container.find_all(["h1", "h2", "h3", "h4", "p", "li", "table"]):
        if node.find_parent("table") and node.name != "table":
            continue
        if node.name in {"h1", "h2", "h3", "h4"}:
            level = int(node.name[1])
            heading = clean_text(node.get_text(" ", strip=True))
            if heading:
                if _HTML_TAIL_STOP_RE.match(heading):
                    break
                md_lines.append(f"{'#' * level} {heading}")
        elif node.name == "table":
            rows = []
            for tr in node.find_all("tr"):
                cells = [clean_text(td.get_text(" ", strip=True)).replace("|", "/") for td in tr.find_all(["th", "td"])]
                if any(cells):
                    rows.append("| " + " | ".join(cells) + " |")
            if len(rows) >= 2:
                header_cols = max(1, rows[0].count("|") - 1)
                sep = "| " + " | ".join(["---"] * header_cols) + " |"
                md_lines.append("\n".join([rows[0], sep] + rows[1:]))
        else:
            if node.name == "li" and node.find("li"):
                continue
            txt = clean_text(node.get_text(" ", strip=True))
            if _HTML_TAIL_STOP_RE.match(txt):
                break
            if len(txt) >= 12:
                md_lines.append(txt)
    return clean_text(title), "\n\n".join(md_lines)


def ingest_ndrc_and_gov_policies_cases(raw_root: Path) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Dir 2: Official ministry policies & industry cases (T3)."""
    targets = [
        (
            "POL-NDRC-2026",
            "airworthiness_compliance",
            "policy_regulation",
            "low_altitude_policy",
            "国家发展改革委低空经济发展司2026年研究课题征集公告",
            "国家发展和改革委员会低空经济发展司",
            "2026-05-09",
            "https://www.ndrc.gov.cn/fzggw/jgsj/dks/zygz/202605/t20260509_1405133.html",
            "policy_fulltext",
        ),
        (
            "POL-NDRC-2025A",
            "airworthiness_compliance",
            "policy_regulation",
            "flight_safety",
            "国家发展改革委推动低空经济安全健康发展专题部署",
            "国家发展和改革委员会低空经济发展司",
            "2025-07-18",
            "https://www.ndrc.gov.cn/fzggw/jgsj/dks/zygz/202507/t20250718_1399292.html",
            "policy_fulltext",
        ),
        (
            "POL-GOV-2024",
            "overall_design",
            "policy_regulation",
            "low_altitude_policy",
            "2024年国务院政府工作报告（低空经济与新兴产业部署）",
            "中国政府网",
            "2024-03-12",
            "https://www.gov.cn/yaowen/liebiao/202403/content_6939153.htm",
            "policy_fulltext",
        ),
        (
            "CASE-GOV-2024",
            "overall_design",
            "industry_case",
            "industry_application",
            "中国政府网：低空经济典型行业应用场景与装备实践综述",
            "中国政府网 / 新华社",
            "2024-04-03",
            "https://www.gov.cn/yaowen/liebiao/202404/content_6943071.htm",
            "industry_case_report",
        ),
        (
            "CASE-NDRC-2025B",
            "overall_design",
            "industry_case",
            "industry_application",
            "国家发展改革委低空司推进低空经济典型场景高质量发展部署",
            "国家发展和改革委员会低空经济发展司",
            "2025-08-12",
            "https://www.ndrc.gov.cn/fzggw/jgsj/dks/zygz/202508/t20250812_1399767.html",
            "industry_case_report",
        ),
        (
            "CASE-NDRC-2025C",
            "overall_design",
            "industry_case",
            "industry_application",
            "国家发展改革委推动低空经济重点场景商业化与基础设施建设部署",
            "国家发展和改革委员会低空经济发展司",
            "2025-04-17",
            "https://www.ndrc.gov.cn/fzggw/jgsj/dks/zygz/202504/t20250417_1397239.html",
            "industry_case_report",
        ),
    ]

    records: list[dict[str, Any]] = []
    manifests: list[dict[str, str]] = []
    for src_id, disc, cat, topic, fallback_title, pub, pub_date, url, kind in targets:
        cnt = 0
        status = "failed"
        note = ""
        cache_path = raw_root / "gov" / f"{src_id}.html"
        if cache_path.is_file():
            html = cache_path.read_text(encoding="utf-8", errors="replace")
            title, md = extract_clean_html_markdown(html)
            if src_id == "POL-GOV-2024":
                paras = [p for p in md.split("\n\n") if any(k in p for k in ("低空经济", "商业航天", "通用航空", "战略性新兴产业"))]
                md = "\n\n".join(paras)
            chunks = chunk_markdown_sections(md, default_section=fallback_title, target_chars=520, min_chars=90)
            for idx, (sec, body) in enumerate(chunks, 1):
                cnt += 1
                records.append({
                    "id": f"{src_id}-C{idx:04d}",
                    "source_id": src_id,
                    "external_id": src_id,
                    "title": title or fallback_title,
                    "discipline": disc,
                    "doc_type": "policy_industry_case",
                    "authority_tier": "T3_recommended_std_handbook",
                    "legal_status": "not_applicable",
                    "category": cat,
                    "topic": topic,
                    "publisher": pub,
                    "published_at": pub_date,
                    "implemented_at": "",
                    "version": "",
                    "section": sec,
                    "page": "",
                    "source_url": url,
                    "retrieved_at": _now_iso(),
                    "license_note": "政府官网公开文件与典型应用报道",
                    "record_kind": kind,
                    "language": "zh",
                    "text": body,
                })
            status = "collected" if cnt else "empty"
        manifests.append({
            "source_id": src_id,
            "discipline": disc,
            "doc_type": "policy_industry_case",
            "authority_tier": "T3_recommended_std_handbook",
            "category": cat,
            "title": fallback_title,
            "source_url": url,
            "access_type": "official_html",
            "record_count": str(cnt),
            "language": "zh",
            "external_id": src_id,
            "status": status,
            "notes": note,
        })
    return records, manifests


_CAAC_SC_DEFAULTS: dict[str, dict[str, str]] = {
    "SC-21-002": {
        "source_id": "SC-21-002",
        "external_id": "SC-21-002",
        "title": "亿航EH216-S型无人驾驶航空器系统专用条件（SC-21-002）",
        "published_at": "2022-02-09",
        "source_url": "https://www.caac.gov.cn/PHONE/XXGK_17/XXGK/BZGF/ZYTJHHM/202202/P020220222611863596239.pdf",
        "record_kind": "special_condition_fulltext",
    },
    "SC-21-003": {
        "source_id": "SC-21-003",
        "external_id": "SC-21-003",
        "title": "TP500型无人驾驶航空器系统专用条件（SC-21-003）",
        "published_at": "2023-12-08",
        "source_url": "https://www.caac.gov.cn/PHONE/XXGK_17/XXGK/BZGF/ZYTJHHM/202312/P020231208581302428343.pdf",
        "record_kind": "special_condition_fulltext",
    },
    "SC-21-004": {
        "source_id": "SC-21-004",
        "external_id": "SC-21-004",
        "title": "V2000CG型无人驾驶航空器系统专用条件（SC-21-004）",
        "published_at": "2023-12-08",
        "source_url": "http://www.caac.gov.cn/PHONE/XXGK_17/XXGK/BZGF/ZYTJHHM/202312/P020231208580548172121.pdf",
        "record_kind": "special_condition_fulltext",
    },
    "SC-21-006": {
        "source_id": "SC-21-006",
        "external_id": "SC-21-006",
        "title": "沃飞AE200-100型电动垂直起降航空器专用条件（征求意见稿）（SC-21-006）",
        "published_at": "2023-12-01",
        "source_url": "https://www.caac.gov.cn/PHONE/HDJL/YJZJ/202312/P020231201323470753292.docx",
        "record_kind": "special_condition_fulltext",
    },
    "AP-21-AA-2022-71": {
        "source_id": "AP-21-AA-2022-71",
        "external_id": "AP-21-AA-2022-71",
        "title": "民用无人驾驶航空器系统适航审定管理程序（AP-21-AA-2022-71）",
        "published_at": "2022-12-20",
        "source_url": "http://www.caac.gov.cn/XXGK/XXGK/GFXWJ/202302/P020230213509928643135.pdf",
        "record_kind": "airworthiness_procedure_fulltext",
    },
    "AC-92-AA-2024-02": {
        "source_id": "AC-92-AA-2024-02",
        "external_id": "AC-92-AA-2024-02",
        "title": "中型民用无人驾驶航空器系统适航标准及符合性指导材料（试行）（AC-92-AA-2024-02）",
        "published_at": "2024-08-07",
        "source_url": "https://www.caac.gov.cn/XXGK/XXGK/GFXWJ/202408/P020240807518082185594.pdf",
        "record_kind": "airworthiness_standard_fulltext",
    },
}


def ingest_caac_special_conditions_and_airworthiness(
    raw_root: Path,
    inspector: SourceHealthInspector,
    registry: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Dir 3: CAAC 4 Special Conditions (LegalClauseASTParser) + AP-21 / AC-92 (paged table/section parser)."""
    sc_dir = raw_root / "caac_sc"
    if not sc_dir.is_dir():
        return [], []

    records: list[dict[str, Any]] = []
    manifests: list[dict[str, str]] = []
    per_source_seq: Counter[str] = Counter()

    for fpath in sorted(sc_dir.iterdir()):
        if not fpath.is_file() or fpath.suffix.lower() not in {".pdf", ".docx"}:
            continue
        fname = fpath.name
        reg_meta = lookup_registry_file(registry, fname) or {}
        if str(reg_meta.get("disposition", "ingest")).startswith("reject"):
            continue

        # Match prefix defaults
        prefix_key = next((k for k in _CAAC_SC_DEFAULTS if fname.upper().startswith(k)), "")
        defaults = _CAAC_SC_DEFAULTS.get(prefix_key, {})

        src_id = str(defaults.get("source_id") or reg_meta.get("source_id") or fpath.stem[:20].upper())
        ext_id = str(defaults.get("external_id") or reg_meta.get("external_id") or prefix_key or src_id)
        title = str(reg_meta.get("title") or defaults.get("title") or fpath.stem)
        pub_at = str(reg_meta.get("published_at") or defaults.get("published_at") or "2024")
        src_url = str(reg_meta.get("source_url") or defaults.get("source_url") or f"local://curated/caac_sc/{fname}")
        rec_kind = str(reg_meta.get("record_kind") or defaults.get("record_kind") or "special_condition_fulltext")

        # Route SC-21-* to LegalClauseASTParser; route AP-21-* & AC-92-* to paged table/section parser (RT-R3-P2-02!)
        is_sc_clause_doc = fname.upper().startswith("SC-21-")

        if fpath.suffix.lower() == ".docx":
            lines, is_blank_form = extract_docx_ordered_elements(fpath)
            if is_blank_form:
                inspector.audit.skipped_blank_forms.append({
                    "file": fname,
                    "reason": "CAAC Form AAC-267 blank feedback table skipped per RT-R3-P2-02",
                })
                continue
            inspector.audit.accepted_files.append({"file": fname, "kind": "docx", "lines": len(lines)})
            if is_sc_clause_doc:
                nodes = LegalClauseASTParser.parse_lines(lines, preserve_preamble=True)
                sc_chunks = LegalClauseASTParser.nodes_to_chunks(nodes, max_chars=1100)
                for sec_path, _, _, txt in sc_chunks:
                    per_source_seq[src_id] += 1
                    records.append({
                        "id": f"{src_id}-C{per_source_seq[src_id]:04d}",
                        "source_id": src_id,
                        "external_id": ext_id,
                        "title": title,
                        "discipline": "airworthiness_compliance",
                        "doc_type": "special_condition",
                        "authority_tier": "T2_airworthiness_sc_mandatory_gb",
                        "legal_status": "not_applicable",
                        "category": "standard",
                        "topic": "special_condition",
                        "publisher": "中国民用航空局航空器适航审定司",
                        "published_at": pub_at,
                        "implemented_at": pub_at,
                        "version": ext_id,
                        "section": sec_path,
                        "page": "",
                        "source_url": src_url,
                        "retrieved_at": _now_iso(),
                        "license_note": "中国民航局公开发布适航专用条件全文",
                        "record_kind": rec_kind,
                        "language": "zh",
                        "text": txt,
                    })
                manifests.append({
                    "source_id": src_id,
                    "discipline": "airworthiness_compliance",
                    "doc_type": "special_condition",
                    "authority_tier": "T2_airworthiness_sc_mandatory_gb",
                    "category": "standard",
                    "title": title,
                    "source_url": src_url,
                    "access_type": "official_docx",
                    "record_count": str(len(sc_chunks)),
                    "language": "zh",
                    "external_id": ext_id,
                    "status": "collected",
                    "notes": f"无损解析 {len(nodes)} 个条款/总述节点",
                })
            else:
                md_doc = "\n\n".join(lines)
                sec_chunks = chunk_markdown_sections(md_doc, default_section=title, target_chars=820, min_chars=80)
                for sec_path, txt in sec_chunks:
                    per_source_seq[src_id] += 1
                    records.append({
                        "id": f"{src_id}-C{per_source_seq[src_id]:04d}",
                        "source_id": src_id,
                        "external_id": ext_id,
                        "title": title,
                        "discipline": "airworthiness_compliance",
                        "doc_type": "special_condition",
                        "authority_tier": "T2_airworthiness_sc_mandatory_gb",
                        "legal_status": "not_applicable",
                        "category": "standard",
                        "topic": "airworthiness_standard",
                        "publisher": "中国民用航空局航空器适航审定司",
                        "published_at": pub_at,
                        "implemented_at": pub_at,
                        "version": ext_id,
                        "section": sec_path,
                        "page": "",
                        "source_url": src_url,
                        "retrieved_at": _now_iso(),
                        "license_note": "中国民航局适航审定规范性文件",
                        "record_kind": rec_kind,
                        "language": "zh",
                        "text": txt,
                    })
        else:
            ok, _ = inspector.inspect_pdf(fpath, known_title=title)
            if not ok:
                continue
            if is_sc_clause_doc:
                pdf_lines: list[str] = []
                line_pages: list[int] = []
                with fitz.open(fpath) as doc:
                    for p_idx, pg in enumerate(doc, 1):
                        for raw_ln in pg.get_text("text").splitlines():
                            ln = raw_ln.lstrip("\u3000").strip()
                            if (
                                not ln
                                or _TOC_NOISE_LINE_RE.search(ln)
                                or _CAAC_PAGE_HEADER_LINE_RE.match(ln)
                                or re.fullmatch(r"[-—–\s]*\d+[-—–\s]*", ln)
                            ):
                                continue
                            ln = _CAAC_PAGE_HEADER_RE.sub("", ln).strip()
                            if not ln:
                                continue
                            norm_ln = clean_text(ln, preserve_tables=False)
                            if norm_ln:
                                pdf_lines.append(norm_ln)
                                line_pages.append(p_idx)
                nodes = LegalClauseASTParser.parse_lines(pdf_lines, preserve_preamble=True, page_by_line=line_pages)
                sc_chunks = LegalClauseASTParser.nodes_to_chunks(nodes, max_chars=1100)
                for sec_path, _, pg_str, txt in sc_chunks:
                    per_source_seq[src_id] += 1
                    records.append({
                        "id": f"{src_id}-C{per_source_seq[src_id]:04d}",
                        "source_id": src_id,
                        "external_id": ext_id,
                        "title": title,
                        "discipline": "airworthiness_compliance",
                        "doc_type": "special_condition",
                        "authority_tier": "T2_airworthiness_sc_mandatory_gb",
                        "legal_status": "not_applicable",
                        "category": "standard",
                        "topic": "special_condition",
                        "publisher": "中国民用航空局航空器适航审定司",
                        "published_at": pub_at,
                        "implemented_at": pub_at,
                        "version": ext_id,
                        "section": sec_path,
                        "page": pg_str or "1",
                        "source_url": src_url,
                        "retrieved_at": _now_iso(),
                        "license_note": "中国民航局公开发布适航专用条件全文",
                        "record_kind": rec_kind,
                        "language": "zh",
                        "text": txt,
                    })
                manifests.append({
                    "source_id": src_id,
                    "discipline": "airworthiness_compliance",
                    "doc_type": "special_condition",
                    "authority_tier": "T2_airworthiness_sc_mandatory_gb",
                    "category": "standard",
                    "title": title,
                    "source_url": src_url,
                    "access_type": "official_pdf",
                    "record_count": str(len(sc_chunks)),
                    "language": "zh",
                    "external_id": ext_id,
                    "status": "collected",
                    "notes": f"无损解析 {len(nodes)} 个专用条件条款与型号总述节点",
                })
            else:
                # AP-21 / AC-92 structured chapter + Markdown table + page number parser (RT-R3-P2-02)
                pages = extract_pdf_pages_markdown(fpath, extract_tables=True)
                p_chunks = chunk_paged_markdown(
                    pages,
                    default_section=ext_id,
                    target_chars=900,
                    max_chars=1400,
                    min_chars=95,
                    strip_references=False,
                )
                for sec_path, pg_str, txt in p_chunks:
                    per_source_seq[src_id] += 1
                    records.append({
                        "id": f"{src_id}-C{per_source_seq[src_id]:04d}",
                        "source_id": src_id,
                        "external_id": ext_id,
                        "title": title,
                        "discipline": "airworthiness_compliance",
                        "doc_type": "special_condition",
                        "authority_tier": "T2_airworthiness_sc_mandatory_gb",
                        "legal_status": "not_applicable",
                        "category": "standard",
                        "topic": "airworthiness_standard",
                        "publisher": "中国民用航空局航空器适航审定司",
                        "published_at": pub_at,
                        "implemented_at": pub_at,
                        "version": ext_id,
                        "section": sec_path,
                        "page": pg_str,
                        "source_url": src_url,
                        "retrieved_at": _now_iso(),
                        "license_note": "中国民航局适航审定程序与符合性标准全文",
                        "record_kind": rec_kind,
                        "language": "zh",
                        "text": txt,
                    })
                manifests.append({
                    "source_id": src_id,
                    "discipline": "airworthiness_compliance",
                    "doc_type": "special_condition",
                    "authority_tier": "T2_airworthiness_sc_mandatory_gb",
                    "category": "standard",
                    "title": title,
                    "source_url": src_url,
                    "access_type": "official_pdf",
                    "record_count": str(len(p_chunks)),
                    "language": "zh",
                    "external_id": ext_id,
                    "status": "collected",
                    "notes": "保留页码与符合性方法矩阵表格切分入库",
                })

    return records, manifests


def ingest_nasa_technical_reports(
    raw_root: Path,
    legacy_kb_path: Path,
    inspector: SourceHealthInspector,
    registry: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Dir 4: NASA UAM Reference Concept PDFs + NASA Glenn Beginner's Guide to Aeronautics (awakening legacy + HTML)."""
    nasa_dir = raw_root / "nasa"
    records: list[dict[str, Any]] = []
    manifests: list[dict[str, str]] = []

    nasa_pdf_defaults = {
        "NASA_2018_Johnson_Silva_VTOL_Concept_Vehicles.pdf": (
            "NASA-UAM-2018",
            "NASA-ARF-2018",
            "Concept Vehicles for VTOL Air Taxi Operations (NASA Ames, Johnson & Silva, 2018)",
            "https://rotorcraft.arc.nasa.gov/Publications/files/Johnson_Silva_ARF2018.pdf",
            "2018",
        ),
        "NASA_2021_UAM_Engineering_Development_20210026170.pdf": (
            "NASA-UAM-2021",
            "NASA-20210026170",
            "NASA Concept Vehicles and the Engineering Development of Urban Air Mobility (20210026170)",
            "https://ntrs.nasa.gov/api/citations/20210026170/downloads/1521_Johnson%20%26%20Silva_122721%20.pdf",
            "2021",
        ),
    }

    if nasa_dir.is_dir():
        for fpath in sorted(nasa_dir.glob("*.pdf")):
            reg_m = lookup_registry_file(registry, fpath.name) or {}
            if str(reg_m.get("disposition", "ingest")).startswith("reject"):
                continue
            ok, _ = inspector.inspect_pdf(fpath)
            if not ok:
                continue
            def_tuple = nasa_pdf_defaults.get(fpath.name)
            if def_tuple is not None:
                src_id = def_tuple[0]
                ext_id = str(reg_m.get("external_id") or def_tuple[1])
                title = str(reg_m.get("title") or def_tuple[2])
                src_url = str(reg_m.get("source_url") or def_tuple[3])
                pub_at = str(reg_m.get("published_at") or def_tuple[4])
            else:
                src_id = str(reg_m.get("source_id") or "NASA-REP")
                ext_id = str(reg_m.get("external_id") or "NASA-NTRS")
                title = str(reg_m.get("title") or fpath.stem)
                src_url = str(reg_m.get("source_url") or f"local://curated/nasa/{fpath.name}")
                pub_at = str(reg_m.get("published_at") or "2021")

            pages = extract_pdf_pages_markdown(fpath, extract_tables=True)
            chunks = chunk_paged_markdown(pages, default_section="NASA UAM Sizing", target_chars=1050, max_chars=1500, min_chars=140)
            for idx, (sec, pg_str, txt) in enumerate(chunks, 1):
                disc = classify_six_discipline(title, sec, txt, "overall_design")
                records.append({
                    "id": f"{src_id}-C{idx:04d}",
                    "source_id": src_id,
                    "external_id": ext_id,
                    "title": title,
                    "discipline": disc,
                    "doc_type": "engineering_manual",
                    "authority_tier": "T3_recommended_std_handbook",
                    "legal_status": "not_applicable",
                    "category": disc,
                    "topic": "uam_vehicle_sizing",
                    "publisher": "NASA Ames Research Center",
                    "published_at": pub_at,
                    "implemented_at": "",
                    "version": ext_id,
                    "section": sec,
                    "page": pg_str,
                    "source_url": src_url,
                    "retrieved_at": _now_iso(),
                    "license_note": "NASA Technical Reports Server Public Domain",
                    "record_kind": "nasa_technical_report",
                    "language": "en",
                    "text": txt,
                })
            manifests.append({
                "source_id": src_id,
                "discipline": "overall_design",
                "doc_type": "engineering_manual",
                "authority_tier": "T3_recommended_std_handbook",
                "category": "overall_design",
                "title": title,
                "source_url": src_url,
                "access_type": "official_open_pdf",
                "record_count": str(len(chunks)),
                "language": "en",
                "external_id": ext_id,
                "status": "collected",
                "notes": "NASA UAM基准构型与多学科定尺报告（含页码与参数表）",
            })

    # NASA Glenn Beginner's Guide to Aeronautics: downloaded HTML + awakened legacy aeronautical entries
    bga_records: list[dict[str, Any]] = []
    bga_dir = nasa_dir / "bga_html"
    bga_url_map = {
        "lift_equation.html": "https://www1.grc.nasa.gov/beginners-guide-to-aeronautics/lift-equation/",
        "what_is_lift.html": "https://www1.grc.nasa.gov/beginners-guide-to-aeronautics/what-is-lift/",
        "bernoulli_and_newton.html": "https://www1.grc.nasa.gov/beginners-guide-to-aeronautics/bernoulli-and-newton/",
        "drag_equation.html": "https://www1.grc.nasa.gov/beginners-guide-to-aeronautics/drag-equation/",
        "propeller_thrust.html": "https://www1.grc.nasa.gov/beginners-guide-to-aeronautics/propeller-thrust/",
    }
    seq_bga = 0
    if bga_dir.is_dir():
        for h_path in sorted(bga_dir.glob("*.html")):
            reg_m = lookup_registry_file(registry, h_path.name) or {}
            if str(reg_m.get("disposition", "ingest")).startswith("reject"):
                continue
            html = h_path.read_text(encoding="utf-8", errors="replace")
            h_title, md = extract_clean_html_markdown(html)
            url = str(reg_m.get("source_url") or bga_url_map.get(h_path.name) or "https://www1.grc.nasa.gov/beginners-guide-to-aeronautics/")
            default_disc: DisciplineType = "propulsion_energy" if "propeller" in h_path.name else "aerodynamics"
            disc: DisciplineType = (
                reg_m["discipline"]  # type: ignore[index]
                if reg_m.get("discipline") in VALID_DISCIPLINES
                else default_disc
            )
            cat = str(reg_m.get("category") or disc)
            topic = str(reg_m.get("topic") or disc)
            rec_kind = str(reg_m.get("record_kind") or "nasa_aerodynamics_guide")
            ext_id = str(reg_m.get("external_id") or "NASA-BGA")
            doc_title = str(reg_m.get("title") or h_title or f"NASA Glenn Aeronautics: {h_path.stem}")
            for sec, txt in chunk_markdown_sections(md, default_section=h_title or h_path.stem, target_chars=820, min_chars=120):
                seq_bga += 1
                bga_records.append({
                    "id": f"NASA-BGA-C{seq_bga:04d}",
                    "source_id": str(reg_m.get("source_id") or "NASA-GLENN-BGA"),
                    "external_id": ext_id,
                    "title": doc_title,
                    "discipline": disc,
                    "doc_type": "engineering_manual",
                    "authority_tier": "T3_recommended_std_handbook",
                    "legal_status": "not_applicable",
                    "category": cat,
                    "topic": topic,
                    "publisher": str(reg_m.get("publisher") or "NASA Glenn Research Center"),
                    "published_at": str(reg_m.get("published_at") or "2024"),
                    "implemented_at": "",
                    "version": "",
                    "section": sec,
                    "page": "",
                    "source_url": url,
                    "retrieved_at": _now_iso(),
                    "license_note": "NASA Glenn Research Center Educational & Engineering Guide",
                    "record_kind": rec_kind,
                    "language": detect_actual_language(txt),
                    "text": txt,
                })

    # Awaken valid aeronautical NASA Glenn entries from legacy_seed_kb.jsonl (filtering out water/model/liquid rockets!)
    if legacy_kb_path.is_file():
        rocket_noise = ("water-rocket", "model-rocket", "liquid-rocket", "gimbal")
        for line in legacy_kb_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            pub = str(row.get("publisher", ""))
            s_url = str(row.get("source_url", ""))
            if pub == "NASA Glenn Research Center":
                if any(rn in s_url.lower() for rn in rocket_noise):
                    inspector.audit.blacklisted_sources.append({"file": s_url, "reason": "non_uav_rocket_page"})
                    continue
                txt = clean_text(row.get("text", ""))
                if len(txt) < 120:
                    continue
                seq_bga += 1
                disc_l: DisciplineType = "propulsion_energy" if "engine" in s_url.lower() or "nozzle" in s_url.lower() else "aerodynamics"
                bga_records.append({
                    "id": f"NASA-BGA-C{seq_bga:04d}",
                    "source_id": "NASA-GLENN-BGA",
                    "external_id": "NASA-Glenn-BGA",
                    "title": clean_text(row.get("title", "NASA Glenn Aeronautics")),
                    "discipline": disc_l,
                    "doc_type": "engineering_manual",
                    "authority_tier": "T3_recommended_std_handbook",
                    "legal_status": "not_applicable",
                    "category": "aerodynamics",
                    "topic": disc_l,
                    "publisher": "NASA Glenn Research Center",
                    "published_at": str(row.get("published_at", "2024")),
                    "implemented_at": "",
                    "version": "",
                    "section": clean_text(row.get("section", "Aeronautics Fundamentals")),
                    "page": "",
                    "source_url": s_url,
                    "retrieved_at": _now_iso(),
                    "license_note": "NASA Glenn Research Center Public Domain",
                    "record_kind": "engineering_doc_en",
                    "language": "en",
                    "text": txt,
                })
            elif pub in {"ArduPilot", "MAVLink"}:
                inspector.audit.blacklisted_sources.append({"file": s_url or pub, "reason": f"noisy_legacy_{pub.lower()}_excluded"})

    if bga_records:
        records.extend(bga_records)
        manifests.append({
            "source_id": "NASA-GLENN-BGA",
            "discipline": "aerodynamics",
            "doc_type": "engineering_manual",
            "authority_tier": "T3_recommended_std_handbook",
            "category": "aerodynamics",
            "title": "NASA Glenn Research Center: Beginner's Guide to Aeronautics (Lift, Drag & Thrust)",
            "source_url": "https://www1.grc.nasa.gov/beginners-guide-to-aeronautics/",
            "access_type": "official_open_doc_en",
            "record_count": str(len(bga_records)),
            "language": "en",
            "external_id": "NASA-Glenn-BGA",
            "status": "collected",
            "notes": "完整恢复英文翼型升力流体机理与螺旋桨推进方程，剔除水火箭/模型火箭噪声页",
        })

    return records, manifests


_PX4_NOISE_BODY_RE = re.compile(
    r"(?:make\s+px4_fmu|st-flash\s+write|canbootloader|刷写固件|烧录固件|电烙铁焊接|焊盘焊接|gdb\s+debugging|sampling\s+profiler)",
    re.I,
)


def ingest_px4_chinese_engineering_docs(raw_root: Path) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Dir 5: PX4 Chinese flight control & power docs — remove [:5] truncation, purge flashing/wiring/GDB/peripheral noise, restrict to flight_control_nav / propulsion_energy (T5)."""
    cache_dir = raw_root / "px4_zh"
    records: list[dict[str, Any]] = []
    if not cache_dir.is_dir():
        return [], {}

    # Strict mapping ONLY to flight_control_nav or propulsion_energy (never pollute structure_materials!)
    propulsion_prefixes = (
        "power_module",
        "peripherals_esc",
        "peripherals_dshot",
        "dronecan_escs",
        "battery",
        "config_battery",
    )
    px4_noise_slug_tokens = (
        "index",
        "readme",
        "release",
        "deprecated",
        "store",
        "donate",
        "build",
        "bootloader",
        "flashing",
        "gdb",
        "profiler",
        "profiling",
        "wiring",
        "console",
        "shell",
        "porting",
        "dronecan_firmware",
        "dronecan_px4_cannode_fw",
        "dronecan_lights",
        "dronecan_agam_florange",
        "serial_mapping",
        "serial_port_mapping",
        "quick_start",
        "config_firmware",
        "rtk_gps",
        "m8n_gps",
    )

    html_files = sorted(p for p in cache_dir.glob("*.html") if not p.name.startswith("_"))
    gathered: list[tuple[str, str, DisciplineType, str, str]] = []

    def _parse_cached_px4(h_file: Path) -> list[tuple[str, str, DisciplineType, str, str]]:
        slug = h_file.stem
        slug_low = slug.lower()
        if any(skip in slug_low for skip in px4_noise_slug_tokens):
            return []
        if slug_low == "debug" or slug_low.startswith("debug_"):
            return []
        html = h_file.read_text(encoding="utf-8", errors="replace")
        title, md = extract_clean_html_markdown(html)
        if sum("\u4e00" <= ch <= "\u9fff" for ch in md) < 60:
            return []
        is_prop = any(slug_low.startswith(pfx) for pfx in propulsion_prefixes) or (
            any(k in (title + " " + slug).lower() for k in ("电池", "电调", "电源模块", "esc", "battery", "power_module", "pmu"))
            and "dronecan" not in slug_low
        )
        disc: DisciplineType = "propulsion_energy" if is_prop else "flight_control_nav"
        clean_slug = slug[:-5] if slug_low.endswith("_html") else slug
        url_rel = clean_slug.replace("_", "/")
        url = f"https://docs.px4.io/main/zh/{url_rel}.html"
        out_items: list[tuple[str, str, DisciplineType, str, str]] = []
        # Removed [:5] truncation! Keep all valid engineering sections in each selected page
        for sec, body in chunk_markdown_sections(md, default_section=title or "飞控工程指南", target_chars=650, max_chars=1100, min_chars=110):
            if sum("\u4e00" <= ch <= "\u9fff" for ch in body) < 35:
                continue
            if _PX4_NOISE_BODY_RE.search(f"{title} {sec} {body}"):
                continue
            out_items.append((url, title or "PX4中文工程指南", disc, sec, body))
        return out_items

    with ThreadPoolExecutor(max_workers=8) as pool:
        for fut in as_completed([pool.submit(_parse_cached_px4, hf) for hf in html_files]):
            try:
                gathered.extend(fut.result())
            except Exception:
                continue

    gathered.sort(key=lambda x: (x[2], x[0], x[3]))
    for idx, (url, title, disc, sec, body) in enumerate(gathered, 1):
        cat = "propulsion_energy" if disc == "propulsion_energy" else "avionics_software"
        records.append({
            "id": f"TECH-PX4ZH-C{idx:04d}",
            "source_id": "TECH-PX4-ZH",
            "external_id": "PX4-Main-ZH",
            "title": f"PX4飞控与电推进工程文档：{title}",
            "discipline": disc,
            "doc_type": "engineering_manual",
            "authority_tier": "T5_ungranted_patent_competition_community",
            "legal_status": "not_applicable",
            "category": cat,
            "topic": disc,
            "publisher": "PX4 Autopilot 官方中文文档",
            "published_at": "2026",
            "implemented_at": "",
            "version": "main-zh",
            "section": sec,
            "page": "",
            "source_url": url,
            "retrieved_at": _now_iso(),
            "license_note": "CC-BY-4.0 开放飞控工程社区文档（T5参考级）",
            "record_kind": "engineering_doc_zh",
            "language": "zh",
            "text": body,
        })

    manifest = {
        "source_id": "TECH-PX4-ZH",
        "discipline": "flight_control_nav",
        "doc_type": "engineering_manual",
        "authority_tier": "T5_ungranted_patent_competition_community",
        "category": "avionics_software",
        "title": "PX4 Autopilot 官方中文飞控与电推进工程文档集",
        "source_url": "https://docs.px4.io/main/zh/",
        "access_type": "official_open_doc_zh",
        "record_count": str(len(records)),
        "language": "zh",
        "external_id": "PX4-Main-ZH",
        "status": "collected" if records else "empty",
        "notes": f"解除 [:5] 截断限制，严格限定归入飞控导航与推进能源两大学科（零污染复合材料学科）",
    }
    return records, manifest


def ingest_formula_design_cards(project_root: Path) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Dir 6: >=120 Six-Discipline Standard LaTeX Aerospace Engineering Formula & Criterion Cards (T3)."""
    cards_path = project_root / "data" / "curated" / "aero_engineering_formula_cards.jsonl"
    if not cards_path.is_file():
        return [], {}

    records: list[dict[str, Any]] = []
    for line in cards_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        cid = str(row["id"]).strip()
        disc = str(row.get("discipline", "overall_design")).strip()
        if disc not in VALID_DISCIPLINES:
            disc = "overall_design"
        records.append({
            "id": cid,
            "source_id": str(row.get("source_id") or f"CARD-{disc[:3].upper()}"),
            "external_id": str(row.get("external_id") or cid),
            "title": clean_text(row["title"], preserve_tables=False),
            "discipline": disc,
            "doc_type": "design_handbook_card",
            "authority_tier": "T3_recommended_std_handbook",
            "legal_status": "not_applicable",
            "category": disc,
            "topic": str(row.get("topic") or "design_formula"),
            "publisher": clean_text(row.get("publisher") or "航空工程设计准则与公式库", preserve_tables=False),
            "published_at": str(row.get("published_at") or "2026-11"),
            "implemented_at": "",
            "version": str(row.get("version") or "v2.0"),
            "section": clean_text(row.get("section") or f"{disc} > 设计准则卡", preserve_tables=False),
            "page": "",
            "source_url": str(row.get("source_url") or f"local://curated/aero_engineering_formula_cards/{cid}"),
            "retrieved_at": _now_iso(),
            "license_note": "航空工程基础物理方程与公开适航设计准则结构化卡片",
            "record_kind": "design_formula_card",
            "language": "zh",
            "text": clean_text(row["text"], preserve_tables=True),
        })

    manifest = {
        "source_id": "CARD-AERO-DESIGN-V2",
        "discipline": "overall_design",
        "doc_type": "design_handbook_card",
        "authority_tier": "T3_recommended_std_handbook",
        "category": "overall_design",
        "title": "低空飞行器六大学科标准LaTeX工程设计公式与准则卡集",
        "source_url": "local://curated/aero_engineering_formula_cards/INDEX",
        "access_type": "curated_formula_jsonl",
        "record_count": str(len(records)),
        "language": "zh",
        "external_id": "CARD-V2",
        "status": "collected" if records else "empty",
        "notes": f"覆盖六大学科共 {len(records)} 张含 $$...$$ 标准公式、量纲定义与教材出处的工程知识卡",
    }
    return records, manifest


def ingest_competition_specs(
    raw_root: Path,
    inspector: SourceHealthInspector,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Chinese low-altitude competition guides SRC00552 & SRC00554 (SRC00553 permanently blacklisted!)."""
    pdf_specs = [
        (
            raw_root / "sources" / "SRC00552.pdf",
            "COMP-2026-GUIDE",
            "2026第十二届中国研究生未来飞行器创新大赛参赛指南",
            "2026",
            "https://cpipc.acge.org.cn/sysFile/downFile.do?fileId=c053c00f66e543d1bf1206ee86ccb677",
        ),
        (
            raw_root / "sources" / "SRC00553.pdf",
            "COMP-2025-TECH",
            "2025第十一届中国研究生未来飞行器创新大赛技术指南（含英文深空超纲赛题）",
            "2025",
            "https://cpipc.acge.org.cn/sysFile/downFile.do?fileId=081703d387e141e198517adfba6490b9",
        ),
        (
            raw_root / "sources" / "SRC00554.pdf",
            "CASE-2025-CHALLENGE",
            "低空飞行器空地协同与行业应用挑战赛技术细则",
            "2025",
            "https://cpipc.acge.org.cn/sysFile/downFile.do?fileId=08deb5472be64d188d47a4f48326de38",
        ),
    ]

    records: list[dict[str, Any]] = []
    manifests: list[dict[str, str]] = []

    for pdf_path, src_id, title, year, url in pdf_specs:
        if not pdf_path.is_file():
            continue
        ok, _ = inspector.inspect_pdf(pdf_path, known_title=title)
        if not ok:
            continue
        pages = extract_pdf_pages_markdown(pdf_path, extract_tables=True)
        cnt = 0
        for page_no, md in pages:
            for sec, body in chunk_markdown_sections(md, default_section=f"第{page_no}页", target_chars=520, min_chars=95):
                if _COMP_ADMIN_RE.search(sec + " " + body[:120]) and not any(
                    k in body for k in ("起飞重量", "载荷", "续航", "航程", "翼展", "旋翼", "电池", "尺寸", "半径", "通道宽度")
                ):
                    continue
                cnt += 1
                disc = classify_six_discipline(title, sec, body, "overall_design")
                records.append({
                    "id": f"{src_id}-C{cnt:04d}",
                    "source_id": src_id,
                    "external_id": f"{year}届赛事任务书",
                    "title": title,
                    "discipline": disc,
                    "doc_type": "competition_spec",
                    "authority_tier": "T5_ungranted_patent_competition_community",
                    "legal_status": "not_applicable",
                    "category": "competition",
                    "topic": "competition_mission",
                    "publisher": "中国研究生未来飞行器创新大赛官方平台",
                    "published_at": f"{year}-05",
                    "implemented_at": "",
                    "version": f"{year}版",
                    "section": sec,
                    "page": str(page_no),
                    "source_url": url,
                    "retrieved_at": _now_iso(),
                    "license_note": "赛事任务书非强制指标（T5参考级，不构成适航审定依据）",
                    "record_kind": "competition_requirement",
                    "language": "zh",
                    "text": body,
                })
        manifests.append({
            "source_id": src_id,
            "discipline": "overall_design",
            "doc_type": "competition_spec",
            "authority_tier": "T5_ungranted_patent_competition_community",
            "category": "competition",
            "title": title,
            "source_url": url,
            "access_type": "official_pdf",
            "record_count": str(cnt),
            "language": "zh",
            "external_id": f"{year}届赛事任务书",
            "status": "collected" if cnt else "empty",
            "notes": "保留低空赛事定量任务书与表格，标记为T5非强制竞赛规范",
        })
    return records, manifests


def _classify_patent_status_and_tier(ident: str, notes: str, abstract: str) -> tuple[PatentLegalStatus, AuthorityTier, str]:
    up = ident.strip().upper()
    blob = f"{notes} {abstract}"
    if "视为撤回" in blob or "已撤回" in blob or "专利权终止" in blob or "无效宣告" in blob:
        return (
            "withdrawn_or_invalid",
            "T5_ungranted_patent_competition_community",
            "中国发明专利申请（法律状态：视为撤回/失效，仅供参考，无有效专利权及适航效力）",
        )
    if up.endswith("B"):
        return (
            "granted_invention_B",
            "T4_peer_reviewed_paper_granted_patent",
            "中国授权发明专利（经实质审查授权公告B）",
        )
    if up.endswith("A"):
        return (
            "pending_application_A",
            "T5_ungranted_patent_competition_community",
            "中国发明专利申请公布（在审未授权A，未经实质审查，属T5参考资料）",
        )
    if up.endswith(("U", "Y")) or "实用新型" in blob:
        return (
            "utility_model_U",
            "T5_ungranted_patent_competition_community",
            "中国实用新型专利（未经实质审查U，属T5参考资料）",
        )
    return (
        "pending_application_A",
        "T5_ungranted_patent_competition_community",
        "中国发明专利申请公布（在审未授权A，未经实质审查，属T5参考资料）",
    )


def ingest_inbox_patents_and_reviews(
    inbox_root: Path,
    inspector: SourceHealthInspector,
    registry: dict[str, Any],
    upgraded_patent_codes: set[str],
    upgraded_paper_keys: set[str],
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Dir 7: 11 valid legacy OA review PDFs + 16 arXiv PDFs + unregistered fulltexts + patent/review summaries."""
    manifest_csv = inbox_root / "retrieval_manifest.csv"
    rows = []
    if manifest_csv.is_file():
        with manifest_csv.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))

    records: list[dict[str, Any]] = []
    manifests: list[dict[str, str]] = []
    handled_fulltext_names: set[str] = set()

    # Pass 1: Process retrieval_manifest.csv entries (fulltext PDFs + fallback summaries)
    for row in rows:
        rec_type = row.get("record_type", "").strip().lower()
        ident = row.get("publication_number_or_doi", "").strip()
        title = row.get("title", "").strip()
        is_patent = rec_type.startswith("patent")

        # Skip summary if human dropped upgraded fulltext in patents_granted/ or papers/
        if is_patent and ident.upper() in upgraded_patent_codes:
            continue
        if not is_patent:
            d_k = normalize_doi_key(ident)
            t_k = normalize_title_key(title)
            if (d_k and d_k in upgraded_paper_keys) or (t_k and t_k in upgraded_paper_keys):
                continue

        slug = re.sub(r"[^\w]+", "-", ident or title).strip("-").upper()[:48]
        src_id = f"PAT-{slug}" if is_patent else f"PAPER-{slug}"
        local_rel = row.get("local_filename", "").strip()
        local_path = (inbox_root / local_rel).resolve() if local_rel else None

        reg_m = lookup_registry_file(registry, local_path.name) if (local_path and local_path.name) else None
        if reg_m and str(reg_m.get("disposition", "ingest")).startswith("reject"):
            continue
        disc_default = classify_six_discipline(
            title,
            row.get("technology_topic", ""),
            row.get("abstract_or_summary", ""),
            "overall_design",
        )
        disc: DisciplineType = (
            reg_m["discipline"]  # type: ignore[index]
            if (reg_m and reg_m.get("discipline") in VALID_DISCIPLINES)
            else disc_default
        )

        entry_chunks: list[tuple[str, str, str, str]] = []
        status = "abstract_collected"

        if local_path and local_path.is_file() and local_path.suffix.lower() == ".pdf":
            handled_fulltext_names.add(local_path.name)
            ok, _ = inspector.inspect_pdf(local_path, known_doi=ident, known_title=title)
            if ok:
                try:
                    # Full lossless PDF ingestion with extract_tables=True and real page numbers (removed >4 cap!)
                    pages = extract_pdf_pages_markdown(local_path, extract_tables=True)
                    p_chunks = chunk_paged_markdown(
                        pages,
                        default_section="综述正文",
                        target_chars=1100,
                        max_chars=1580,
                        min_chars=160,
                        strip_references=True,
                    )
                    for sec, pg_str, body in p_chunks:
                        entry_chunks.append((sec, pg_str, "paper_fulltext", body))
                    if entry_chunks:
                        status = "fulltext_pdf_cleaned"
                except Exception:
                    entry_chunks = []

        if is_patent:
            legal_st, auth_tier, pat_label = _classify_patent_status_and_tier(
                ident, row.get("notes", ""), row.get("abstract_or_summary", "")
            )
            doc_type: DocType = "patent_document"
            cat = "patent"
        else:
            legal_st = "not_applicable"
            auth_tier = "T4_peer_reviewed_paper_granted_patent"
            pat_label = ""
            doc_type = "academic_paper"
            cat = "research_paper"

        if not entry_chunks:
            abstract = clean_text(row.get("abstract_or_summary", ""))
            scope = clean_text(row.get("claims_or_review_scope", ""))
            parts: list[str] = []
            if is_patent:
                applicant = clean_text(row.get("authors_or_applicant", ""))
                if ident.upper() == "CN112421071B" and not applicant:
                    applicant = "中国科学院广州能源研究所"
                parts.append(f"专利类型：{pat_label}；公开/公告号：{ident}；申请人/专利权人：{applicant}。")
                if abstract:
                    parts.append(f"技术问题与设计方案摘要：{abstract}")
                if scope:
                    parts.append(f"独立权利要求与核心技术特征：{scope}")
                rec_kind = "patent_abstract_claims"
                sec_name = "摘要与主权项技术特征"
                if abstract and scope and (len(abstract) + len(scope) >= 260):
                    p_head = parts[0]
                    c1 = f"{p_head}\n技术问题与总体设计方案：{abstract}"
                    c2 = f"{p_head}\n独立权利要求与定量结构/控制特征：{scope}"
                    if len(c1) >= 90:
                        entry_chunks.append(("专利技术方案摘要", "", rec_kind, c1))
                    if len(c2) >= 90:
                        entry_chunks.append(("独立权利要求特征", "", rec_kind, c2))
                else:
                    merged = "\n".join(parts).strip()
                    if len(merged) >= 90:
                        entry_chunks.append((sec_name, "", rec_kind, merged))
            else:
                parts.append(
                    f"文献题名：《{title}》；发表载体：{row.get('venue_or_portal', '')}"
                    + (f"（{row.get('published_at', '')}）" if row.get("published_at") else "")
                    + (f"；DOI/标识：{ident}" if ident else "")
                    + "。"
                )
                if abstract:
                    parts.append(f"综述核心内容摘要：{abstract}")
                if scope:
                    parts.append(f"综述覆盖范围与边界说明：{scope}")
                merged = "\n".join(parts).strip()
                if len(merged) >= 90:
                    entry_chunks.append(("文献摘要与综述范围", "", "review_abstract", merged))

        pub_date = str(row.get("published_at", "")).strip()
        if ident.upper() == "CN115610680B":
            pub_date = "2024-10-11"
        elif ident.upper() == "CN110589018B":
            pub_date = "2021-02-26"

        src_url = str(row.get("source_url", "")).strip() or f"local://curated/inbox/{src_id}"
        for ordinal, (sec, page_str, rec_kind, body) in enumerate(entry_chunks, 1):
            chunk_disc = classify_six_discipline(title, sec, body, disc) if rec_kind == "paper_fulltext" else disc
            records.append({
                "id": f"{src_id}-C{ordinal:04d}",
                "source_id": src_id,
                "external_id": ident,
                "title": title,
                "discipline": chunk_disc,
                "doc_type": doc_type,
                "authority_tier": auth_tier,
                "legal_status": legal_st,
                "category": cat,
                "topic": chunk_disc,
                "publisher": (
                    "中国科学院广州能源研究所"
                    if ident.upper() == "CN112421071B" and not row.get("authors_or_applicant", "").strip()
                    else (row.get("authors_or_applicant", "") if is_patent else row.get("venue_or_portal", ""))
                ),
                "published_at": pub_date,
                "implemented_at": "",
                "version": "",
                "section": sec,
                "page": page_str,
                "source_url": src_url,
                "retrieved_at": row.get("retrieved_at", "") or _now_iso(),
                "license_note": row.get("license_or_access_note", "") or "公开专利/学术文献记录",
                "record_kind": rec_kind,
                "language": detect_actual_language(body),
                "text": body,
            })

        manifests.append({
            "source_id": src_id,
            "discipline": disc,
            "doc_type": doc_type,
            "authority_tier": auth_tier,
            "category": cat,
            "title": title,
            "source_url": src_url,
            "access_type": row.get("access_type", ""),
            "record_count": str(len(entry_chunks)),
            "language": (
                detect_actual_language("\n".join(c[-1] for c in entry_chunks[:3]))
                if entry_chunks
                else ("zh" if row.get("language", "").lower().startswith("zh") else "en")
            ),
            "external_id": ident,
            "status": status,
            "notes": row.get("notes", "")[:160],
        })

    # Pass 2: Scan remaining files in data/inbox/fulltext/ (16 ARXIV_*.pdf + 11th OA review + duplicates/fragments)
    fulltext_dir = inbox_root / "fulltext"
    if fulltext_dir.is_dir():
        # Sort ARXIV_* and PAPER_* first so canonical files win deduplication over stray filenames
        remaining = [p for p in fulltext_dir.iterdir() if p.is_file() and p.name not in handled_fulltext_names]
        remaining.sort(key=lambda p: (0 if p.name.startswith(("ARXIV_", "PAPER_")) else 1, p.name.lower()))

        for fpath in remaining:
            reg_m = lookup_registry_file(registry, fpath.name) or {}
            disp = str(reg_m.get("disposition", "ingest"))
            if disp == "reject_fragment":
                inspector.audit.rejected_fragments.append({"file": fpath.name, "reason": "registry_reject_fragment"})
                continue
            if disp == "reject_zero_text_scan":
                inspector.audit.rejected_scan_no_text.append({"file": fpath.name, "reason": "registry_reject_zero_text_scan"})
                continue
            if disp.startswith("reject"):
                inspector.audit.blacklisted_sources.append({"file": fpath.name, "reason": f"registry_{disp}"})
                continue
            known_title = str(reg_m.get("title") or "")
            known_doi = str(reg_m.get("external_id") or "")
            ok, meta = inspector.inspect_pdf(fpath, known_doi=known_doi, known_title=known_title)
            if not ok:
                continue

            # Determine clean metadata from registry or arXiv filename
            arxiv_m = re.match(r"^ARXIV_(\d{4}\.\d{4,5})_(.+)\.pdf$", fpath.name, re.I)
            if arxiv_m:
                arxiv_id = arxiv_m.group(1)
                src_id = str(reg_m.get("source_id") or f"ARXIV-{arxiv_id}").replace(".", "-")
                ext_id = str(reg_m.get("external_id") or f"arXiv:{arxiv_id}")
                title = str(reg_m.get("title") or meta.get("title") or arxiv_m.group(2).replace("_", " "))
                src_url = str(reg_m.get("source_url") or f"https://arxiv.org/pdf/{arxiv_id}.pdf")
                pub_yr = f"20{arxiv_id[:2]}"
                publisher = str(reg_m.get("publisher") or "arXiv Open Access Preprint / Peer-Reviewed")
            else:
                slug_f = re.sub(r"[^\w]+", "-", fpath.stem).strip("-").upper()[:36]
                src_id = str(reg_m.get("source_id") or f"PAPER-{slug_f}")
                ext_id = str(reg_m.get("external_id") or meta.get("doi") or slug_f)
                title = str(reg_m.get("title") or meta.get("title") or fpath.stem)
                src_url = str(reg_m.get("source_url") or (f"https://doi.org/{meta['doi']}" if meta.get("doi") else f"local://curated/inbox/fulltext/{fpath.name}"))
                pub_yr = str(reg_m.get("published_at") or "2021")
                publisher = str(reg_m.get("publisher") or "Open Access Academic Journal")

            base_disc: DisciplineType = (
                reg_m["discipline"]  # type: ignore[index]
                if reg_m.get("discipline") in VALID_DISCIPLINES
                else classify_six_discipline(title, "", fpath.stem, "flight_control_nav" if "communication" in fpath.name.lower() else "overall_design")
            )

            pages = extract_pdf_pages_markdown(fpath, extract_tables=True)
            p_chunks = chunk_paged_markdown(
                pages,
                default_section="Paper Main Text",
                target_chars=1100,
                max_chars=1580,
                min_chars=160,
                strip_references=True,
            )
            for idx, (sec, pg_str, body) in enumerate(p_chunks, 1):
                records.append({
                    "id": f"{src_id}-C{idx:04d}",
                    "source_id": src_id,
                    "external_id": ext_id,
                    "title": title,
                    "discipline": base_disc,
                    "doc_type": "academic_paper",
                    "authority_tier": "T4_peer_reviewed_paper_granted_patent",
                    "legal_status": "not_applicable",
                    "category": "research_paper",
                    "topic": base_disc,
                    "publisher": publisher,
                    "published_at": pub_yr,
                    "implemented_at": "",
                    "version": "",
                    "section": sec,
                    "page": pg_str,
                    "source_url": src_url,
                    "retrieved_at": _now_iso(),
                    "license_note": "Open Access Fulltext Academic Paper",
                    "record_kind": "paper_fulltext",
                    "language": detect_actual_language(body),
                    "text": body,
                })

            manifests.append({
                "source_id": src_id,
                "discipline": base_disc,
                "doc_type": "academic_paper",
                "authority_tier": "T4_peer_reviewed_paper_granted_patent",
                "category": "research_paper",
                "title": title,
                "source_url": src_url,
                "access_type": "open_access_pdf",
                "record_count": str(len(p_chunks)),
                "language": detect_actual_language("\n".join(c[-1] for c in p_chunks[:3])) if p_chunks else "en",
                "external_id": ext_id,
                "status": "fulltext_pdf_cleaned",
                "notes": f"全量解析 {len(pages)} 页 PDF 正文与表格（切分 {len(p_chunks)} 条带真实页码切片）",
            })

    return records, manifests


def ingest_fulltext_standards(
    inbox_root: Path,
    inspector: SourceHealthInspector,
    registry: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, str]], set[str]]:
    """Dir 8: Fulltext standards in data/inbox/standards/ (MH/T 1069-2018 + human-dropped GB / GB/T / HB / EASA)."""
    std_dir = inbox_root / "standards"
    if not std_dir.is_dir():
        return [], [], set()

    records: list[dict[str, Any]] = []
    manifests: list[dict[str, str]] = []
    fulltext_norm_std_keys: set[str] = set()

    for fpath in sorted(std_dir.iterdir()):
        if not fpath.is_file() or fpath.suffix.lower() not in {".pdf", ".docx"}:
            continue
        fname = fpath.name
        reg_m = lookup_registry_file(registry, fname) or {}
        if str(reg_m.get("disposition", "ingest")).startswith("reject"):
            continue
        pfx_rule = match_registry_prefix_rule(registry, fname) or {}

        # Infer standard code from registry or filename (e.g. STD_GB_42590-2023_... -> GB 42590-2023)
        ext_id = str(reg_m.get("external_id") or "")
        if not ext_id:
            m_std = re.match(r"^STD_(GB|GBT|HB|MHT|EASA)_([A-Za-z0-9.-]+)_(.+)\.(?:pdf|docx)$", fname, re.I)
            if m_std:
                pfx, num_part, _ = m_std.groups()
                pfx_map = {"GB": "GB", "GBT": "GB/T", "HB": "HB", "MHT": "MH/T", "EASA": "EASA"}
                ext_id = f"{pfx_map.get(pfx.upper(), pfx.upper())} {num_part}"
            else:
                ext_id = fpath.stem

        norm_key = normalize_standard_key(ext_id)
        if norm_key:
            fulltext_norm_std_keys.add(norm_key)

        is_mandatory_gb = ext_id.upper().startswith("GB ") or (
            fname.upper().startswith("STD_GB_") and not fname.upper().startswith("STD_GBT_")
        )
        tier: AuthorityTier = (
            reg_m["authority_tier"]  # type: ignore[index]
            if reg_m.get("authority_tier") in VALID_AUTHORITY_TIERS
            else (
                pfx_rule["authority_tier"]  # type: ignore[index]
                if pfx_rule.get("authority_tier") in VALID_AUTHORITY_TIERS
                else ("T2_airworthiness_sc_mandatory_gb" if is_mandatory_gb else "T3_recommended_std_handbook")
            )
        )
        disc: DisciplineType = (
            reg_m["discipline"]  # type: ignore[index]
            if reg_m.get("discipline") in VALID_DISCIPLINES
            else classify_six_discipline(fname, ext_id, "", str(pfx_rule.get("default_discipline") or "airworthiness_compliance"))
        )
        src_id = str(reg_m.get("source_id") or f"STD-{re.sub(r'[^A-Za-z0-9]+', '-', ext_id).strip('-').upper()}")
        title = str(reg_m.get("title") or fpath.stem.replace("_", " "))
        src_url = str(
            reg_m.get("source_url")
            or (
                "http://www.caac.gov.cn/PHONE/XXGK_17/XXGK/BZGF/HYBZ/201904/P020240719361941543191.pdf"
                if "1069-2018" in fname
                else f"local://curated/inbox/standards/{fname}"
            )
        )
        pub_at = str(reg_m.get("published_at") or (re.search(r"(?:19|20)\d{2}", ext_id).group(0) if re.search(r"(?:19|20)\d{2}", ext_id) else "2024"))

        chunks_out: list[tuple[str, str, str]] = []
        if fpath.suffix.lower() == ".pdf":
            ok, _ = inspector.inspect_pdf(fpath, known_title=title)
            if not ok:
                continue
            pages = extract_pdf_pages_markdown(fpath, extract_tables=True)
            chunks_out = chunk_paged_markdown(pages, default_section=ext_id, target_chars=880, max_chars=1380, min_chars=95, strip_references=False)
        else:
            lines, is_blank = extract_docx_ordered_elements(fpath)
            if is_blank:
                continue
            for sec, body in chunk_markdown_sections("\n\n".join(lines), default_section=ext_id, target_chars=880, min_chars=95):
                chunks_out.append((sec, "", body))

        for idx, (sec, pg_str, txt) in enumerate(chunks_out, 1):
            records.append({
                "id": f"{src_id}-C{idx:04d}",
                "source_id": src_id,
                "external_id": ext_id,
                "title": title,
                "discipline": disc,
                "doc_type": "technical_standard",
                "authority_tier": tier,
                "legal_status": "not_applicable",
                "category": "standard",
                "topic": disc,
                "publisher": str(reg_m.get("publisher") or ("中国民用航空局" if "MH/T" in ext_id else "国家标准化管理委员会")),
                "published_at": pub_at,
                "implemented_at": str(reg_m.get("implemented_at") or ""),
                "version": ext_id,
                "section": sec,
                "page": pg_str,
                "source_url": src_url,
                "retrieved_at": _now_iso(),
                "license_note": "正式发布国家/行业/国际适航标准正文",
                "record_kind": "standard_fulltext",
                "language": detect_actual_language(txt),
                "text": txt,
            })

        manifests.append({
            "source_id": src_id,
            "discipline": disc,
            "doc_type": "technical_standard",
            "authority_tier": tier,
            "category": "standard",
            "title": title,
            "source_url": src_url,
            "access_type": "standard_fulltext_pdf",
            "record_count": str(len(chunks_out)),
            "language": detect_actual_language("\n".join(c[-1] for c in chunks_out[:3])) if chunks_out else ("zh" if "EASA" not in ext_id.upper() else "en"),
            "external_id": ext_id,
            "status": "collected" if chunks_out else "empty",
            "notes": f"标准全文入库（归一化主键 {norm_key} 自动淘汰目录空壳）",
        })

    return records, manifests, fulltext_norm_std_keys


def ingest_curated_national_standard_catalog(
    legacy_kb_path: Path,
    eliminated_std_keys: set[str],
    registry: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """30 Legacy GB Catalog Meta entries — apply registry gb_catalog_fixes, isolate as standard_catalog_meta (T5), auto-evict when fulltext exists!"""
    records: list[dict[str, Any]] = []
    url = "https://openstd.samr.gov.cn/bzgk/gb/std_list?p.p1=0&p.p90=circulation_date&p.p91=desc&p.p2=%E6%97%A0%E4%BA%BA%E6%9C%BA"

    gb_fixes = (registry or {}).get("gb_catalog_fixes", {})
    if not isinstance(gb_fixes, dict):
        gb_fixes = {}
    translation_pub_date_fixes = {
        "GBT395672020": ("2020-12-14", "2023-11-02"),
    }

    if legacy_kb_path.is_file():
        idx = 0
        for line in legacy_kb_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("category") != "standard":
                continue

            idx += 1
            entry_id = f"STD-GB-C{idx:04d}"
            raw_txt = str(row.get("text", ""))
            # Extract full standard number including decimal part & year (fixes STD-GB-C0012 GB/T47827 -> GB/T 47827.1-2026!)
            m_full_code = re.search(r"GB(?:/T)?\s*\d+(?:\.\d+)?-\d{4}", raw_txt)
            if m_full_code:
                raw_code = m_full_code.group(0)
                std_no = re.sub(r"^(GB(?:/T)?)\s*", r"\1 ", raw_code).strip()
            else:
                std_no = str(row.get("version") or row.get("section") or "").strip()

            fix_row = (
                gb_fixes.get(entry_id)
                or gb_fixes.get(std_no)
                or gb_fixes.get(std_no.replace(" ", ""))
            )
            if isinstance(fix_row, dict) and fix_row.get("fixed_external_id"):
                std_no = str(fix_row["fixed_external_id"])

            norm_std = normalize_standard_key(std_no)
            if norm_std in eliminated_std_keys:
                # Automatically evicted because fulltext PDF was ingested in data/inbox/standards/!
                continue

            parts = [p.strip() for p in raw_txt.split("；")]
            is_mandatory = std_no.startswith("GB") and not std_no.startswith("GB/T")
            std_level = "强制性国家标准（GB）" if is_mandatory else "推荐性国家标准（GB/T）"
            status_str = next((p for p in parts if p in {"现行", "即将实施", "废止"}), "现行/公开目录")
            dates = re.findall(r"\d{4}-\d{2}-\d{2}", raw_txt)
            pub_date = dates[0] if len(dates) >= 1 else ""
            impl_date = dates[1] if len(dates) >= 2 else ""

            en_note = ""
            if isinstance(fix_row, dict):
                if fix_row.get("published_at"):
                    pub_date = str(fix_row["published_at"])
                if fix_row.get("implemented_at"):
                    impl_date = str(fix_row["implemented_at"])
                if fix_row.get("foreign_edition_approved_at"):
                    en_note = f"（注：目录同时登记外文翻译版批准日期 {fix_row['foreign_edition_approved_at']}）"
            elif norm_std in translation_pub_date_fixes:
                orig_pub, en_pub = translation_pub_date_fixes[norm_std]
                pub_date = orig_pub
                en_note = f"（注：目录同时登记外文翻译版批准日期 {en_pub}）"
            elif pub_date and impl_date and pub_date > impl_date:
                # Generic safeguard ensuring pub_date <= impl_date if translation date leaked
                yr_m = re.search(r"-(\d{4})$", std_no)
                if yr_m and yr_m.group(1) <= impl_date[:4]:
                    en_note = f"（注：外文版或修订备案日期 {pub_date}）"
                    pub_date = f"{yr_m.group(1)}-12-01" if f"{yr_m.group(1)}-12-01" <= impl_date else impl_date

            title = clean_text(row.get("title", ""), preserve_tables=False)
            disc = classify_six_discipline(title, std_no, "", "airworthiness_compliance")

            structured_text = (
                f"国家标准编号：{std_no}；标准名称：《{title}》；标准属性：{std_level}；"
                f"当前状态：{status_str}"
                + (f"；发布日期：{pub_date}" if pub_date else "")
                + (f"；实施日期：{impl_date}" if impl_date else "")
                + en_note
                + "。数据边界说明：本记录来自国家标准信息公共服务平台官方目录元数据（T5目录级），"
                "仅用于核验标准编号、强制/推荐属性、状态与发布实施日期，不包含标准正文的具体技术指标或试验细则条文。"
            )

            records.append({
                "id": f"STD-GB-C{idx:04d}",
                "source_id": "STD-SAMR-CATALOG",
                "external_id": std_no,
                "title": f"{std_no} {title}",
                "discipline": disc,
                "doc_type": "standard_catalog_meta",
                "authority_tier": "T5_ungranted_patent_competition_community",
                "legal_status": "not_applicable",
                "category": "standard",
                "topic": "design_standard_meta",
                "publisher": "国家市场监督管理总局 / 国家标准化管理委员会",
                "published_at": pub_date,
                "implemented_at": impl_date,
                "version": std_no,
                "section": "国家标准目录元数据",
                "page": "",
                "source_url": str(row.get("source_url") or url),
                "retrieved_at": _now_iso(),
                "license_note": "国家标准信息公共服务平台公开目录元数据（不含受版权保护的未公开正文）",
                "record_kind": "standard_metadata",
                "language": "zh",
                "text": structured_text,
            })

    manifest = {
        "source_id": "STD-SAMR-CATALOG",
        "discipline": "airworthiness_compliance",
        "doc_type": "standard_catalog_meta",
        "authority_tier": "T5_ungranted_patent_competition_community",
        "category": "standard",
        "title": "国家标准信息公共服务平台民用无人机国家标准目录元数据（物理隔离池）",
        "source_url": url,
        "access_type": "official_catalog_metadata",
        "record_count": str(len(records)),
        "language": "zh",
        "external_id": "GB/GB-T-CATALOG",
        "status": "collected" if records else "empty",
        "notes": "已修复GB/T 47827.1-2026截断与GB/T 39567-2020日期倒挂，降级为standard_catalog_meta(T5)移出默认技术池",
    }
    return records, manifest


def ingest_inbox_supplement_dirs(
    inbox_root: Path,
    inspector: SourceHealthInspector,
    registry: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, str]], set[str], set[str]]:
    """Dirs 9, 10, 11: Human-dropped files in policies/, papers/, handbooks/, and patents_granted/."""
    records: list[dict[str, Any]] = []
    manifests: list[dict[str, str]] = []
    upgraded_patents: set[str] = set()
    upgraded_papers: set[str] = set()

    subdir_configs = (
        ("policies", "airworthiness_compliance", "policy_industry_case", "T2_airworthiness_sc_mandatory_gb", "policy_regulation"),
        ("papers", "overall_design", "academic_paper", "T4_peer_reviewed_paper_granted_patent", "research_paper"),
        ("handbooks", "overall_design", "engineering_manual", "T3_recommended_std_handbook", "overall_design"),
        ("patents_granted", "overall_design", "patent_document", "T4_peer_reviewed_paper_granted_patent", "patent"),
    )

    for subdir_name, def_disc, def_doc, def_tier, def_cat in subdir_configs:
        target_dir = inbox_root / subdir_name
        if not target_dir.is_dir():
            continue
        for fpath in sorted(target_dir.iterdir()):
            if not fpath.is_file() or fpath.suffix.lower() not in {".pdf", ".docx"}:
                continue
            fname = fpath.name
            reg_m = lookup_registry_file(registry, fname) or {}
            if str(reg_m.get("disposition", "ingest")).startswith("reject"):
                continue
            pfx_rule = match_registry_prefix_rule(registry, fname) or {}

            # Prefix inference for unknown human-dropped files (registry prefix_rules -> suffix -> dir defaults)
            up_name = fname.upper()
            tier: AuthorityTier = (
                pfx_rule["authority_tier"]  # type: ignore[index]
                if pfx_rule.get("authority_tier") in VALID_AUTHORITY_TIERS
                else def_tier  # type: ignore[assignment]
            )
            doc_t: DocType = (
                pfx_rule["doc_type"]  # type: ignore[index]
                if pfx_rule.get("doc_type") in VALID_DOC_TYPES
                else def_doc  # type: ignore[assignment]
            )
            legal_st: PatentLegalStatus = (
                pfx_rule["legal_status"]  # type: ignore[index]
                if pfx_rule.get("legal_status") in VALID_PATENT_STATUSES
                else "not_applicable"
            )
            if up_name.startswith("REG_CCAR"):
                tier = "T1_mandatory_law_reg"
                doc_t = "law_regulation"
            elif up_name.startswith(("POL_AC-", "POL_SC-", "SC-21-")):
                tier = "T2_airworthiness_sc_mandatory_gb"
                doc_t = "special_condition"
            elif up_name.startswith("POL_MIIT"):
                tier = "T3_recommended_std_handbook"
                doc_t = "policy_industry_case"
            elif subdir_name == "patents_granted" or up_name.startswith("PAT_CN"):
                pat_m = re.search(r"CN\d{8,12}[A-Z]", up_name)
                if pat_m:
                    pat_code = pat_m.group(0)
                    upgraded_patents.add(pat_code)
                    if pat_code.endswith("B"):
                        legal_st = "granted_invention_B"
                    elif pat_code.endswith(("U", "Y")):
                        legal_st = "utility_model_U"
                    else:
                        legal_st = "pending_application_A"
                else:
                    legal_st = "pending_application_A"
                tier = (
                    "T4_peer_reviewed_paper_granted_patent"
                    if legal_st == "granted_invention_B"
                    else "T5_ungranted_patent_competition_community"
                )

            if reg_m.get("legal_status") in VALID_PATENT_STATUSES:
                legal_st = reg_m["legal_status"]
                if doc_t == "patent_document":
                    tier = (
                        "T4_peer_reviewed_paper_granted_patent"
                        if legal_st == "granted_invention_B"
                        else "T5_ungranted_patent_competition_community"
                    )
            if reg_m.get("authority_tier") in VALID_AUTHORITY_TIERS:
                tier = reg_m["authority_tier"]
            if reg_m.get("doc_type") in VALID_DOC_TYPES:
                doc_t = reg_m["doc_type"]

            title = str(reg_m.get("title") or fpath.stem.replace("_", " "))
            ext_id = str(reg_m.get("external_id") or fpath.stem[:28])
            if subdir_name == "papers":
                d_k = normalize_doi_key(ext_id)
                if d_k:
                    upgraded_papers.add(d_k)
                upgraded_papers.add(normalize_title_key(title))
                if reg_m.get("replaces_title"):
                    upgraded_papers.add(normalize_title_key(str(reg_m["replaces_title"])))
                # Strip PAPER_ZH_2025_venue_ prefix for title matching
                m_p = re.match(r"^PAPER_(?:ZH|EN)_\d{4}_[^_]+_(.+)\.pdf$", fname, re.I)
                if m_p:
                    upgraded_papers.add(normalize_title_key(m_p.group(1)))

            src_id = str(reg_m.get("source_id") or f"{subdir_name[:4].upper()}-{re.sub(r'[^A-Za-z0-9]+', '-', fpath.stem).strip('-').upper()[:32]}")
            src_url = str(reg_m.get("source_url") or f"local://curated/inbox/{subdir_name}/{fname}")
            disc: DisciplineType = (
                reg_m["discipline"]  # type: ignore[index]
                if reg_m.get("discipline") in VALID_DISCIPLINES
                else classify_six_discipline(title, ext_id, fname, def_disc)  # type: ignore[arg-type]
            )

            chunks_out: list[tuple[str, str, str]] = []
            if fpath.suffix.lower() == ".pdf":
                ok, _ = inspector.inspect_pdf(fpath, known_doi=ext_id, known_title=title)
                if not ok:
                    continue
                pages = extract_pdf_pages_markdown(fpath, extract_tables=True)
                chunks_out = chunk_paged_markdown(
                    pages,
                    default_section=title[:40],
                    target_chars=980,
                    max_chars=1480,
                    min_chars=120,
                    strip_references=(subdir_name == "papers"),
                )
            else:
                lines, is_blank = extract_docx_ordered_elements(fpath)
                if is_blank:
                    continue
                for sec, body in chunk_markdown_sections("\n\n".join(lines), default_section=title[:40], target_chars=950, min_chars=110):
                    chunks_out.append((sec, "", body))

            actual_pub = str(reg_m.get("actual_source_publication") or "").strip()
            reg_notes = str(reg_m.get("notes") or "").strip()
            ver_str = f"{actual_pub}公开文本（同案已授权{ext_id}）" if actual_pub else ""
            lic_note = f"人工拖入高价值全文补料资产；{reg_notes}" if (actual_pub and reg_notes) else "人工拖入高价值全文补料资产"

            for idx, (sec, pg_str, txt) in enumerate(chunks_out, 1):
                records.append({
                    "id": f"{src_id}-C{idx:04d}",
                    "source_id": src_id,
                    "external_id": ext_id,
                    "title": title,
                    "discipline": disc,
                    "doc_type": doc_t,
                    "authority_tier": tier,
                    "legal_status": legal_st,
                    "category": def_cat,
                    "topic": disc,
                    "publisher": str(reg_m.get("publisher") or "权威补充文献源"),
                    "published_at": str(reg_m.get("published_at") or "2024"),
                    "implemented_at": str(reg_m.get("implemented_at") or ""),
                    "version": ver_str,
                    "section": sec,
                    "page": pg_str,
                    "source_url": src_url,
                    "retrieved_at": _now_iso(),
                    "license_note": lic_note,
                    "record_kind": f"{subdir_name}_fulltext",
                    "language": detect_actual_language(txt),
                    "text": txt,
                })

            manifests.append({
                "source_id": src_id,
                "discipline": disc,
                "doc_type": doc_t,
                "authority_tier": tier,
                "category": def_cat,
                "title": title,
                "source_url": src_url,
                "access_type": f"supplement_{subdir_name}",
                "record_count": str(len(chunks_out)),
                "language": detect_actual_language("\n".join(c[-1] for c in chunks_out[:3])) if chunks_out else "zh",
                "external_id": ext_id,
                "status": "collected" if chunks_out else "empty",
                "notes": f"来自 data/inbox/{subdir_name}/ 自动识别入库",
            })

    return records, manifests, upgraded_patents, upgraded_papers


# ============================================================================
# Master Corpus Builder & Gate Validator
# ============================================================================


def build_curated_knowledge_base(project_root: Path) -> tuple[list[KnowledgeEntry], list[dict[str, str]], dict[str, Any]]:
    raw_root = project_root / "data" / "raw"
    inbox_root = project_root / "data" / "inbox"
    legacy_backup = raw_root / "legacy_seed_kb.jsonl"
    current_kb = project_root / "data" / "processed" / "knowledge_base.jsonl"
    if not legacy_backup.exists() and current_kb.exists():
        legacy_backup.parent.mkdir(parents=True, exist_ok=True)
        legacy_backup.write_bytes(current_kb.read_bytes())

    registry = load_expansion_registry(project_root)
    audit_tracker = HealthAuditTracker()
    inspector = SourceHealthInspector(audit_tracker)

    raw_records: list[dict[str, Any]] = []
    manifests: list[dict[str, str]] = []

    # 1. Lossless Decree 761 (63 articles) + CCAR-92 (189 articles)
    reg_recs, reg_mans = ingest_lossless_regulations(raw_root)
    raw_records.extend(reg_recs)
    manifests.extend(reg_mans)

    # 2. NDRC & State Council low-altitude policies & cases
    pol_recs, pol_mans = ingest_ndrc_and_gov_policies_cases(raw_root)
    raw_records.extend(pol_recs)
    manifests.extend(pol_mans)

    # 3. CAAC 4 Special Conditions (SC-21-002/003/004/006) + AP-21 + AC-92
    sc_recs, sc_mans = ingest_caac_special_conditions_and_airworthiness(raw_root, inspector, registry)
    raw_records.extend(sc_recs)
    manifests.extend(sc_mans)

    # 4. NASA UAM Reference Reports + Glenn Aeronautics
    nasa_recs, nasa_mans = ingest_nasa_technical_reports(raw_root, legacy_backup, inspector, registry)
    raw_records.extend(nasa_recs)
    manifests.extend(nasa_mans)

    # 5. PX4 Chinese Engineering Docs (untruncated, zero composite pollution)
    px4_recs, px4_man = ingest_px4_chinese_engineering_docs(raw_root)
    raw_records.extend(px4_recs)
    if px4_man:
        manifests.append(px4_man)

    # 6. Six-Discipline >=120 Standard LaTeX Formula & Criterion Cards
    card_recs, card_man = ingest_formula_design_cards(project_root)
    raw_records.extend(card_recs)
    if card_man:
        manifests.append(card_man)

    # 8. Fulltext Standards in data/inbox/standards/ (before GB catalog so matching shells are evicted!)
    std_recs, std_mans, fulltext_std_keys = ingest_fulltext_standards(inbox_root, inspector, registry)
    raw_records.extend(std_recs)
    manifests.extend(std_mans)

    # Legacy 30 GB Catalog Metadata (repaired & isolated as standard_catalog_meta T5)
    gb_recs, gb_man = ingest_curated_national_standard_catalog(legacy_backup, fulltext_std_keys, registry=registry)
    raw_records.extend(gb_recs)
    manifests.append(gb_man)

    # 9, 10, 11. Supplement dirs (policies/, papers/, handbooks/, patents_granted/) before summaries!
    sup_recs, sup_mans, up_patents, up_papers = ingest_inbox_supplement_dirs(inbox_root, inspector, registry)
    raw_records.extend(sup_recs)
    manifests.extend(sup_mans)

    # 7. Inbox Fulltext Reviews + 16 arXiv PDFs + Patent/Paper Summaries
    inbox_recs, inbox_mans = ingest_inbox_patents_and_reviews(
        inbox_root, inspector, registry, up_patents, up_papers
    )
    raw_records.extend(inbox_recs)
    manifests.extend(inbox_mans)

    # Low-altitude competition specs (SRC00552 & SRC00554; SRC00553 blacklisted)
    comp_recs, comp_mans = ingest_competition_specs(raw_root, inspector)
    raw_records.extend(comp_recs)
    manifests.extend(comp_mans)

    # Persist SourceHealthInspector audit report
    audit_path = project_root / "data" / "ingest_health_audit.json"
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_report = audit_tracker.to_report()
    audit_path.write_text(json.dumps(audit_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Assemble validated KnowledgeEntry objects
    entries: list[KnowledgeEntry] = []
    seen_ids: set[str] = set()
    seen_norm_texts: set[str] = set()

    for row in raw_records:
        doc_type = str(row.get("doc_type", ""))
        text = sanitize_unicode_and_formulas(row.get("text", "")).strip()
        if not text:
            continue
        # Short legal clauses & special conditions are 100% exempt from min-length filter (Sec 2.2 Engine 3 Rule 5!)
        is_exempt_clause = doc_type in {"law_regulation", "special_condition", "design_handbook_card"}
        if not is_exempt_clause and len(text) < 85:
            continue
        if not is_exempt_clause and is_bibliography_garbage(text):
            continue

        row["text"] = text
        row["section"] = clean_section_title(str(row.get("section") or ""), fallback=str(row.get("title") or "正文")[:40])
        # Deduplicate identical prose chunks ONLY across non-legal documents (two short legal clauses could share phrasing in different regs)
        norm_key = (
            f"{row.get('source_id')}:{row.get('section')}:{text}"
            if is_exempt_clause
            else re.sub(r"\s+", " ", text).casefold()
        )
        if norm_key in seen_norm_texts:
            continue

        entry = KnowledgeEntry.from_dict(row)
        if entry.id in seen_ids:
            continue
        seen_ids.add(entry.id)
        seen_norm_texts.add(norm_key)
        entries.append(entry)

    disc_counts = Counter(e.discipline for e in entries)
    tech_disc_counts = Counter(e.discipline for e in entries if e.doc_type != "standard_catalog_meta")
    doc_counts = Counter(e.doc_type for e in entries)
    tier_counts = Counter(e.authority_tier for e in entries)
    lang_counts = Counter(e.language for e in entries)
    zh_ratio = round(lang_counts["zh"] / max(1, len(entries)), 4)

    stats: dict[str, Any] = {
        "total_entries": len(entries),
        "unique_sources": len({e.source_id for e in entries}),
        "zh_entries": lang_counts["zh"],
        "en_entries": lang_counts["en"],
        "zh_ratio": zh_ratio,
        "disciplines_all": dict(sorted(disc_counts.items())),
        "disciplines_technical_non_catalog": dict(sorted(tech_disc_counts.items())),
        "doc_types": dict(sorted(doc_counts.items())),
        "authority_tiers": dict(sorted(tier_counts.items())),
        "health_audit_summary": audit_report["counts"],
    }
    return entries, manifests, stats


def validate_knowledge_base(entries: list[KnowledgeEntry]) -> dict[str, Any]:
    if len(entries) < 600:
        raise ValueError(f"Knowledge base has only {len(entries)} entries (required >= 600)")

    # 1. Zero PUA garbled characters
    pua_bad = [e.id for e in entries if _PUA_CHAR_RE.search(e.text)]
    if pua_bad:
        raise ValueError(f"PUA garbled characters detected in entries: {pua_bad[:5]}")

    # 1b. Zero academic [n] / [n-m] citations leaked into chunk section metadata
    sec_cit_bad = [e.id for e in entries if _SECTION_NUM_CIT_RE.search(e.section)]
    if sec_cit_bad:
        raise ValueError(f"Academic bracket citations detected in section field: {sec_cit_bad[:5]}")

    # 2. Zero bibliography garbage in non-legal entries
    bib_leaks = [
        e.id
        for e in entries
        if e.doc_type not in {"law_regulation", "special_condition"} and is_bibliography_garbage(e.text)
    ]
    if bib_leaks:
        raise ValueError(f"Bibliography garbage detected in entries: {bib_leaks[:5]}")

    # 3. Valid URI scheme contract (http://, https://, local://curated/)
    bad_uris = [
        e.id
        for e in entries
        if not e.source_url.startswith(("http://", "https://", "local://curated/"))
    ]
    if bad_uris:
        raise ValueError(f"Entries with invalid source_url scheme: {bad_uris[:5]}")

    # 4. Language truth consistency
    lang_mismatches = [
        e.id for e in entries if e.language != detect_actual_language(e.text)
    ]
    if lang_mismatches:
        raise ValueError(f"Language mislabeling detected: {lang_mismatches[:5]}")

    # 5. Six-discipline minimum technical slice threshold (>= 60 per discipline excluding standard_catalog_meta)
    tech_by_disc = Counter(e.discipline for e in entries if e.doc_type != "standard_catalog_meta")
    for req_disc in VALID_DISCIPLINES:
        if tech_by_disc[req_disc] < 60:
            raise ValueError(
                f"Discipline '{req_disc}' has only {tech_by_disc[req_disc]} non-catalog technical entries (required >= 60)"
            )

    # 6. Formula cards >= 120
    formula_cards = [e for e in entries if e.doc_type == "design_handbook_card"]
    if len(formula_cards) < 120:
        raise ValueError(f"Formula cards count is {len(formula_cards)} (required >= 120)")

    # 7. GB catalog metadata clean check (year suffix & pub_date <= impl_date)
    for e in entries:
        if e.doc_type == "standard_catalog_meta":
            if not re.search(r"-\d{4}$", e.external_id):
                raise ValueError(f"Truncated GB standard code in {e.id}: {e.external_id}")
            if e.published_at and e.implemented_at and e.published_at > e.implemented_at:
                raise ValueError(
                    f"Inverted publication/implementation dates in {e.id}: {e.published_at} > {e.implemented_at}"
                )

    zh_count = sum(1 for e in entries if e.language == "zh")
    return {
        "total": len(entries),
        "zh_ratio": round(zh_count / len(entries), 4),
        "disciplines_technical": dict(sorted(tech_by_disc.items())),
        "formula_cards": len(formula_cards),
        "authority_tiers": dict(sorted(Counter(e.authority_tier for e in entries).items())),
    }


def save_knowledge_base(
    entries: list[KnowledgeEntry],
    manifests: list[dict[str, str]],
    kb_path: Path,
    manifest_path: Path,
) -> None:
    kb_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_kb = kb_path.with_suffix(".jsonl.tmp")
    with tmp_kb.open("w", encoding="utf-8", newline="\n") as stream:
        for entry in entries:
            stream.write(json.dumps(entry.as_dict(), ensure_ascii=False) + "\n")
    tmp_kb.replace(kb_path)

    with manifest_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=SOURCE_MANIFEST_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(manifests)
