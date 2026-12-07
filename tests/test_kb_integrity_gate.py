from __future__ import annotations

from collections import Counter
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lowalt_qa.config import Settings
from lowalt_qa.ingest import _PUA_CHAR_RE, normalize_standard_key, validate_knowledge_base
from lowalt_qa.schemas import VALID_DISCIPLINES, detect_actual_language, load_knowledge


@pytest.fixture(scope="module")
def kb_entries():
    settings = Settings.from_env()
    assert settings.knowledge_path.is_file(), f"Missing rebuilt KB at {settings.knowledge_path}"
    return load_knowledge(settings.knowledge_path)


def test_lossless_regulations_and_sc(kb_entries) -> None:
    """Gate 2 RT-R2-P0-01 & RT-R3-P2-01/02: 761==63 articles, CCAR-92==189 articles, 4 CAAC SCs intact, 0 ' >  > ', 0 TOC noise."""
    # 1. Decree 761: all 63 unique articles including Art. 10 & Art. 62 (all 15 definitions)
    reg761 = [e for e in kb_entries if e.source_id == "REG-SC-761"]
    art761_set = set()
    for e in reg761:
        m = re.search(r"第[一二三四五六七八九十百零]+条", e.section + " " + e.text[:30])
        if m:
            art761_set.add(m.group(0))
    assert len(art761_set) == 63, f"Expected 63 unique articles in Decree 761, got {len(art761_set)}"
    assert "第十条" in art761_set
    assert "第六十二条" in art761_set
    art62_text = "\n".join(e.text for e in reg761 if "第六十二条" in e.section or "第六十二条" in e.text)
    for cn_num in ("一", "二", "三", "四", "五", "十", "十五"):
        assert re.search(rf"[（(]{cn_num}[）)]", art62_text), f"Missing subclause ({cn_num}) in Decree 761 Article 62"

    # 2. CCAR-92: all 189 unique articles including 92.301(b)生产许可证 and tail-clean 92.1103
    ccar92 = [e for e in kb_entries if e.source_id == "STD-CCAR-92"]
    art92_set = set()
    for e in ccar92:
        m = re.search(r"第\s*92\.\d+[A-Za-z]?\s*条", e.section + " " + e.text[:30])
        if m:
            art92_set.add(re.sub(r"\s+", "", m.group(0)))
    assert len(art92_set) == 189, f"Expected 189 unique articles in CCAR-92, got {len(art92_set)}"
    c301 = "\n".join(e.text for e in ccar92 if "第92.301条" in e.section or "第92.301条" in e.text)
    assert "生产许可证" in c301, "Missing 92.301(b) 生产许可证 in CCAR-92!"
    c1103 = "\n".join(e.text for e in ccar92 if "第92.1103条" in e.section or "第92.1103条" in e.text)
    assert "相关文档" not in c1103 and "相关解读" not in c1103, "HTML tail links leaked into CCAR-92 Art 92.1103!"

    # 3. Four CAAC Special Conditions (SC-21-002, SC-21-003, SC-21-004, SC-21-006) + AP-21 + AC-92
    by_src = defaultdict_list = {}
    for e in kb_entries:
        by_src.setdefault(e.source_id, []).append(e)
    for sc_id, code_prefix in (
        ("SC-21-002", "PEU."),
        ("SC-21-003", "TP."),
        ("SC-21-004", "AEC."),
        ("SC-21-006", "VHS."),
    ):
        chunks = by_src.get(sc_id, [])
        assert len(chunks) >= 50, f"Special Condition {sc_id} has too few chunks: {len(chunks)}"
        assert any("总述" in c.section for c in chunks), f"Missing aircraft feature preamble in {sc_id}"
        assert any(code_prefix in c.text for c in chunks), f"Missing {code_prefix} clauses in {sc_id}"

    # Appendix VHS.A.* present & blank AAC-267 skipped
    sc006_all = "\n".join(c.text for c in by_src["SC-21-006"])
    assert "VHS.A.1" in sc006_all
    assert not any("AAC-267" in e.text for e in kb_entries)
    assert "AP-21-AA-2022-71" in by_src
    assert "AC-92-AA-2024-02" in by_src

    # 4. Zero double-arrow section path & zero TOC dotted lines
    for e in kb_entries:
        assert " >  > " not in e.section, f"Double arrow in {e.id}: {e.section}"
        assert not re.search(r"\.{5,}\s*\d+\s*$", e.text), f"TOC dotted line leaked into {e.id}"


def test_registry_and_dedup(kb_entries) -> None:
    """Gate 2 RT-R2-P1-02: Health audit isolates 4 duplicate PDFs, fragments, 0-page/scan files; 27 Manifest A items verified."""
    audit_path = ROOT / "data" / "ingest_health_audit.json"
    dl_path = ROOT / "data" / "open_corpus_download_manifest.json"
    reg_path = ROOT / "data" / "curated" / "expansion_registry.json"
    assert audit_path.is_file()
    assert dl_path.is_file()
    assert reg_path.is_file()

    dl = json.loads(dl_path.read_text(encoding="utf-8"))
    assert dl["manifest_a_verified_items"] == 27
    assert dl["failed_count"] == 0

    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    assert audit["counts"]["rejected_fragments"] >= 1
    chang_fulltext_ok = any(
        e.source_id == "PAPER-10-1016-J-ROBOT-2023-104533" and e.record_kind == "paper_fulltext"
        for e in kb_entries
    )
    if chang_fulltext_ok:
        assert audit["counts"]["rejected_corrupt_or_empty"] == 0
    else:
        assert audit["counts"]["rejected_corrupt_or_empty"] >= 1
    assert audit["counts"]["rejected_scan_no_text"] >= 1
    assert audit["counts"]["isolated_duplicates"] >= 4
    assert audit["counts"]["skipped_blank_forms"] >= 1

    # Verify MH/T 1069-2018 fulltext standard is ingested
    assert any(normalize_standard_key(e.external_id) == "MHT10692018" and e.doc_type == "technical_standard" for e in kb_entries)


def test_gb_metadata_clean(kb_entries) -> None:
    """Gate 2 RT-R2-P2-01: All GB catalog records have -YYYY year suffix, pub <= impl, and evict on fulltext match."""
    gb_meta = [e for e in kb_entries if e.doc_type == "standard_catalog_meta"]
    fulltext_std_keys = {
        normalize_standard_key(e.external_id)
        for e in kb_entries
        if e.doc_type == "technical_standard"
    }
    meta_keys = {normalize_standard_key(e.external_id) for e in gb_meta}
    assert not (meta_keys & fulltext_std_keys), "Catalog meta should be evicted when fulltext standard is ingested"
    assert 0 < len(gb_meta) <= 30
    assert len(gb_meta) + len(
        fulltext_std_keys & {"GBT389972020", "GBT380582019", "GB425902023", "GBT447172024", "GB467502025", "GB467612025", "GBT464602025"}
    ) == 30
    for e in gb_meta:
        assert e.authority_tier == "T5_ungranted_patent_competition_community"
        assert re.search(r"-\d{4}$", e.external_id), f"Truncated standard code in {e.id}: {e.external_id}"
        if e.published_at and e.implemented_at:
            assert e.published_at <= e.implemented_at, f"Date inversion in {e.id}: {e.published_at} > {e.implemented_at}"
    ext_ids = {e.external_id for e in gb_meta}
    assert "GB/T 47827.1-2026" in ext_ids


def test_six_disciplines_formulas_pua_and_language_truth(kb_entries) -> None:
    """Gate 2 RT-R1-P0-01/03/04: >=60 slices/discipline, >=120 formula cards, PUA==0, language mislabeling==0, PX4 zero composite leak."""
    val = validate_knowledge_base(kb_entries)
    assert val["formula_cards"] >= 120

    tech_counts = Counter(e.discipline for e in kb_entries if e.doc_type != "standard_catalog_meta")
    for d in VALID_DISCIPLINES:
        assert tech_counts[d] >= 60, f"Discipline {d} has only {tech_counts[d]} slices"

    # Formula cards must contain standard LaTeX $$...$$
    cards = [e for e in kb_entries if e.doc_type == "design_handbook_card"]
    assert all("$$" in c.text for c in cards)

    # Zero PUA & Zero language mismatch & 100% PDF page retention on academic/NASA PDFs
    for e in kb_entries:
        assert not _PUA_CHAR_RE.search(e.text), f"PUA char in {e.id}"
        assert e.language == detect_actual_language(e.text), f"Lang mismatch in {e.id}"
        if e.record_kind in {"paper_fulltext", "nasa_technical_report", "standard_fulltext"} and "DOCX" not in e.license_note:
            assert e.page != "", f"Missing PDF page number in {e.id}"
        if e.source_id == "TECH-PX4-ZH":
            assert e.discipline in {"flight_control_nav", "propulsion_energy"}, f"PX4 leaked into {e.discipline}"


def test_v21_corpus_purification_gates() -> None:
    import json
    import re
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    kb_path = root / "data" / "processed" / "knowledge_base.jsonl"
    assert kb_path.is_file(), "Rebuilt knowledge_base.jsonl must exist"
    rows = [json.loads(ln) for ln in kb_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

    # 1. CAAC page headers stripped
    pg_re = re.compile(r"第\s*\d+\s*页\s*/?\s*共\s*\d+\s*页")
    assert sum(1 for r in rows if pg_re.search(r["text"])) == 0

    # 2. CN110513217A classified as pending_application_A (not B/granted!)
    cn_rows = [r for r in rows if "110513217" in r["id"] or "110513217" in r.get("external_id", "")]
    assert cn_rows and all(r["legal_status"] == "pending_application_A" and r["authority_tier"] == "T5_ungranted_patent_competition_community" for r in cn_rows)

    # 3. PX4 flashing/gdb/wiring/bootloader URL noise removed while legitimate docs preserved
    px4 = [r for r in rows if r["source_id"] == "TECH-PX4-ZH"]
    url_noise_re = re.compile(r"bootloader|flashing|gdb|profiler|wiring|console|shell|porting|serial_mapping|dronecan/lights|dronecan/px4/cannode/fw|rtk/gps|m8n/gps|agam/florange", re.I)
    text_noise_re = re.compile(r"make\s+px4_fmu|st-flash|canbootloader|刷写固件|烧录固件", re.I)
    assert [
        r["id"] for r in px4
        if url_noise_re.search(r.get("source_url", "")) or text_noise_re.search(r.get("text", ""))
    ] == []
    assert any("LNDMC_ROT_MAX" in r["text"] for r in px4)

    # 4. NASA BGA registry parity (5/5) & propeller_thrust mapped to propulsion_energy
    bga = [r for r in rows if r["source_id"] == "NASA-GLENN-BGA"]
    assert len(bga) >= 5
    prop_bga = [r for r in bga if "propeller" in r.get("source_url", "")]
    assert prop_bga and all(r["discipline"] == "propulsion_energy" for r in prop_bga)

    # 5. All 6 disciplines populated >= 60 non-catalog chunks
    from collections import Counter
    non_cat = Counter(r["discipline"] for r in rows if r.get("doc_type") != "standard_catalog_meta")
    assert len(non_cat) == 6 and all(cnt >= 60 for cnt in non_cat.values()), dict(non_cat)


def test_workflows_chunk_regex_covers_all_kb_ids(kb_entries) -> None:
    """GT2-R2-P1-02: 100% of all KB chunk IDs must match workflows bracketed and bare citation regexes."""
    from lowalt_qa.workflows import _BARE_CHUNK_ID_RE, _BRACKETED_CITATION_RE

    missed_bracket: list[str] = []
    missed_bare: list[str] = []
    for e in kb_entries:
        b_matches = [next(g for g in m if g) for m in _BRACKETED_CITATION_RE.findall(f"[{e.id}]")]
        if b_matches != [e.id]:
            missed_bracket.append(e.id)
        if _BARE_CHUNK_ID_RE.findall(f"依据 {e.id} 条款") != [e.id]:
            missed_bare.append(e.id)

    assert missed_bracket == [], f"Bracket regex missed {len(missed_bracket)} KB IDs: {missed_bracket[:5]}"
    assert missed_bare == [], f"Bare regex missed {len(missed_bare)} KB IDs: {missed_bare[:5]}"


def test_gate2_zero_section_bracket_citations_and_manifest_parity(kb_entries) -> None:
    """Gate 2 P0+P2: Zero [n]/[n-m] academic citations in section metadata and CN112520024A/CN108190000A parity."""
    sec_cit_re = re.compile(r"\[\s*\d+(?:\s*[-–—,，]\s*\d+)*\s*\]")
    bad_secs = [(e.id, e.section) for e in kb_entries if sec_cit_re.search(e.section or "")]
    assert bad_secs == [], f"Found {len(bad_secs)} KB sections with bracket citations: {bad_secs[:5]}"

    by_src = {
        src: [e for e in kb_entries if e.source_id == src]
        for src in ("PAT-CN112520024B", "PAT-CN108190000B")
    }
    assert by_src["PAT-CN112520024B"] and all("CN112520024A" in e.license_note and "CN112520024A" in e.version for e in by_src["PAT-CN112520024B"])
    assert by_src["PAT-CN108190000B"] and all("CN108190000A" in e.license_note and "CN108190000A" in e.version for e in by_src["PAT-CN108190000B"])

    manifest_text = (ROOT / "docs" / "kb_expansion_manifest.md").read_text(encoding="utf-8")
    assert "CN112520024A" in manifest_text and "CN108190000A" in manifest_text
    reg = json.loads((ROOT / "data" / "curated" / "expansion_registry.json").read_text(encoding="utf-8"))
    ef = reg["exact_files"]
    assert ef["PAT_CN112520024B_一种倾转翼无人机.pdf"]["actual_source_publication"] == "CN112520024A"
    assert ef["PAT_CN108190000B_碳纤维复合材料无人机多墙式机翼.pdf"]["actual_source_publication"] == "CN108190000A"
