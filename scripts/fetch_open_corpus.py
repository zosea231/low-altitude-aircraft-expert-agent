from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import time
import zipfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import httpx
import pymupdf as fitz

ROOT = Path(__file__).resolve().parents[1]

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/pdf,application/octet-stream,*/*;q=0.9",
    "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
}


@dataclass(frozen=True)
class DownloadSpec:
    manifest_id: str
    group: str
    discipline: str
    authority_tier: str
    title: str
    url: str
    dest_rel: str
    expected_kind: Literal["pdf", "docx", "html"]


# Manifest A: 27 open authoritative items (AUTO-AIRW-04 has 2 DOCX files; AUTO-NASA-03 has multi-page Glenn BGA HTML)
MANIFEST_A_PRIMARY_SPECS: tuple[DownloadSpec, ...] = (
    # A1: Chinese Gov Regulation & CAAC Special Conditions / Airworthiness Standards (8 items)
    DownloadSpec(
        manifest_id="AUTO-REG-01",
        group="A1",
        discipline="airworthiness_compliance",
        authority_tier="T1_mandatory_law_reg",
        title="无人驾驶航空器飞行管理暂行条例（国务院、中央军委令第761号）",
        url="https://www.gov.cn/zhengce/content/202306/content_6888799.htm",
        dest_rel="data/raw/gov/reg_761.html",
        expected_kind="html",
    ),
    DownloadSpec(
        manifest_id="AUTO-AIRW-01",
        group="A1",
        discipline="airworthiness_compliance",
        authority_tier="T2_airworthiness_sc_mandatory_gb",
        title="亿航EH216-S型无人驾驶航空器系统专用条件（SC-21-002）",
        url="https://www.caac.gov.cn/PHONE/XXGK_17/XXGK/BZGF/ZYTJHHM/202202/P020220222611863596239.pdf",
        dest_rel="data/raw/caac_sc/SC-21-002_EH216-S_专用条件.pdf",
        expected_kind="pdf",
    ),
    DownloadSpec(
        manifest_id="AUTO-AIRW-02",
        group="A1",
        discipline="airworthiness_compliance",
        authority_tier="T2_airworthiness_sc_mandatory_gb",
        title="TP500型无人驾驶航空器系统专用条件（SC-21-003）",
        url="https://www.caac.gov.cn/PHONE/XXGK_17/XXGK/BZGF/ZYTJHHM/202312/P020231208581302428343.pdf",
        dest_rel="data/raw/caac_sc/SC-21-003_TP500_专用条件.pdf",
        expected_kind="pdf",
    ),
    DownloadSpec(
        manifest_id="AUTO-AIRW-03",
        group="A1",
        discipline="airworthiness_compliance",
        authority_tier="T2_airworthiness_sc_mandatory_gb",
        title="V2000CG型无人驾驶航空器系统专用条件（SC-21-004）",
        url="http://www.caac.gov.cn/PHONE/XXGK_17/XXGK/BZGF/ZYTJHHM/202312/P020231208580548172121.pdf",
        dest_rel="data/raw/caac_sc/SC-21-004_V2000CG_专用条件.pdf",
        expected_kind="pdf",
    ),
    DownloadSpec(
        manifest_id="AUTO-AIRW-04",
        group="A1",
        discipline="airworthiness_compliance",
        authority_tier="T2_airworthiness_sc_mandatory_gb",
        title="沃飞AE200-100型电动垂直起降航空器专用条件征求意见稿（SC-21-006 附件1）",
        url="https://www.caac.gov.cn/PHONE/HDJL/YJZJ/202312/P020231201323470753292.docx",
        dest_rel="data/raw/caac_sc/SC-21-006_AE200-100_专用条件征求意见稿.docx",
        expected_kind="docx",
    ),
    DownloadSpec(
        manifest_id="AUTO-AIRW-04-ATT2",
        group="A1",
        discipline="airworthiness_compliance",
        authority_tier="T2_airworthiness_sc_mandatory_gb",
        title="沃飞AE200-100型电动垂直起降航空器专用条件编制说明/附件2（SC-21-006 附件2）",
        url="https://www.caac.gov.cn/PHONE/HDJL/YJZJ/202312/P020231201317653596621.docx",
        dest_rel="data/raw/caac_sc/SC-21-006_AE200-100_专用条件编制说明.docx",
        expected_kind="docx",
    ),
    DownloadSpec(
        manifest_id="AUTO-AIRW-05",
        group="A1",
        discipline="airworthiness_compliance",
        authority_tier="T2_airworthiness_sc_mandatory_gb",
        title="民用无人驾驶航空器系统适航审定管理程序（AP-21-AA-2022-71）",
        url="http://www.caac.gov.cn/XXGK/XXGK/GFXWJ/202302/P020230213509928643135.pdf",
        dest_rel="data/raw/caac_sc/AP-21-AA-2022-71_适航审定管理程序.pdf",
        expected_kind="pdf",
    ),
    DownloadSpec(
        manifest_id="AUTO-AIRW-06",
        group="A1",
        discipline="airworthiness_compliance",
        authority_tier="T2_airworthiness_sc_mandatory_gb",
        title="中型民用无人驾驶航空器系统适航标准及符合性指导材料（试行）（AC-92-AA-2024-02）",
        url="https://www.caac.gov.cn/XXGK/XXGK/GFXWJ/202408/P020240807518082185594.pdf",
        dest_rel="data/raw/caac_sc/AC-92-AA-2024-02_中型无人机适航标准试行.pdf",
        expected_kind="pdf",
    ),
    DownloadSpec(
        manifest_id="AUTO-AIRW-07",
        group="A1",
        discipline="airworthiness_compliance",
        authority_tier="T3_recommended_std_handbook",
        title="无人驾驶航空器系统作业飞行技术规范（MH/T 1069-2018）",
        url="http://www.caac.gov.cn/PHONE/XXGK_17/XXGK/BZGF/HYBZ/201904/P020240719361941543191.pdf",
        dest_rel="data/inbox/standards/STD_MHT_1069-2018_无人驾驶航空器系统作业飞行技术规范.pdf",
        expected_kind="pdf",
    ),
    # A2: NASA Technical Reports & Aerodynamics Guide (3 items)
    DownloadSpec(
        manifest_id="AUTO-NASA-01",
        group="A2",
        discipline="overall_design",
        authority_tier="T3_recommended_std_handbook",
        title="Concept Vehicles for VTOL Air Taxi Operations (Johnson, Silva, Solis, NASA 2018)",
        url="https://rotorcraft.arc.nasa.gov/Publications/files/Johnson_Silva_ARF2018.pdf",
        dest_rel="data/raw/nasa/NASA_2018_Johnson_Silva_VTOL_Concept_Vehicles.pdf",
        expected_kind="pdf",
    ),
    DownloadSpec(
        manifest_id="AUTO-NASA-02",
        group="A2",
        discipline="overall_design",
        authority_tier="T3_recommended_std_handbook",
        title="NASA Concept Vehicles and the Engineering Development of Urban Air Mobility (20210026170)",
        url="https://ntrs.nasa.gov/api/citations/20210026170/downloads/1521_Johnson%20%26%20Silva_122721%20.pdf",
        dest_rel="data/raw/nasa/NASA_2021_UAM_Engineering_Development_20210026170.pdf",
        expected_kind="pdf",
    ),
    DownloadSpec(
        manifest_id="AUTO-NASA-03",
        group="A2",
        discipline="aerodynamics",
        authority_tier="T3_recommended_std_handbook",
        title="NASA Glenn Beginner's Guide to Aeronautics — Lift Equation & Aerodynamics",
        url="https://www1.grc.nasa.gov/beginners-guide-to-aeronautics/lift-equation/",
        dest_rel="data/raw/nasa/bga_html/lift_equation.html",
        expected_kind="html",
    ),
    # A3: 16 Open-Access arXiv Fulltext Papers across 6 Disciplines
    DownloadSpec(
        manifest_id="AUTO-ARXIV-01",
        group="A3",
        discipline="overall_design",
        authority_tier="T4_peer_reviewed_paper_granted_patent",
        title="Large-scale multidisciplinary design optimization of the NASA lift-plus-cruise concept using a novel aircraft design framework",
        url="https://arxiv.org/pdf/2304.14889.pdf",
        dest_rel="data/inbox/fulltext/ARXIV_2304.14889_NASA_LiftPlusCruise_MDO.pdf",
        expected_kind="pdf",
    ),
    DownloadSpec(
        manifest_id="AUTO-ARXIV-02",
        group="A3",
        discipline="overall_design",
        authority_tier="T4_peer_reviewed_paper_granted_patent",
        title="Future Pathways for eVTOLs: A Design Optimization Perspective",
        url="https://arxiv.org/pdf/2412.18078.pdf",
        dest_rel="data/inbox/fulltext/ARXIV_2412.18078_Future_Pathways_eVTOL_Optimization.pdf",
        expected_kind="pdf",
    ),
    DownloadSpec(
        manifest_id="AUTO-ARXIV-03",
        group="A3",
        discipline="overall_design",
        authority_tier="T4_peer_reviewed_paper_granted_patent",
        title="Battery-Electric Powertrain System Design for the HorizonUAM Multirotor Air Taxi Concept",
        url="https://arxiv.org/pdf/2309.10631.pdf",
        dest_rel="data/inbox/fulltext/ARXIV_2309.10631_HorizonUAM_Multirotor_Powertrain_Sizing.pdf",
        expected_kind="pdf",
    ),
    DownloadSpec(
        manifest_id="AUTO-ARXIV-04",
        group="A3",
        discipline="aerodynamics",
        authority_tier="T4_peer_reviewed_paper_granted_patent",
        title="Wind Tunnel Testing and Aerodynamic Characterization of a QuadPlane Uncrewed Aircraft System",
        url="https://arxiv.org/pdf/2301.12316.pdf",
        dest_rel="data/inbox/fulltext/ARXIV_2301.12316_QuadPlane_Wind_Tunnel_Aerodynamics.pdf",
        expected_kind="pdf",
    ),
    DownloadSpec(
        manifest_id="AUTO-ARXIV-05",
        group="A3",
        discipline="aerodynamics",
        authority_tier="T4_peer_reviewed_paper_granted_patent",
        title="Design Optimization of eVTOL Propellers using a Viscous-Extension Discrete Vortex Method",
        url="https://arxiv.org/pdf/2604.16501.pdf",
        dest_rel="data/inbox/fulltext/ARXIV_2604.16501_eVTOL_Propeller_Optimization.pdf",
        expected_kind="pdf",
    ),
    DownloadSpec(
        manifest_id="AUTO-ARXIV-06",
        group="A3",
        discipline="aerodynamics",
        authority_tier="T4_peer_reviewed_paper_granted_patent",
        title="Bioinspired Drone Rotors for Reduced Aeroacoustic Noise and Improved Efficiency",
        url="https://arxiv.org/pdf/2501.01577.pdf",
        dest_rel="data/inbox/fulltext/ARXIV_2501.01577_Drone_Rotor_Aeroacoustic_Noise.pdf",
        expected_kind="pdf",
    ),
    DownloadSpec(
        manifest_id="AUTO-ARXIV-07",
        group="A3",
        discipline="aerodynamics",
        authority_tier="T4_peer_reviewed_paper_granted_patent",
        title="Shielding of rotor noise by plates and wings",
        url="https://arxiv.org/pdf/2202.13936.pdf",
        dest_rel="data/inbox/fulltext/ARXIV_2202.13936_Rotor_Noise_Shielding_Wings.pdf",
        expected_kind="pdf",
    ),
    DownloadSpec(
        manifest_id="AUTO-ARXIV-08",
        group="A3",
        discipline="structure_materials",
        authority_tier="T4_peer_reviewed_paper_granted_patent",
        title="A comparative study of uncertainty quantification methods in gust response analysis of a Lift-Plus-Cruise eVTOL aircraft wing",
        url="https://arxiv.org/pdf/2501.03964.pdf",
        dest_rel="data/inbox/fulltext/ARXIV_2501.03964_eVTOL_Wing_Gust_Response.pdf",
        expected_kind="pdf",
    ),
    DownloadSpec(
        manifest_id="AUTO-ARXIV-09",
        group="A3",
        discipline="structure_materials",
        authority_tier="T4_peer_reviewed_paper_granted_patent",
        title="A failure mode dependent continuum damage model for laminated composites with optimized model parameters: Application to curved beams",
        url="https://arxiv.org/pdf/2509.19051.pdf",
        dest_rel="data/inbox/fulltext/ARXIV_2509.19051_Laminated_Composite_Beam_Damage.pdf",
        expected_kind="pdf",
    ),
    DownloadSpec(
        manifest_id="AUTO-ARXIV-10",
        group="A3",
        discipline="structure_materials",
        authority_tier="T4_peer_reviewed_paper_granted_patent",
        title="Lift augmentation by incorporating bend twist coupled composites in flapping wing",
        url="https://arxiv.org/pdf/2505.23372.pdf",
        dest_rel="data/inbox/fulltext/ARXIV_2505.23372_Bend_Twist_Coupled_Composites_Wing.pdf",
        expected_kind="pdf",
    ),
    DownloadSpec(
        manifest_id="AUTO-ARXIV-11",
        group="A3",
        discipline="propulsion_energy",
        authority_tier="T4_peer_reviewed_paper_granted_patent",
        title="Thermo-mechanical level-set topology optimization of a load carrying battery pack for electric aircraft",
        url="https://arxiv.org/pdf/2307.16521.pdf",
        dest_rel="data/inbox/fulltext/ARXIV_2307.16521_Load_Carrying_Battery_Pack_Thermo_Mech.pdf",
        expected_kind="pdf",
    ),
    DownloadSpec(
        manifest_id="AUTO-ARXIV-12",
        group="A3",
        discipline="propulsion_energy",
        authority_tier="T4_peer_reviewed_paper_granted_patent",
        title="System-level thermal and electrical modeling of battery systems for electric aircraft design",
        url="https://arxiv.org/pdf/2408.16494.pdf",
        dest_rel="data/inbox/fulltext/ARXIV_2408.16494_Electric_Aircraft_Battery_Thermal_Model.pdf",
        expected_kind="pdf",
    ),
    DownloadSpec(
        manifest_id="AUTO-ARXIV-13",
        group="A3",
        discipline="propulsion_energy",
        authority_tier="T4_peer_reviewed_paper_granted_patent",
        title="Universal Battery Performance and Degradation Model for Electric Aircraft",
        url="https://arxiv.org/pdf/2008.01527.pdf",
        dest_rel="data/inbox/fulltext/ARXIV_2008.01527_Electric_Aircraft_Battery_Degradation.pdf",
        expected_kind="pdf",
    ),
    DownloadSpec(
        manifest_id="AUTO-ARXIV-14",
        group="A3",
        discipline="flight_control_nav",
        authority_tier="T4_peer_reviewed_paper_granted_patent",
        title="Incremental Nonlinear Fault-Tolerant Control of a Quadrotor with Complete Loss of Two Opposing Rotors",
        url="https://arxiv.org/pdf/2002.07837.pdf",
        dest_rel="data/inbox/fulltext/ARXIV_2002.07837_Quadrotor_INDI_Fault_Tolerant_Control.pdf",
        expected_kind="pdf",
    ),
    DownloadSpec(
        manifest_id="AUTO-ARXIV-15",
        group="A3",
        discipline="flight_control_nav",
        authority_tier="T4_peer_reviewed_paper_granted_patent",
        title="Quad-cone-rotor: A Novel Tilt Quadrotor with Severe-fault-tolerant Ability",
        url="https://arxiv.org/pdf/2108.08520.pdf",
        dest_rel="data/inbox/fulltext/ARXIV_2108.08520_Tilt_Quadrotor_Fault_Tolerant.pdf",
        expected_kind="pdf",
    ),
    DownloadSpec(
        manifest_id="AUTO-ARXIV-16",
        group="A3",
        discipline="flight_control_nav",
        authority_tier="T4_peer_reviewed_paper_granted_patent",
        title="Long Distance GNSS-Denied Visual Inertial Navigation for Autonomous Fixed Wing Unmanned Air Vehicles: SO(3) Manifold Filter based on Virtual Vision Sensor",
        url="https://arxiv.org/pdf/2303.03804.pdf",
        dest_rel="data/inbox/fulltext/ARXIV_2303.03804_GNSS_Denied_Visual_Inertial_Navigation_UAV.pdf",
        expected_kind="pdf",
    ),
)

# Extra NASA Glenn BGA pages bundled under AUTO-NASA-03 (only active HTTP 200 pages)
NASA_BGA_EXTRA_PAGES: tuple[tuple[str, str], ...] = (
    ("https://www1.grc.nasa.gov/beginners-guide-to-aeronautics/what-is-lift/", "data/raw/nasa/bga_html/what_is_lift.html"),
    ("https://www1.grc.nasa.gov/beginners-guide-to-aeronautics/bernoulli-and-newton/", "data/raw/nasa/bga_html/bernoulli_and_newton.html"),
    ("https://www1.grc.nasa.gov/beginners-guide-to-aeronautics/drag-equation/", "data/raw/nasa/bga_html/drag_equation.html"),
    ("https://www1.grc.nasa.gov/beginners-guide-to-aeronautics/propeller-thrust/", "data/raw/nasa/bga_html/propeller_thrust.html"),
)


class DualRouteVerifiedDownloader:
    """Domain-aware dual-route downloader (domestic gov direct-first, international proxy-first) with strict magic verification."""

    @staticmethod
    def verify_bytes(data: bytes, expected_kind: Literal["pdf", "docx", "html"]) -> dict[str, Any]:
        if expected_kind == "pdf":
            if not data.startswith(b"%PDF-"):
                raise ValueError(f"PDF magic mismatch (got {data[:20]!r}, likely WAF HTML page)")
            with fitz.open(stream=data, filetype="pdf") as doc:
                if len(doc) == 0:
                    raise ValueError("Zero-page corrupt PDF")
                return {"magic": "%PDF-", "page_count": len(doc)}
        if expected_kind == "docx":
            if not data.startswith(b"PK\x03\x04"):
                raise ValueError(f"DOCX ZIP magic mismatch (got {data[:20]!r})")
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                if "word/document.xml" not in zf.namelist():
                    raise ValueError("Invalid DOCX missing word/document.xml")
                return {"magic": "PK\\x03\\x04", "xml_entries": len(zf.namelist())}
        if expected_kind == "html":
            head_low = data[:1200].lower()
            if len(data) < 1500 or b"<title>403" in head_low or b"access denied" in head_low:
                raise ValueError(f"HTML response blocked or truncated (len={len(data)})")
            return {"magic": "HTML_OK", "byte_len": len(data)}
        raise ValueError(f"Unknown expected_kind: {expected_kind}")

    @classmethod
    def download_verified_asset(
        cls,
        url: str,
        dest_path: Path,
        expected_kind: Literal["pdf", "docx", "html"],
        *,
        force: bool = False,
    ) -> dict[str, Any]:
        if not force and dest_path.is_file() and dest_path.stat().st_size > 1500:
            try:
                existing = dest_path.read_bytes()
                meta = cls.verify_bytes(existing, expected_kind)
                return {
                    "status": "cached_verified",
                    "route_used": "local_cache",
                    "bytes": len(existing),
                    "sha256": hashlib.sha256(existing).hexdigest(),
                    **meta,
                }
            except Exception:
                pass

        url_low = url.lower()
        is_domestic_gov = any(d in url_low for d in (".gov.cn", ".caac.gov.cn", ".mot.gov.cn"))
        route_order = [False, True] if is_domestic_gov else [True, False]
        errors: list[str] = []

        for use_proxy in route_order:
            route_name = "proxy_env(trust_env=True)" if use_proxy else "direct(trust_env=False)"
            for attempt in range(1, 3):
                try:
                    with httpx.Client(
                        trust_env=use_proxy,
                        follow_redirects=True,
                        timeout=45.0,
                        headers=HEADERS,
                    ) as client:
                        resp = client.get(url)
                        resp.raise_for_status()
                        data = resp.content
                        if expected_kind == "html":
                            # Normalize HTML encoding to UTF-8 text cleanly
                            enc = resp.encoding
                            if not enc or enc.lower() in {"iso-8859-1", "latin-1"}:
                                enc = "utf-8"
                            decoded = data.decode(enc, errors="replace")
                            data = decoded.encode("utf-8")
                        meta = cls.verify_bytes(data, expected_kind)
                        dest_path.parent.mkdir(parents=True, exist_ok=True)
                        tmp = dest_path.with_suffix(dest_path.suffix + ".part")
                        tmp.write_bytes(data)
                        tmp.replace(dest_path)
                        return {
                            "status": "downloaded_verified",
                            "route_used": route_name,
                            "bytes": len(data),
                            "sha256": hashlib.sha256(data).hexdigest(),
                            **meta,
                        }
                except Exception as exc:
                    errors.append(f"{route_name}#try{attempt}: {exc}")
                    time.sleep(0.6 * attempt)

        raise RuntimeError(f"All routes failed for {url} -> {' | '.join(errors)}")


def download_verified_asset(
    url: str,
    dest_path: Path,
    expected_kind: Literal["pdf", "docx", "html"],
) -> Path:
    DualRouteVerifiedDownloader.download_verified_asset(url, dest_path, expected_kind)
    return dest_path


def run_fetch_all(*, force: bool = False) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []

    print(f">>> Starting DualRouteVerifiedDownloader for {len(MANIFEST_A_PRIMARY_SPECS)} primary files (27 Manifest A items)...")
    for idx, spec in enumerate(MANIFEST_A_PRIMARY_SPECS, 1):
        dest = ROOT / spec.dest_rel
        t0 = time.perf_counter()
        try:
            info = DualRouteVerifiedDownloader.download_verified_asset(
                spec.url, dest, spec.expected_kind, force=force
            )
            elapsed = round(time.perf_counter() - t0, 2)
            row = {
                **asdict(spec),
                **info,
                "elapsed_sec": elapsed,
            }
            records.append(row)
            print(
                f"  [{idx:02d}/{len(MANIFEST_A_PRIMARY_SPECS)}] OK {spec.manifest_id:17s} | "
                f"{info['magic']:10s} | {info['bytes'] // 1024:6d} KB | {info['route_used']} -> {spec.dest_rel}"
            )
        except Exception as exc:
            err_row = {**asdict(spec), "status": "failed", "error": str(exc)}
            records.append(err_row)
            failed.append(err_row)
            print(f"  [{idx:02d}/{len(MANIFEST_A_PRIMARY_SPECS)}] FAIL {spec.manifest_id}: {exc}", file=sys.stderr)

    bga_extra_results: list[dict[str, Any]] = []
    for extra_url, extra_rel in NASA_BGA_EXTRA_PAGES:
        try:
            info = DualRouteVerifiedDownloader.download_verified_asset(
                extra_url, ROOT / extra_rel, "html", force=force
            )
            bga_extra_results.append({"url": extra_url, "dest_rel": extra_rel, **info})
        except Exception as exc:
            bga_extra_results.append({"url": extra_url, "dest_rel": extra_rel, "status": "failed", "error": str(exc)})

    unique_manifest_ids_ok = sorted({
        r["manifest_id"].replace("-ATT2", "")
        for r in records
        if r.get("status") in {"downloaded_verified", "cached_verified"}
    })
    # Ensure AUTO-AIRW-04 counts as ok only if both attachments succeeded
    att2_ok = any(
        r["manifest_id"] == "AUTO-AIRW-04-ATT2" and r.get("status") in {"downloaded_verified", "cached_verified"}
        for r in records
    )
    att1_ok = any(
        r["manifest_id"] == "AUTO-AIRW-04" and r.get("status") in {"downloaded_verified", "cached_verified"}
        for r in records
    )
    if not (att1_ok and att2_ok) and "AUTO-AIRW-04" in unique_manifest_ids_ok:
        unique_manifest_ids_ok.remove("AUTO-AIRW-04")

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "manifest_a_target_items": 27,
        "manifest_a_verified_items": len(unique_manifest_ids_ok),
        "primary_files_total": len(MANIFEST_A_PRIMARY_SPECS),
        "primary_files_verified": len(MANIFEST_A_PRIMARY_SPECS) - len(failed),
        "nasa_bga_extra_pages_verified": sum(1 for x in bga_extra_results if "verified" in str(x.get("status"))),
        "failed_count": len(failed),
        "records": records,
        "nasa_bga_extra": bga_extra_results,
    }
    audit_out = ROOT / "data" / "open_corpus_download_manifest.json"
    audit_out.parent.mkdir(parents=True, exist_ok=True)
    audit_out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"\n>>> Download audit saved to {audit_out}: "
        f"{report['manifest_a_verified_items']}/27 Manifest A items verified ({report['primary_files_verified']}/{report['primary_files_total']} files)."
    )
    if failed:
        raise RuntimeError(f"{len(failed)} primary files failed verification!")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch and magic-verify all 27 open authoritative corpus items in Manifest A")
    parser.add_argument("--force", action="store_true", help="Re-download even if verified file already exists")
    args = parser.parse_args()
    run_fetch_all(force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
