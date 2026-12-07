from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime
import json
from pathlib import Path
import sys
from typing import Any

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lowalt_qa.config import ProviderName, Settings
from lowalt_qa.evaluation import compute_judge_human_agreement, judge_answer_with_llm
from lowalt_qa.llm import DualBackendLLMClient


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _collect_stratified_human_sheet(
    settings: Settings,
    runs_dir: Path,
    target_size: int = 30,
) -> list[dict[str, Any]]:
    """Export 30 stratified real multi_agent outputs (with hidden references) for genuine human blind review."""
    candidates: list[dict[str, Any]] = []
    search_dirs = [runs_dir]
    for sub in ("clean60_self_judge", "clean60_rule_only", "blind40_self_judge", "blind40_rule_only"):
        cand_dir = settings.eval_output_dir / sub
        if cand_dir.is_dir() and cand_dir not in search_dirs:
            search_dirs.append(cand_dir)

    dataset_by_id: dict[str, dict[str, Any]] = {}
    for ds_path in (settings.benchmark_path, settings.blind_benchmark_path):
        for s in _read_jsonl(ds_path):
            dataset_by_id[str(s["id"])] = s

    seen_keys: set[str] = set()
    for d in search_dirs:
        ma_rows = _read_jsonl(d / "multi_agent.jsonl")
        if not ma_rows and (d / "summary.json").is_file():
            try:
                summary_obj = json.loads((d / "summary.json").read_text(encoding="utf-8"))
                ma_rows = (summary_obj.get("cases") or {}).get("multi_agent") or []
            except Exception:
                ma_rows = []
        for row in ma_rows:
            sid = str(row.get("sample_id") or row.get("id") or "")
            if not sid or sid in seen_keys:
                continue
            if str(row.get("status", "")) == "model_unavailable":
                continue
            seen_keys.add(sid)
            spec = dataset_by_id.get(sid, {})
            candidates.append({
                "sample_id": sid,
                "mode": "multi_agent",
                "tier": str(row.get("tier") or spec.get("tier") or "unspecified"),
                "scenario": str(row.get("scenario") or spec.get("scenario") or ""),
                "question": str(row.get("question") or spec.get("question") or ""),
                "status": str(row.get("status", "complete")),
                "answer": str(row.get("answer", "")),
                "citations": row.get("citations", []),
                "tool_outputs": row.get("tool_outputs", []),
                "expected_points": spec.get("expected_points", row.get("expected_points", [])),
                "is_abstention_case": bool(spec.get("is_abstention_case") or str(row.get("tier", "")).startswith("L4")),
                "human_score": None,
                "human_hit_point_ids": None,
                "human_abstained_correctly": None,
                "human_reviewer_notes": "",
                "human_gold": {
                    "key_points_hit_ids": None,
                    "abstained_correctly": None,
                    "factual_accuracy_1_to_5": None,
                    "reviewer": "",
                    "audit_note": "请人工对照 expected_points 与原始证据/工具输出独立填写 human_hit_point_ids 或 human_gold.key_points_hit_ids",
                },
            })

    if not candidates:
        raise FileNotFoundError(
            f"No completed real multi_agent evaluation runs found under {runs_dir} or {settings.eval_output_dir}."
        )

    by_tier_prefix: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in candidates:
        by_tier_prefix[item["tier"][:2]].append(item)

    # Exact v2.1 Sec 7.5 stratified quota: 5 L1 + 5 L2 + 6 L3 + 4 L4 + 4 B1 + 2 B2 + 2 B3 + 2 B4 = 30
    quotas = [("L1", 5), ("L2", 5), ("L3", 6), ("L4", 4), ("B1", 4), ("B2", 2), ("B3", 2), ("B4", 2)]
    selected: list[dict[str, Any]] = []
    seen_sids: set[str] = set()
    for tp, q_cnt in quotas:
        for row in by_tier_prefix.get(tp, [])[:q_cnt]:
            if row["sample_id"] not in seen_sids:
                selected.append(row)
                seen_sids.add(row["sample_id"])

    # Fill remaining slots cleanly via round-robin only if any tier had fewer candidates
    if len(selected) < min(target_size, len(candidates)):
        tier_keys = sorted(by_tier_prefix.keys())
        idx = 0
        while len(selected) < min(target_size, len(candidates)):
            added = False
            for tk in tier_keys:
                bucket = by_tier_prefix[tk]
                if idx < len(bucket) and bucket[idx]["sample_id"] not in seen_sids:
                    selected.append(bucket[idx])
                    seen_sids.add(bucket[idx]["sample_id"])
                    added = True
                    if len(selected) >= min(target_size, len(candidates)):
                        break
            if not added and idx >= max((len(v) for v in by_tier_prefix.values()), default=0):
                break
            idx += 1
    return selected


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run synthetic Judge sanity check or export/score real human blind review sheets"
    )
    parser.add_argument("--calibration-file", type=Path, help="Path to synthetic_judge_sanity_30.jsonl")
    parser.add_argument("--judge-provider", choices=("local", "deepseek", "rule_only"), help="Judge backend")
    parser.add_argument("--allow-untrusted-self-judge", action="store_true")
    parser.add_argument("--output", type=Path, help="Output JSON path (defaults to synthetic_judge_sanity_report.json)")
    parser.add_argument("--runs-dir", type=Path, help="Directory holding real multi_agent.jsonl runs")
    parser.add_argument(
        "--export-human-sheet",
        action="store_true",
        help="Export 30 stratified real multi_agent answers for independent human blind scoring",
    )
    parser.add_argument(
        "--human-sheet",
        type=Path,
        help="Path to human blind review sheet (default data/evaluation/human_blind_review_sheet_30.jsonl)",
    )
    args = parser.parse_args()

    settings = Settings.from_env()
    human_sheet_path = args.human_sheet or settings.human_blind_review_path
    runs_dir = args.runs_dir or settings.eval_output_dir

    if args.export_human_sheet:
        sheet_rows = _collect_stratified_human_sheet(settings, runs_dir, target_size=30)
        human_sheet_path.parent.mkdir(parents=True, exist_ok=True)
        with human_sheet_path.open("w", encoding="utf-8", newline="\n") as f:
            for row in sheet_rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"Exported {len(sheet_rows)} stratified real multi_agent items -> {human_sheet_path}")
        return 0

    if args.human_sheet and not args.calibration_file:
        rows = _read_jsonl(human_sheet_path)
        annotated = [
            r for r in rows
            if isinstance(r.get("human_hit_point_ids"), list)
            or isinstance((r.get("human_gold") or {}).get("key_points_hit_ids"), list)
        ]
        if len(annotated) < len(rows) or not annotated:
            pending_rep = {
                "dataset_nature": "HUMAN_BLIND_REVIEW_SHEET",
                "status": "PENDING_HUMAN_LABELS",
                "labeled_count": len(annotated),
                "target_count": len(rows) or 30,
                "agreement_rate": None,
                "kappa": None,
                "sheet_path": str(human_sheet_path),
            }
            out_path = args.output or (settings.eval_output_dir / "human_agreement_report.json")
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(pending_rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(f"Human sheet currently has {len(annotated)}/{len(rows)} annotated rows -> {out_path} (PENDING_HUMAN_LABELS)")
            return 0

        judge_reviews = _read_jsonl(runs_dir / "judge_reviews.jsonl")
        human_reviews = [
            {
                "sample_id": str(r["sample_id"]),
                "mode": str(r.get("mode", "multi_agent")),
                "key_points_total": len(r.get("expected_points", [])),
                "key_points_hit_ids": (
                    r["human_hit_point_ids"]
                    if isinstance(r.get("human_hit_point_ids"), list)
                    else r["human_gold"]["key_points_hit_ids"]
                ),
                "abstained_correctly": (
                    r.get("human_abstained_correctly")
                    if r.get("human_abstained_correctly") is not None
                    else (r.get("human_gold") or {}).get("abstained_correctly")
                ),
            }
            for r in annotated
        ]
        agreement = compute_judge_human_agreement(judge_reviews, human_reviews)
        rep = {
            "dataset_nature": "GENUINE_HUMAN_BLIND_LABELS",
            "status": "HUMAN_BLIND_VERIFIED",
            "labeled_count": len(annotated),
            "target_count": len(rows),
            "sheet_path": str(human_sheet_path),
            "agreement_rate": agreement.get("agreement_rate"),
            "kappa": agreement.get("cohens_kappa"),
            "agreement": agreement,
        }
        out_path = args.output or (settings.eval_output_dir / "human_agreement_report.json")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"Human agreement computed -> {out_path}: {json.dumps(agreement, ensure_ascii=False)}")
        return 0

    cal_path = args.calibration_file or settings.calibration_path
    out_path = args.output or (settings.eval_output_dir / "synthetic_judge_sanity_report.json")

    if not cal_path.is_file():
        raise FileNotFoundError(f"Synthetic Judge sanity dataset not found: {cal_path}")

    judge_choice, trust_tier = settings.resolve_judge_gate(
        args.judge_provider,
        generation_provider=settings.llm_provider,
        allow_untrusted_self_judge=args.allow_untrusted_self_judge,
    )

    judge_client: DualBackendLLMClient | None = None
    prov_override: ProviderName | None = None
    if judge_choice != "rule_only":
        prov_override = judge_choice  # type: ignore[assignment]
        judge_client = DualBackendLLMClient(settings, for_judge=True)
        judge_client.configure_runtime(prov_override)

    rows = [json.loads(ln) for ln in cal_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    judge_reviews: list[dict[str, Any]] = []
    synthetic_refs: list[dict[str, Any]] = []

    for idx, item in enumerate(rows, 1):
        sid = str(item["sample_id"])
        mode = str(item.get("mode", "multi_agent"))
        sample_spec = item["sample"]
        candidate_answer = str(item["candidate_answer"])
        ev_list = item.get("evidence", [])
        run_meta = item.get("run_result", {})

        rev = judge_answer_with_llm(
            sample_spec,
            candidate_answer,
            ev_list,
            judge_client,
            provider_override=prov_override,
            run_result=run_meta,
        )
        rev["mode"] = mode
        rev["sample_id"] = sid
        judge_reviews.append(rev)

        syn_gold = item.get("synthetic_gold") or item.get("human_gold") or {}
        synthetic_refs.append({
            "sample_id": sid,
            "mode": mode,
            "key_points_total": len(sample_spec.get("expected_points", [])),
            "key_points_hit_ids": syn_gold["key_points_hit_ids"],
            "abstained_correctly": syn_gold.get("abstained_correctly"),
        })
        print(
            f"[{idx:02d}/{len(rows)}] {sid} | judge_hits={rev['key_points_hit_ids']} vs synthetic_ref={syn_gold['key_points_hit_ids']}"
        )

    agreement = compute_judge_human_agreement(judge_reviews, synthetic_refs)
    report = {
        "dataset_nature": "SYNTHETIC_SANITY_CHECK_NOT_HUMAN_LABELS",
        "note": "仅用于校验裁判逻辑与一票否决护栏的自洽性，不代表真人盲审一致性。",
        "warning": "仅基于程序合成基准对照样本检验 Judge 确定性逻辑与否决一致性，不能替代真实人工盲评一致性。",
        "judge_trust_tier": trust_tier,
        "judge_backend": judge_choice,
        "calibrated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "calibration_items": len(rows),
        "synthetic_sanity_agreement_rate": agreement.get("agreement_rate"),
        "synthetic_sanity_kappa": agreement.get("cohens_kappa"),
        "agreement": agreement,
        "passed_thresholds": (
            (agreement["agreement_rate"] or 0.0) >= 0.90
            and (agreement["cohens_kappa"] or 0.0) >= 0.80
        ),
        "details": judge_reviews,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Synthetic Judge sanity check complete -> {out_path}: {json.dumps(agreement, ensure_ascii=False)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
