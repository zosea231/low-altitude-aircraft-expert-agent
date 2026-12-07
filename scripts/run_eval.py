from __future__ import annotations

import argparse
from collections import Counter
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
from lowalt_qa.evaluation import (
    aggregate_quality_metrics,
    compute_judge_human_agreement,
    cost_metrics,
    judge_answer_with_llm,
    retrieval_metrics,
)
from lowalt_qa.llm import DualBackendLLMClient
from lowalt_qa.retriever import HybridRetriever
from lowalt_qa.workflows import RAGService


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run controlled dual-mode benchmark & blind engineering evaluation with Honest Dual-Mode Judge Gate"
    )
    parser.add_argument("--dataset", type=Path, help="Benchmark JSONL path (defaults to benchmark_clean_60.jsonl)")
    parser.add_argument("--output-dir", type=Path, help="Evaluation output folder")
    parser.add_argument("--mode", choices=("both", "basic_rag", "multi_agent"), default="both")
    parser.add_argument("--provider", choices=("local", "deepseek"), help="QA generation backend")
    parser.add_argument("--judge-provider", choices=("local", "deepseek", "rule_only"), help="Evaluation judge backend")
    parser.add_argument(
        "--allow-untrusted-self-judge",
        action="store_true",
        help="Explicitly allow local Qwen3-8B self-judge baseline with UNTRUSTED_LOCAL_SELF_JUDGE_PENDING_EXTERNAL_KEY watermark",
    )
    parser.add_argument(
        "--reuse-runs-dir",
        type=Path,
        help="Optional existing run output dir (containing basic_rag.jsonl / multi_agent.jsonl) to re-audit under another Judge without regenerating answers",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from non-failed sample_ids already persisted in output_dir/<mode>.jsonl and judge_reviews.jsonl",
    )
    parser.add_argument("--limit", type=int, default=0, help="Optional question cap for quick smoke test")
    args = parser.parse_args()

    settings = Settings.from_env()
    dataset_path = args.dataset or settings.benchmark_path
    output_dir = args.output_dir or settings.eval_output_dir
    gen_provider: ProviderName = args.provider or settings.llm_provider

    # Enforce Honest Dual-Mode Judge Gate (RT-R2-P0-04)
    judge_choice, judge_trust_tier = settings.resolve_judge_gate(
        args.judge_provider,
        generation_provider=gen_provider,
        allow_untrusted_self_judge=args.allow_untrusted_self_judge,
    )

    samples = read_jsonl(dataset_path)
    if not samples:
        raise ValueError(f"Benchmark dataset not found or empty: {dataset_path}")
    if args.limit > 0:
        samples = samples[: args.limit]

    print(f"Judge Gate Status: {judge_trust_tier} (judge={judge_choice}, generation={gen_provider})")
    print(f"Loading LanceDB + singleton FP16 BGE-M3 retriever (top_k={settings.evidence_top_k})...")
    retriever = HybridRetriever.from_settings(settings)
    llm_client = DualBackendLLMClient(settings)
    llm_client.configure_runtime(gen_provider)

    judge_client: DualBackendLLMClient | None = None
    judge_prov_override: ProviderName | None = None
    if judge_choice != "rule_only":
        judge_prov_override = judge_choice  # type: ignore[assignment]
        judge_client = DualBackendLLMClient(settings, for_judge=True)
        judge_client.configure_runtime(judge_prov_override)

    service = RAGService(retriever, llm_client, settings)
    modes = ("basic_rag", "multi_agent") if args.mode == "both" else (args.mode,)
    k = settings.evidence_top_k

    all_judge_reviews: list[dict[str, Any]] = []
    summary: dict[str, Any] = {
        "judge_trust_tier": judge_trust_tier,
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "dataset": str(dataset_path.relative_to(ROOT)) if dataset_path.is_relative_to(ROOT) else str(dataset_path),
        "question_count": len(samples),
        "tier_counts": dict(Counter(str(s.get("tier", "unspecified")) for s in samples)),
        "scenario_counts": dict(Counter(str(s.get("scenario", "")) for s in samples)),
        "knowledge_entries": len(retriever.entries),
        "index_engine": "LanceDB + Singleton FP16 BGE-M3 (Dense + Sparse + ColBERT + T1~T5)",
        "generation_backend": f"{gen_provider}:{llm_client.active_endpoint(gen_provider).model}",
        "judge_backend": (
            f"{judge_prov_override}:{judge_client.active_endpoint(judge_prov_override).model}"
            if judge_client and judge_prov_override
            else "rule_only"
        ),
        "k": k,
        "modes": {},
        "cases": {},
    }

    cached_reviews: dict[tuple[str, str], dict[str, Any]] = {}
    if args.resume and (output_dir / "judge_reviews.jsonl").is_file():
        for rv in read_jsonl(output_dir / "judge_reviews.jsonl"):
            if rv.get("mode") and rv.get("sample_id"):
                cached_reviews[(str(rv["mode"]), str(rv["sample_id"]))] = rv

    for mode in modes:
        print(f"\n=== Running mode: {mode} ({len(samples)} questions) ===", flush=True)
        runs: list[dict[str, Any]] = []
        mode_reviews: list[dict[str, Any]] = []
        case_details: list[dict[str, Any]] = []
        cached_by_id: dict[str, dict[str, Any]] = {}
        source_runs_dir = args.reuse_runs_dir or (output_dir if args.resume else None)
        if source_runs_dir and (source_runs_dir / f"{mode}.jsonl").is_file():
            cached_by_id = {
                str(r["sample_id"]): r
                for r in read_jsonl(source_runs_dir / f"{mode}.jsonl")
                if r.get("status") != "model_unavailable"
            }

        for idx, sample in enumerate(samples, 1):
            sid = str(sample["id"])
            sess_id = f"eval-{mode}-{sid}" if sample.get("followup_query") else None
            if sid in cached_by_id:
                c_row = cached_by_id[sid]
                ev_rehydrated = [
                    service._serialize_evidence(
                        type("EvProxy", (), {
                            "entry": retriever.by_id[eid],
                            "score": 0.85,
                            "raw_rerank_score": 0.85,
                            "dense_score": 0.85,
                            "sparse_score": 0.85,
                            "colbert_score": 0.85,
                            "matched_subquery": "",
                        })()
                    )
                    for eid in c_row.get("retrieved_ids", [])
                    if eid in retriever.by_id
                ]
                t2 = c_row.get("turn2_followup")
                res = {
                    "mode": mode,
                    "status": c_row["status"],
                    "complexity": c_row.get("complexity", "single_hop"),
                    "supplemented": c_row.get("supplemented", False),
                    "subqueries": c_row.get("subqueries", []),
                    "tool_outputs": c_row.get("tool_outputs", []),
                    "raw_draft": c_row.get("raw_draft", ""),
                    "answer": c_row["answer"],
                    "reasoning_trace": c_row.get("reasoning_trace", []),
                    "citations": c_row.get("citations", []),
                    "invalid_citations": c_row.get("invalid_citations", []),
                    "verification": c_row.get("verification", {}),
                    "evidence": ev_rehydrated,
                    "metrics": {
                        "latency_ms": c_row.get("latency_ms", 0.0),
                        "llm_calls": c_row.get("llm_calls", 0),
                        "prompt_tokens": c_row.get("prompt_tokens", 0),
                        "completion_tokens": c_row.get("completion_tokens", 0),
                        "total_tokens": int(c_row.get("prompt_tokens", 0)) + int(c_row.get("completion_tokens", 0)),
                    },
                }
                if sample.get("followup_query") and mode == "multi_agent":
                    res["turn2_completed"] = bool(t2 and t2.get("turn2_status") == "complete")
                turn2_info = t2
            else:
                res = service.answer(
                    str(sample["question"]),
                    mode,
                    provider_override=gen_provider,
                    session_id=sess_id,
                )
                # Multi-turn B4 verification: if sample has followup_query and Turn 1 requested clarification, test Turn 2 slot merging!
                turn2_info = None
                if mode == "multi_agent" and sess_id and sample.get("followup_query") and res["status"] == "needs_clarification":
                    res_t2 = service.answer(
                        str(sample["followup_query"]),
                        mode,
                        provider_override=gen_provider,
                        session_id=sess_id,
                    )
                    res["turn2_completed"] = (
                        res_t2["status"] == "complete"
                        and len(res_t2.get("invalid_citations", [])) == 0
                        and bool(res_t2.get("answer", "").strip())
                    )
                    turn2_info = {
                        "followup_query": sample["followup_query"],
                        "turn2_status": res_t2["status"],
                        "turn2_answer": res_t2["answer"],
                        "turn2_tool_outputs": res_t2.get("tool_outputs", []),
                        "turn2_citations": res_t2.get("citations", []),
                    }

            metrics = res["metrics"]
            retrieved_ids = [item["id"] for item in res["evidence"]]

            if args.resume and (mode, sid) in cached_reviews:
                rev = dict(cached_reviews[(mode, sid)])
            else:
                rev = judge_answer_with_llm(
                    sample,
                    res["answer"],
                    res["evidence"],
                    judge_client,
                    provider_override=judge_prov_override,
                    run_result=res,
                )
            rev["mode"] = mode
            mode_reviews.append(rev)
            all_judge_reviews.append(rev)

            run_row = {
                "sample_id": sid,
                "tier": str(sample.get("tier", "")),
                "scenario": str(sample.get("scenario", "")),
                "mode": mode,
                "status": res["status"],
                "complexity": res["complexity"],
                "supplemented": res["supplemented"],
                "subqueries": res["subqueries"],
                "tool_outputs": res.get("tool_outputs", []),
                "raw_draft": res.get("raw_draft", ""),
                "answer": res["answer"],
                "reasoning_trace": res.get("reasoning_trace", []),
                "citations": res["citations"],
                "invalid_citations": res["invalid_citations"],
                "verification": res["verification"],
                "retrieved_ids": retrieved_ids,
                "turn2_followup": turn2_info,
                "latency_ms": metrics["latency_ms"],
                "llm_calls": metrics["llm_calls"],
                "prompt_tokens": metrics["prompt_tokens"],
                "completion_tokens": metrics["completion_tokens"],
            }
            runs.append(run_row)
            if not args.reuse_runs_dir:
                write_jsonl(output_dir / f"{mode}.jsonl", runs)
                write_jsonl(output_dir / "judge_reviews.jsonl", all_judge_reviews)

            gold_set = {str(g) for g in sample.get("gold_chunk_ids", []) if str(g).strip()}
            hit_count = len(gold_set & set(retrieved_ids[: max(k, len(gold_set))]))
            print(
                f"[{idx:02d}/{len(samples)}] {mode} | {sid} ({sample.get('tier','')}) | "
                f"status={res['status']} | gold={hit_count}/{len(gold_set)} | "
                f"kp={rev['key_points_hit']}/{rev['key_points_total']} | "
                f"tools={len(res.get('tool_outputs',[]))} | {metrics['latency_ms']} ms ({metrics['llm_calls']} calls)",
                flush=True,
            )

            case_details.append({
                **sample,
                "status": res["status"],
                "complexity": res["complexity"],
                "supplemented": res["supplemented"],
                "subqueries": res["subqueries"],
                "tool_outputs": res.get("tool_outputs", []),
                "raw_draft": res.get("raw_draft", ""),
                "answer": res["answer"],
                "reasoning_trace": res.get("reasoning_trace", []),
                "citations": res["citations"],
                "invalid_citations": res["invalid_citations"],
                "verification": res["verification"],
                "retrieved_ids": retrieved_ids,
                "turn2_followup": turn2_info,
                "gold_hit": bool(gold_set & set(retrieved_ids[: max(k, len(gold_set))])) if gold_set else rev.get("abstained_correctly", True),
                "gold_recall": round(hit_count / len(gold_set), 4) if gold_set else None,
                "latency_ms": metrics["latency_ms"],
                "llm_calls": metrics["llm_calls"],
                "total_tokens": metrics["total_tokens"],
                "judge": rev,
            })

        write_jsonl(output_dir / f"{mode}.jsonl", runs)

        by_scenario: dict[str, Any] = {}
        for scen in summary["scenario_counts"]:
            s_samples = [s for s in samples if s.get("scenario") == scen]
            s_runs = [r for r in runs if r.get("scenario") == scen]
            s_revs = [rv for rv in mode_reviews if rv.get("scenario") == scen]
            by_scenario[scen] = {
                "retrieval": retrieval_metrics(s_samples, s_runs, k=k),
                "quality": aggregate_quality_metrics(s_revs),
                "cost": cost_metrics(s_runs),
            }

        by_tier: dict[str, Any] = {}
        for tier in sorted(summary["tier_counts"]):
            t_samples = [s for s in samples if str(s.get("tier", "unspecified")) == tier]
            t_runs = [r for r in runs if str(r.get("tier", "unspecified")) == tier]
            t_revs = [rv for rv in mode_reviews if str(rv.get("tier", "unspecified")) == tier]
            by_tier[tier] = {
                "retrieval": retrieval_metrics(t_samples, t_runs, k=k),
                "quality": aggregate_quality_metrics(t_revs),
                "cost": cost_metrics(t_runs),
            }

        qual = aggregate_quality_metrics(mode_reviews)
        summary["modes"][mode] = {
            "completed_answers": sum(r["status"] in {"complete", "needs_clarification", "rejected_contradiction"} for r in runs),
            "degraded_answers": sum(r["status"] == "degraded_extractive_summary" for r in runs),
            "status_breakdown": dict(Counter(r["status"] for r in runs)),
            "failed_answers": sum(r["status"] == "model_unavailable" for r in runs),
            "retrieval": retrieval_metrics(samples, runs, k=k),
            "quality": qual,
            "answer_and_citations": qual,
            "cost": cost_metrics(runs),
            "tiers": by_tier,
            "scenarios": by_scenario,
        }
        summary["cases"][mode] = case_details

    write_jsonl(output_dir / "judge_reviews.jsonl", all_judge_reviews)
    human_reviews = read_jsonl(output_dir / "human_reviews.jsonl")
    sheet_rows = read_jsonl(settings.human_blind_review_path) if settings.human_blind_review_path.is_file() else []
    annotated_sheet = [
        r for r in sheet_rows
        if isinstance(r.get("human_hit_point_ids"), list)
        or isinstance((r.get("human_gold") or {}).get("key_points_hit_ids"), list)
    ]
    if human_reviews:
        human_agreement_obj: dict[str, Any] = {
            "status": "HUMAN_BLIND_VERIFIED",
            **compute_judge_human_agreement(all_judge_reviews, human_reviews),
        }
    elif len(annotated_sheet) >= 30:
        converted = [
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
            for r in annotated_sheet
        ]
        human_agreement_obj = {
            "status": "HUMAN_BLIND_VERIFIED",
            **compute_judge_human_agreement(all_judge_reviews, converted),
        }
    else:
        human_agreement_obj = {
            "status": "PENDING_HUMAN_LABELS",
            "labeled_count": len(annotated_sheet),
            "target_count": 30,
            "agreement_rate": None,
            "kappa": None,
            "sheet_path": str(settings.human_blind_review_path),
            "note": "仅使用真实人工盲评标注表计算人机一致性，尚未完成全部30题标注前保持 PENDING_HUMAN_LABELS。",
        }
    summary["human_agreement"] = human_agreement_obj
    summary["agreement"] = human_agreement_obj

    summary_path = output_dir / "summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nBenchmark complete! Summary saved to {summary_path} (judge_trust_tier={judge_trust_tier})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
