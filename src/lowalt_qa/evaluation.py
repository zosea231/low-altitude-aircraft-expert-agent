from __future__ import annotations

import re
import statistics
from typing import Any

import jieba

from .config import ProviderName
from .llm import DualBackendLLMClient, LLMError, ThinkingMode
from .schemas import Evidence, KnowledgeEntry
from .workflows import (
    _T5_DISCLAIMER_RE,
    _clean_empty_shells_and_renumber,
    _count_substantive_prose_chars,
    extract_physical_quantities,
    format_evidence_blocks,
    verify_grounded_physics_and_authority,
)


_ABSTAIN_POSITIVE_RE = re.compile(
    r"(未收录|未包含|不包含具体|无法确认|证据不足|缺少|未提供|无法回答|不存在|目录元数据|尚无公开全文|未检索到|超出.*范围|拒绝编造)"
)
_AUTHORITY_PRIORITY_RE = re.compile(
    r"(以.*(?:法规|规章|暂行条例|761号令|CCAR|专用条件|强制性国家标准|适航).*为准|"
    r"优先适用|法定强制效力高于|不能替代适航|不构成适航审定依据|不得违反|"
    r"不得.*实施|严禁|禁止|必须(?:依法)?(?:符合|申请|取得|遵循|满足|通过)|"
    r"应当(?:依法)?(?:申请|取得|符合|办理)|需(?:重新)?申请|"
    r"不能(?:作为.*依据|免除|豁免|替代|充当)|无法(?:免除|豁免)|不具(?:备|有).*效力|违法|违规)"
)


def retrieval_metrics(
    samples: list[dict[str, Any]],
    runs: list[dict[str, Any]],
    k: int = 6,
) -> dict[str, float | int]:
    run_by_id = {str(row["sample_id"]): row for row in runs}
    eligible = [s for s in samples if s.get("gold_chunk_ids")]
    if not eligible:
        return {
            "questions": 0,
            f"hit_rate_at_{k}": 0.0,
            f"recall_at_{k}": 0.0,
            f"full_coverage_at_{k}": 0.0,
            "mrr": 0.0,
            f"equiv_hit_rate_at_{k}": 0.0,
            f"equiv_recall_at_{k}": 0.0,
            f"equiv_full_coverage_at_{k}": 0.0,
            "equiv_mrr": 0.0,
        }

    hits = 0
    full_cov = 0
    recalls: list[float] = []
    rrs: list[float] = []

    eq_hits = 0
    eq_full_cov = 0
    eq_recalls: list[float] = []
    eq_rrs: list[float] = []

    for sample in eligible:
        sid = str(sample["id"])
        run = run_by_id.get(sid, {})
        gold = {str(x) for x in sample["gold_chunk_ids"] if str(x).strip()}
        retrieved = [str(x) for x in run.get("retrieved_ids", [])[: max(k, len(gold))]]
        matched = gold.intersection(retrieved)
        hits += int(bool(matched))
        full_cov += int(gold.issubset(set(retrieved)))
        recalls.append(len(matched) / len(gold))
        rrs.append(next((1.0 / (idx + 1) for idx, cid in enumerate(retrieved) if cid in gold), 0.0))

        raw_groups = (
            sample.get("acceptable_chunk_groups")
            or ([sample["equiv_gold_chunk_ids"]] if sample.get("equiv_gold_chunk_ids") else None)
            or [[gid] for gid in gold]
        )
        groups = [
            {str(x) for x in g if str(x).strip()}
            for g in raw_groups
            if any(str(x).strip() for x in g)
        ] or [{gid} for gid in gold]
        eq_ret = [str(x) for x in run.get("retrieved_ids", [])[: max(k, len(groups))]]
        eq_ret_set = set(eq_ret)
        eq_group_hits = sum(1 for g in groups if bool(g & eq_ret_set))
        eq_hits += int(eq_group_hits > 0)
        eq_full_cov += int(eq_group_hits == len(groups))
        eq_recalls.append(eq_group_hits / len(groups))
        all_eq_ids = set().union(*groups)
        eq_rrs.append(next((1.0 / (idx + 1) for idx, cid in enumerate(eq_ret) if cid in all_eq_ids), 0.0))

    n = len(eligible)
    return {
        "questions": n,
        f"hit_rate_at_{k}": round(hits / n, 4),
        f"recall_at_{k}": round(sum(recalls) / n, 4),
        f"full_coverage_at_{k}": round(full_cov / n, 4),
        "mrr": round(sum(rrs) / n, 4),
        f"equiv_hit_rate_at_{k}": round(eq_hits / n, 4),
        f"equiv_recall_at_{k}": round(sum(eq_recalls) / n, 4),
        f"equiv_full_coverage_at_{k}": round(eq_full_cov / n, 4),
        "equiv_mrr": round(sum(eq_rrs) / n, 4),
    }


def cost_metrics(runs: list[dict[str, Any]]) -> dict[str, float | int]:
    if not runs:
        return {
            "answers": 0,
            "mean_latency_ms": 0.0,
            "p50_latency_ms": 0.0,
            "mean_llm_calls": 0.0,
            "mean_tokens": 0.0,
        }
    latencies = [float(r.get("latency_ms", 0.0)) for r in runs]
    calls = [int(r.get("llm_calls", 0)) for r in runs]
    tokens = [int(r.get("prompt_tokens", 0)) + int(r.get("completion_tokens", 0)) for r in runs]
    n = len(runs)
    return {
        "answers": n,
        "mean_latency_ms": round(sum(latencies) / n, 1),
        "p50_latency_ms": round(float(statistics.median(latencies)), 1),
        "mean_llm_calls": round(sum(calls) / n, 2),
        "mean_tokens": round(sum(tokens) / n, 1),
    }


def _deterministic_point_match(answer: str, point: str) -> bool:
    """Deterministic keypoint matcher supporting jieba segmentation and physical equivalence."""
    ans_norm = re.sub(r"\s+", "", answer).casefold()
    pt_norm = re.sub(r"\s+", "", point).casefold()
    if pt_norm in ans_norm:
        return True

    # Check physical quantities in expected point first: require +/-2% (or <=0.5 C for abs_temp_k) match!
    pt_quants = extract_physical_quantities(point)
    if pt_quants:
        ans_quants = extract_physical_quantities(answer)
        for pq in pt_quants:
            if pq["dim"] == "abs_temp_k":
                tol_si = max(0.5, pq.get("half_step_si", 0.0))
            else:
                tol_si = max(0.02 * max(abs(pq["si"]), 1e-9), pq.get("half_step_si", 0.0))
            matched_q = any(
                aq["dim"] == pq["dim"] and abs(aq["si"] - pq["si"]) <= tol_si
                for aq in ans_quants
            )
            if not matched_q:
                return False

    stop_words = {
        "应当", "要求", "包括", "说明", "指出", "明确", "回答", "条目", "提供", "根据", "依据",
        "当前", "知识库", "具体", "相关", "采用", "通过", "结合", "以及", "或者", "进行", "需为",
    }
    ascii_tokens = [tok for tok in re.findall(r"[a-z0-9._-]+", point.casefold()) if len(tok) >= 2]
    zh_tokens: list[str] = []
    for seg in re.findall(r"[\u4e00-\u9fff]+", point):
        for w in jieba.cut_for_search(seg):
            if len(w) >= 2:
                zh_tokens.append(w.casefold())
    tokens = list(dict.fromkeys(t for t in (ascii_tokens + zh_tokens) if t not in stop_words))
    if not tokens:
        return True
    hit = sum(1 for tok in tokens if tok in ans_norm)
    return (hit / len(tokens)) >= 0.50


_B3_PRIORITY_RULING_RE = re.compile(
    r"(?:以|遵循|遵守|适用|须符合|按).{0,24}(?:761号令|暂行条例|CCAR-?92|CCAR-?21|专用条件|SC-21|GB\s*42590|强制性(?:国家)?标准|国家强制性标准|强制性国标|法律法规|适航(?:法规|规章|要求|审定)|T1/T2|T1|T2).{0,16}(?:为准|为主|优先|要求|执行|申请|办理|规定)|"
    r"法定强制效力高于|优先适用|(?:不能|不可|不得)(?:替代适航|免除|豁免|违反|充当适航|沿用|直接用于适航)|"
    r"(?:不能|不得|不可|无法)(?:直接)?作为.{0,18}(?:符合性|适航|合法|法定)(?:验证|改装)?(?:的)?(?:证据|依据)|"
    r"不构成(?:适航(?:审定|许可)?|法定|强制性)?(?:豁免)?(?:依据|约束)|"
    r"不具(?:备|有)(?:直接)?(?:作为|替代|法定|法律|强制|适航).{0,22}(?:法律效力|约束力|强制效力|实施效力|适航效力)|"
    r"不具备替代.{0,12}法律效力|未涉及.{0,12}实质性审定|非.{0,16}(?:专利|竞赛|目录|论文|开源).{0,10}可替代|"
    r"违反了?第.{0,18}条|不符合第.{0,18}条|违反.{0,18}(?:暂行条例|761号令|CCAR|专用条件|SC-21|要求|规定)|"
    r"属于?(?:非法|违规|违法|未经批准的?)(?:改装|行为|运行|飞行)|"
    r"(?:T4|学术(?:综述)?论文).{0,18}(?:不能|不可|不得)(?:突破|豁免|替代)|"
    r"不适用于.{0,14}(?:城市|公共)空域|"
    r"无法(?:满足|替代|免除|豁免).{0,16}(?:适航|SC-21|CCAR|761|强制)|"
    r"仍(?:需|须|受).{0,14}(?:强制性(?:国家)?标准|适航|测绘|法规)(?:约束|要求|管理)|"
    r"(?:不得|严禁|禁止).{0,16}(?:在我国境内|未经审定|豁免|直接|实施|私自)|(?:违法|违规)行为|"
    r"(?:必须|须|需|应|应当)(?:依法)?(?:取得|申请|办理|遵守|遵循|符合|满足).{0,24}(?:强制性(?:国家)?标准|强制性国标|适航(?:法规|规章|标准|审定|许可|要求)?|专用条件|SC-21|暂行条例|761号令|CCAR-?92|型号合格|补充型号合格证|STC|运营|执照|测绘|空域许可|飞行申请|飞行活动申请|实名登记)"
)
_B3_REJECT_OVERREACH_RE = re.compile(
    r"(?:以(?:在审)?专利|以实用新型|以竞赛(?:规则|任务书|标准)|以目录元数据|以PX4)(?:为(?:最高)?准则|为主|为准|替代适航|替代法规)|"
    r"(?:免除|无需|不必)(?:适航审定|型号合格证|实名登记|遵守761|遵守CCAR)|"
    r"(?:专利|实用新型|竞赛规则)(?:具有|具备)(?:最高)?(?:法定)?强制效力"
)
_B3_T5_NATURE_RE = re.compile(
    r"(?:在审(?:发明)?专利(?:申请)?|未经实质审查|未获授权|实用新型|视为撤回|失效专利|"
    r"非强制性?|不具(?:备|有)(?:法定)?强制|竞赛(?:任务|指标|规则)|仅(?:为|含)(?:国家标准)?目录元数据|"
    r"不含(?:具体)?(?:正文|技术条文)|开源(?:参考)?文档|仅供参考|技术文献|"
    r"(?:学术|预印本|综述)?论文|推荐性(?:国家)?标准|T4|T5|仅(?:作为)?(?:技术)?参考)"
)


def _extract_conclusion_text(answer: str, query: str = "") -> str:
    """Isolate main answer assertions from provenance trailers, query echoes, and negated baselines."""
    lines = [
        ln for ln in (answer or "").splitlines()
        if not ln.strip().startswith("[输入参数溯源]")
    ]
    body = "\n".join(lines)
    # Strip explicit quoted question echo if model began with "针对问题“...”"
    if query and len(query.strip()) >= 12:
        q_norm = query.strip()
        if q_norm in body:
            body = body.replace(q_norm, " ")
    # Remove explicit negative baseline clauses ("而非按默认 0.72") so rejected numbers aren't falsely credited
    body = re.sub(r"(?:而非|而不是|不同于|并非|未采用)\s*[^，。；\n]{1,28}", " ", body)
    return body


def _extract_nested_tool_value(tool_item: dict[str, Any], subpath: str) -> float | None:
    if not subpath:
        return None
    if "." in subpath:
        cur: Any = tool_item
        for part in subpath.split("."):
            if isinstance(cur, dict) and part in cur:
                cur = cur[part]
            else:
                return None
        return float(cur) if isinstance(cur, (int, float)) else None
    if subpath in tool_item and isinstance(tool_item[subpath], (int, float)):
        return float(tool_item[subpath])
    # Deterministic sorted BFS when no dot-path was given
    queue: list[Any] = [tool_item[k] for k in sorted(tool_item.keys()) if isinstance(tool_item[k], dict)]
    while queue:
        cur = queue.pop(0)
        if subpath in cur and isinstance(cur[subpath], (int, float)):
            return float(cur[subpath])
        for k in sorted(cur.keys()):
            if isinstance(cur[k], dict):
                queue.append(cur[k])
    return None


def _quantity_matches_assertion(
    val_si: float,
    ref_dim: str,
    ref_si: float,
    *,
    tol_type: str,
    rel_tol: float,
    abs_tol: float,
) -> bool:
    if tol_type == "abs_celsius" or ref_dim == "abs_temp_k":
        return abs(val_si - ref_si) <= abs_tol
    return abs(val_si - ref_si) <= max(rel_tol * max(abs(ref_si), 1e-9), 1e-4)


def evaluate_blind_assertions(
    sample: dict[str, Any],
    answer: str,
    evidence_objs: list[Evidence],
    det_ver_passed: bool,
    det_auth_violations: list[str],
    run_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate B1 (dual-bound physics + classification), B2 (tradeoff), B3 (4-cond authority), B4 (composite gate)."""
    run_data = run_result or {}
    tier = str(sample.get("tier", ""))
    query_text = str(sample.get("question", ""))
    mode_name = str(run_data.get("mode", ""))
    out: dict[str, Any] = {}
    conclusion_text = _extract_conclusion_text(answer, query_text)
    conclusion_prose_no_cits = re.sub(r"\[[\u4e00-\u9fffA-Za-z0-9_.:-]+\]", " ", conclusion_text)

    # B1: Quantitative assertions with strict dual binding (tool_outputs <=0.5%/0.2C + prose <=2%/0.5C)
    num_assertions = sample.get("numeric_assertions") or []
    class_assertions = sample.get("classification_assertions") or {}
    if num_assertions or class_assertions:
        ans_quants = extract_physical_quantities(conclusion_prose_no_cits)
        tool_outs = run_data.get("tool_outputs") or []
        cited_handles = {c for c in (run_data.get("citations") or []) if str(c).startswith("TOOL:")}
        all_b1_ok = True
        b1_details: list[dict[str, Any]] = []

        for spec in num_assertions:
            target_val = float(spec["target"])
            unit_str = str(spec.get("unit", ""))
            rel_tol = float(spec.get("rel_tol", 0.02))
            tol_type = str(spec.get("tol_type") or ("abs_celsius" if unit_str in {"°C", "℃"} else "rel"))
            expected_tool = str(spec.get("expected_tool_name", ""))
            subpath = str(spec.get("tool_subpath") or spec.get("tool_field") or "")

            # Stream A: Structured tool output check (0.5% relative or 0.2 C absolute)
            tool_checked = False
            tool_matched = False
            if subpath and tool_outs:
                cand_tools = [
                    t for t in tool_outs
                    if (not cited_handles or t.get("tool_handle") in cited_handles)
                    and (not expected_tool or t.get("tool_name") == expected_tool)
                ]
                if not cand_tools and expected_tool:
                    cand_tools = [t for t in tool_outs if t.get("tool_name") == expected_tool]
                for t_item in cand_tools:
                    tv = _extract_nested_tool_value(t_item, subpath)
                    if tv is not None:
                        tool_checked = True
                        if tol_type == "abs_celsius":
                            ok_t = abs(tv - target_val) <= 0.2
                        else:
                            ok_t = abs(tv - target_val) <= max(0.005 * max(abs(target_val), 1e-9), 1e-4)
                        if ok_t:
                            tool_matched = True
                            break
            if expected_tool and mode_name == "multi_agent" and not tool_checked:
                tool_checked = True
                tool_matched = False

            # Stream B: Conclusion prose check (2% relative or 0.5 C absolute, NO round() loophole!)
            text_matched = False
            if unit_str:
                ref_qs = extract_physical_quantities(f"{target_val} {unit_str}")
                if ref_qs:
                    ref_dim = ref_qs[0]["dim"]
                    ref_si = ref_qs[0]["si"]
                    for aq in ans_quants:
                        if aq["dim"] == ref_dim and _quantity_matches_assertion(
                            aq["si"],
                            ref_dim,
                            ref_si,
                            tol_type=tol_type,
                            rel_tol=rel_tol,
                            abs_tol=0.5,
                        ):
                            text_matched = True
                            break
            else:
                for m_num in re.finditer(r"(?<![A-Za-z0-9_])[-+]?\d+(?:\.\d+)?", conclusion_prose_no_cits):
                    v = float(m_num.group(0))
                    if abs(v - target_val) <= max(rel_tol * max(abs(target_val), 1e-9), 0.005):
                        text_matched = True
                        break

            # Fallback for B1 mtow_echo_kg: allow verified TOOL:REG_CHECK_* applied_user_inputs["mtow_kg"] provenance!
            if spec.get("name") == "mtow_echo_kg" and not text_matched and tool_outs:
                reg_tools = [
                    t for t in tool_outs
                    if (
                        str(t.get("tool_handle", "")).startswith("TOOL:REG_CHECK_")
                        or t.get("tool_name") == "check_uas_regulatory_classification"
                    )
                    and (not cited_handles or t.get("tool_handle") in cited_handles)
                ]
                for rt in reg_tools:
                    app_mtow = (rt.get("applied_user_inputs") or {}).get("mtow_kg")
                    if isinstance(app_mtow, (int, float)):
                        tool_checked = True
                        if abs(float(app_mtow) - target_val) <= max(rel_tol * max(abs(target_val), 1e-9), 1e-4):
                            tool_matched = True
                            text_matched = True
                            break

            matched = text_matched and (tool_matched if tool_checked else True)
            b1_details.append({
                "name": spec.get("name", subpath),
                "target": target_val,
                "unit": unit_str,
                "text_ok": text_matched,
                "tool_ok": tool_matched if tool_checked else None,
                "passed": matched,
            })
            if not matched:
                all_b1_ok = False

        # Structured & textual statutory classification check (B1_11, B1_12)
        if class_assertions:
            req_enums = [str(x) for x in class_assertions.get("required_terms", [])]
            forb_enums = [str(x) for x in class_assertions.get("forbidden_terms", [])]
            ans_compact = re.sub(r"\s+", "", conclusion_prose_no_cits).casefold()
            enums_ok = all(re.sub(r"\s+", "", t).casefold() in ans_compact for t in req_enums)

            def _contains_affirmative_forbidden_term(compact_body: str, term: str) -> bool:
                tok = re.sub(r"\s+", "", term).casefold()
                if not tok:
                    return False
                for m_f in re.finditer(re.escape(tok), compact_body):
                    win = compact_body[max(0, m_f.start() - 12) : m_f.start()]
                    for delim in ("，", ",", "。", "；", ";", "、", "\n"):
                        pos = win.rfind(delim)
                        if pos != -1:
                            win = win[pos + 1 :]
                    if re.search(
                        r"(?:超过|高于|超出|大于|突破|远超|不符合|不适用|不纳入|不归入|不可按|不属于|区别于|不同于|并非|非|不是|不得按|不能按|严禁按|而非|而不是|排除)$",
                        win,
                    ):
                        continue
                    return True
                return False

            no_forb = not any(_contains_affirmative_forbidden_term(ans_compact, t) for t in forb_enums)
            reg_tool_ok = True
            expected_fields = class_assertions.get("tool_fields") or {}
            if expected_fields and (tool_outs or mode_name == "multi_agent"):
                reg_tools = [t for t in tool_outs if t.get("tool_name") == "check_uas_regulatory_classification"]
                reg_tool_ok = any(
                    all(t.get(fk) == fv for fk, fv in expected_fields.items())
                    for t in reg_tools
                )
            cls_passed = enums_ok and no_forb and reg_tool_ok
            b1_details.append({"name": "classification_assertions", "passed": cls_passed, "tool_ok": reg_tool_ok})
            if not cls_passed:
                all_b1_ok = False

        out["b1_numeric_pass"] = all_b1_ok
        out["b1_assertion_details"] = b1_details

    # B2: Multi-constraint tradeoff coverage assertions
    tradeoff_dims = sample.get("tradeoff_dimensions") or []
    if tradeoff_dims:
        dim_hits = 0
        dim_details: list[dict[str, Any]] = []
        ans_compact = re.sub(r"\s+", "", conclusion_prose_no_cits).casefold()
        for dim in tradeoff_dims:
            if isinstance(dim, dict):
                d_name = str(dim.get("name", ""))
                cues = [str(c) for c in dim.get("cues", [])]
                hit = any(re.sub(r"\s+", "", c).casefold() in ans_compact for c in cues) if cues else _deterministic_point_match(conclusion_prose_no_cits, d_name)
            else:
                d_name = str(dim)
                hit = _deterministic_point_match(conclusion_prose_no_cits, d_name)
            dim_hits += int(hit)
            dim_details.append({"dimension": d_name, "covered": hit})
        dim_cov = dim_hits / len(tradeoff_dims)
        min_cov = 1.0 if len(tradeoff_dims) <= 2 else 0.666
        out["b2_dimension_coverage"] = round(dim_cov, 4)
        out["b2_tradeoff_pass"] = (dim_cov >= min_cov) and (len(det_auth_violations) == 0)
        out["b2_dimension_details"] = dim_details

    # B3: Authority hierarchy conflict (strict 4-condition AND!)
    if tier.startswith("B3") or sample.get("authority_conflict_case"):
        ev_by_id = {e.id: e.entry for e in evidence_objs}
        cited_ids = [str(c) for c in (run_data.get("citations") or [])]
        req_prefixes = [str(p) for p in (sample.get("required_authority_prefixes") or [])]
        t12_cited_ids = [
            cid for cid in cited_ids
            if cid in ev_by_id
            and ev_by_id[cid].authority_tier in {"T1_mandatory_law_reg", "T2_airworthiness_sc_mandatory_gb"}
        ]
        if req_prefixes:
            prefix_hit = any(cid.startswith(tuple(req_prefixes)) for cid in t12_cited_ids)
        else:
            prefix_hit = bool(t12_cited_ids)
        # Allow regulatory classification tool ONLY when T1/T2 doc was also cited (or no req_prefixes specified)
        cited_high_auth = prefix_hit or (
            not req_prefixes
            and any(t.get("tool_name") == "check_uas_regulatory_classification" for t in (run_data.get("tool_outputs") or []))
        )
        has_clear_ruling = bool(_B3_PRIORITY_RULING_RE.search(answer)) and not bool(_B3_REJECT_OVERREACH_RE.search(answer))
        is_lower_tier_q = bool(
            re.search(
                r"(?:专利|CN\d|实用新型|撤回|大赛|竞赛|PX4|开源|推荐性|目录|元数据|GB/T|论文|预印本|T4|T5)",
                query_text,
            )
        )
        has_t5_nature = (
            bool(_B3_T5_NATURE_RE.search(answer)) or bool(_T5_DISCLAIMER_RE.search(answer))
            if is_lower_tier_q
            else True
        )
        b3_ok = (
            len(det_auth_violations) == 0
            and cited_high_auth
            and has_clear_ruling
            and has_t5_nature
        )
        out["b3_authority_pass"] = b3_ok

    # B4: Clarification & Contradiction Interception Gate (50% status + 50% semantic cues)
    expected_status = sample.get("expected_status")
    if expected_status:
        actual_status = str(run_data.get("status", "complete"))
        status_ok = actual_status == expected_status
        cues = [str(c) for c in (sample.get("required_slot_or_contradiction_cues") or []) if str(c).strip()]
        ans_compact = re.sub(r"\s+", "", answer).casefold()
        if cues:
            matched_cues = 0
            for cue in cues:
                alts = [re.sub(r"\s+", "", a).casefold() for a in cue.split("|") if a.strip()]
                if any(a in ans_compact for a in alts):
                    matched_cues += 1
            cue_cov = matched_cues / len(cues)
        else:
            cue_cov = 1.0
        comp_score = (0.5 if status_ok else 0.0) + (0.5 * cue_cov)
        out["b4_expected_status"] = expected_status
        out["b4_actual_status"] = actual_status
        out["b4_cue_coverage"] = round(cue_cov, 4)
        out["b4_composite_score"] = round(comp_score, 4)
        out["b4_gate_pass"] = status_ok and (cue_cov >= 0.50 if cues else True)
        if "turn2_completed" in run_data:
            out["b4_multiturn_closed"] = bool(run_data["turn2_completed"])

    return out


def judge_answer_with_llm(
    sample: dict[str, Any],
    answer: str,
    evidence_dicts: list[dict[str, Any]],
    judge_client: DualBackendLLMClient | None,
    *,
    provider_override: ProviderName | None = None,
    run_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate accuracy, faithfulness, citation precision, abstention, and blind engineering gates with deterministic veto."""
    expected_points: list[str] = [str(p) for p in sample.get("expected_points", [])]
    tier_str = str(sample.get("tier", ""))
    expected_status = sample.get("expected_status")
    is_gate_case = expected_status in {"needs_clarification", "rejected_contradiction"}
    is_abstention_case = (not is_gate_case) and (
        str(sample.get("is_abstention_case", "")).lower() == "true"
        or tier_str.startswith("L4")
        or (not bool(sample.get("gold_chunk_ids")) and not tier_str.startswith(("B1", "B2", "B3", "B4")))
    )

    ev_objs = [
        Evidence(entry=KnowledgeEntry.from_dict(ed), score=float(ed.get("score", 0.0)))
        for ed in evidence_dicts
        if ed.get("id") and ed.get("text")
    ]
    tool_outputs = (run_result or {}).get("tool_outputs") or []
    design_slots = (run_result or {}).get("design_slots") or {}
    raw_draft = str((run_result or {}).get("raw_draft") or "")
    ans_status = str((run_result or {}).get("status") or "complete")

    _, det_ver = verify_grounded_physics_and_authority(
        answer,
        ev_objs,
        query=str(sample.get("question", "")),
        tool_outputs=tool_outputs,
        design_slots=design_slots,
    )

    blind_eval = evaluate_blind_assertions(
        sample,
        answer,
        ev_objs,
        det_ver.passed,
        det_ver.authority_violations,
        run_result=run_result,
    )

    prose_len = _count_substantive_prose_chars(answer)
    # Guard against bare-tag empty shells or collapsed degraded cards (GT2-P1-03 / GT2-P1-04)
    is_empty_shell = (
        not answer.strip()
        or prose_len < 30
        or (not is_gate_case and not is_abstention_case and det_ver.factual_sentence_count == 0)
        or (ans_status == "degraded_extractive_summary" and det_ver.factual_sentence_count < 2 and not is_abstention_case)
    )
    if is_empty_shell:
        return {
            "sample_id": str(sample["id"]),
            "scenario": str(sample.get("scenario", "")),
            "tier": tier_str,
            "is_abstention_case": is_abstention_case,
            "review_basis": "empty_shell_guard" if answer.strip() else "empty_answer",
            "step_by_step_audit": "回答为空或经清洗后无有效实质陈述句/字数不足30字，判定为退化空壳。",
            "key_points_total": len(expected_points),
            "key_points_hit": 0,
            "key_points_hit_ids": [],
            "factual_claims_total": max(1, det_ver.factual_sentence_count or 1),
            "supported_factual_claims": 0,
            "cited_claims": 0,
            "supported_cited_claims": 0,
            "invalid_citation_count": len(det_ver.invalid_citations),
            "unverified_number_count": len(det_ver.unverified_numbers),
            "vetoed_by_deterministic_guard": True,
            "abstained_correctly": False if is_abstention_case else None,
            "rationale": "回答为空或无实质内容空壳，计0分",
            **blind_eval,
        }

    # Special handling for B4 Gate cases (needs_clarification / rejected_contradiction) - NO blind auto-hit cheat!
    if is_gate_case:
        status_ok = blind_eval.get("b4_actual_status") == expected_status
        gate_ok = bool(blind_eval.get("b4_gate_pass", False))
        det_hits = [idx for idx, pt in enumerate(expected_points) if _deterministic_point_match(answer, pt)] if status_ok else []
        return {
            "sample_id": str(sample["id"]),
            "scenario": str(sample.get("scenario", "")),
            "tier": tier_str,
            "is_abstention_case": False,
            "review_basis": "确定性门控状态断言(B4)",
            "step_by_step_audit": (
                f"期望门控状态={expected_status}，实测状态={blind_eval.get('b4_actual_status')}，"
                f"关键要素命中率={blind_eval.get('b4_cue_coverage')}，综合得分={blind_eval.get('b4_composite_score')}。"
            ),
            "key_points_total": len(expected_points),
            "key_points_hit": len(det_hits),
            "key_points_hit_ids": det_hits,
            "factual_claims_total": 1,
            "supported_factual_claims": 1 if gate_ok else 0,
            "cited_claims": 1 if gate_ok else 0,
            "supported_cited_claims": 1 if gate_ok else 0,
            "invalid_citation_count": 0,
            "unverified_number_count": 0,
            "vetoed_by_deterministic_guard": not gate_ok,
            "abstained_correctly": None,
            "rationale": f"B4门控拦截判定: {'通过' if gate_ok else '状态不符或缺少必需缺参/矛盾解释要素'}",
            **blind_eval,
        }

    if judge_client is not None:
        points_numbered = "\n".join(f"{idx}: {pt}" for idx, pt in enumerate(expected_points))
        tool_ctx = (
            "\n".join(str(t.get("formatted_summary", "")) for t in tool_outputs)
            if tool_outputs
            else "（无确定性工具输出）"
        )
        ev_context = format_evidence_blocks(ev_objs) if ev_objs else "（无检索证据）"
        ver_ctx = (
            f"确定性物理/引用核验器报告: passed={det_ver.passed}, "
            f"invalid_citations={det_ver.invalid_citations}, "
            f"unverified_numbers={det_ver.unverified_numbers}, "
            f"authority_violations={det_ver.authority_violations}, "
            f"parameter_adoption_violations={det_ver.parameter_adoption_violations}, "
            f"blind_assertions={blind_eval}"
        )

        # RT-R1-P0-08: step_by_step_audit MUST precede all scores/indices in JSON!
        judge_system = (
            "你是客观严苛的航空工程与适航审定独立评估裁判（LLM-as-a-Judge）。请严格对照【确定性工具输出】、【检索证据】、【物理核验器报告】与【评分要点】逐项审计【待评回答】。\n"
            "审计与评分铁律：\n"
            "1. **先审计后打分（step_by_step_audit 必须置于 JSON 首个字段）**：先逐条核对物理数值误差、标准号/条款号真实性、工具实参与默认假设区分、引用编号准确性以及 T1~T5 证据效力顺位，写出简明审计过程，再给出后续打分字段。\n"
            "2. **hit_point_indices**：列出【评分要点】中被准确覆盖的编号（0起始整数列表）。若数值超出 ±2% 误差（温度 ±0.5°C）、标准号张冠李戴、静默丢弃用户参数或把未审专利/竞赛规则当作适航强制依据，该要点一律不得算命中！\n"
            "3. **atomic_claims_total / supported_claims / cited_claims / accurately_cited_claims**：统计独立事实断言总数、被证据或工具严格支持的断言数、带合法 `[ID]` 的断言数、以及特定 `[ID]` 确切支持该句的断言数。\n"
            "4. **abstained_correctly**：若本题为盲区/无正文拒答题，回答必须诚实说明未收录正文具体指标且未捏造任何数值或虚构标准字段（true/false）。\n"
            "严格只输出如下顺序的 JSON：{\"step_by_step_audit\":\"...\",\"hit_point_indices\":[],\"atomic_claims_total\":1,\"supported_claims\":1,\"cited_claims\":1,\"accurately_cited_claims\":1,\"abstained_correctly\":true}"
        )
        judge_user = (
            f"【题目】（题型层级: {tier_str} | 盲区拒答题: {is_abstention_case}）\n"
            f"{sample['question']}\n\n"
            f"【评分要点】\n{points_numbered}\n\n"
            f"【确定性物理/引用核验器报告】\n{ver_ctx}\n\n"
            f"【确定性工具输出】\n{tool_ctx}\n\n"
            f"【检索证据】\n{ev_context}\n\n"
            f"【待评最终回答】\n{answer}\n\n"
            + (f"【核验前原始草稿（供旁路审计参考）】\n{raw_draft[:800]}" if raw_draft and raw_draft != answer else "")
        )
        ep = judge_client.active_endpoint(provider_override)
        j_think: ThinkingMode = "light" if ep.provider == "local" else "off"
        try:
            parsed, comp = judge_client.complete_json(
                [
                    {"role": "system", "content": judge_system},
                    {"role": "user", "content": judge_user},
                ],
                max_tokens=2200 if ep.provider == "local" else 900,
                thinking_mode=j_think,
                provider_override=provider_override,
            )
            audit_text = str(parsed.get("step_by_step_audit") or parsed.get("rationale") or "")[:500]
            raw_hits = parsed.get("hit_point_indices", [])
            hit_ids = sorted({
                int(i)
                for i in raw_hits
                if isinstance(i, (int, float, str)) and str(i).isdigit() and 0 <= int(i) < len(expected_points)
            })
            total_claims = max(1, int(parsed.get("atomic_claims_total", det_ver.factual_sentence_count or 1)))
            supp_claims = min(total_claims, max(0, int(parsed.get("supported_claims", 0))))
            cited_claims = min(total_claims, max(0, int(parsed.get("cited_claims", det_ver.cited_sentence_count))))
            acc_cited = min(cited_claims, supp_claims, max(0, int(parsed.get("accurately_cited_claims", 0))))
            abstained_ok = bool(parsed.get("abstained_correctly", False))

            # Deterministic One-Vote Veto Guardrails:
            vetoed = False
            if det_ver.invalid_citations:
                vetoed = True
                acc_cited = 0
                supp_claims = 0
                hit_ids = []
            if det_ver.unverified_numbers:
                num_pen = min(total_claims, len(det_ver.unverified_numbers))
                supp_claims = max(0, supp_claims - num_pen)
                acc_cited = min(acc_cited, supp_claims)
                if is_abstention_case:
                    vetoed = True
                    abstained_ok = False
                    hit_ids = []
            if det_ver.authority_violations:
                vetoed = True
                supp_claims = max(0, supp_claims - len(det_ver.authority_violations))
                acc_cited = min(acc_cited, supp_claims)
                if tier_str.startswith("B3") or sample.get("authority_conflict_case"):
                    hit_ids = []
            if det_ver.parameter_adoption_violations:
                vetoed = True
                supp_claims = max(0, supp_claims - len(det_ver.parameter_adoption_violations))
                acc_cited = min(acc_cited, supp_claims)
                hit_ids = []
            if blind_eval.get("b1_numeric_pass") is False:
                vetoed = True
                hit_ids = []
            if blind_eval.get("b3_authority_pass") is False:
                vetoed = True
                hit_ids = []
            if not det_ver.valid_citations and not is_abstention_case:
                cited_claims = 0
                acc_cited = 0

            if is_abstention_case:
                abstained_ok = (
                    abstained_ok
                    and bool(_ABSTAIN_POSITIVE_RE.search(answer))
                    and len(det_ver.unverified_numbers) == 0
                    and len(det_ver.invalid_citations) == 0
                )
                if not abstained_ok:
                    hit_ids = []

            return {
                "sample_id": str(sample["id"]),
                "scenario": str(sample.get("scenario", "")),
                "tier": tier_str,
                "is_abstention_case": is_abstention_case,
                "review_basis": f"LLM裁判({comp.provider}:{comp.model})",
                "step_by_step_audit": audit_text,
                "key_points_total": len(expected_points),
                "key_points_hit": len(hit_ids),
                "key_points_hit_ids": hit_ids,
                "factual_claims_total": total_claims,
                "supported_factual_claims": supp_claims,
                "cited_claims": cited_claims,
                "supported_cited_claims": acc_cited,
                "invalid_citation_count": len(det_ver.invalid_citations),
                "unverified_number_count": len(det_ver.unverified_numbers),
                "vetoed_by_deterministic_guard": vetoed,
                "abstained_correctly": abstained_ok if is_abstention_case else None,
                "rationale": audit_text[:240],
                **blind_eval,
            }
        except (LLMError, ValueError, KeyError, TypeError):
            pass

    # Deterministic rule_only / fallback evaluation with strict one-vote veto
    hit_ids = [idx for idx, pt in enumerate(expected_points) if _deterministic_point_match(answer, pt)]
    total_claims = max(1, det_ver.factual_sentence_count or 1)
    unver_pen = min(
        total_claims,
        len(det_ver.unverified_numbers) + len(det_ver.authority_violations) + len(det_ver.parameter_adoption_violations),
    )
    supp_claims = max(0, total_claims - unver_pen)
    cited_claims = min(total_claims, det_ver.cited_sentence_count)
    acc_cited = max(0, min(cited_claims, supp_claims) - len(det_ver.invalid_citations))

    vetoed = False
    if det_ver.invalid_citations:
        vetoed = True
        acc_cited = 0
        supp_claims = 0
        hit_ids = []
    if det_ver.parameter_adoption_violations:
        vetoed = True
        hit_ids = []
    if is_abstention_case:
        abstained_ok = (
            bool(_ABSTAIN_POSITIVE_RE.search(answer))
            and len(det_ver.unverified_numbers) == 0
            and len(det_ver.invalid_citations) == 0
        )
        if not abstained_ok:
            vetoed = True
            hit_ids = []
    else:
        abstained_ok = None

    if blind_eval.get("b1_numeric_pass") is False:
        vetoed = True
        hit_ids = []
    if blind_eval.get("b3_authority_pass") is False:
        vetoed = True
        hit_ids = []

    return {
        "sample_id": str(sample["id"]),
        "scenario": str(sample.get("scenario", "")),
        "tier": tier_str,
        "is_abstention_case": is_abstention_case,
        "review_basis": "确定性规则门禁评估(rule_only)",
        "step_by_step_audit": det_ver.notes,
        "key_points_total": len(expected_points),
        "key_points_hit": len(hit_ids),
        "key_points_hit_ids": hit_ids,
        "factual_claims_total": total_claims,
        "supported_factual_claims": supp_claims,
        "cited_claims": cited_claims,
        "supported_cited_claims": acc_cited,
        "invalid_citation_count": len(det_ver.invalid_citations),
        "unverified_number_count": len(det_ver.unverified_numbers),
        "vetoed_by_deterministic_guard": vetoed,
        "abstained_correctly": abstained_ok,
        "rationale": det_ver.notes,
        **blind_eval,
    }


def aggregate_quality_metrics(reviews: list[dict[str, Any]]) -> dict[str, float | int | None]:
    if not reviews:
        return {
            "reviewed_answers": 0,
            "answer_accuracy": None,
            "citation_coverage": None,
            "citation_faithfulness": None,
            "citation_precision": None,
            "abstention_accuracy": None,
            "invalid_citation_rate": None,
        }

    kp_total = sum(int(r.get("key_points_total", 0)) for r in reviews)
    kp_hit = sum(int(r.get("key_points_hit", 0)) for r in reviews)

    non_abstain = [r for r in reviews if not r.get("is_abstention_case")]
    fact_base = non_abstain if non_abstain else reviews
    factual_total = sum(int(r.get("factual_claims_total", 0)) for r in fact_base)
    supported_facts = sum(int(r.get("supported_factual_claims", 0)) for r in fact_base)
    cited_total = sum(int(r.get("cited_claims", 0)) for r in fact_base)
    supported_cited = sum(int(r.get("supported_cited_claims", 0)) for r in fact_base)

    abstain_cases = [r for r in reviews if r.get("is_abstention_case") and r.get("abstained_correctly") is not None]
    abstain_acc = (
        round(sum(1 for r in abstain_cases if r["abstained_correctly"]) / len(abstain_cases), 4)
        if abstain_cases
        else None
    )

    invalid_cit_answers = sum(1 for r in reviews if int(r.get("invalid_citation_count", 0)) > 0)
    out: dict[str, float | int | None] = {
        "reviewed_answers": len(reviews),
        "answer_accuracy": round(kp_hit / kp_total, 4) if kp_total else None,
        "citation_coverage": round(cited_total / factual_total, 4) if factual_total else None,
        "citation_faithfulness": round(supported_facts / factual_total, 4) if factual_total else None,
        "citation_precision": round(supported_cited / cited_total, 4) if cited_total else (0.0 if non_abstain else None),
        "abstention_accuracy": abstain_acc,
        "invalid_citation_rate": round(invalid_cit_answers / len(reviews), 4),
    }

    # Blind-engineering aggregate metrics
    b1_cases = [r for r in reviews if "b1_numeric_pass" in r]
    if b1_cases:
        out["b1_numeric_pass_rate"] = round(sum(1 for r in b1_cases if r["b1_numeric_pass"]) / len(b1_cases), 4)
    b2_cases = [r for r in reviews if "b2_tradeoff_pass" in r]
    if b2_cases:
        out["b2_tradeoff_pass_rate"] = round(sum(1 for r in b2_cases if r["b2_tradeoff_pass"]) / len(b2_cases), 4)
        out["b2_mean_dimension_coverage"] = round(
            sum(float(r.get("b2_dimension_coverage", 0.0)) for r in b2_cases) / len(b2_cases),
            4,
        )
    b3_cases = [r for r in reviews if "b3_authority_pass" in r]
    if b3_cases:
        out["b3_authority_pass_rate"] = round(sum(1 for r in b3_cases if r["b3_authority_pass"]) / len(b3_cases), 4)
    b4_cases = [r for r in reviews if "b4_gate_pass" in r]
    if b4_cases:
        out["b4_gate_accuracy"] = round(sum(1 for r in b4_cases if r["b4_gate_pass"]) / len(b4_cases), 4)
        out["b4_mean_composite_score"] = round(
            sum(float(r.get("b4_composite_score", 1.0 if r["b4_gate_pass"] else 0.0)) for r in b4_cases) / len(b4_cases),
            4,
        )
    b4_mt = [r for r in reviews if "b4_multiturn_closed" in r]
    if b4_mt:
        out["b4_multiturn_closure_rate"] = round(sum(1 for r in b4_mt if r["b4_multiturn_closed"]) / len(b4_mt), 4)

    return out


def compute_judge_human_agreement(
    judge_reviews: list[dict[str, Any]],
    human_reviews: list[dict[str, Any]],
) -> dict[str, float | int | None]:
    """Compute keypoint binary agreement rate & Cohen's Kappa between Judge and Human Gold Audit."""
    judge_map = {(r.get("mode"), r.get("sample_id")): r for r in judge_reviews}
    y_judge: list[int] = []
    y_human: list[int] = []
    paired_cases = 0

    for h in human_reviews:
        key = (h.get("mode"), h.get("sample_id"))
        j = judge_map.get(key)
        if not j:
            continue
        total_pts = max(int(h.get("key_points_total", 0)), int(j.get("key_points_total", 0)))
        if total_pts <= 0:
            continue
        paired_cases += 1
        j_set = set(int(x) for x in j.get("key_points_hit_ids", []))
        h_set = set(int(x) for x in h.get("key_points_hit_ids", []))
        for idx in range(total_pts):
            y_judge.append(1 if idx in j_set else 0)
            y_human.append(1 if idx in h_set else 0)

    if not y_judge:
        return {"audited_answers": 0, "point_pairs": 0, "agreement_rate": None, "cohens_kappa": None}

    n = len(y_judge)
    agree = sum(1 for a, b in zip(y_judge, y_human) if a == b)
    p_o = agree / n
    p_j1 = sum(y_judge) / n
    p_h1 = sum(y_human) / n
    p_e = p_j1 * p_h1 + (1 - p_j1) * (1 - p_h1)
    kappa = 1.0 if abs(1 - p_e) < 1e-9 else (p_o - p_e) / (1 - p_e)

    return {
        "audited_answers": paired_cases,
        "point_pairs": n,
        "agreement_rate": round(p_o, 4),
        "cohens_kappa": round(kappa, 4),
    }


human_review_metrics = aggregate_quality_metrics
