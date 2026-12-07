from __future__ import annotations

import hashlib
import json
import math
import re
import threading
from collections import defaultdict
from pathlib import Path
from typing import Any, Protocol

import jieba
import lancedb

from .config import Settings
from .schemas import (
    AUTHORITY_RANK,
    Evidence,
    KnowledgeEntry,
    VALID_CATEGORIES,
    VALID_DISCIPLINES,
)


_EXACT_CODE_RE = re.compile(
    r"(?:GB(?:/T)?\s*\d{3,6}(?:\.\d+)?(?:-\d{4})?|(?:HB|MH/T)\s*\d{3,5}(?:-\d{4})?"
    r"|CCAR-\d+(?:-R\d+)?(?:部)?|SC-21-\d{3}|(?:AP|AC)-\d{2}-AA-\d{4}-\d{2}[A-Z0-9]*"
    r"|PEU\.[A-Z]\d{3}[A-Za-z]?|AEC\.\d{4}[A-Za-z]?|VHS\.\d{4}[A-Za-z]?|VHS\.[A-Z]\.\d+"
    r"|(?:第\s*)?TP\.[A-Z]\d{3}[A-Za-z]?(?:\s*条)?"
    r"|CN\d{8,12}[A-Z]?|第\s*\d+\.\d+[A-Za-z]?\s*条|第[一二三四五六七八九十百零]+条(?![件款目例])"
    r"|CARD-[A-Z]{3}-\d{3,4}|[A-Z]{2,6}_[A-Z0-9_]{2,20})"
)

_CATALOG_META_QUERY_CUE_RE = re.compile(
    r"(?:GB(?:/T)?\s*\d|国家标准|标准目录|实施日期|发布日期|现行|即将实施|元数据)",
    flags=re.IGNORECASE,
)

_OVERVIEW_HUB_QUERY_RE = re.compile(r"总述|概述|背景|定位|构型|座位数|最大起飞|设计巡航|对比|路线")

EXPECTED_SPARSE_LINEAR_SHA256 = "45c93804d2142b8f6d7ec6914ae23a1eee9c6a1d27d83d908a20d2afb3595ad9"

_AUTHORITY_SOFT_WEIGHT: dict[int, float] = {
    5: 0.020,  # T1: Law & Regulation
    4: 0.015,  # T2: Special Condition & Mandatory GB
    3: 0.010,  # T3: Recommended Std / NASA / Formula Card
    2: 0.005,  # T4: Peer-reviewed Paper & Granted Invention Patent B
    1: 0.000,  # T5: Pending Patent A / Utility U / Competition / Community / Catalog Meta
}


def normalize_exact_code(raw: str) -> str:
    compact = re.sub(r"\s+", "", raw).upper()
    if compact.startswith("CCAR-") and compact.endswith("部"):
        compact = compact[:-1]
    if compact.startswith("第TP.") and compact.endswith("条"):
        compact = compact[1:-1]
    return compact


def extract_exact_codes(text: str) -> list[str]:
    codes: list[str] = []
    for m in _EXACT_CODE_RE.finditer(text or ""):
        norm = normalize_exact_code(m.group(0))
        if norm:
            codes.append(norm)
            # Also index year-stripped GB prefix if full GB code is given (e.g. GB/T38997-2020 -> GB/T38997)
            if norm.startswith("GB") and "-" in norm:
                codes.append(norm.split("-", 1)[0])
    return codes


class EmbedRerankBackend(Protocol):
    def encode_queries(self, texts: list[str]) -> tuple[list[list[float]], list[dict[str, float]]]:
        ...

    def encode_passages(
        self, texts: list[str], batch_size: int = 16
    ) -> tuple[list[list[float]], list[dict[str, float]]]:
        ...

    def rerank_pairs(
        self,
        query: str,
        passages: list[str],
        batch_size: int = 18,
        *,
        query_sparse_self_energy: float | None = None,
    ) -> list[dict[str, float]]:
        ...


_BGEM3_SINGLETON_CACHE: dict[tuple[str, bool], "BgeM3Backend"] = {}
_BGEM3_CACHE_LOCK = threading.Lock()


def get_shared_bge_backend(model_path: Path, use_fp16: bool = True) -> "BgeM3Backend":
    key = (str(model_path.resolve()), bool(use_fp16))
    with _BGEM3_CACHE_LOCK:
        cached = _BGEM3_SINGLETON_CACHE.get(key)
        if cached is not None and getattr(cached, "_initialized", False):
            return cached
    instance = BgeM3Backend(model_path, use_fp16=use_fp16, _allow_direct=True)
    with _BGEM3_CACHE_LOCK:
        _BGEM3_SINGLETON_CACHE[key] = instance
    return instance


class BgeM3Backend:
    """Singleton FP16 BGE-M3 backend providing Dense + Learned Sparse + ColBERT reranking under lock & inference_mode."""

    def __new__(cls, model_path: Path, use_fp16: bool = True, *, _allow_direct: bool = False) -> "BgeM3Backend":
        if not _allow_direct:
            key = (str(model_path.resolve()), bool(use_fp16))
            with _BGEM3_CACHE_LOCK:
                cached = _BGEM3_SINGLETON_CACHE.get(key)
                if cached is not None and getattr(cached, "_initialized", False):
                    return cached
                inst = super().__new__(cls)
                inst._initialized = False  # type: ignore[attr-defined]
                inst._cache_key = key  # type: ignore[attr-defined]
                return inst
        inst = super().__new__(cls)
        inst._initialized = False  # type: ignore[attr-defined]
        inst._cache_key = None  # type: ignore[attr-defined]
        return inst

    def __init__(self, model_path: Path, use_fp16: bool = True, *, _allow_direct: bool = False):
        if getattr(self, "_initialized", False):
            return
        if not model_path.exists():
            raise FileNotFoundError(
                f"BGE-M3 模型目录不存在: {model_path}。请确认 models/bge-m3 已就绪。"
            )
        for w_name in ("pytorch_model.bin", "colbert_linear.pt", "sparse_linear.pt"):
            w_path = model_path / w_name
            if not w_path.is_file() or w_path.stat().st_size <= 1024:
                raise FileNotFoundError(
                    f"BGE-M3 必需权重文件缺失或体积异常 (<=1024B): {w_path}。"
                    "缺失 sparse_linear.pt 将导致稀疏线性头随机初始化，请执行 scripts/download_models.py --only embedding 补全。"
                )
        sparse_path = model_path / "sparse_linear.pt"
        if (model_path / "pytorch_model.bin").stat().st_size > 100_000_000:
            sparse_sha = hashlib.sha256(sparse_path.read_bytes()).hexdigest()
            if sparse_sha != EXPECTED_SPARSE_LINEAR_SHA256:
                raise ValueError(
                    f"BGE-M3 sparse_linear.pt SHA-256 校验失败: {sparse_sha} != {EXPECTED_SPARSE_LINEAR_SHA256}"
                )

        import torch
        from FlagEmbedding import BGEM3FlagModel

        self._torch = torch
        self._infer_lock = threading.Lock()
        self.model_path = model_path
        self.model = BGEM3FlagModel(str(model_path), use_fp16=use_fp16)
        self._initialized = True
        cache_key = getattr(self, "_cache_key", None)
        if cache_key is not None:
            with _BGEM3_CACHE_LOCK:
                _BGEM3_SINGLETON_CACHE[cache_key] = self

    @staticmethod
    def _clean_sparse(raw_weights: list[dict[Any, Any]]) -> list[dict[str, float]]:
        cleaned: list[dict[str, float]] = []
        for item in raw_weights:
            cleaned.append({
                str(k): round(float(v), 5)
                for k, v in item.items()
                if float(v) > 0.0
            })
        return cleaned

    def encode_queries(self, texts: list[str]) -> tuple[list[list[float]], list[dict[str, float]]]:
        if not texts:
            return [], []
        with self._infer_lock, self._torch.inference_mode():
            out: Any = self.model.encode(
                texts,
                batch_size=min(len(texts), 16),
                max_length=512,
                return_dense=True,
                return_sparse=True,
                return_colbert_vecs=False,
            )
        return out["dense_vecs"].tolist(), self._clean_sparse(out["lexical_weights"])

    def encode_passages(
        self, texts: list[str], batch_size: int = 16
    ) -> tuple[list[list[float]], list[dict[str, float]]]:
        if not texts:
            return [], []
        with self._infer_lock, self._torch.inference_mode():
            out: Any = self.model.encode(
                texts,
                batch_size=batch_size,
                max_length=1024,
                return_dense=True,
                return_sparse=True,
                return_colbert_vecs=False,
            )
        return out["dense_vecs"].tolist(), self._clean_sparse(out["lexical_weights"])

    def rerank_pairs(
        self,
        query: str,
        passages: list[str],
        batch_size: int = 18,
        *,
        query_sparse_self_energy: float | None = None,
    ) -> list[dict[str, float]]:
        if not passages:
            return []
        s_self = query_sparse_self_energy
        if s_self is None:
            _, q_sparses = self.encode_queries([query])
            q_sp = q_sparses[0] if q_sparses else {}
            s_self = sum(float(w) * float(w) for w in q_sp.values() if float(w) > 0.0)
        denom_base = max(0.5 * float(s_self), 0.35)

        pairs = [(query, passage) for passage in passages]
        with self._infer_lock, self._torch.inference_mode():
            scores: Any = self.model.compute_score(
                pairs,
                batch_size=min(batch_size, 16),
                max_query_length=256,
                max_passage_length=1024,
                weights_for_different_modes=[0.4, 0.2, 0.4],
            )
        dense_list = scores["dense"]
        sparse_list = scores["sparse"]
        colbert_list = scores["colbert"]
        results: list[dict[str, float]] = []
        for i in range(len(passages)):
            sp_raw = max(0.0, float(sparse_list[i]))
            sp_norm = sp_raw / (sp_raw + denom_base)
            c_clip = min(1.0, max(0.0, float(colbert_list[i])))
            d_clip = min(1.0, max(0.0, float(dense_list[i])))
            base_rerank = 0.45 * c_clip + 0.35 * d_clip + 0.20 * sp_norm
            results.append({
                "score": base_rerank,
                "dense": d_clip,
                "sparse": sp_norm,
                "colbert": c_clip,
            })
        return results


class JiebaLightweightBackend:
    """Deterministic CPU backend used solely in fast unit tests (never silently substituted in production)."""

    def __init__(self, dim: int = 32):
        self.dim = dim

    @staticmethod
    def _tokens(text: str) -> dict[str, float]:
        weights: dict[str, float] = defaultdict(float)
        lowered = text.casefold()
        for code in extract_exact_codes(text):
            weights[f"CODE:{code}"] += 2.5
        for tok in jieba.cut_for_search(lowered):
            tok = tok.strip()
            if len(tok) >= 2 or (tok and tok.isalnum()):
                weights[tok] += 1.0
        return dict(weights)

    def _vec(self, sparse: dict[str, float]) -> list[float]:
        vec = [0.0] * self.dim
        for tok, w in sparse.items():
            vec[hash(tok) % self.dim] += w
        norm = sum(x * x for x in vec) ** 0.5 or 1.0
        return [x / norm for x in vec]

    def encode_queries(self, texts: list[str]) -> tuple[list[list[float]], list[dict[str, float]]]:
        sp = [self._tokens(t) for t in texts]
        return [self._vec(s) for s in sp], sp

    def encode_passages(
        self, texts: list[str], batch_size: int = 16
    ) -> tuple[list[list[float]], list[dict[str, float]]]:
        return self.encode_queries(texts)

    def rerank_pairs(
        self,
        query: str,
        passages: list[str],
        batch_size: int = 18,
        *,
        query_sparse_self_energy: float | None = None,
    ) -> list[dict[str, float]]:
        q_sp = self._tokens(query)
        q_norm = sum(q_sp.values()) or 1.0
        results: list[dict[str, float]] = []
        for p in passages:
            p_sp = self._tokens(p)
            overlap = sum(min(w, p_sp.get(tok, 0.0)) for tok, w in q_sp.items()) / q_norm
            score = min(1.0, overlap)
            results.append({"score": score, "dense": score, "sparse": score, "colbert": score})
        return results


def build_lancedb_index(
    entries: list[KnowledgeEntry],
    settings: Settings,
    backend: EmbedRerankBackend | None = None,
    batch_size: int = 16,
) -> int:
    if not entries:
        raise ValueError("Cannot build LanceDB index from an empty knowledge base")
    encoder = backend or get_shared_bge_backend(settings.bge_model_path)

    index_texts = [entry.build_index_text() for entry in entries]
    dense_vecs: list[list[float]] = []
    sparse_dicts: list[dict[str, float]] = []

    for start in range(0, len(index_texts), batch_size):
        batch = index_texts[start : start + batch_size]
        d_batch, s_batch = encoder.encode_passages(batch, batch_size=batch_size)
        dense_vecs.extend(d_batch)
        sparse_dicts.extend(s_batch)
        print(f"Encoded {min(start + len(batch), len(index_texts))}/{len(index_texts)} chunks with BGE-M3 (Dense+Sparse)")

    rows: list[dict[str, Any]] = []
    for entry, idx_txt, vec, sp in zip(entries, index_texts, dense_vecs, sparse_dicts, strict=True):
        rows.append({
            **entry.as_dict(),
            "index_text": idx_txt,
            "vector": [float(x) for x in vec],
            "sparse_json": json.dumps(sp, ensure_ascii=False),
        })

    settings.lancedb_path.mkdir(parents=True, exist_ok=True)
    db = lancedb.connect(str(settings.lancedb_path))
    db.create_table(settings.lancedb_table, data=rows, mode="overwrite")
    return len(rows)


class HybridRetriever:
    """Lock-free LanceDB + Singleton FP16 BGE-M3 (Dense + Sparse + Capped Exact Boost + Authority Tier + ColBERT) retriever."""

    def __init__(
        self,
        entries: list[KnowledgeEntry],
        table: Any,
        backend: EmbedRerankBackend,
        *,
        recall_pool_k: int = 30,
        rerank_pool_k: int = 20,
    ):
        if not entries:
            raise ValueError("HybridRetriever requires a non-empty entry list")
        self.entries = entries
        self.by_id: dict[str, KnowledgeEntry] = {e.id: e for e in entries}
        self.index_text_by_id: dict[str, str] = {e.id: e.build_index_text() for e in entries}
        self.table = table
        self.backend = backend
        self.recall_pool_k = recall_pool_k
        self.rerank_pool_k = rerank_pool_k

        self._inverted_sparse: dict[str, list[tuple[str, float]]] = defaultdict(list)
        self._exact_heading_index: dict[str, set[str]] = defaultdict(set)
        self._exact_body_index: dict[str, set[str]] = defaultdict(set)
        self._exact_code_index: dict[str, set[str]] = self._exact_body_index

        arrow_tbl = self.table.to_arrow()
        ids_col = arrow_tbl["id"].to_pylist()
        sp_col = arrow_tbl["sparse_json"].to_pylist()
        for entry_id, sp_raw in zip(ids_col, sp_col):
            entry = self.by_id.get(str(entry_id))
            if entry is None:
                continue
            sp_map: dict[str, float] = json.loads(sp_raw) if sp_raw else {}
            for tok_id, weight in sp_map.items():
                if weight > 0.0:
                    self._inverted_sparse[str(tok_id)].append((entry.id, float(weight)))
            heading_meta = f"{entry.id} {entry.external_id} {entry.section} {entry.title}"
            for code in extract_exact_codes(heading_meta):
                self._exact_heading_index[code].add(entry.id)
            full_meta_text = f"{entry.id} {entry.title} {entry.external_id} {entry.version} {entry.section} {entry.text}"
            for code in extract_exact_codes(full_meta_text):
                self._exact_body_index[code].add(entry.id)

    @classmethod
    def from_settings(cls, settings: Settings, backend: EmbedRerankBackend | None = None) -> "HybridRetriever":
        if not settings.knowledge_path.exists():
            raise FileNotFoundError(
                f"知识库文件不存在: {settings.knowledge_path}。请先运行 python scripts/ingest_kb.py"
            )
        if not settings.lancedb_path.exists():
            raise FileNotFoundError(
                f"LanceDB 索引目录不存在: {settings.lancedb_path}。请先运行 python scripts/ingest_kb.py"
            )
        from .schemas import load_knowledge

        entries = load_knowledge(settings.knowledge_path)
        db = lancedb.connect(str(settings.lancedb_path))
        if settings.lancedb_table not in db.table_names():
            raise RuntimeError(
                f"LanceDB 表 '{settings.lancedb_table}' 不存在，请运行 python scripts/ingest_kb.py 重建索引。"
            )
        table = db.open_table(settings.lancedb_table)
        encoder = backend or get_shared_bge_backend(settings.bge_model_path)
        return cls(
            entries=entries,
            table=table,
            backend=encoder,
            recall_pool_k=settings.recall_pool_k,
            rerank_pool_k=settings.rerank_pool_k,
        )

    def matches_exact_code(self, code: str, entry_id: str) -> bool:
        norm = normalize_exact_code(code)
        return entry_id in self._exact_code_index.get(norm, set())

    def is_low_df_heading_match(self, code: str, entry_id: str, max_df: int = 8) -> bool:
        norm = normalize_exact_code(code)
        h_eids = self._exact_heading_index.get(norm, set())
        return entry_id in h_eids and 0 < len(h_eids) <= max_df

    @staticmethod
    def _sanitize_categories(categories: list[str] | None) -> list[str]:
        if not categories:
            return []
        valid_set = set(VALID_CATEGORIES)
        return sorted({c.strip() for c in categories if c and c.strip() in valid_set})

    @staticmethod
    def _sanitize_disciplines(disciplines: list[str] | None) -> list[str]:
        if not disciplines:
            return []
        valid_set = set(VALID_DISCIPLINES)
        return sorted({d.strip() for d in disciplines if d and d.strip() in valid_set})

    def search(
        self,
        query: str,
        *,
        top_k: int = 6,
        categories: list[str] | None = None,
        preferred_categories: list[str] | None = None,
        disciplines: list[str] | None = None,
        preferred_disciplines: list[str] | None = None,
        en_keywords: str = "",
        matched_subquery: str = "",
        include_catalog_meta: bool | None = None,
        per_source_max: int | None = 2,
    ) -> list[Evidence]:
        clean_q = query.strip()
        if not clean_q:
            return []

        valid_cats = self._sanitize_categories(categories)
        cat_set = set(valid_cats)
        pref_cat_set = set(self._sanitize_categories(preferred_categories))

        valid_discs = self._sanitize_disciplines(disciplines)
        disc_set = set(valid_discs)
        pref_disc_set = set(self._sanitize_disciplines(preferred_disciplines))

        combined_query = f"{clean_q} {en_keywords.strip()}".strip() if en_keywords.strip() else clean_q
        allow_catalog = (
            include_catalog_meta
            if include_catalog_meta is not None
            else bool(_CATALOG_META_QUERY_CUE_RE.search(combined_query))
        )

        def _entry_allowed(entry: KnowledgeEntry) -> bool:
            if not allow_catalog and entry.doc_type == "standard_catalog_meta":
                return False
            if cat_set and entry.category not in cat_set:
                return False
            if disc_set and entry.discipline not in disc_set:
                return False
            return True

        q_vecs, q_sparses = self.backend.encode_queries([combined_query])
        q_vec = q_vecs[0]
        q_sparse = q_sparses[0]

        # 1. Pre-filtered Dense Search in LanceDB
        search_builder = self.table.search(q_vec)
        where_clauses: list[str] = []
        if valid_cats:
            quoted = ", ".join(f"'{c}'" for c in valid_cats)
            where_clauses.append(f"category IN ({quoted})")
        if valid_discs:
            quoted_d = ", ".join(f"'{d}'" for d in valid_discs)
            where_clauses.append(f"discipline IN ({quoted_d})")
        if not allow_catalog:
            where_clauses.append("doc_type != 'standard_catalog_meta'")
        if where_clauses:
            try:
                search_builder = search_builder.where(" AND ".join(where_clauses), prefilter=True)
            except Exception:
                # Graceful fallback if legacy table lacks v2 columns during unit test transition
                if valid_cats:
                    quoted = ", ".join(f"'{c}'" for c in valid_cats)
                    search_builder = self.table.search(q_vec).where(f"category IN ({quoted})", prefilter=True)

        dense_hits = search_builder.limit(self.recall_pool_k).to_list()

        rrf_scores: dict[str, float] = defaultdict(float)
        for rank, row in enumerate(dense_hits, 1):
            eid = str(row["id"])
            entry = self.by_id.get(eid)
            if entry is not None and _entry_allowed(entry):
                rrf_scores[eid] += 1.0 / (50 + rank)

        # 2. Pre-filtered BGE-M3 Learned Sparse Search
        sparse_acc: dict[str, float] = defaultdict(float)
        for tok_id, q_weight in q_sparse.items():
            if q_weight <= 0.0:
                continue
            for eid, d_weight in self._inverted_sparse.get(tok_id, ()):
                entry = self.by_id.get(eid)
                if entry is None or not _entry_allowed(entry):
                    continue
                sparse_acc[eid] += q_weight * d_weight

        positive_sparse = sorted(
            ((eid, sc) for eid, sc in sparse_acc.items() if sc > 0.0),
            key=lambda item: (-item[1], item[0]),
        )[: self.recall_pool_k]
        for rank, (eid, _) in enumerate(positive_sparse, 1):
            rrf_scores[eid] += 1.0 / (50 + rank)

        # 3. Tiered exact-code recall boost & Stage-1 hard injection for low-DF clause headings
        exact_codes_in_q = set(extract_exact_codes(combined_query))
        forced_heading_eids: list[str] = []
        forced_seen: set[str] = set()
        for code in sorted(exact_codes_in_q):
            h_eids = self._exact_heading_index.get(code, set())
            if 0 < len(h_eids) <= 8:
                for eid in sorted(h_eids):
                    entry = self.by_id.get(eid)
                    if entry is not None and _entry_allowed(entry) and eid not in forced_seen:
                        forced_seen.add(eid)
                        forced_heading_eids.append(eid)
                        rrf_scores[eid] += 0.25

            matching_eids = self._exact_body_index.get(code, set())
            if not matching_eids:
                continue
            idf_boost = 0.14 / math.log2(1.5 + len(matching_eids))
            for eid in matching_eids:
                entry = self.by_id.get(eid)
                if entry is not None and _entry_allowed(entry):
                    rrf_scores[eid] += idf_boost

        if not rrf_scores:
            return []

        pool_target = max(self.rerank_pool_k, len(forced_heading_eids))
        candidate_ids = list(forced_heading_eids)
        for eid, _ in sorted(rrf_scores.items(), key=lambda item: (-item[1], item[0])):
            if eid in forced_seen:
                continue
            candidate_ids.append(eid)
            if len(candidate_ids) >= pool_target:
                break
        candidate_passages = [self.index_text_by_id[eid] for eid in candidate_ids]

        # 4. Stage-2 Fine-grained Reranking ([0,1] normalized ColBERT + Dense + Sparse on shared BGE-M3)
        s_self = sum(float(w) * float(w) for w in q_sparse.values() if float(w) > 0.0)
        rerank_details = self.backend.rerank_pairs(
            combined_query,
            candidate_passages,
            query_sparse_self_energy=s_self,
        )

        is_overview_query = bool(_OVERVIEW_HUB_QUERY_RE.search(clean_q))
        scored_evidence: list[Evidence] = []
        for eid, detail in zip(candidate_ids, rerank_details, strict=True):
            entry = self.by_id[eid]
            raw_score = float(detail["score"])
            final_score = raw_score

            # Authority tier soft preference (T1 > T2 > T3 > T4 > T5)
            final_score += _AUTHORITY_SOFT_WEIGHT.get(AUTHORITY_RANK.get(entry.authority_tier, 1), 0.0)

            # Soft discipline / category preference without excluding cross-domain hits
            if pref_disc_set and entry.discipline in pref_disc_set:
                final_score += 0.022
            elif pref_cat_set and entry.category in pref_cat_set:
                final_score += 0.020

            # Tiered exact-code fast-lane (+0.180 low-DF heading vs +0.025 doc-level vs +0.040 low-DF body)
            code_bonus = 0.0
            if exact_codes_in_q:
                for c in exact_codes_in_q:
                    h_eids = self._exact_heading_index.get(c, set())
                    b_eids = self._exact_body_index.get(c, set())
                    if eid in h_eids:
                        code_bonus = max(code_bonus, 0.180 if len(h_eids) <= 8 else 0.025)
                    elif eid in b_eids and len(b_eids) <= 12:
                        code_bonus = max(code_bonus, 0.040)
                final_score += code_bonus

            # Gentle overview-hub specificity suppression when query is not asking for model overview
            is_overview_hub = (
                "总述" in entry.section
                or "编制背景" in entry.section
                or (entry.doc_type == "special_condition" and entry.id.endswith("-C0001") and len(entry.text) > 850)
            )
            if is_overview_hub and not is_overview_query and code_bonus < 0.10:
                final_score -= 0.040

            scored_evidence.append(
                Evidence(
                    entry=entry,
                    score=round(final_score, 6),
                    raw_rerank_score=round(raw_score, 6),
                    dense_score=round(float(detail["dense"]), 6),
                    sparse_score=round(float(detail["sparse"]), 6),
                    colbert_score=round(float(detail["colbert"]), 6),
                    matched_subquery=matched_subquery or clean_q,
                )
            )

        scored_evidence.sort(key=lambda ev: (-ev.score, -ev.entry.authority_rank, ev.id))
        if per_source_max is not None and per_source_max > 0 and len(scored_evidence) > top_k:
            diversified: list[Evidence] = []
            selected_ids: set[str] = set()
            source_counts: dict[str, int] = defaultdict(int)
            for ev in scored_evidence:
                src = ev.entry.source_id or ev.id
                if source_counts[src] < per_source_max:
                    diversified.append(ev)
                    selected_ids.add(ev.id)
                    source_counts[src] += 1
                    if len(diversified) >= top_k:
                        break
            if len(diversified) < top_k:
                for ev in scored_evidence:
                    if ev.id not in selected_ids:
                        diversified.append(ev)
                        if len(diversified) >= top_k:
                            break
            return diversified
        return scored_evidence[:top_k]
