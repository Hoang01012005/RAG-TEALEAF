"""
Module truy xuất RAG cho hệ thống Chè Xanh:
- Dense Vector Search (ChromaDB cosine similarity)
- Dual-BM25 Search (tiếng Việt có dấu + không dấu ASCII)
- Chuẩn hóa câu hỏi: bỏ từ chức năng khi tính BM25, mở rộng từ viết tắt, khôi phục dấu cho câu gõ không dấu
- Độ phủ có xét khoảng cách: đoạn chứa các từ của câu hỏi đứng gần nhau được cộng điểm
- Ưu tiên đúng mục khi câu hỏi gọi tên sâu/bệnh
- Hybrid Fusion bằng Reciprocal Rank Fusion (RRF) có trọng số
- Metadata Filtering theo class_id (0..6), vision_class_key, topic, part_id, has_pesticide_info
- Chế độ strict_class_filter và tự động bổ sung safety chunks (Phần IV)
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Set, Tuple

import numpy as np
from rank_bm25 import BM25Okapi

from config import CLASS_MAPPING, settings
from rag.embeddings import EmbeddingService, get_embedding_service
from rag.evidence import EvidenceScorer
from rag.indexer import deserialize_metadata
from rag.lexicon import DomainLexicon
from rag.vi_text import (  # noqa: F401 - strip_accents, tokenize_vi được module khác import lại từ đây
    AccentRestorer,
    apply_synonyms,
    expand_shorthand,
    has_diacritics,
    normalize_vi,
    search_tokens,
    strip_accents,
    tokenize_vi,
)

logger = logging.getLogger("tea_leaf_rag.retriever")

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _resolve_path(path_value: Optional[str | Path], default_rel: str) -> Path:
    p = Path(path_value) if path_value is not None else Path(default_rel)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def _configure_utf8_stdio() -> None:
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if stream is not None and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


@dataclass
class RetrievedChunk:
    """Kết quả 1 chunk trả về từ hệ thống truy xuất."""

    chunk_id: str
    rank: int
    score: float
    vector_score: Optional[float]
    bm25_score: Optional[float]
    retrieval_source: str
    text: str
    metadata: Dict[str, Any]


class TeaLeafRetriever:
    """Bộ truy xuất Hybrid (ChromaDB Vector + Dual-BM25 + RRF + Metadata Filter)."""

    SAFETY_CHUNK_IDS: Tuple[str, ...] = (
        "p4_01_khai_niem_cach_ly",
        "p4_04_nguyen_tac_4_dung",
    )

    def __init__(
        self,
        persist_dir: Optional[str | Path] = None,
        collection_name: Optional[str] = None,
        embedding_model: Optional[str] = None,
        device: Optional[str] = None,
    ) -> None:
        import chromadb

        self.persist_dir = _resolve_path(persist_dir, settings.RAG_VECTOR_STORE_DIR)
        self.collection_name = (collection_name or settings.RAG_COLLECTION_NAME).strip()
        self.device = device

        meta_path = self.persist_dir.parent / "index_meta.json"
        self.index_meta: Dict[str, Any] = {}
        if meta_path.exists():
            try:
                self.index_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception as exc:
                logger.warning("Không đọc được index_meta.json (%s): %s", meta_path, exc)

        indexed_model = self.index_meta.get("embedding_model")
        if embedding_model is not None:
            self.embedding_model = embedding_model.strip()
            if indexed_model and self.embedding_model != indexed_model:
                logger.warning(
                    "Model embedding truy vấn ('%s') khác với model đã build index ('%s').",
                    self.embedding_model,
                    indexed_model,
                )
        else:
            self.embedding_model = str(indexed_model or settings.RAG_EMBEDDING_MODEL).strip()

        if not self.persist_dir.exists():
            raise RuntimeError(
                f"Không tìm thấy thư mục ChromaDB '{self.persist_dir}'. "
                "Vui lòng chạy 'python -m rag.indexer --rebuild' trước."
            )

        self._client = chromadb.PersistentClient(path=str(self.persist_dir))
        existing_names = [c.name for c in self._client.list_collections()]
        if self.collection_name not in existing_names:
            raise RuntimeError(
                f"Collection '{self.collection_name}' chưa tồn tại trong '{self.persist_dir}'. "
                "Vui lòng chạy 'python -m rag.indexer --rebuild' trước."
            )

        self._collection = self._client.get_collection(name=self.collection_name)
        stored = self._collection.get(include=["documents", "metadatas"])
        ids = stored.get("ids") or []
        docs = stored.get("documents") or []
        raw_metas = stored.get("metadatas") or []

        if not ids:
            raise RuntimeError(
                f"Collection '{self.collection_name}' đang rỗng. "
                "Vui lòng chạy 'python -m rag.indexer --rebuild' trước."
            )

        self._records: List[Dict[str, Any]] = []
        self._id_to_index: Dict[str, int] = {}
        corpus_exact: List[List[str]] = []
        corpus_folded: List[List[str]] = []

        for idx, (cid, doc, raw_meta) in enumerate(zip(ids, docs, raw_metas)):
            meta = deserialize_metadata(raw_meta or {})
            record = {
                "chunk_id": str(cid),
                "text": str(doc or ""),
                "metadata": meta,
                "raw_meta": dict(raw_meta or {}),
            }
            self._records.append(record)
            self._id_to_index[str(cid)] = idx

            section_title = str(meta.get("section_title") or "")
            aliases_text = " ".join(str(a) for a in (meta.get("aliases") or []))
            bm25_doc = f"{section_title} {section_title} {aliases_text} {doc}"
            corpus_exact.append(tokenize_vi(bm25_doc, fold_accents=False))
            corpus_folded.append(tokenize_vi(bm25_doc, fold_accents=True))

        self._bm25_exact = BM25Okapi(corpus_exact)
        self._bm25_folded = BM25Okapi(corpus_folded)
        self._embedder: Optional[EmbeddingService] = None
        self._neighbours: Optional[Dict[str, List[str]]] = None

        label_aliases = {int(c["class_id"]): str(c["disease_vi"]).split("/")[0] for c in CLASS_MAPPING}
        self.lexicon = DomainLexicon(self._records, label_aliases=label_aliases)
        self.restorer = AccentRestorer(self._accent_corpus())
        self.scorer = EvidenceScorer(self._records)

    def _accent_corpus(self) -> List[str]:
        """Văn bản có dấu để học khôi phục dấu: thân đoạn (bỏ dòng tiêu đề lặp), tên mục, bí danh."""
        texts: List[str] = []
        for rec in self._records:
            meta = rec["metadata"]
            texts.append(rec["text"].split("\n", 1)[-1])
            texts.extend([str(meta.get("section_title") or "")] * 2)
            texts.extend(str(a) for a in (meta.get("aliases") or []) if has_diacritics(str(a)))
        return texts

    def prepare_query(self, query: str) -> str:
        """Chuẩn hóa câu hỏi: từ viết tắt, Unicode/đơn vị, khôi phục dấu nếu gõ không dấu, từ đồng nghĩa."""
        text = expand_shorthand(query.strip())
        if not has_diacritics(query):
            text = strip_accents(text)  # "bi con j" -> "bi con gi": từ viết tắt có dấu làm bước khôi phục tưởng câu đã có dấu
        return apply_synonyms(self.restorer.restore(normalize_vi(text)))

    @property
    def records(self) -> List[Dict[str, Any]]:
        """Toàn bộ đoạn tài liệu đã nạp (chunk_id, text, metadata)."""
        return self._records

    @property
    def chunk_count(self) -> int:
        return len(self._records)

    def related_ids(self, chunk_id: str, limit: int = 6) -> List[str]:
        """Các mục có nội dung gần nhất với một mục, theo cosine giữa vector đã lưu trong chỉ mục."""
        if self._neighbours is None:
            stored = self._collection.get(include=["embeddings"])
            vectors = np.asarray(stored["embeddings"], dtype=float)
            vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
            ids = [str(cid) for cid in stored["ids"]]
            order = np.argsort(-(vectors @ vectors.T), axis=1)
            self._neighbours = {ids[i]: [ids[j] for j in row if j != i] for i, row in enumerate(order)}
        return self._neighbours.get(chunk_id, [])[:limit]

    def matching_ids(self, class_id: Optional[int] = None, topic: Optional[str] = None) -> Set[str]:
        """Mã các đoạn thỏa bộ lọc, dùng để giới hạn những đoạn được đưa vào ngữ cảnh."""
        return {self._records[i]["chunk_id"] for i in self._get_matching_indices(class_id=class_id, topic=topic)}

    @property
    def embedder(self) -> EmbeddingService:
        """Lazy-load EmbeddingService khi thực sự cần vector hoặc hybrid search."""
        if self._embedder is None:
            self._embedder = get_embedding_service(
                model_name=self.embedding_model,
                device=self.device,
            )
        return self._embedder

    def _get_matching_indices(
        self,
        class_id: Optional[int] = None,
        vision_class_key: Optional[str] = None,
        topic: Optional[str] = None,
        part_id: Optional[str] = None,
        has_pesticide_info: Optional[bool] = None,
    ) -> List[int]:
        """Lọc chỉ mục các chunk thỏa mãn đồng thời toàn bộ điều kiện metadata."""
        norm_key = vision_class_key.strip().lower() if vision_class_key is not None else None
        norm_topic = topic.strip() if topic is not None else None
        norm_part = part_id.strip() if part_id is not None else None

        matched: List[int] = []
        for idx, rec in enumerate(self._records):
            meta = rec["metadata"]
            if class_id is not None and int(class_id) not in (meta.get("vision_class_ids") or []):
                continue
            if norm_key is not None:
                keys = [str(k).lower() for k in (meta.get("vision_class_keys") or [])]
                if norm_key not in keys:
                    continue
            if norm_topic is not None and meta.get("topic") != norm_topic:
                continue
            if norm_part is not None and meta.get("part_id") != norm_part:
                continue
            if has_pesticide_info is not None and bool(meta.get("has_pesticide_info")) != bool(
                has_pesticide_info
            ):
                continue
            matched.append(idx)
        return matched

    def _build_chroma_where(
        self,
        matched_chunk_ids: Sequence[str],
        class_id: Optional[int] = None,
        vision_class_key: Optional[str] = None,
        topic: Optional[str] = None,
        part_id: Optional[str] = None,
        has_pesticide_info: Optional[bool] = None,
    ) -> Optional[Dict[str, Any]]:
        """Tạo điều kiện where chuẩn ChromaDB (không bọc $and nếu chỉ có 1 điều kiện)."""
        conditions: List[Dict[str, Any]] = []

        if class_id is not None:
            if 0 <= int(class_id) <= 6:
                conditions.append({f"has_class_{int(class_id)}": True})
            else:
                conditions.append({"chunk_id": {"$in": list(matched_chunk_ids)}})

        if vision_class_key is not None:
            conditions.append({"chunk_id": {"$in": list(matched_chunk_ids)}})

        if topic is not None:
            conditions.append({"topic": topic.strip()})

        if part_id is not None:
            conditions.append({"part_id": part_id.strip()})

        if has_pesticide_info is not None:
            conditions.append({"has_pesticide_info": bool(has_pesticide_info)})

        if not conditions:
            return None
        if len(conditions) == 1:
            return conditions[0]
        return {"$and": conditions}

    def _vector_search(
        self,
        query: str,
        limit: int,
        matched_indices: Sequence[int],
        where: Optional[Dict[str, Any]],
    ) -> List[Tuple[str, float]]:
        """Chạy truy vấn Dense Vector trên ChromaDB và trả về danh sách (chunk_id, similarity)."""
        if not matched_indices or limit <= 0:
            return []

        n_results = min(limit, len(matched_indices))
        query_vec = self.embedder.embed_query(query)
        res = self._collection.query(
            query_embeddings=[query_vec],
            n_results=n_results,
            where=where,
            include=["distances"],
        )

        ids_batch = (res.get("ids") or [[]])[0]
        dist_batch = (res.get("distances") or [[]])[0]

        ranked: List[Tuple[str, float]] = []
        for cid, dist in zip(ids_batch, dist_batch):
            sim = max(0.0, 1.0 - float(dist))
            ranked.append((str(cid), sim))
        return ranked

    def _bm25_search(
        self,
        query: str,
        limit: int,
        matched_indices: Sequence[int],
        keep_positive_only: bool = True,
    ) -> List[Tuple[str, float]]:
        """Chạy Dual-BM25 (có dấu + không dấu) trên tập matched_indices, sau khi bỏ từ chức năng."""
        if not matched_indices or limit <= 0:
            return []

        q_exact = search_tokens(query)
        q_folded = [strip_accents(token) for token in q_exact]

        exact_scores = (
            self._bm25_exact.get_scores(q_exact) if q_exact else [0.0] * len(self._records)
        )
        folded_scores = (
            self._bm25_folded.get_scores(q_folded) if q_folded else [0.0] * len(self._records)
        )

        scored: List[Tuple[str, float]] = []
        for idx in matched_indices:
            combined = 0.65 * float(exact_scores[idx]) + 0.35 * float(folded_scores[idx])
            scored.append((self._records[idx]["chunk_id"], combined))

        scored.sort(key=lambda item: item[1], reverse=True)
        if keep_positive_only:
            positives = [item for item in scored if item[1] > 0.0]
            if positives:
                return positives[:limit]
        return scored[:limit]

    def _coverage_search(self, query: str, limit: int, matched_indices: Sequence[int]) -> List[str]:
        """Xếp hạng theo độ phủ nội dung câu hỏi, có xét các từ đứng gần nhau trong đoạn."""
        scored = [
            (self.scorer.coverage(query, self._records[idx]["chunk_id"]).score, self._records[idx]["chunk_id"])
            for idx in matched_indices
        ]
        ranked = sorted((item for item in scored if item[0] > 0), key=lambda item: item[0], reverse=True)
        return [chunk_id for _, chunk_id in ranked[:limit]]

    def _append_safety_chunks(
        self,
        results: List[RetrievedChunk],
    ) -> List[RetrievedChunk]:
        """Nếu kết quả có thông tin thuốc BVTV, bổ sung các chunk an toàn Phần IV."""
        if not any(bool(r.metadata.get("has_pesticide_info")) for r in results):
            return results

        existing_ids = {r.chunk_id for r in results}
        augmented = list(results)
        next_rank = len(augmented) + 1
        for safety_id in self.SAFETY_CHUNK_IDS:
            if safety_id in existing_ids or safety_id not in self._id_to_index:
                continue
            rec = self._records[self._id_to_index[safety_id]]
            augmented.append(
                RetrievedChunk(
                    chunk_id=rec["chunk_id"],
                    rank=next_rank,
                    score=0.0,
                    vector_score=None,
                    bm25_score=None,
                    retrieval_source="safety_context",
                    text=rec["text"],
                    metadata=dict(rec["metadata"]),
                )
            )
            existing_ids.add(safety_id)
            next_rank += 1
        return augmented

    def _run_filtered_search(
        self,
        query: str,
        top_k: int,
        mode: Literal["hybrid", "vector", "bm25"],
        class_id: Optional[int],
        vision_class_key: Optional[str],
        topic: Optional[str],
        part_id: Optional[str],
        has_pesticide_info: Optional[bool],
        rrf_k: int,
        vector_weight: float,
        bm25_weight: float,
        subject_weight: float,
        coverage_weight: float,
    ) -> List[RetrievedChunk]:
        matched_indices = self._get_matching_indices(
            class_id=class_id,
            vision_class_key=vision_class_key,
            topic=topic,
            part_id=part_id,
            has_pesticide_info=has_pesticide_info,
        )
        if not matched_indices or top_k <= 0:
            return []

        matched_ids = [self._records[i]["chunk_id"] for i in matched_indices]
        where = self._build_chroma_where(
            matched_chunk_ids=matched_ids,
            class_id=class_id,
            vision_class_key=vision_class_key,
            topic=topic,
            part_id=part_id,
            has_pesticide_info=has_pesticide_info,
        )

        if mode == "vector":
            vec_ranked = self._vector_search(
                query=query,
                limit=top_k,
                matched_indices=matched_indices,
                where=where,
            )
            results: List[RetrievedChunk] = []
            for rank_idx, (cid, sim) in enumerate(vec_ranked, start=1):
                rec = self._records[self._id_to_index[cid]]
                results.append(
                    RetrievedChunk(
                        chunk_id=cid,
                        rank=rank_idx,
                        score=round(sim, 6),
                        vector_score=round(sim, 6),
                        bm25_score=None,
                        retrieval_source="vector",
                        text=rec["text"],
                        metadata=dict(rec["metadata"]),
                    )
                )
            return results

        if mode == "bm25":
            bm25_ranked = self._bm25_search(
                query=query,
                limit=top_k,
                matched_indices=matched_indices,
                keep_positive_only=False,
            )
            results = []
            for rank_idx, (cid, bscore) in enumerate(bm25_ranked, start=1):
                rec = self._records[self._id_to_index[cid]]
                results.append(
                    RetrievedChunk(
                        chunk_id=cid,
                        rank=rank_idx,
                        score=round(bscore, 6),
                        vector_score=None,
                        bm25_score=round(bscore, 6),
                        retrieval_source="bm25",
                        text=rec["text"],
                        metadata=dict(rec["metadata"]),
                    )
                )
            return results

        if mode != "hybrid":
            raise ValueError(f"Chế độ mode='{mode}' không hợp lệ. Chỉ hỗ trợ: hybrid, vector, bm25.")

        fetch_k = min(max(top_k * 3, 15), len(matched_indices))
        vec_ranked = self._vector_search(
            query=query,
            limit=fetch_k,
            matched_indices=matched_indices,
            where=where,
        )
        bm25_ranked = self._bm25_search(
            query=query,
            limit=fetch_k,
            matched_indices=matched_indices,
            keep_positive_only=True,
        )

        coverage_ranked = self._coverage_search(query, limit=fetch_k, matched_indices=matched_indices)
        coverage_rank_map = {cid: r_idx for r_idx, cid in enumerate(coverage_ranked, start=1)}
        named_chunks = {subject.chunk_id for subject in self.lexicon.find_subjects(query)}

        vec_score_map: Dict[str, float] = {}
        vec_rank_map: Dict[str, int] = {}
        for r_idx, (cid, vscore) in enumerate(vec_ranked, start=1):
            vec_score_map[cid] = vscore
            vec_rank_map[cid] = r_idx

        bm25_score_map: Dict[str, float] = {}
        bm25_rank_map: Dict[str, int] = {}
        for r_idx, (cid, bscore) in enumerate(bm25_ranked, start=1):
            bm25_score_map[cid] = bscore
            bm25_rank_map[cid] = r_idx

        candidate_ids = list(
            dict.fromkeys(
                [cid for cid, _ in vec_ranked]
                + [cid for cid, _ in bm25_ranked]
                + coverage_ranked
                + [cid for cid in matched_ids if cid in named_chunks]
            )
        )
        fused: List[Tuple[str, float, Optional[float], Optional[float]]] = []
        for cid in candidate_ids:
            rrf_score = 0.0
            if cid in vec_rank_map:
                rrf_score += vector_weight / (rrf_k + vec_rank_map[cid])
            if cid in bm25_rank_map:
                rrf_score += bm25_weight / (rrf_k + bm25_rank_map[cid])
            if cid in coverage_rank_map:
                rrf_score += coverage_weight / (rrf_k + coverage_rank_map[cid])
            if cid in named_chunks:
                rrf_score += subject_weight / (rrf_k + 1)
            fused.append(
                (
                    cid,
                    rrf_score,
                    vec_score_map.get(cid),
                    bm25_score_map.get(cid),
                )
            )

        fused.sort(
            key=lambda x: (
                x[1],
                x[3] if x[3] is not None else -1.0,
                x[2] if x[2] is not None else -1.0,
            ),
            reverse=True,
        )

        results = []
        for rank_idx, (cid, rrf_score, vscore, bscore) in enumerate(fused[:top_k], start=1):
            rec = self._records[self._id_to_index[cid]]
            results.append(
                RetrievedChunk(
                    chunk_id=cid,
                    rank=rank_idx,
                    score=round(rrf_score, 6),
                    vector_score=round(vscore, 6) if vscore is not None else None,
                    bm25_score=round(bscore, 6) if bscore is not None else None,
                    retrieval_source="hybrid",
                    text=rec["text"],
                    metadata=dict(rec["metadata"]),
                )
            )
        return results

    def search(
        self,
        query: str,
        top_k: int = 5,
        mode: Literal["hybrid", "vector", "bm25"] = "hybrid",
        class_id: Optional[int] = None,
        vision_class_key: Optional[str] = None,
        topic: Optional[str] = None,
        part_id: Optional[str] = None,
        has_pesticide_info: Optional[bool] = None,
        strict_class_filter: bool = True,
        include_safety_chunks: bool = False,
        rrf_k: int = 60,
        vector_weight: float = 0.48,
        bm25_weight: float = 0.52,
        subject_weight: float = 0.5,
        coverage_weight: float = 0.5,
    ) -> List[RetrievedChunk]:
        """Truy xuất top_k chunks phù hợp nhất theo mode, metadata filters và tùy chọn an toàn BVTV."""
        if top_k <= 0:
            return []
        query = self.prepare_query(query)

        if class_id is not None and not strict_class_filter:
            class_matched_indices = self._get_matching_indices(
                class_id=class_id,
                vision_class_key=vision_class_key,
                topic=topic,
                part_id=part_id,
                has_pesticide_info=has_pesticide_info,
            )
            class_results = self._run_filtered_search(
                query=query,
                top_k=max(top_k, len(class_matched_indices)),
                mode=mode,
                class_id=class_id,
                vision_class_key=vision_class_key,
                topic=topic,
                part_id=part_id,
                has_pesticide_info=has_pesticide_info,
                rrf_k=rrf_k,
                vector_weight=vector_weight,
                bm25_weight=bm25_weight,
                subject_weight=subject_weight,
                coverage_weight=coverage_weight,
            )

            seen_ids = {r.chunk_id for r in class_results}
            merged: List[RetrievedChunk] = list(class_results)

            if len(merged) < top_k:
                cross_results = self._run_filtered_search(
                    query=query,
                    top_k=top_k + len(seen_ids),
                    mode=mode,
                    class_id=None,
                    vision_class_key=None,
                    topic=topic,
                    part_id=part_id,
                    has_pesticide_info=has_pesticide_info,
                    rrf_k=rrf_k,
                    vector_weight=vector_weight,
                    bm25_weight=bm25_weight,
                    subject_weight=subject_weight,
                    coverage_weight=coverage_weight,
                )
                for cr in cross_results:
                    if cr.chunk_id not in seen_ids:
                        merged.append(cr)
                        seen_ids.add(cr.chunk_id)
                        if len(merged) >= top_k:
                            break

            final_results: List[RetrievedChunk] = []
            for rank_idx, item in enumerate(merged[:top_k], start=1):
                final_results.append(
                    RetrievedChunk(
                        chunk_id=item.chunk_id,
                        rank=rank_idx,
                        score=item.score,
                        vector_score=item.vector_score,
                        bm25_score=item.bm25_score,
                        retrieval_source=item.retrieval_source,
                        text=item.text,
                        metadata=item.metadata,
                    )
                )
        else:
            final_results = self._run_filtered_search(
                query=query,
                top_k=top_k,
                mode=mode,
                class_id=class_id,
                vision_class_key=vision_class_key,
                topic=topic,
                part_id=part_id,
                has_pesticide_info=has_pesticide_info,
                rrf_k=rrf_k,
                vector_weight=vector_weight,
                bm25_weight=bm25_weight,
                subject_weight=subject_weight,
                coverage_weight=coverage_weight,
            )

        if include_safety_chunks and final_results:
            final_results = self._append_safety_chunks(final_results)

        return final_results

    def get_chunk(self, chunk_id: str) -> Optional[RetrievedChunk]:
        """Lấy trực tiếp một đoạn theo mã, dùng khi câu hỏi đã gọi đúng tên mục cần tra."""
        idx = self._id_to_index.get(chunk_id)
        if idx is None:
            return None
        rec = self._records[idx]
        return RetrievedChunk(
            chunk_id=rec["chunk_id"],
            rank=0,
            score=0.0,
            vector_score=None,
            bm25_score=None,
            retrieval_source="named",
            text=rec["text"],
            metadata=dict(rec["metadata"]),
        )

    def get_by_class_id(
        self,
        class_id: int,
        include_safety: bool = False,
    ) -> List[RetrievedChunk]:
        """Tra cứu trực tiếp toàn bộ chunks ánh xạ tới một Vision class_id (0..6)."""
        matched_indices = self._get_matching_indices(class_id=class_id)
        matched_recs = [self._records[i] for i in matched_indices]
        matched_recs.sort(key=lambda r: r["chunk_id"])

        results: List[RetrievedChunk] = []
        for rank_idx, rec in enumerate(matched_recs, start=1):
            results.append(
                RetrievedChunk(
                    chunk_id=rec["chunk_id"],
                    rank=rank_idx,
                    score=1.0,
                    vector_score=None,
                    bm25_score=None,
                    retrieval_source="filter",
                    text=rec["text"],
                    metadata=dict(rec["metadata"]),
                )
            )

        if include_safety and results:
            results = self._append_safety_chunks(results)
        return results


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Kiểm thử truy vấn RAG Chè Xanh qua CLI.")
    parser.add_argument("query", type=str, help="Câu hỏi / từ khóa tìm kiếm.")
    parser.add_argument("--mode", choices=["hybrid", "vector", "bm25"], default="hybrid")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--class-id", type=int, default=None)
    parser.add_argument("--vision-key", type=str, default=None)
    parser.add_argument("--topic", type=str, default=None)
    parser.add_argument("--part-id", type=str, default=None)
    parser.add_argument("--pesticide-only", action="store_true", default=False)
    parser.add_argument("--no-strict", action="store_true", default=False)
    parser.add_argument("--with-safety", action="store_true", default=False)
    return parser.parse_args()


if __name__ == "__main__":
    _configure_utf8_stdio()
    args = _parse_args()
    retriever = TeaLeafRetriever()
    hits = retriever.search(
        query=args.query,
        top_k=args.top_k,
        mode=args.mode,
        class_id=args.class_id,
        vision_class_key=args.vision_key,
        topic=args.topic,
        part_id=args.part_id,
        has_pesticide_info=True if args.pesticide_only else None,
        strict_class_filter=not args.no_strict,
        include_safety_chunks=args.with_safety,
    )
    print("=" * 72)
    print(f"QUERY: {args.query!r} | mode={args.mode} | hits={len(hits)}")
    print("=" * 72)
    for h in hits:
        preview = h.text.replace("\n", " ")[:140]
        print(
            f"#{h.rank} [{h.chunk_id}] src={h.retrieval_source} "
            f"score={h.score:.6f} vec={h.vector_score} bm25={h.bm25_score} "
            f"classes={h.metadata.get('vision_class_ids')} topic={h.metadata.get('topic')}"
        )
        print(f"   {preview}...")
