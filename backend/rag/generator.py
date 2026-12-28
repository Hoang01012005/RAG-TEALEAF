"""
Dịch vụ hỏi đáp RAG + LLM cho hệ thống tư vấn bệnh lá chè.

Một câu hỏi đi qua sáu bước (câu hỏi về chính cuộc trò chuyện được trả lời ngay từ lịch sử, xem memory):
1. Hiểu câu hỏi (query_understanding): ý định, sâu bệnh, thuốc, câu nối tiếp, kết quả ảnh.
2. Trả lời ngay bằng luật nếu không cần LLM (replies): chào hỏi, ngoài phạm vi, pháp lý, ảnh chưa chắc chắn...
3. Truy xuất Hybrid (retriever) rồi qua cổng bằng chứng (evidence).
4. Chọn đoạn, dựng ngữ cảnh và chỉ dẫn theo kiểu câu hỏi (context_builder, prompts).
5. Gọi LM Studio hoặc Gemini, đối chiếu câu trả lời với tài liệu (answer_guard), viết lại một lần nếu sai số liệu.
6. Đánh số lại nguồn, thêm lưu ý an toàn thuốc (safety) và câu hỏi gợi ý (suggestions).
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from collections import Counter
from dataclasses import dataclass, replace
from typing import Any, Dict, List, Literal, Optional, Sequence, Set, Tuple

import httpx

from config import CLASS_MAPPING, settings
from rag.answer_cache import AnswerCache
from rag.answer_guard import (
    CITATION_RE,
    AnswerGuard,
    GuardResult,
    extract_answer,
    renumber_citations,
    states_only_limits,
)
from rag.context_builder import SAFETY_CHUNK_ID, ContextBlock, ContextBuilder, asked_month, focused_excerpt
from rag.evidence import EvidenceDecision, EvidenceGate
from rag.farm_math import amounts_for_age, head_high_pruning, planting_density, plucking_standard, scaled_amounts
from rag.memory import find_replay, recall
from rag.prompts import NO_PESTICIDE_RE, SYSTEM_INSTRUCTION, build_prompt
from rag.query_understanding import (
    Diagnosis,
    QueryAnalyzer,
    QueryPlan,
    asked_pest_topic,
    asks_which_pest,
    mentions_pest_kind,
    plain_style,
    shows_signs,
)
from rag.replies import AnswerType, Reply, RuleResponder, label_lead, location_lead, name_the_subject, reply_sources
from rag.retriever import RetrievedChunk, TeaLeafRetriever
from rag.smalltalk import is_idle_remark, social_reply
from rag.section_router import CANDIDATE_COUNT as ROUTER_CANDIDATES, SectionRouter
from rag.safety import mentions_pesticide, safety_note
from rag.suggestions import STARTER_QUESTIONS, suggest_follow_ups

logger = logging.getLogger("tea_leaf_rag.generator")

# Số ứng viên lấy từ bộ truy xuất trước khi cổng bằng chứng và bộ dựng ngữ cảnh chọn lại
CANDIDATE_COUNT = 5
# Số mục đọc thêm khi những mục LLM chọn không có câu trả lời
SECOND_LOOK_SECTIONS = 3
_NOT_STATED_RE = re.compile(r"\W*(?:tài liệu (?:hiện có )?không|không có thông tin)", re.IGNORECASE)
_ABSENT_DETAIL_RE = re.compile(r"không nhắc tới «(.+?)».*Trả lời theo mẫu: (.+)$")
HISTORY_CHAR_LIMIT = 400
RETRY_DELAY_SECONDS = 1.0

PLACEHOLDER_KEYS = {"", "your_gemini_api_key_here", "paste_your_api_key_here"}
THINK_CLOSED_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
THINK_UNCLOSED_RE = re.compile(r"<think>.*$", flags=re.DOTALL | re.IGNORECASE)

SOURCE_DISPLAY_META: Dict[str, Dict[str, Any]] = {
    "ttr21_che_2013.pdf": {
        "title": "Kỹ thuật sản xuất và chế biến chè xanh (2013)",
        "document_type": "Hướng dẫn kỹ thuật",
        "description": (
            "Quy trình kỹ thuật trồng, chăm sóc, nhận biết sâu bệnh hại chè, "
            "nguyên tắc sử dụng thuốc BVTV an toàn và chế biến chè xanh."
        ),
    },
    "bo_sung_dom_rong.md": {
        "title": "Tài liệu bổ sung: Bệnh đốm rong (tảo) lá chè",
        "document_type": "Tài liệu khuyến nông",
        "description": (
            "Triệu chứng, tác nhân tảo Cephaleuros virescens và biện pháp phòng trừ "
            "bệnh đốm rong trên lá chè."
        ),
    },
}


class GeminiNotConfiguredError(RuntimeError):
    """Ném ra khi nhà cung cấp LLM đang chọn chưa được cấu hình hợp lệ."""


class LLMGenerationError(RuntimeError):
    """Ném ra khi gọi LM Studio hoặc Gemini API gặp lỗi."""


class GeminiGenerationError(LLMGenerationError):
    """Ném ra khi gọi Gemini API gặp lỗi (tương thích ngược)."""


def _keep_absence_open(text: str, notes: Sequence[str]) -> str:
    """Tài liệu không nhắc một dấu hiệu thì không được kết luận "không có dấu hiệu đó": thay câu đầu bằng mẫu đúng."""
    for note in notes:
        found = _ABSENT_DETAIL_RE.search(note)
        first, _, rest = text.partition("\n")
        if found and re.search(rf"\bkhông có\s+{re.escape(found.group(1))}", first.replace("**", ""), re.IGNORECASE):
            return "\n".join([found.group(2), rest]).strip()
    return text


@dataclass
class LLMDraft:
    """Bản nháp do LLM viết. `truncated` cho biết câu trả lời bị cắt vì chạm giới hạn token."""

    text: str
    truncated: bool = False


@dataclass
class Pipeline:
    """Các thành phần xử lý câu hỏi, dựng một lần sau khi nạp chỉ mục."""

    analyzer: QueryAnalyzer
    responder: RuleResponder
    gate: EvidenceGate
    builder: ContextBuilder
    guard: AnswerGuard
    router: SectionRouter

    @classmethod
    def build(cls, retriever: TeaLeafRetriever) -> "Pipeline":
        return cls(
            analyzer=QueryAnalyzer(
                lexicon=retriever.lexicon,
                prepare=retriever.prepare_query,
                is_known=retriever.scorer.is_known,
                corpus_text=" ".join(rec["text"] for rec in retriever.records),
            ),
            responder=RuleResponder(retriever, num_classes=len(CLASS_MAPPING)),
            gate=EvidenceGate(
                retriever.scorer,
                min_vector=settings.RAG_GATE_MIN_VECTOR,
                min_coverage=settings.RAG_GATE_MIN_COVERAGE,
                strong_coverage=settings.RAG_GATE_STRONG_COVERAGE,
            ),
            builder=ContextBuilder(retriever),
            guard=AnswerGuard(retriever.scorer, retriever.lexicon),
            router=SectionRouter(retriever.records),
        )


@dataclass(frozen=True)
class _Turn:
    """Một câu hỏi đang được xử lý, cùng các lựa chọn của người gọi."""

    pipeline: Pipeline
    plan: QueryPlan
    vision: Optional[Diagnosis]
    history: Optional[List[Dict[str, str]]]
    mode: str
    top_k: int
    topic: Optional[str]
    # Chỉ dùng tài liệu của lớp bệnh này (khi bật strict_class_filter)
    only_class_id: Optional[int]
    include_safety: bool

    @property
    def is_filtered(self) -> bool:
        return self.topic is not None or self.only_class_id is not None


@dataclass(frozen=True)
class _Draft:
    """Câu trả lời đã qua kiểm chứng, chưa đánh số nguồn."""

    text: str
    answer_type: AnswerType
    blocks: List[ContextBlock]

    @property
    def only_limits(self) -> bool:
        """Câu trả lời chỉ nói tài liệu không có thông tin."""
        return self.answer_type == "answer" and states_only_limits(self.text)


def _calculated_reply(plan: QueryPlan, blocks: Sequence[ContextBlock]) -> Optional[Reply]:
    """Câu cần tính hoặc chép đủ bảng mức (phân cho mấy sào, chiều cao đốn, số lá hái, mật độ trồng): code làm, không để LLM viết."""
    for block in blocks:
        amounts = (
            scaled_amounts(plan.text, block.body)
            or amounts_for_age(plan.text, block.body)
            or head_high_pruning(plan.text, block.body)
            or plucking_standard(plan.text, block.body)
            or planting_density(plan.text, block.body)
        )
        if amounts:
            lines = "\n".join(f"- {line[:-1]} [1]." for line in amounts)
            return Reply(lines, "answer", [block.chunk_id], list(STARTER_QUESTIONS))
    return None


def _strip_think_tags(text: str) -> str:
    """Loại bỏ block suy luận <think>...</think> (kể cả thẻ <think> chưa đóng nếu bị cắt do max_tokens)."""
    cleaned = THINK_CLOSED_RE.sub("", text)
    cleaned = THINK_UNCLOSED_RE.sub("", cleaned)
    return cleaned.strip()


def _chunk_to_source_dict(chunk: RetrievedChunk, excerpt: str) -> Dict[str, Any]:
    meta = chunk.metadata or {}
    source_name = str(meta.get("source") or "")
    source_meta = SOURCE_DISPLAY_META.get(source_name, {})
    return {
        "chunk_id": chunk.chunk_id,
        "rank": chunk.rank,
        "score": chunk.score,
        "vector_score": chunk.vector_score,
        "bm25_score": chunk.bm25_score,
        "retrieval_source": chunk.retrieval_source,
        "document_title": source_meta.get("title", source_name or "Tài liệu kỹ thuật chè"),
        "document_type": source_meta.get("document_type", "Tài liệu kỹ thuật"),
        "source": source_name,
        "part_title": str(meta.get("part_title") or ""),
        "section_title": str(meta.get("section_title") or chunk.chunk_id),
        "topic": str(meta.get("topic") or ""),
        "pages": [int(p) for p in (meta.get("pages") or [])],
        "has_pesticide_info": bool(meta.get("has_pesticide_info", False)),
        "deprecated_chemicals": [
            str(c) for c in (meta.get("deprecated_chemicals_mentioned") or [])
        ],
        "excerpt": excerpt,
    }


class TeaLeafRagService:
    """Quản lý bộ truy xuất Hybrid RAG và sinh câu trả lời bằng LM Studio hoặc Gemini."""

    def __init__(self) -> None:
        self.retriever: Optional[TeaLeafRetriever] = None
        self.pipeline: Optional[Pipeline] = None
        self.is_loaded: bool = False
        self._cache = AnswerCache(settings.RAG_ANSWER_CACHE_SIZE)
        self._llm_slots = threading.BoundedSemaphore(max(1, settings.LLM_MAX_CONCURRENCY))

    def load(self) -> None:
        """Khởi tạo TeaLeafRetriever từ ChromaDB + BM25 một lần khi server bật."""
        if self.is_loaded and self.retriever is not None:
            return
        self.retriever = TeaLeafRetriever(
            persist_dir=settings.RAG_VECTOR_STORE_DIR,
            collection_name=settings.RAG_COLLECTION_NAME,
            embedding_model=settings.RAG_EMBEDDING_MODEL,
            device=settings.RAG_DEVICE,
        )
        self.pipeline = Pipeline.build(self.retriever)
        try:
            self.retriever.embedder.warm_up()
        except Exception as exc:  # không chặn máy chủ khởi động, lần hỏi đầu sẽ thử nạp lại
            logger.warning("Chưa nạp được mô hình embedding: %s", exc)
        self._cache.clear()
        self.is_loaded = True
        logger.info(
            "RAG Retriever đã sẵn sàng (%d chunks, collection='%s', model='%s').",
            self.retriever.chunk_count,
            self.retriever.collection_name,
            self.retriever.embedding_model,
        )

    @property
    def chunk_count(self) -> int:
        if not self.is_loaded or self.retriever is None:
            return 0
        return self.retriever.chunk_count

    @property
    def active_provider(self) -> str:
        return (settings.LLM_PROVIDER or "lmstudio").strip().lower()

    @property
    def active_model(self) -> str:
        if self.active_provider == "lmstudio":
            return (settings.LMSTUDIO_MODEL or "").strip()
        if self.active_provider == "gemini":
            return (settings.GEMINI_MODEL or "").strip()
        return ""

    def is_gemini_configured(self) -> bool:
        api_key = (settings.GEMINI_API_KEY or "").strip()
        return api_key.lower() not in PLACEHOLDER_KEYS

    def is_llm_configured(self) -> bool:
        provider = self.active_provider
        if provider == "lmstudio":
            return bool(settings.LMSTUDIO_BASE_URL.strip() and settings.LMSTUDIO_MODEL.strip())
        if provider == "gemini":
            return self.is_gemini_configured()
        return False

    def _require_retriever(self) -> TeaLeafRetriever:
        if not self.is_loaded or self.retriever is None:
            raise RuntimeError("Hệ thống RAG chưa được nạp hoặc khởi động lỗi.")
        return self.retriever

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
    ) -> Dict[str, Any]:
        retriever = self._require_retriever()
        t0 = time.perf_counter()
        hits = retriever.search(
            query=query.strip(),
            top_k=top_k,
            mode=mode,
            class_id=class_id,
            vision_class_key=vision_class_key,
            topic=topic,
            part_id=part_id,
            has_pesticide_info=has_pesticide_info,
            strict_class_filter=strict_class_filter,
            include_safety_chunks=include_safety_chunks,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000
        return {
            "query": query.strip(),
            "mode": mode,
            "total_hits": len(hits),
            "latency_ms": round(elapsed_ms, 2),
            "results": [
                _chunk_to_source_dict(h, focused_excerpt(h.text, query, retriever.scorer)) for h in hits
            ],
        }

    def get_knowledge_summary(self) -> Dict[str, Any]:
        retriever = self._require_retriever()
        by_source: Dict[str, Dict[str, Any]] = {}
        topic_counts: Counter[str] = Counter()

        for rec in retriever.records:
            meta = rec.get("metadata") or {}
            src = str(meta.get("source") or "unknown")
            topic = str(meta.get("topic") or "other")
            topic_counts[topic] += 1

            if src not in by_source:
                display = SOURCE_DISPLAY_META.get(src, {})
                by_source[src] = {
                    "id": src,
                    "title": display.get("title", src),
                    "document_type": display.get("document_type", "Tài liệu kỹ thuật"),
                    "description": display.get("description", ""),
                    "chunk_count": 0,
                    "pages_set": set(),
                    "topics_set": set(),
                }
            entry = by_source[src]
            entry["chunk_count"] += 1
            entry["topics_set"].add(topic)
            for page in meta.get("pages") or []:
                if isinstance(page, int):
                    entry["pages_set"].add(page)

        documents: List[Dict[str, Any]] = []
        for entry in by_source.values():
            pages_count = len(entry["pages_set"]) if entry["pages_set"] else 1
            documents.append(
                {
                    "id": entry["id"],
                    "title": entry["title"],
                    "document_type": entry["document_type"],
                    "description": entry["description"],
                    "pages": pages_count,
                    "chunks": entry["chunk_count"],
                    "topics": sorted(entry["topics_set"]),
                    "status": "Đã xử lý",
                }
            )

        return {
            "collection_name": retriever.collection_name,
            "embedding_model": retriever.embedding_model,
            "total_chunks": retriever.chunk_count,
            "total_documents": len(documents),
            "topics": dict(topic_counts),
            "built_at": retriever.index_meta.get("built_at"),
            "documents": documents,
        }

    # ---------------------------------------------------------------- gọi LLM
    def _require_llm(self) -> None:
        provider = self.active_provider
        if provider not in ("lmstudio", "gemini"):
            raise GeminiNotConfiguredError(
                f"LLM_PROVIDER='{settings.LLM_PROVIDER}' không hợp lệ. Chỉ hỗ trợ 'lmstudio' hoặc 'gemini'."
            )
        if self.is_llm_configured():
            return
        if provider == "gemini":
            raise GeminiNotConfiguredError(
                "Chưa cấu hình GEMINI_API_KEY trong backend/.env. "
                "Vui lòng dán key Gemini hoặc đặt LLM_PROVIDER=lmstudio."
            )
        raise GeminiNotConfiguredError("Chưa cấu hình LMSTUDIO_BASE_URL hoặc LMSTUDIO_MODEL trong backend/.env.")

    @staticmethod
    def _last_exchange(history: Optional[Sequence[Dict[str, str]]]) -> List[Dict[str, str]]:
        """
        Cặp hỏi - đáp gần nhất, đủ để LLM hiểu mạch hội thoại mà không bị kéo sang chủ đề cũ.
        Số trích dẫn và khối lưu ý của lượt trước bị bỏ vì chúng trỏ tới bộ tài liệu khác.
        """
        turns = [t for t in history or [] if t.get("role") in ("user", "assistant") and (t.get("content") or "").strip()]
        for idx in range(len(turns) - 1, 0, -1):
            if turns[idx]["role"] == "assistant" and turns[idx - 1]["role"] == "user":
                answer = "\n".join(ln for ln in turns[idx]["content"].splitlines() if not ln.startswith(">"))
                answer = re.sub(r"\s*" + CITATION_RE.pattern, "", answer).strip()
                return [
                    {"role": "user", "content": turns[idx - 1]["content"].strip()[:HISTORY_CHAR_LIMIT]},
                    {"role": "assistant", "content": answer[:HISTORY_CHAR_LIMIT] or "(đã trả lời)"},
                ]
        return []

    def _call_llm(
        self,
        prompt: str,
        history: Optional[List[Dict[str, str]]],
        system: str = SYSTEM_INSTRUCTION,
        schema: Optional[Dict[str, Any]] = None,
    ) -> LLMDraft:
        """Gọi nhà cung cấp LLM đang chọn. Chỉ cho vài lượt chạy cùng lúc để máy chủ LLM cục bộ không quá tải."""
        if not self._llm_slots.acquire(timeout=max(1, settings.LLM_QUEUE_TIMEOUT_SECONDS)):
            raise LLMGenerationError("Đang có quá nhiều câu hỏi chờ xử lý. Vui lòng thử lại sau ít phút.")
        try:
            exchange = self._last_exchange(history)
            if self.active_provider == "lmstudio":
                return self._call_lmstudio(prompt=prompt, history=exchange, system=system, schema=schema)
            return self._call_gemini(prompt=prompt, history=exchange, system=system, schema=schema)
        finally:
            self._llm_slots.release()

    @staticmethod
    def _post(url: str, payload: Dict[str, Any], headers: Dict[str, str]) -> httpx.Response:
        with httpx.Client(timeout=float(settings.LMSTUDIO_TIMEOUT_SECONDS)) as client:
            return client.post(url, json=payload, headers=headers)

    def _post_with_retry(self, url: str, payload: Dict[str, Any], headers: Dict[str, str]) -> httpx.Response:
        """Gửi yêu cầu, thử lại đúng một lần khi máy chủ trả lỗi hoặc ngắt kết nối giữa chừng."""
        try:
            resp = self._post(url, payload, headers)
            if resp.status_code < 400:
                return resp
            logger.warning("LM Studio trả về HTTP %s, thử lại: %s", resp.status_code, resp.text[:200])
        except (httpx.ReadError, httpx.RemoteProtocolError) as exc:
            logger.warning("Kết nối LM Studio bị ngắt, thử lại: %s", exc)
        time.sleep(RETRY_DELAY_SECONDS)
        return self._post(url, payload, headers)

    def _call_lmstudio(
        self,
        prompt: str,
        history: Sequence[Dict[str, str]] = (),
        system: str = SYSTEM_INSTRUCTION,
        schema: Optional[Dict[str, Any]] = None,
    ) -> LLMDraft:
        base_url = settings.LMSTUDIO_BASE_URL.strip().rstrip("/")
        url = f"{base_url}/chat/completions"
        messages = [
            {"role": "system", "content": system},
            *history,
            {"role": "user", "content": prompt},
        ]

        payload = {
            "model": settings.LMSTUDIO_MODEL.strip(),
            "messages": messages,
            "temperature": settings.LMSTUDIO_TEMPERATURE,
            "max_tokens": settings.LMSTUDIO_MAX_TOKENS,
            "stream": False,
        }
        if settings.LMSTUDIO_REASONING_EFFORT.strip():
            payload["reasoning_effort"] = settings.LMSTUDIO_REASONING_EFFORT.strip()
        if schema is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "reply", "strict": True, "schema": schema},
            }
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {settings.LMSTUDIO_API_KEY.strip() or 'lm-studio'}",
        }

        try:
            resp = self._post_with_retry(url, payload, headers)
        except httpx.ConnectError as exc:
            raise LLMGenerationError(
                f"Không kết nối được LM Studio tại {base_url}. "
                "Hãy chắc chắn đã bật Local Server (Developer -> Start Server) trong LM Studio."
            ) from exc
        except httpx.TimeoutException as exc:
            raise LLMGenerationError(
                f"LM Studio phản hồi quá thời gian ({settings.LMSTUDIO_TIMEOUT_SECONDS}s)."
            ) from exc
        except Exception as exc:
            logger.error("Lỗi kết nối LM Studio: %s", exc, exc_info=True)
            raise LLMGenerationError(f"Lỗi khi gọi LM Studio: {exc}") from exc

        if resp.status_code >= 400:
            raise LLMGenerationError(
                f"LM Studio trả về lỗi HTTP {resp.status_code}: {resp.text[:300]}"
            )

        try:
            data = resp.json()
            choice = data["choices"][0]
            raw_content = str(choice["message"]["content"] or "")
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMGenerationError(
                f"Phản hồi từ LM Studio không đúng định dạng OpenAI chat/completions: {exc}"
            ) from exc

        cleaned = _strip_think_tags(raw_content)
        if not cleaned:
            if "<think>" in raw_content.lower():
                raise LLMGenerationError(
                    "Model LM Studio chạm giới hạn token trong lúc suy luận (<think>) trước khi sinh câu trả lời. "
                    "Hãy tăng LMSTUDIO_MAX_TOKENS hoặc dùng model không bật reasoning."
                )
            raise LLMGenerationError("LM Studio trả về nội dung rỗng.")
        return LLMDraft(text=cleaned, truncated=choice.get("finish_reason") == "length")

    def _call_gemini(
        self,
        prompt: str,
        history: Sequence[Dict[str, str]] = (),
        system: str = SYSTEM_INSTRUCTION,
        schema: Optional[Dict[str, Any]] = None,
    ) -> LLMDraft:
        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise GeminiGenerationError(
                "Thiếu thư viện google-genai. Vui lòng chạy 'pip install google-genai' hoặc dùng LLM_PROVIDER=lmstudio."
            ) from exc

        if history:
            labels = {"user": "Người dùng", "assistant": "Trợ lý"}
            previous = "\n".join(f"- {labels[t['role']]}: {t['content']}" for t in history)
            prompt = f"LƯỢT TRƯỚC:\n{previous}\n\n{prompt}"
        try:
            client = genai.Client(api_key=settings.GEMINI_API_KEY.strip())
            response = client.models.generate_content(
                model=settings.GEMINI_MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system,
                    response_mime_type="application/json" if schema is not None else None,
                    temperature=settings.GEMINI_TEMPERATURE,
                    max_output_tokens=settings.GEMINI_MAX_OUTPUT_TOKENS,
                ),
            )
            raw_text = getattr(response, "text", None) or ""
            answer_text = _strip_think_tags(raw_text)
            if not answer_text:
                raise GeminiGenerationError("Gemini trả về nội dung rỗng.")
            finish = str(getattr((getattr(response, "candidates", None) or [None])[0], "finish_reason", ""))
            return LLMDraft(text=answer_text, truncated="MAX_TOKENS" in finish)
        except GeminiGenerationError:
            raise
        except Exception as exc:
            logger.error("Lỗi khi gọi Gemini API: %s", exc, exc_info=True)
            raise GeminiGenerationError(f"Lỗi khi gọi Gemini API: {exc}") from exc

    # ---------------------------------------------------------------- hỏi đáp
    def generate_answer(
        self,
        question: str,
        history: Optional[List[Dict[str, str]]] = None,
        class_id: Optional[int] = None,
        topic: Optional[str] = None,
        top_k: int = 3,
        mode: Literal["hybrid", "vector", "bm25"] = "hybrid",
        include_safety_chunks: bool = True,
        strict_class_filter: bool = False,
        diagnosis: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Trả lời một câu hỏi. Sáu bước xử lý được mô tả ở đầu file."""
        retriever = self._require_retriever()
        pipeline = self.pipeline
        if pipeline is None:
            raise RuntimeError("Hệ thống RAG chưa được nạp hoặc khởi động lỗi.")
        self._require_llm()

        started = time.perf_counter()
        vision = None
        if class_id is not None:
            details = {k: v for k, v in (diagnosis or {}).items() if v is not None}
            vision = Diagnosis(class_id=class_id, **details)
        # "nói ngắn lại", "giải thích ý thứ hai": trả lời lại câu trước theo yêu cầu mới
        replay = find_replay(question, history, retriever.prepare_query) if history else None
        if replay:
            question, history = replay.question, replay.history
        plan = pipeline.analyzer.analyze(question, history, vision)
        if replay:
            plan.rewrite_guide, plan.rewrite_label, plan.rewrite_ask = replay.guide, replay.label, replay.ask
        results = _ResultBuilder(retriever, plan, mode, started)

        reply = self._reply_from_chat(plan, history, vision) or pipeline.responder.reply(plan, vision)
        if reply is not None:
            return results.with_reply(reply)

        cache_key = json.dumps(
            [plan.question.lower(), plan.text, plan.search_text, plan.rewrite_guide, self._last_exchange(history), class_id, diagnosis, topic,
             top_k, mode, include_safety_chunks, strict_class_filter, self.active_provider, self.active_model],
            ensure_ascii=False, sort_keys=True,
        )  # fmt: skip
        cached = self._cache.get(cache_key)
        if cached is not None:
            return {**cached, "cached": True, "latency_ms": results.elapsed_ms()}

        turn = _Turn(
            pipeline=pipeline,
            plan=plan,
            vision=vision,
            history=history,
            mode=mode,
            top_k=top_k,
            topic=topic,
            only_class_id=class_id if strict_class_filter else None,
            include_safety=include_safety_chunks,
        )
        result = self._answer_from_documents(turn, results)
        if result["answer_type"] == "answer" and result["provider_used"] == self.active_provider:
            self._cache.put(cache_key, result)
        return result

    def _reply_from_chat(
        self, plan: QueryPlan, history: Optional[List[Dict[str, str]]], vision: Optional[Diagnosis]
    ) -> Optional[Reply]:
        """Câu hỏi về điều đã nói trong cuộc trò chuyện, và câu xã giao."""
        assert self.pipeline is not None and self.retriever is not None
        text = None
        if history:
            text = recall(plan.question, history, self.pipeline.analyzer.notes(history), self.retriever.prepare_query)
        if text is None and vision is None:
            text = social_reply(plan.question, history)
        if not text:
            return None
        plan.is_follow_up, plan.filled_in = False, []  # không nối với sâu bệnh đang nói nên không hiện "Hiểu là"
        return self.pipeline.responder.social(text)

    def _answer_from_documents(self, turn: _Turn, results: _ResultBuilder) -> Dict[str, Any]:
        """Bước 3 đến 6: tìm bằng chứng, chọn đoạn, để LLM viết rồi hoàn thiện câu trả lời."""
        plan, pipeline = turn.plan, turn.pipeline
        responder, builder = pipeline.responder, pipeline.builder
        hits, decision = self._find_evidence(turn)
        if not (decision.allows_answer or turn.history or turn.vision) and is_idle_remark(plan.text):
            return results.with_reply(responder.idle_remark())
        if decision.verdict == "clarify":
            return results.with_reply(responder.clarify(plan))
        if not decision.allows_answer:
            return results.with_reply(responder.no_evidence())

        blocks = builder.build(plan, builder.select(plan, hits, limit=turn.top_k, allowed=self._allowed_ids(turn)))
        if not blocks:
            month = asked_month(plan.text)
            return results.with_reply(responder.no_month(month) if month else responder.no_evidence())
        calculated = _calculated_reply(plan, blocks)
        if calculated is not None:
            return results.with_reply(calculated)

        draft = self._write_with_second_look(turn, hits, blocks, decision)
        if draft.answer_type == "no_evidence" or (draft.only_limits and not plan.names_something):
            return results.with_reply(
                responder.not_covered(draft.text), provider=self.active_provider, model=self.active_model
            )
        text, sources = self._finish(turn, draft)
        return results.build(
            text=text,
            answer_type=draft.answer_type,
            sources=sources,
            provider=self.active_provider,
            model=self.active_model,
            suggestions=suggest_follow_ups(plan, self._require_retriever(), [c.chunk_id for c in sources]),
        )

    def _find_evidence(self, turn: _Turn) -> Tuple[List[RetrievedChunk], EvidenceDecision]:
        """Truy xuất, qua cổng bằng chứng, và để LLM đọc câu hỏi khi truy xuất chưa khớp rõ."""
        plan = turn.plan
        hits = self._require_retriever().search(
            query=plan.search_text,
            top_k=max(turn.top_k, CANDIDATE_COUNT),
            mode=turn.mode,
            class_id=turn.only_class_id,
            topic=turn.topic,
            strict_class_filter=True,
        )
        decision = turn.pipeline.gate.evaluate(plan, hits)
        if not turn.is_filtered and self._needs_reading(plan, decision):
            decision = self._read_question(turn.pipeline, plan, decision, turn.mode)
        logger.info(
            "Câu hỏi %r: kiểu=%s, cổng=%s (độ phủ %.2f, vector %.3f)",
            plan.question[:100], plan.style, decision.verdict, decision.coverage, decision.vector_score,
        )  # fmt: skip
        if not settings.RAG_EVIDENCE_GATE_ENABLED and hits:
            decision = EvidenceDecision("answer")
        return hits, decision

    def _allowed_ids(self, turn: _Turn) -> Optional[Set[str]]:
        """Các đoạn được phép dùng khi người gọi lọc theo lớp bệnh hoặc chủ đề."""
        if not turn.is_filtered:
            return None
        return self._require_retriever().matching_ids(class_id=turn.only_class_id, topic=turn.topic)

    def _write_with_second_look(
        self, turn: _Turn, hits: List[RetrievedChunk], blocks: List[ContextBlock], decision: EvidenceDecision
    ) -> _Draft:
        """Các mục đã chọn không có câu trả lời thì đọc thêm những mục kế tiếp một lần."""
        first = _Draft(*self._write_answer(turn, blocks, decision), blocks)
        if not (first.answer_type == "no_evidence" or first.only_limits) or not self._look_further(turn.plan, turn.mode):
            return first
        builder = turn.pipeline.builder
        more = builder.build(turn.plan, builder.select(turn.plan, hits, limit=turn.top_k))
        second = _Draft(*self._write_answer(turn, more, replace(decision, verdict="weak")), more)
        still_missing = states_only_limits(second.text) or _NOT_STATED_RE.match(second.text)
        return second if second.answer_type == "answer" and not still_missing else first

    def _finish(self, turn: _Turn, draft: _Draft) -> Tuple[str, List[RetrievedChunk]]:
        """Thêm câu dẫn, đánh số lại nguồn và kèm lưu ý an toàn khi câu trả lời có nhắc thuốc."""
        retriever, plan, text = self._require_retriever(), turn.plan, draft.text
        if NO_PESTICIDE_RE.search(plan.text.lower()):
            lines = text.splitlines()
            kept = [ln for ln in lines if not mentions_pesticide(ln, retriever.lexicon)]
            text = "\n".join(kept) if any(ln.strip() for ln in kept) else text
        lead = label_lead(plan, turn.vision)
        if not draft.only_limits:
            text = text if lead else name_the_subject(text, plan, draft.blocks, retriever.lexicon)
            place = location_lead(plan, draft.blocks[0])
            if place:
                # LLM đôi khi tự nhắc lại "Xem mục ...", chỉ giữ dòng lấy từ dữ liệu
                rest = [ln for ln in text.splitlines() if not ln.lstrip("- ").lower().startswith("xem mục")]
                text = "\n".join([place, *rest])

        text, used = renumber_citations(text, draft.blocks)
        if lead:
            text = f"{lead}\n{text}"
        sources = [b.chunk for b in (used or draft.blocks)]
        if plan.asks_safety or not mentions_pesticide(text, retriever.lexicon):
            return text, sources
        citation = None
        safety_chunk = retriever.get_chunk(SAFETY_CHUNK_ID) if turn.include_safety else None
        if safety_chunk is not None:
            if SAFETY_CHUNK_ID not in [c.chunk_id for c in sources]:
                safety_chunk.retrieval_source = "safety_context"
                sources.append(safety_chunk)
            citation = [c.chunk_id for c in sources].index(SAFETY_CHUNK_ID) + 1
        return f"{text}\n\n{safety_note(text, retriever.lexicon, citation)}", sources

    @staticmethod
    def _needs_reading(plan: QueryPlan, decision: EvidenceDecision) -> bool:
        """
        Câu không nêu tên sâu bệnh, tên thuốc, không nối câu trước và truy xuất chưa khớp rõ. Câu lọc theo tháng đã có
        luật chính xác, còn câu "loại nào..." luôn cần xét đủ mọi loại.
        """
        named = plan.names_something or plan.is_follow_up or bool(plan.sections)
        by_month = plan.style == "list" and asked_month(plan.text)
        clear = decision.top_agrees and decision.coverage >= settings.RAG_ROUTER_TRUST_COVERAGE
        clear = clear and not asks_which_pest(plan.text.lower())
        # "liều lượng bao nhiêu", "nó là con gì": không có gì để đọc thêm, LLM sẽ đoán bừa nên hỏi lại luôn
        return settings.RAG_LLM_ROUTER_ENABLED and not (named or by_month or clear or plan.is_generic)

    def _read_question(
        self, pipeline: Pipeline, plan: QueryPlan, decision: EvidenceDecision, mode: str
    ) -> EvidenceDecision:
        """Để LLM chọn mục cần mở, ghi vào plan và cập nhật quyết định của cổng. LLM lỗi thì giữ nguyên cách cũ."""
        retriever = self._require_retriever()
        text = plan.text.lower()
        hints = [f"({hint})" for hint in [*plan.filled_in, *plan.term_meanings]]
        question = " ".join([plan.restored_question or plan.question, *hints])
        subjects = retriever.lexicon.subjects

        def ask(system: str, prompt: str, schema: Dict[str, Any]) -> str:
            return self._call_llm(prompt, None, system=system, schema=schema).text

        def survey() -> bool:
            """Xét từng loại sâu bệnh thuộc nhóm được hỏi, ghi các loại khớp vào plan."""
            plan.sections = pipeline.router.survey(question, subjects, asked_pest_topic(text), ask) or []
            plan.style = "list" if plan.sections else plan.style
            return bool(plan.sections)

        accepted = replace(decision, verdict="answer" if decision.verdict == "answer" else "weak")
        try:
            if asks_which_pest(text) and survey():
                return accepted
            found = retriever.search(query=plan.search_text, top_k=ROUTER_CANDIDATES, mode=mode)
            candidates = [h.chunk_id for h in found]
            if plan.style in ("identify", "list") or mentions_pest_kind(text):
                candidates += [s.chunk_id for s in subjects]  # hỏi về sâu bệnh thì phải xét đủ mọi loại
            reading = pipeline.router.read(question, candidates, ask)
            if reading is None or (reading.kind == "ngoai" and mentions_pest_kind(text)):
                return decision  # câu có nhắc sâu bệnh thì để cổng bằng chứng quyết định, không vội từ chối
            logger.info("LLM hiểu câu hỏi: %s, mục %s, ý: %s", reading.kind, reading.sections, reading.meaning)
            if reading.kind == "tim_loai" and not asks_which_pest(text) and survey():
                return accepted
        except LLMGenerationError as exc:
            logger.warning("Không đọc được câu hỏi bằng LLM, chọn mục theo truy xuất: %s", exc)
            return decision
        if reading.kind == "thieu_y" and decision.verdict == "answer":
            return decision  # tài liệu có mục khớp khá rõ thì trả lời, không hỏi lại
        no_signs = reading.kind == "dau_hieu" and not shows_signs(text)  # "chè nhà tôi bị bệnh rồi"
        if not reading.sections or no_signs or reading.kind == "thieu_y":
            return replace(decision, verdict="no_evidence" if reading.kind == "ngoai" else "clarify")
        plan.sections = reading.sections
        about_pest = any(retriever.lexicon.subject_by_chunk(cid) for cid in reading.sections)
        if about_pest and reading.kind in ("tim_loai", "dau_hieu"):
            plan.style = "list" if reading.kind == "tim_loai" else "identify"
            if reading.kind == "dau_hieu":
                picked = reading.sections[:2]
                plan.sections = list(dict.fromkeys([*picked, *pipeline.builder.second_opinion(plan, found, picked)]))
        else:
            # Mục truy xuất xếp đầu được mở kèm, phòng khi LLM chọn nhầm mục gần giống (chè non và chè trưởng thành)
            first = candidates[0]
            if about_pest == (retriever.lexicon.subject_by_chunk(first) is not None):
                plan.sections = list(dict.fromkeys([*reading.sections, first]))
            if plan.style in ("identify", "list"):
                plan.style = plain_style(text)
        return accepted

    def _look_further(self, plan: QueryPlan, mode: str) -> bool:
        """Các mục LLM chọn không có câu trả lời: chuyển sang những mục truy xuất kế tiếp để đọc thêm một lần."""
        if not plan.sections or plan.style in ("list", "identify"):
            return False
        found = self._require_retriever().search(query=plan.search_text, top_k=ROUTER_CANDIDATES, mode=mode)
        plan.sections = [h.chunk_id for h in found if h.chunk_id not in plan.sections][:SECOND_LOOK_SECTIONS]
        return bool(plan.sections)

    def _write_answer(
        self, turn: _Turn, blocks: List[ContextBlock], decision: EvidenceDecision
    ) -> Tuple[str, AnswerType]:
        """Để LLM viết, kiểm chứng, viết lại một lần nếu sai số liệu; không đạt thì trích nguyên văn tài liệu."""
        pipeline, plan = turn.pipeline, turn.plan
        notes = pipeline.builder.cross_reference_notes(plan, blocks)
        allow_abstain = decision.verdict == "weak"

        def attempt(corrections: Sequence[str] = ()) -> GuardResult:
            prompt = build_prompt(plan, blocks, notes, turn.vision, allow_abstain, corrections)
            draft = self._call_llm(prompt, turn.history)
            return pipeline.guard.check(draft.text, plan, blocks, truncated=draft.truncated)

        try:
            checked = attempt()
        except LLMGenerationError as exc:
            if not settings.RAG_EXTRACTIVE_FALLBACK:
                raise
            logger.warning("LLM không phản hồi, chuyển sang trích nguyên văn: %s", exc)
            lead = "Mô hình ngôn ngữ chưa phản hồi được. Dưới đây là phần liên quan, trích từ tài liệu:"
            return f"{lead}\n{extract_answer(plan, blocks, pipeline.guard.scorer)}", "excerpt"

        if checked.problems and not checked.abstained:
            logger.info("Câu trả lời chưa đạt, yêu cầu viết lại: %s", checked.problems)
            try:
                second = attempt(checked.problems)
                if not second.abstained and (checked.is_empty or len(second.problems) <= len(checked.problems)):
                    checked = second
            except LLMGenerationError as exc:
                logger.warning("Không viết lại được, dùng bản đã lọc: %s", exc)

        if checked.abstained:
            return "", "no_evidence"
        if checked.repairs:
            logger.info("Đã chỉnh câu trả lời: %s", checked.repairs)
        if checked.is_empty:
            lead = "Dưới đây là phần liên quan, trích từ tài liệu:"
            return f"{lead}\n{extract_answer(plan, blocks, pipeline.guard.scorer)}", "excerpt"
        return _keep_absence_open(checked.text, notes), "answer"


class _ResultBuilder:
    """Đóng gói kết quả theo đúng cấu trúc ChatResponse cho một câu hỏi."""

    def __init__(self, retriever: TeaLeafRetriever, plan: QueryPlan, mode: str, started: float) -> None:
        self._retriever = retriever
        self._plan = plan
        self._mode = mode
        self._started = started

    def elapsed_ms(self) -> float:
        return round((time.perf_counter() - self._started) * 1000, 2)

    def _excerpt(self, chunk: RetrievedChunk, answer: str) -> str:
        """Phần tài liệu sát nhất với những câu trong câu trả lời có trích nguồn này."""
        mark = f"[{chunk.rank}]"
        cited = " ".join(line for line in answer.splitlines() if mark in line)
        return focused_excerpt(chunk.text, cited or self._plan.search_text, self._retriever.scorer)

    def with_reply(self, reply: Reply, provider: str = "", model: str = "none") -> Dict[str, Any]:
        """Câu trả lời theo luật: từ chối thì không kèm nguồn, tra cứu thì kèm nguồn như bình thường."""
        has_knowledge = reply.answer_type in ("answer", "excerpt")
        return self.build(
            text=reply.text,
            answer_type=reply.answer_type,
            sources=reply_sources(self._retriever, reply.source_ids),
            provider=provider or ("knowledge_rule" if has_knowledge else "evidence_gate"),
            model=model,
            suggestions=reply.suggestions,
            evidence_sufficient=has_knowledge or bool(reply.source_ids),
        )

    def build(
        self,
        text: str,
        answer_type: AnswerType,
        sources: Sequence[RetrievedChunk],
        provider: str,
        model: str,
        suggestions: Sequence[str],
        evidence_sufficient: bool = True,
    ) -> Dict[str, Any]:
        for rank, chunk in enumerate(sources, start=1):
            chunk.rank = rank
        warnings = [
            str(chem).strip()
            for chunk in sources
            for chem in (chunk.metadata or {}).get("deprecated_chemicals_mentioned") or []
            if str(chem).strip()
        ]
        return {
            "answer": text,
            "sources": [_chunk_to_source_dict(ch, self._excerpt(ch, text)) for ch in sources],
            "deprecated_chemical_warnings": list(dict.fromkeys(warnings)),
            "provider_used": provider,
            "model_used": model,
            "retrieval_mode": self._mode,
            "latency_ms": self.elapsed_ms(),
            "evidence_sufficient": evidence_sufficient,
            "answer_type": answer_type,
            "suggestions": list(suggestions),
            "resolved_question": self._plan.resolved_question or None,
            "cached": False,
        }


rag_service = TeaLeafRagService()
