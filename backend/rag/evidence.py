"""
Cổng đánh giá bằng chứng: quyết định tài liệu tìm được có thực sự nói về điều người dùng hỏi hay không.

Điểm BM25 thô phụ thuộc độ dài câu hỏi nên khó đặt một ngưỡng chung. Thay vào đó cổng đo ĐỘ PHỦ:
- unigram: bao nhiêu phần nội dung câu hỏi (tính theo độ hiếm IDF) xuất hiện trong đoạn.
- cặp từ: hai âm tiết liền nhau trong câu hỏi có đứng gần nhau trong đoạn không. Nhờ đó "giảm cân" không bị
  coi là khớp với một đoạn có "giảm năng suất" ở đầu và "bón phân cân đối" ở cuối.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, FrozenSet, List, Literal, Sequence, Tuple

from rag.vi_text import content_tokens, tokenize_vi

if TYPE_CHECKING:
    from rag.query_understanding import QueryPlan
    from rag.retriever import RetrievedChunk

PAIR_WINDOW = 4
_TEA_WORD_RE = re.compile(r"\b(?:chè|trà|tea|camellia)\b", flags=re.IGNORECASE)


@dataclass(frozen=True)
class Coverage:
    """Độ phủ nội dung câu hỏi của một đoạn, mỗi giá trị trong khoảng 0..1."""

    unigram: float
    pair: float

    @property
    def score(self) -> float:
        return 0.5 * self.unigram + 0.5 * self.pair


class EvidenceScorer:
    """Tính độ phủ và tìm những từ trong câu hỏi không có trong tài liệu."""

    def __init__(self, records: Sequence[Dict[str, Any]]) -> None:
        self._positions: Dict[str, Dict[str, List[int]]] = {}
        document_frequency: Counter[str] = Counter()
        for rec in records:
            meta = rec.get("metadata") or {}
            aliases = " . ".join(str(a) for a in (meta.get("aliases") or []))
            tokens = tokenize_vi(f"{meta.get('section_title') or ''} . {aliases} . {rec.get('text') or ''}")
            positions: Dict[str, List[int]] = defaultdict(list)
            for idx, token in enumerate(tokens):
                positions[token].append(idx)
            self._positions[str(rec["chunk_id"])] = dict(positions)
            document_frequency.update(positions.keys())
        self._size = max(1, len(records))
        self._df = document_frequency

    def idf(self, token: str) -> float:
        return math.log((self._size + 1) / (self._df.get(token, 0) + 0.5))

    def is_known(self, token: str) -> bool:
        return token in self._df

    def _near(self, chunk_id: str, first: str, second: str) -> bool:
        positions = self._positions.get(chunk_id, {})
        return any(
            abs(a - b) <= PAIR_WINDOW
            for a in positions.get(first, ())
            for b in positions.get(second, ())
            if a != b
        )

    def coverage(self, text: str, chunk_id: str) -> Coverage:
        tokens = list(dict.fromkeys(content_tokens(text)))
        if not tokens or chunk_id not in self._positions:
            return Coverage(0.0, 0.0)
        present = self._positions[chunk_id]
        total = sum(self.idf(t) for t in tokens)
        unigram = sum(self.idf(t) for t in tokens if t in present) / total if total else 0.0

        pairs = list(zip(tokens, tokens[1:]))
        if not pairs:
            return Coverage(unigram, unigram)
        weights = [self.idf(a) + self.idf(b) for a, b in pairs]
        matched = sum(w for w, (a, b) in zip(weights, pairs) if self._near(chunk_id, a, b))
        return Coverage(unigram, matched / sum(weights))

    def best(self, text: str, chunk_ids: Sequence[str]) -> Tuple[str, Coverage]:
        """Đoạn có độ phủ cao nhất trong danh sách ứng viên."""
        scored = [(cid, self.coverage(text, cid)) for cid in chunk_ids]
        return max(scored, key=lambda item: item[1].score, default=("", Coverage(0.0, 0.0)))

    def contains(self, chunk_id: str, token: str) -> bool:
        return token in self._positions.get(chunk_id, {})

    def chunks_with_phrase(self, phrase: str) -> List[str]:
        """Các đoạn có ít nhất hai âm tiết liền nhau của cụm từ, ví dụ "đồng tâm" trong "vòng đồng tâm"."""
        tokens = tokenize_vi(phrase)
        return [
            chunk_id
            for chunk_id, positions in self._positions.items()
            if any(
                at + 1 in positions.get(second, ())
                for first, second in zip(tokens, tokens[1:])
                for at in positions.get(first, ())
            )
        ]

    def missing_phrases(
        self, text: str, chunk_ids: Sequence[str], min_length: int = 2, ignore: FrozenSet[str] = frozenset()
    ) -> List[str]:
        """
        Cụm từ người dùng hỏi nhưng không có trong các đoạn được chọn, ví dụ "vòng đồng tâm" với bệnh chấm xám.
        Chỉ báo cụm từ hai âm tiết trở lên: một âm tiết lẻ thường chỉ là cách diễn đạt khác.
        """
        phrases: List[str] = []
        run: List[str] = []
        for token in [*content_tokens(text), ""]:
            if token and token not in ignore and not any(self.contains(cid, token) for cid in chunk_ids):
                run.append(token)
                continue
            if len(run) >= min_length:
                phrases.append(" ".join(run))
            run = []
        return phrases


# --------------------------------------------------------------------------------------
# Cổng quyết định trước khi gọi LLM
# --------------------------------------------------------------------------------------
Verdict = Literal["answer", "weak", "clarify", "unknown_name", "no_evidence"]


@dataclass(frozen=True)
class EvidenceDecision:
    """Kết luận của cổng: được trả lời, trả lời thận trọng, cần hỏi lại, hay không đủ bằng chứng."""

    verdict: Verdict
    coverage: float = 0.0
    vector_score: float = 0.0
    # Mục xếp đầu sau khi gộp cũng là mục gần nhất theo vector
    top_agrees: bool = True

    @property
    def allows_answer(self) -> bool:
        return self.verdict in ("answer", "weak")


class EvidenceGate:
    """
    Quyết định dựa trên hai tín hiệu độc lập: điểm tương đồng vector và độ phủ nội dung câu hỏi.
    - Câu gọi đúng tên sâu, bệnh, thuốc có trong tài liệu: cho trả lời.
    - Câu quá chung, chưa rõ đối tượng: hỏi lại thay vì đoán.
    - Câu có bằng chứng yếu: vẫn cho LLM đọc tài liệu nhưng cho phép LLM trả lời "không có thông tin".
    - Câu ngoài kho tài liệu: từ chối, không gọi LLM.
    """

    def __init__(
        self,
        scorer: EvidenceScorer,
        min_vector: float,
        min_coverage: float,
        strong_coverage: float,
    ) -> None:
        self._scorer = scorer
        self._min_vector = min_vector
        self._min_coverage = min_coverage
        self._strong_coverage = strong_coverage

    def evaluate(self, plan: "QueryPlan", hits: Sequence["RetrievedChunk"]) -> EvidenceDecision:
        if plan.unknown_name:
            return EvidenceDecision("unknown_name")
        if plan.is_generic:
            return EvidenceDecision("clarify")
        if not hits:
            return EvidenceDecision("no_evidence")

        _, best = self._scorer.best(plan.search_text, [h.chunk_id for h in hits])
        vector = max((h.vector_score for h in hits if h.vector_score is not None), default=None)
        coverage = best.score
        if plan.subjects or plan.drugs or plan.is_follow_up:
            return EvidenceDecision("answer", coverage, vector or 0.0)

        # Câu không nhắc tới chè phải có bằng chứng từ vựng. Nếu vector cũng thấp thì đòi độ phủ cao hơn.
        in_domain = plan.asks_safety or bool(_TEA_WORD_RE.search(plan.text))
        far_away = vector is not None and vector < self._min_vector
        required = self._min_coverage if far_away else self._min_coverage / 2
        if not in_domain and coverage < required:
            return EvidenceDecision("no_evidence", coverage, vector or 0.0)
        verdict: Verdict = "answer" if coverage >= self._strong_coverage else "weak"
        return EvidenceDecision(verdict, coverage, vector or 0.0, top_agrees=hits[0].vector_score == vector)
