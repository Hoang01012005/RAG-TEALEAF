"""
Dựng ngữ cảnh cho LLM: chọn đúng đoạn cần thiết và trình bày lại cho dễ đọc.

Mô hình nhỏ (4B) dễ bị nhiễu bởi các đoạn gần giống nhau, nên nguyên tắc ở đây là "ít nhưng đúng":
- Câu gọi tên sâu/bệnh: chỉ đưa mục của sâu/bệnh đó, thêm đoạn khác khi đoạn ấy bổ sung ý còn thiếu.
- Câu so sánh: đưa đủ mục của mọi đối tượng.
- Câu hỏi về một thuốc hoặc "bệnh nào...": quét mọi mục sâu bệnh, chỉ lấy những câu liên quan.
Văn bản gốc trong kho tài liệu không bị sửa; việc chuẩn hóa chỉ áp dụng cho bản đưa vào LLM.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Collection, Dict, List, Optional, Sequence, Set, Tuple

from rag.evidence import EvidenceScorer
from rag.places import regions_of
from rag.query_understanding import GENERIC_TOKENS, QueryPlan, asks_which_pest
from rag.retriever import RetrievedChunk, TeaLeafRetriever
from rag.vi_text import content_tokens, normalize_vi, split_sentences, tokenize_vi

MAX_LIST_CHARS = 5200
# Đoạn thêm phải bổ sung ít nhất chừng này nội dung câu hỏi, hoặc khớp gần bằng đoạn tốt nhất
NEW_INFO_SHARE = 0.25
SIMILAR_COVERAGE = 0.8
# Khi chính đoạn tốt nhất cũng chỉ khớp yếu thì chưa chắc nó đúng, nên lấy rộng hơn
UNSURE_REFERENCE = 0.45
UNSURE_SIMILAR_COVERAGE = 0.55
# Mục sâu bệnh khớp dưới mức này là trùng vài chữ ngẫu nhiên. Trên 39 câu tả dấu hiệu, mục đúng hầu hết đạt từ 0,39
WEAK_SIGN_COVERAGE = 0.30
LIST_MATCH_SHARE = 0.35
# Ranh giới giữa phần dấu hiệu và phần phòng trừ trong mỗi mục sâu bệnh
_TREATMENT_PART_RE = re.compile(r"(?:^|\n)\W*Biện pháp phòng trừ\W*")

SAFETY_CHUNK_ID = "p4_01_khai_niem_cach_ly"
FOUR_RIGHTS_CHUNK_ID = "p4_04_nguyen_tac_4_dung"

# Lỗi chính tả, lỗi trích xuất có sẵn trong bản PDF gốc
_TYPO_FIXES = (
    (re.compile(r"\bkai nguyên chất"), "kali nguyên chất"),
    (re.compile(r"\bdung dich\b"), "dung dịch"),
    (re.compile(r"(?<=\d)oC\b"), "°C"),
    (re.compile(r"\bsàng mau\b"), "sàng mắt"),
    (re.compile(r"\bcám vụ\b"), "cám vụn"),
    (re.compile(r"DuPontTM\s*"), ""),
    (re.compile(r"®"), ""),
    # Câu gốc dễ bị hiểu là "sau 48 giờ thì không vào vườn"
    (re.compile(r"(?<=[Kk]hông vào vườn chè) sau khi phun thuốc 48 giờ"), " trong 48 giờ sau khi phun thuốc"),
    (re.compile(r"\*\*|(?<!\w)\*(?=\S)|(?<=\S)\*(?!\w)"), ""),
)
_TABLE_ROW_RE = re.compile(r"^\|(.+)\|\s*$")


# Dấu hiệu cho thấy mục sâu bệnh có nêu thời điểm hoặc điều kiện phát sinh
_TIME_RE = re.compile(r"\btháng\s+\d|\bvụ\s+(?:xuân|hè|thu)\b|\bnóng\b|\bẩm\b|\bkhô hạn\b|\bban đêm\b")

# Câu hỏi về thời gian chờ sau khi phun luôn cần mục "Thời gian cách ly"
_WAITING_RE = re.compile(r"\bcách ly\b|\b(?:phun|thuốc)\b.*\b(?:vào (?:lại )?(?:vườn|nương|đồi)|hái|thu hoạch)\b")

# Cách gọi chung, không phải một chi tiết cần dò xem tài liệu có nhắc tới hay không
_NOT_A_DETAIL = GENERIC_TOKENS | frozenset("tập tính đặc điểm trạng thái quá trình chắc chắn".split())

# Từ quá chung khi tìm "bệnh nào...", "sâu nào..." trong các mục sâu bệnh
_LIST_NOISE = frozenset("bệnh sâu hại chè con loại loài cây gây bị thường".split())


@dataclass
class ContextBlock:
    """Một đoạn tài liệu đã đánh số để LLM trích dẫn."""

    index: int
    chunk: RetrievedChunk
    title: str
    body: str

    @property
    def chunk_id(self) -> str:
        return self.chunk.chunk_id

    def render(self) -> str:
        return f"[{self.index}] {self.title}\n{self.body}"


def _cell_phrase(header: str, value: str) -> str:
    """'Lượng phân (kg/ha)' + '85 - 90' -> 'lượng phân 85 - 90 kg/ha'; cột tháng -> 'tháng 2 - 3 và tháng 6 - 7'."""
    match = re.match(r"^(.*?)\s*\(([^)]+)\)$", header)
    name, unit = (match.group(1), match.group(2)) if match else (header, "")
    if unit.lower() == "tháng":
        return f"{name.lower()}: " + " và ".join(f"tháng {part.strip()}" for part in value.split(" và "))
    if name.lower().startswith("số lần"):
        unit = "lần"
    return f"{name.lower()} {value} {unit}".strip()


def table_to_sentences(lines: Sequence[str]) -> List[str]:
    """Đổi bảng markdown thành câu: mô hình nhỏ đọc câu chính xác hơn đọc cột."""
    out: List[str] = []
    header: List[str] = []
    for line in lines:
        match = _TABLE_ROW_RE.match(line.strip())
        if not match:
            out.append(line)
            header = []
            continue
        cells = [c.strip() for c in match.group(1).split("|")]
        if not header:
            header = cells
        elif not all(set(c) <= set(":- ") for c in cells):
            details = ", ".join(_cell_phrase(h, v) for h, v in zip(header[2:], cells[2:]) if v)
            out.append(f"- {header[0]}: {cells[0]}; {cells[1]}: {details}.")
    return out


def clean_text(text: str) -> str:
    """Bản trình bày cho LLM: bỏ dòng tiêu đề lặp, sửa lỗi gõ của bản gốc, đổi bảng thành câu."""
    body = re.sub(r"^\[[^\n]*\]\n", "", text.strip())
    body = "\n".join(table_to_sentences(body.splitlines()))
    body = re.sub(r"^#+\s*", "", body, flags=re.MULTILINE)
    for pattern, replacement in _TYPO_FIXES:
        body = pattern.sub(replacement, body)
    return re.sub(r"\n{2,}", "\n", normalize_vi(body)).strip()


def split_units(text: str) -> List[str]:
    """Tách thành từng ý: mỗi gạch đầu dòng, và mỗi câu trong đoạn dài."""
    units: List[str] = []
    for line in text.splitlines():
        line = line.strip()
        if line:
            units.extend(split_sentences(line))
    return units


def focused_excerpt(text: str, focus: str, scorer: EvidenceScorer, max_chars: int = 450) -> str:
    """
    Đoạn trích hiển thị ở phần nguồn: các câu liền nhau sát nội dung cần dẫn chứng nhất.
    Nhờ đó người dùng thấy ngay câu gốc thay vì luôn thấy phần đầu của mục.
    """
    units = split_units(clean_text(text))
    if sum(len(u) + 1 for u in units) <= max_chars or not units:
        return "\n".join(units)
    wanted = {t: scorer.idf(t) for t in tokenize_vi(focus) if t in set(content_tokens(focus)) or t[:1].isdigit()}
    best_score, best_span = -1.0, (0, 1)
    for start in range(len(units)):
        end, size, seen = start, 0, set()
        while end < len(units) and (end == start or size + len(units[end]) <= max_chars):
            size += len(units[end]) + 1
            seen |= set(tokenize_vi(units[end]))
            end += 1
        score = sum(weight for token, weight in wanted.items() if token in seen)
        if score > best_score + 1e-9:
            best_score, best_span = score, (start, end)
    start, end = best_span
    excerpt = "\n".join(units[start:end])
    if len(excerpt) > max_chars:
        excerpt = excerpt[:max_chars].rsplit(" ", 1)[0] + "…"
    return f"{'… ' if start else ''}{excerpt}{' …' if end < len(units) else ''}"


def block_title(chunk: RetrievedChunk) -> str:
    meta = chunk.metadata or {}
    title = re.sub(r"^\s*[\d\-]+\.\s*", "", str(meta.get("section_title") or chunk.chunk_id)).strip(" :")
    # Bỏ tên khoa học dài trong tiêu đề: LLM hay chép lại nguyên cụm vào câu trả lời
    title = re.sub(r"\s*\((?=[A-Z][a-z]+\s+[a-z]).*\)\s*$", "", title)
    notes = []
    if "kiến thiết cơ bản" in title.lower():
        notes.append("chè tuổi 1 - 3")
    elif str(meta.get("part_id") or "") == "II":
        notes.append("chè kinh doanh, từ tuổi 4")
    pages = ", ".join(str(p) for p in (meta.get("pages") or []))
    notes.append(f"trang {pages}" if pages else "tài liệu bổ sung")
    return f"{title} ({'; '.join(notes)})"


def pure_nutrients(body: str) -> List[Tuple[str, str, str, str]]:
    """'30kg đạm nguyên chất (65kg urê)' -> ('30', 'đạm', '65', 'urê')."""
    found = re.findall(r"(\d+)\s?kg ([^\d(\n]+?) nguyên chất \((\d+)\s?kg ([^)\n]+)\)", body.lower())
    return [(pure, nutrient, amount, product.split(" hay ")[0].strip()) for pure, nutrient, amount, product in found]


_REGIONS = ("Miền Bắc", "Bắc Trung Bộ", "Tây Nguyên", "Lâm Đồng")


def only_asked_region(text: str, body: str) -> str:
    """
    Mục chia theo vùng (a, b, c): chỉ giữ phần của vùng được hỏi để LLM không lấy lẫn vùng khác.
    Câu không nêu vùng, hoặc mục không chia theo vùng đó, thì giữ nguyên.
    """
    asked = [region for region in _REGIONS if re.search(rf"\b{region.lower()}\b", text.lower())] + regions_of(text)
    parts = [p for p in re.split(r"\n(?=[a-e]\) )", body)]
    kept = [p for p in parts if re.match(r"[a-e]\) ", p) and any(region in p.split("\n")[0] for region in asked)]
    return "\n".join(kept) or body


def only_asked_item(text: str, body: str) -> str:
    """
    Mục gồm nhiều phần đánh dấu "•" (cây cốt khí, cây lạc đậu, cây che bóng): câu hỏi gọi đúng tên phần nào thì chỉ giữ
    phần đó, tránh để LLM ghép cây của phần này sang phần kia.
    """
    asked = set(tokenize_vi(text))
    parts = [p for p in re.split(r"\n(?=• )", body) if p.startswith("• ")]
    names = [set(content_tokens(p.split("\n")[0].split(":")[0])) - {"cây", "loại"} for p in parts]
    kept = [part for part, name in zip(parts, names) if name and name <= asked]
    return "\n".join(kept) or body


def _variety_notes(text: str, body: str) -> List[str]:
    """Giống được hỏi không nằm trong dòng nêu tên thì áp dụng dòng 'các giống khác'."""
    named = re.search(r"Đối với các giống (?!khác)([^:\n]+): ([^\n]+)", body)
    others = re.search(r"các giống khác: ([^\n]+)", body)
    listed = re.search(r"sử dụng các giống như: ([^\n]+)", body)
    if not (named and others and listed):
        return []
    names = [n.strip(" .") for n in listed.group(1).split(",")]
    asked = [n for n in names if re.search(rf"\b{re.escape(n.lower())}\b", text.lower())]
    rest = [n for n in asked if n not in named.group(1)]
    return [f"Giống {n} không nằm trong dòng nêu tên nên theo dòng «các giống khác»: {others.group(1)}" for n in rest]


def asked_month(text: str) -> int:
    """Tháng được hỏi (1..12), 0 nếu câu hỏi không nêu tháng cụ thể."""
    match = re.search(r"\btháng\s+(\d{1,2})\b", text.lower())
    return int(match.group(1)) if match and 1 <= int(match.group(1)) <= 12 else 0


def months_in(text: str) -> Set[int]:
    """Các tháng nằm trong những khoảng thời gian mà câu nêu: 'từ tháng 7 đến tháng 9' -> {7, 8, 9}."""
    months: Set[int] = set()
    pattern = r"\btháng\s+(\d{1,2})(?:\s*(?:-|đến)\s*(?:đầu\s+|giữa\s+|cuối\s+)?(?:tháng\s+)?(\d{1,2}))?"
    for match in re.finditer(pattern, text.lower()):
        first = int(match.group(1))
        last = int(match.group(2) or first)
        if 1 <= first <= 12 and 1 <= last <= 12:
            span = last - first if last >= first else last + 12 - first
            months.update((first + step - 1) % 12 + 1 for step in range(span + 1))
    return months


_AGE_RE = re.compile(r"\btuổi\s+(?:thứ\s+)?(\d{1,2})(?:\s*-\s*(\d))?(\s+trở đi)?", re.IGNORECASE)


def _age_notes(question: str, blocks: Sequence[ContextBlock], limit: int = 3) -> List[str]:
    """Chỉ sẵn những dòng áp dụng cho đúng tuổi chè được hỏi, vì LLM nhỏ hay lấy nhầm dòng của tuổi khác."""
    asked = _AGE_RE.search(question)
    if asked is None:
        return []
    age, notes = int(asked.group(1)), []
    for block in blocks:
        for unit in split_units(block.body):
            spans = [
                (int(m.group(1)), 99 if m.group(3) else int(m.group(2) or m.group(1))) for m in _AGE_RE.finditer(unit)
            ]
            if "|" not in unit and any(first <= age <= last for first, last in spans):
                notes.append(f"Dòng áp dụng cho chè tuổi {age}: «{unit.lstrip('-+• ')[:160]}» [{block.index}].")
    return notes[:limit]


_DEFINITION_RE = re.compile(r"\blà\s+(?:cái\s+)?gì\b|\bnghĩa là\b|\blà (?:như )?thế nào\b")
_ASKED_SLOPE_RE = re.compile(r"\bdốc\D{0,12}(\d+(?:,\d+)?)\s*(?:°|độ)", re.IGNORECASE)
_ASKED_PH_RE = re.compile(r"\bph\D{0,6}(\d+(?:[.,]\d+)?)", re.IGNORECASE)
_LEVEL_RE = re.compile(r"(không quá|dưới|từ trên|trên|<|>|≥|≤)?\s*(\d+(?:,\d+)?)(?:\s*-\s*(\d+(?:,\d+)?))?\s*(?:°|độ|$|\.)", re.IGNORECASE)


def _level_notes(question: str, blocks: Sequence[ContextBlock], limit: int = 4) -> List[str]:
    """So sẵn độ dốc hoặc độ pH được hỏi với từng mức trong tài liệu."""
    notes: List[str] = []
    for pattern, word, name in ((_ASKED_SLOPE_RE, "dốc", "độ dốc"), (_ASKED_PH_RE, "ph", "độ pH")):
        asked = pattern.search(question)
        if asked is None:
            continue
        value = float(asked.group(1).replace(",", "."))
        for block in blocks:
            for unit in split_units(block.body):
                at = unit.lower().rfind(word)
                if at < 0 and word == "dốc" and re.search(r"\d\s*°(?!\s*C)", unit):
                    at = 0  # "+ Chè trồng tập trung: Không quá 25°." nằm dưới dòng "Độ dốc đất trồng chè:"
                level = _LEVEL_RE.search(unit, at) if at >= 0 and "|" not in unit else None
                if level is None:
                    continue
                verdict = "áp dụng" if _within(value, level) else "KHÔNG áp dụng"
                notes.append(f"«{unit.lstrip('-+• ')[:120]}» [{block.index}]: {verdict} cho {name} {asked.group(1)}.")
    return notes[:limit]


def _within(value: float, level: "re.Match[str]") -> bool:
    low = float(level.group(2).replace(",", "."))
    if level.group(3):
        return low <= value <= float(level.group(3).replace(",", "."))
    sign = (level.group(1) or "").lower()
    if sign in ("không quá", "≤"):
        return value <= low
    if sign in ("dưới", "<"):
        return value < low
    return value >= low if sign == "≥" else value > low if sign else value == low


def _month_notes(month: int, blocks: Sequence[ContextBlock], limit: int = 4) -> List[str]:
    """So sẵn tháng được hỏi với từng khoảng tháng trong tài liệu, vì LLM nhỏ hay kết luận ngược."""
    notes: List[str] = []
    for block in blocks:
        for unit in split_units(block.body):
            months = months_in(unit)
            if not months or "|" in unit:
                continue
            verdict = "có gồm" if month in months else "KHÔNG gồm"
            notes.append(f"«{unit.lstrip('-+• ')[:110]}» [{block.index}]: {verdict} tháng {month}.")
    return notes[:limit]


class ContextBuilder:
    """Chọn đoạn và dựng các khối ngữ cảnh theo kiểu câu hỏi."""

    def __init__(self, retriever: TeaLeafRetriever) -> None:
        self._retriever = retriever
        self._scorer = retriever.scorer

    # ---------------------------------------------------------------- chọn đoạn
    def select(
        self,
        plan: QueryPlan,
        hits: Sequence[RetrievedChunk],
        limit: int,
        allowed: Optional[Collection[str]] = None,
    ) -> List[RetrievedChunk]:
        """Chọn các đoạn cần cho câu hỏi. `allowed` giới hạn trong những đoạn thỏa bộ lọc mà nơi gọi yêu cầu."""
        chosen = self._select_ids(plan, hits, limit)
        return self._materialize([cid for cid in chosen if allowed is None or cid in allowed], hits)

    def _select_ids(self, plan: QueryPlan, hits: Sequence[RetrievedChunk], limit: int) -> List[str]:
        if plan.sections:
            return plan.sections
        if self._scans_all_pests(plan):
            return self._drug_chunk_ids(plan) or self._subject_ids()

        if plan.style == "identify" and not plan.subjects:
            closest = self.closest_subjects(plan, hits)
            if closest:
                return closest

        named = [s.chunk_id for s in plan.subjects] + self._drug_chunk_ids(plan)[: max(limit, 3)]
        if plan.style == "compare" and len(plan.subjects) >= 2:
            return named
        if plan.asks_safety and plan.subjects:
            named += [SAFETY_CHUNK_ID, FOUR_RIGHTS_CHUNK_ID]
        elif _WAITING_RE.search(plan.text.lower()):
            named.append(SAFETY_CHUNK_ID)

        chosen = list(dict.fromkeys(named))
        if not chosen and hits:
            chosen = [hits[0].chunk_id]
        limit = max(limit, len(chosen))
        reference = max((self._scorer.coverage(plan.search_text, cid).score for cid in chosen), default=0.0)
        for hit in hits:
            if len(chosen) >= limit:
                break
            if hit.chunk_id not in chosen and self._is_useful(plan, hit.chunk_id, chosen, reference):
                chosen.append(hit.chunk_id)
        return chosen

    def closest_subjects(self, plan: QueryPlan, hits: Sequence[RetrievedChunk]) -> List[str]:
        """
        Câu tả dấu hiệu: chấm độ khớp với mọi mục sâu bệnh thay vì chỉ lấy vài kết quả tìm kiếm đầu, vì nhiều bệnh
        được tả bằng những từ giống nhau (nâu, xám, mép lá). Kèm mục thứ hai khi hai mục khớp gần ngang nhau.
        Trả về rỗng nếu một mục canh tác hoặc chế biến khớp hơn.
        """
        score = {cid: self._scorer.coverage(plan.search_text, cid).score for cid in self._subject_ids()}
        ranked = sorted(score, key=lambda cid: score[cid], reverse=True)
        best = score[ranked[0]]
        if best <= 0 or any(self._scorer.coverage(plan.search_text, h.chunk_id).score > best for h in hits):
            return []
        return [cid for cid in ranked[:2] if score[cid] >= SIMILAR_COVERAGE * best]

    def second_opinion(self, plan: QueryPlan, hits: Sequence[RetrievedChunk], picked: Sequence[str]) -> List[str]:
        """
        Mục khớp chữ nhất, mở kèm các mục LLM đã chọn phòng khi LLM chọn nhầm. Câu tả bằng lời khác tài liệu khớp yếu
        với mọi mục: khi đó chỉ kèm mục khớp hơn hẳn, vì mục trùng vài chữ dễ làm LLM kết luận nhầm sang sâu bệnh đó.
        """
        closest = self.closest_subjects(plan, hits)[:1]
        if not closest:
            return []
        score = self._scorer.coverage(plan.search_text, closest[0]).score
        reference = max((self._scorer.coverage(plan.search_text, cid).score for cid in picked), default=0.0)
        return closest if score >= WEAK_SIGN_COVERAGE or score * SIMILAR_COVERAGE >= reference else []

    def _subject_ids(self) -> List[str]:
        return [s.chunk_id for s in self._retriever.lexicon.subjects]

    @staticmethod
    def _scans_all_pests(plan: QueryPlan) -> bool:
        """Câu "bệnh nào...", "thuốc X dùng cho sâu nào": phải dò mọi mục sâu bệnh chứ không chỉ vài đoạn đầu."""
        return plan.style == "list" and not (plan.subjects or plan.asks_safety or plan.sections)

    def _drug_chunk_ids(self, plan: QueryPlan) -> List[str]:
        """Các mục có nhắc tới mọi thuốc được hỏi (nếu hỏi hai thuốc mà không có mục chung thì lấy hợp)."""
        if not plan.drugs:
            return []
        groups = [self._retriever.lexicon.drugs.get(name, []) for name in plan.drugs]
        shared = [cid for cid in groups[0] if all(cid in g for g in groups[1:])]
        return shared or list(dict.fromkeys(cid for g in groups for cid in g))

    def _is_useful(self, plan: QueryPlan, chunk_id: str, chosen: Sequence[str], reference: float) -> bool:
        """Đoạn được thêm khi bổ sung ý câu hỏi còn thiếu, hoặc khớp gần bằng đoạn tốt nhất."""
        if plan.subjects and self._retriever.lexicon.subject_by_chunk(chunk_id):
            # Đang hỏi về một sâu bệnh cụ thể: dấu hiệu, thuốc của sâu bệnh khác chỉ gây nhầm
            return False
        tokens = list(dict.fromkeys(content_tokens(plan.search_text)))
        total = sum(self._scorer.idf(t) for t in tokens) or 1.0
        missing = [t for t in tokens if not any(self._scorer.contains(cid, t) for cid in chosen)]
        gained = sum(self._scorer.idf(t) for t in missing if self._scorer.contains(chunk_id, t)) / total
        if plan.subjects:
            return gained >= 1.4 * NEW_INFO_SHARE
        if gained >= NEW_INFO_SHARE:
            return True
        similar = SIMILAR_COVERAGE if reference >= UNSURE_REFERENCE else UNSURE_SIMILAR_COVERAGE
        same_topic = self._topic(chunk_id) in {self._topic(cid) for cid in chosen}
        return same_topic and self._scorer.coverage(plan.search_text, chunk_id).score >= similar * reference

    def _topic(self, chunk_id: str) -> str:
        chunk = self._retriever.get_chunk(chunk_id)
        return str(chunk.metadata.get("topic")) if chunk else ""

    def _materialize(self, chunk_ids: Sequence[str], hits: Sequence[RetrievedChunk]) -> List[RetrievedChunk]:
        by_id: Dict[str, RetrievedChunk] = {h.chunk_id: h for h in hits}
        out: List[RetrievedChunk] = []
        for rank, chunk_id in enumerate(dict.fromkeys(chunk_ids), start=1):
            chunk = by_id.get(chunk_id) or self._retriever.get_chunk(chunk_id)
            if chunk is not None:
                chunk.rank = rank
                out.append(chunk)
        return out

    # ---------------------------------------------------------------- dựng khối
    def build(self, plan: QueryPlan, chunks: Sequence[RetrievedChunk]) -> List[ContextBlock]:
        if self._scans_all_pests(plan):
            return self._build_list_blocks(plan, chunks)
        if (plan.sections and plan.style == "list") or (plan.style == "identify" and not plan.asks_treatment):
            return self._build_survey_blocks(plan, chunks)
        return [
            ContextBlock(
                index=i, chunk=ch, title=block_title(ch),
                body=only_asked_item(plan.text, only_asked_region(plan.text, clean_text(ch.text))),
            )
            for i, ch in enumerate(chunks, start=1)
        ]

    @staticmethod
    def _build_survey_blocks(plan: QueryPlan, chunks: Sequence[RetrievedChunk]) -> List[ContextBlock]:
        """Đủ mọi loại sâu bệnh nhưng chỉ lấy phần câu hỏi cần: dấu hiệu và mùa vụ, hoặc cách phòng trừ."""
        blocks: List[ContextBlock] = []
        for chunk in chunks:
            parts = _TREATMENT_PART_RE.split(clean_text(chunk.text), maxsplit=1)
            body = parts[-1] if plan.asks_treatment else parts[0]
            blocks.append(ContextBlock(index=len(blocks) + 1, chunk=chunk, title=block_title(chunk), body=body.strip()))
        return blocks

    def _build_list_blocks(self, plan: QueryPlan, chunks: Sequence[RetrievedChunk]) -> List[ContextBlock]:
        """Chỉ giữ những câu chạm tới điều được hỏi để quét được nhiều mục trong một lượt."""
        drug_tokens = {t for name in plan.drugs for t in tokenize_vi(name)}
        month = asked_month(plan.text)
        wanted = set(content_tokens(plan.text)) - _LIST_NOISE
        full = sum(self._scorer.idf(t) for t in wanted) or 1.0
        scored = []
        for chunk in chunks:
            kept, weight = [], 0.0
            for unit in split_units(clean_text(chunk.text)):
                tokens = set(tokenize_vi(unit))
                if drug_tokens:
                    share = float(bool(drug_tokens & tokens))
                elif month:
                    share = float(month in months_in(unit))
                else:
                    share = sum(self._scorer.idf(t) for t in wanted & tokens) / full
                if share >= LIST_MATCH_SHARE:
                    kept.append(unit)
                    weight = max(weight, share)
            if kept:
                scored.append((weight, chunk, "\n".join(kept)))
        scored.sort(key=lambda item: item[0], reverse=True)

        blocks: List[ContextBlock] = []
        used = 0
        for _, chunk, body in scored:
            if blocks and used + len(body) > MAX_LIST_CHARS:
                continue
            used += len(body)
            blocks.append(ContextBlock(index=len(blocks) + 1, chunk=chunk, title=block_title(chunk), body=body))
        return blocks

    # ---------------------------------------------------------------- ghi chú đối chiếu tự động
    def cross_reference_notes(self, plan: QueryPlan, blocks: Sequence[ContextBlock]) -> List[str]:
        """Những kết luận tra từ điển được chính xác thì đưa sẵn, không để LLM tự dò."""
        notes: List[str] = []
        lexicon = self._retriever.lexicon
        index_of = {b.chunk_id: b.index for b in blocks}
        for drug in plan.drugs:
            places = [
                f"{subject.name} [{index_of[cid]}]" if cid in index_of else subject.name
                for cid in lexicon.drugs.get(drug, [])
                if (subject := lexicon.subject_by_chunk(cid)) is not None
            ]
            if places:
                notes.append(f"Tài liệu nêu {drug} ở {len(places)} mục: {', '.join(places)}.")
        month = asked_month(plan.text)
        if month and plan.style == "list" and blocks:
            names = ", ".join(f"{block_title(b.chunk).split(' (')[0]} [{b.index}]" for b in blocks)
            notes.append(f"Mục có thời gian gây hại gồm tháng {month}: {names}. Các mục khác không ghi tháng này.")
        notes += _age_notes(plan.text, blocks) + _level_notes(plan.text, blocks)
        if plan.unknown_tokens and _DEFINITION_RE.search(plan.text.lower()):
            notes.append(
                f"Tài liệu không có từ «{' '.join(plan.unknown_tokens)}». Không tự đoán nghĩa, viết rõ tài liệu không nêu."
            )
        if asks_which_pest(plan.text.lower()) and re.search(r"\bnhất\b", plan.text.lower()):
            notes.append(
                "Tài liệu không xếp hạng các loại sâu bệnh. Nêu những loại phù hợp kèm mức hại được ghi, không kết luận "
                "loại nào nhất."
            )
        if month and plan.style != "list":
            notes += _month_notes(month, blocks)
        if plan.subjects and plan.style != "compare":
            named = [s.chunk_id for s in plan.subjects]
            title = " và ".join(s.name for s in plan.subjects)
            for phrase in self._scorer.missing_phrases(plan.text, named, ignore=_NOT_A_DETAIL):
                notes += self._missing_phrase_note(phrase, title)
        if plan.style == "compare":
            for block in blocks:
                if lexicon.subject_by_chunk(block.chunk_id) and not _TIME_RE.search(block.body.lower()):
                    notes.append(f"Mục {block.title.split(' (')[0]} [{block.index}] không nêu thời điểm phát sinh.")
        notes += self._shared_drug_notes(plan)
        for block in blocks:
            notes += _variety_notes(plan.text, block.body)
            notes += [
                f"{pure}kg {nutrient} nguyên chất tương đương {amount}kg {product}. Hỏi {product} thì dùng số {amount}kg."
                for pure, nutrient, amount, product in pure_nutrients(block.body)
                if product in plan.text.lower()
            ]
        return notes

    def _missing_phrase_note(self, phrase: str, title: str) -> List[str]:
        """
        Chi tiết được hỏi không có trong mục của sâu bệnh. Nếu mục khác có chi tiết đó thì chắc chắn là thiếu;
        nếu cả tài liệu không dùng cụm này thì có thể chỉ là cách diễn đạt khác, để LLM tự đối chiếu.
        """
        if phrase.isascii():
            return []  # từ tiếng Anh, tên khoa học hoặc chữ không dấu không khôi phục được
        subjects = [self._retriever.lexicon.subject_by_chunk(cid) for cid in self._scorer.chunks_with_phrase(phrase)]
        elsewhere = ", ".join(s.name for s in subjects if s is not None)
        if elsewhere:
            return [
                f"Mục {title} không nhắc tới «{phrase}»; chi tiết này có ở mục {elsewhere}. Trả lời theo mẫu: Tài liệu "
                f"không nêu {phrase} khi mô tả {title}, nên chưa đủ căn cứ để khẳng định có hay không."
            ]
        return [
            f"Mục {title} không có cụm «{phrase}». Nếu mục này diễn đạt cùng ý bằng từ khác thì trả lời theo đó, "
            "nếu không thì viết rõ tài liệu không nêu."
        ]

    def _shared_drug_notes(self, plan: QueryPlan) -> List[str]:
        """Hỏi cách trị hai sâu bệnh cùng lúc: tra sẵn thuốc nào được nêu ở cả hai mục."""
        notes: List[str] = []
        lexicon = self._retriever.lexicon
        if len(plan.subjects) >= 2 and plan.asks_treatment:
            shared = [
                name for name, ids in lexicon.drugs.items() if all(s.chunk_id in ids for s in plan.subjects)
            ]
            names = " và ".join(s.name for s in plan.subjects)
            if shared:
                notes.append(f"Thuốc được nêu ở cả {names}: {', '.join(shared)}.")
            else:
                notes.append(f"Không có thuốc nào được nêu chung cho {names}.")
        return notes
