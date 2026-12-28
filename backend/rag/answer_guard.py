"""
Kiểm chứng câu trả lời của LLM với tài liệu trước khi gửi cho người dùng.

LLM nhỏ vẫn có thể bịa số liệu, nhầm nguồn hoặc gộp hai khái niệm an toàn khác nhau. Bộ kiểm chứng tách câu trả lời
thành từng câu rồi đối chiếu bằng luật:
- Con số kèm đơn vị và tên thuốc phải có trong ngữ cảnh.
- Con số lấy từ bảng phải đúng dòng: lượng supe lân tuổi 3 không được gán cho urê tuổi 2.
- "48 giờ" chỉ là thời gian không vào vườn, không được dùng làm thời gian chờ thu hái.
- Số trích dẫn phải trỏ tới đoạn thực sự chứa nội dung của câu.
- Không khẳng định tình trạng pháp lý hiện nay của một loại thuốc.
Lỗi sửa được thì sửa tại chỗ; lỗi số liệu hoặc tên thuốc được trả về để nơi gọi yêu cầu LLM viết lại.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import FrozenSet, Iterator, List, Sequence, Set, Tuple

from rag.context_builder import SAFETY_CHUNK_ID, ContextBlock, split_units, table_to_sentences, pure_nutrients
from rag.evidence import EvidenceScorer
from rag.lexicon import DomainLexicon
from rag.query_understanding import QueryPlan
from rag.vi_text import content_tokens, normalize_vi, split_sentences, tokenize_vi

CITATION_RE = re.compile(r"\[(\d{1,2})\]")
_VERDICT_RE = re.compile(r"\W*(?:Có|Không|Được|Chưa)\b")
_PERCENT_RE = re.compile(r"(\d+(?:,\d+)?)\s*%")
_CITATION_GROUP_RE = re.compile(r"\[\s*(?:nguồn|đoạn|tài liệu)?\s*(\d{1,2}(?:\s*[,;]\s*\d{1,2})+|\d{1,2})\s*\]", re.IGNORECASE)
_FOREIGN_SCRIPT_RE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]+")

# Đơn vị đo mà sai một chữ là sai nghĩa. "3 giai đoạn", "2 cách" là LLM tự đếm nên không bắt lỗi.
_STRICT_UNITS = frozenset(
    "giờ phút ngày tuần tháng năm cm mm m kg g tấn tạ lít ml ha % °c ° vòng lứa lần vạn tuổi".split()
)
_UNIT_ALIASES = {"tiếng": "giờ", "h": "giờ", "độ": "°c", "gram": "g", "lit": "lít", "l": "lít"}
# Ký hiệu dạng thuốc: số đi kèm là nồng độ ("Diboxylin 8SL"), không chứng minh được cho "tháng 8" hay "8 ngày"
_DRUG_UNITS = frozenset("ec wp wsp sl wg wsg sc df ew gr sp nd fl fc dd btn br".split())
_LEADING_UNITS = r"tháng|tuổi|lần|năm thứ|năm"
_NUMBER = r"\d+(?:[.,]\d+)*"
_QUANTITY_RE = re.compile(
    rf"(?:\b({_LEADING_UNITS})\s+)?(?<![\w.,])({_NUMBER})(?:\s*(?:-|–|—|~|đến|tới|và|,)\s*(?:(?:{_LEADING_UNITS})\s+)?({_NUMBER}))?"
    r"\s*(%|°\s?c|°|[a-zà-ỹđ]+)?",
    flags=re.IGNORECASE,
)

# Câu nói về giới hạn của tài liệu ("Tài liệu không nêu...", "không có thông tin...") thì không đòi căn cứ
_LIMIT_RE = re.compile(
    r"\b(?:không|chưa)\s+(?:nêu|đề cập|ghi|cung cấp|nói|mô tả|quy định|xác định|nhắc|bao gồm|liệt kê|so sánh|"
    r"có\s+(?:thông tin|số liệu|mục|danh sách|hướng dẫn|dữ liệu|nội dung|khuyến cáo))\b"
    # "tài liệu không cho phép...", "tài liệu ghi rõ không quá 20cm" là quy định, không phải thiếu thông tin
    r"|\btài liệu\b[^.;]{0,40}\b(?:không|chưa)\b(?!\s+(?:quá|cho phép|cho|dùng|sử dụng|nên|được|tự ý|để|trồng|thu|hái|"
    r"phun|vào|bón|pha|đổ|nhét|cần|phải|khuyến cáo|khuyến khích|làm|lấy|tưới|trộn|hỗn hợp)\b)",
    re.IGNORECASE,
)
# "Tài liệu không nêu X, chỉ ghi Y": vẫn có kiến thức cho người hỏi
_NEAREST_FACT_RE = re.compile(r"\bchỉ\s+(?:ghi|nêu|nói|quy định|yêu cầu|khuyến cáo|cung cấp|có)\b|\bghi rõ\b", re.IGNORECASE)
_ABSTAIN_RE = re.compile(r"KHÔNG[_ ]CÓ[_ ]THÔNG[_ ]TIN[.!]?")
_REENTRY_RE = re.compile(r"\b48\s*(?:giờ|h|tiếng)\b", re.IGNORECASE)
_HARVEST_RE = re.compile(r"\b(?:thu\s+hái|hái|thu\s+hoạch|cách\s+ly)\b", re.IGNORECASE)
_ENTER_RE = re.compile(r"\b(?:vào|ra)\s+(?:lại\s+)?(?:vườn|nương|đồi)\b|\btiếp\s+cận\b", re.IGNORECASE)
_DISTINGUISH_RE = re.compile(r"\b(?:không\s+phải|khác|phân\s+biệt|chỉ\s+(?:là|áp\s+dụng)|không\s+nêu|theo\s+nhãn)\b", re.IGNORECASE)
_LEGAL_CLAIM_RE = re.compile(
    r"\b(?:hiện|đang|vẫn|còn)\b[^.;]{0,25}\b(?:được\s+phép|bị\s+cấm|hợp\s+pháp|lưu\s+hành)\b", re.IGNORECASE
)
_DRUG_CODE_RE = re.compile(
    r"\b([A-ZĐ][A-Za-zĐđ\-]{2,})\s+\d+(?:[.,]\d+)?\s?(?:EC|WP|SL|WG|SC|DF|EW|GR|SP)\b"
)
# Dòng bảng sau khi context_builder đổi thành câu: "- Tuổi chè: Tuổi 2; Urê: lượng phân 130kg/ha, ..."
# Ô của bảng không có dấu phẩy, nhờ đó câu văn như "Biện pháp phòng trừ: làm cỏ, xới gốc; phun: ..." không bị nhận nhầm
_TABLE_ROW_RE = re.compile(r"^- [^:;,]+: (?P<age>[^:;,]+); (?P<label>[^:;,]+): (?P<details>.+)$")
_TREATMENT_HEADING_RE = re.compile(r"^(?:- )?(?:biện pháp )?phòng trừ\b", re.IGNORECASE)
_PREAMBLE_RE = re.compile(
    r"^(?:trả lời|câu trả lời|đáp án)\s*:\s*|^(?:dựa (?:trên|vào|theo))\s+[^,:.]{0,60}[,:]\s*", re.IGNORECASE
)

# Dưới mức này coi như câu không có căn cứ. Đo trên 227 câu của phiên bản trước: câu đúng nguồn hầu hết đạt từ 0,54,
# còn 72% câu ghép với đoạn ngẫu nhiên nằm dưới 0,30.
MIN_SUPPORT = 0.30
CITE_SUPPORT = 0.5
# Năm xuất bản của sổ tay, câu trả lời được phép nhắc tới
_ALWAYS_KNOWN = {("2013", "năm")}

# Tên riêng từ ba chữ viết hoa liền nhau ("Hùng Đỉnh Bạch"): LLM đôi khi viết hỏng chữ cuối
_UPPER = "A-ZĐÀÁẢÃẠĂẰẮẲẴẶÂẦẤẨẪẬÈÉẺẼẸÊỀẾỂỄỆÌÍỈĨỊÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢÙÚỦŨỤƯỪỨỬỮỰỲÝỶỸỴ"
_LOWER = _UPPER.lower()
_PROPER_NAME_RE = re.compile(rf"\b[{_UPPER}][{_LOWER}]+(?: [{_UPPER}][{_LOWER}]*(?!\w)){{2,}}")


# Điều kiện áp dụng LLM hay tự thêm: tuổi cây tính bằng tháng, loại địa hình. Chỉ chấp nhận khi có đúng cụm trong tài liệu
_SCOPE_RE = re.compile(
    r"\b\d+\s*(?:-\s*\d+\s*)?tháng\s+tuổi\b|\b(?:cao\s+nguyên|đồng\s+bằng|trung\s+du|ven\s+biển|miền\s+núi|vùng\s+(?:cao|thấp|trũng))\b",
    re.IGNORECASE,
)


def _invented_scope(sentence: str, allowed: str) -> List[str]:
    if _LIMIT_RE.search(sentence):
        return []
    return [f"«{m}»" for m in dict.fromkeys(_SCOPE_RE.findall(sentence.lower())) if m not in allowed]


_SHARED_RE = re.compile(r"\b(?:đều|cả hai|cùng)\b", re.IGNORECASE)
_PLANT_PART_RE = re.compile(r"\b(?:cành|quả|búp|thân|rễ|hoa)\b")


@dataclass(frozen=True)
class TableRow:
    """Một dòng của bảng trong ngữ cảnh: tuổi chè, loại phân và các con số thuộc dòng đó."""

    age: str
    label: str
    label_tokens: FrozenSet[str]
    values: FrozenSet[Tuple[str, str]]


@dataclass
class GuardResult:
    """Câu trả lời sau kiểm chứng và những lỗi nghiêm trọng cần LLM viết lại."""

    text: str
    problems: List[str] = field(default_factory=list)
    repairs: List[str] = field(default_factory=list)
    abstained: bool = False

    @property
    def is_empty(self) -> bool:
        """Không còn câu nào mang nội dung: chỉ còn dòng dẫn, số trích dẫn hoặc một từ lẻ."""
        return not any(
            len(tokenize_vi(CITATION_RE.sub("", ln))) >= 2 and not _is_header(ln) for ln in self.text.splitlines()
        )


def _is_header(line: str) -> bool:
    """Dòng dẫn như "Biện pháp phòng trừ:" hoặc "**Dấu hiệu:**", không phải gạch đầu dòng."""
    return not line.startswith("- ") and line.strip().strip("*").rstrip().endswith(":")


def _append_citation(plain: str, index: int) -> str:
    """Đặt số trích dẫn trước dấu kết câu: 'Tủ dày 10 - 15cm.' -> 'Tủ dày 10 - 15cm [1].'"""
    match = re.search(r"[\s.,;:!?…]*$", plain)
    tail = match.group(0) if match else ""
    body = plain[: len(plain) - len(tail)]
    if "…" in tail or ".." in tail:
        return f"{body}… [{index}]"
    return f"{body} [{index}]{tail.strip()[:1]}"


def _norm_number(raw: str) -> str:
    value = raw.strip(".,")
    if re.fullmatch(r"\d{1,3}(?:\.\d{3})+", value):
        value = value.replace(".", "")
    value = value.replace(",", ".")
    if "." in value and value.count(".") == 1:
        value = value.rstrip("0").rstrip(".")
    return value.lstrip("0") or "0"


def quantities(text: str) -> Iterator[Tuple[str, str]]:
    """Sinh các cặp (số, đơn vị) trong văn bản. '25 - 30 tấn/ha' -> ('25','tấn'), ('30','tấn')."""
    for match in _QUANTITY_RE.finditer(CITATION_RE.sub(" ", text)):
        leading, first, second, trailing = match.groups()
        unit = (trailing or "").lower().replace(" ", "")
        unit = _UNIT_ALIASES.get(unit, unit)
        if leading and unit not in _STRICT_UNITS:
            unit = leading.lower().split()[0]
        for raw in (first, second):
            if raw:
                yield _norm_number(raw), unit


def ages_in(text: str) -> Set[str]:
    """Tuổi chè được nhắc tới: 'chè 2 tuổi', 'tuổi 2', 'chè tuổi 1 và 2'."""
    return set(re.findall(r"\btuổi\s+(?:thứ\s+)?(\d)", text.lower())) | set(re.findall(r"\b(\d)\s+tuổi\b", text.lower()))


def table_rows(blocks: Sequence[ContextBlock]) -> Tuple[List[TableRow], Set[Tuple[str, str]]]:
    """Tách các dòng bảng khỏi phần văn xuôi. Trả về (các dòng, những con số nằm ngoài bảng)."""
    lines = [line for b in blocks for line in f"{b.title}\n{b.body}".splitlines()]
    matches = [(line, _TABLE_ROW_RE.match(line)) for line in lines]
    prose = " \n ".join(line for line, match in matches if match is None)
    shared = set(tokenize_vi(prose))
    rows = [
        TableRow(
            age=next(iter(ages_in(m.group("age"))), ""),
            label=m.group("label"),
            label_tokens=frozenset(tokenize_vi(m.group("label").split("(")[0])) - shared,
            values=frozenset(quantities(m.group("details"))),
        )
        for _, m in matches
        if m is not None
    ]
    return rows, set(quantities(prose))


def _tidy(raw: str) -> str:
    """Thống nhất cách trình bày: gạch đầu dòng, trích dẫn, bỏ tiêu đề markdown và lời mở đầu."""
    text = raw.replace("\r", "").strip()
    text = _CITATION_GROUP_RE.sub(lambda m: "".join(f"[{n}]" for n in re.findall(r"\d+", m.group(1))), text)
    text = re.sub(r"\s*\[\d+\.\d+\]", "", text)  # "[7.3]" là số mục trong tài liệu, không phải số nguồn
    text = re.sub(r"\][ \t]*,?[ \t]*\[(?=\d{1,2}\])", "][", text)
    text = re.sub(r"\bnear[- ](?=\w)", "gần ", text)  # LLM đôi khi viết "near-tròn"
    text = re.sub(r"(?<=[^\s\]])\[(?=\d{1,2}\])", " [", text)
    # "Có [1]. Sâu chùm sống quần tụ [1].": số nguồn sau chữ "Có" là thừa
    text = re.sub(r"^((?:- )?(?:Có|Không|Được))\s*\[\d+\](?=[.,]\s+\S)", r"\1", text)
    text = re.sub(r"^(Có|Không|Được)\.\s*\n(?=[^\-\n])", r"\1. ", text)
    text = re.sub(r"(\[\d+\]),(?=\s*(?:\.|$))", r"\1", text, flags=re.MULTILINE)
    lines = []
    for line in table_to_sentences(text.splitlines()):
        line = re.sub(r"^\s*#{1,6}\s*", "", line)
        line = re.sub(r"^\s*(?:[*•–]|\d{1,2}[.)])\s+", "- ", line)
        lines.append(line.rstrip())
    text = "\n".join(lines).strip()
    stripped = _PREAMBLE_RE.sub("", text)
    if stripped and stripped != text:
        text = stripped[0].upper() + stripped[1:]
    text = re.sub(r"\bngữ cảnh(?: tài liệu)?\b", "tài liệu", text, flags=re.IGNORECASE)
    return re.sub(r"\n{3,}", "\n\n", text)


def _shared_plant_part(sentence: str, plan: QueryPlan, blocks: Sequence[ContextBlock]) -> str:
    """Câu so sánh nói "cả hai đều hại cành" trong khi chỉ một mục nhắc tới bộ phận đó."""
    if plan.style != "compare" or not _SHARED_RE.search(sentence):
        return ""
    bodies = {b.chunk_id: b.body.lower() for b in blocks}
    subjects = [s for s in plan.subjects if s.chunk_id in bodies]
    for part in dict.fromkeys(_PLANT_PART_RE.findall(sentence.lower())):
        lacking = [s.name for s in subjects if not re.search(rf"\b{part}\b", bodies[s.chunk_id])]
        if lacking and len(lacking) < len(subjects):
            return f"Mục {', '.join(lacking)} không nhắc tới {part}. Viết riêng từng loại theo đúng mục của nó."
    return ""


@dataclass(frozen=True)
class _Facts:
    """Những gì câu trả lời được phép dùng: nội dung tài liệu và điều người hỏi đã nói."""

    plan: QueryPlan
    blocks: Sequence[ContextBlock]
    context: str
    given: str
    quantities: Set[Tuple[str, str]]
    rows: List[TableRow]
    outside_table: Set[Tuple[str, str]]

    @classmethod
    def gather(cls, plan: QueryPlan, blocks: Sequence[ContextBlock]) -> "_Facts":
        context = "\n".join(f"{b.title}\n{b.body}" for b in blocks)
        given = normalize_vi("\n".join([plan.question, plan.text, *plan.term_meanings]))
        known = set(quantities(context)) | set(quantities(given)) | _ALWAYS_KNOWN
        if "½" in context:
            known.add(("50", "%"))
        rows, outside_table = table_rows(blocks)
        return cls(plan, blocks, context, given, known, rows, outside_table)


class AnswerGuard:
    """Đối chiếu từng câu của câu trả lời với các khối ngữ cảnh."""

    def __init__(self, scorer: EvidenceScorer, lexicon: DomainLexicon) -> None:
        self.scorer = scorer
        self._lexicon = lexicon

    def check(
        self,
        raw_answer: str,
        plan: QueryPlan,
        blocks: Sequence[ContextBlock],
        truncated: bool = False,
    ) -> GuardResult:
        """Trả về câu trả lời đã sửa và danh sách lỗi số liệu, tên thuốc, tên bệnh cần viết lại."""
        result = GuardResult(text="")
        text = _tidy(raw_answer)
        if _ABSTAIN_RE.search(text):
            text = _ABSTAIN_RE.sub("", text).strip()
            if len(text) < 40:
                result.abstained = True
                return result
        if _FOREIGN_SCRIPT_RE.search(text):
            result.problems.append("Câu trả lời lẫn chữ nước ngoài, phải viết hoàn toàn bằng tiếng Việt.")
            text = _FOREIGN_SCRIPT_RE.sub("", text)

        facts = _Facts.gather(plan, blocks)
        out_lines: List[str] = []
        seen: Set[str] = set()
        reentry_fixed = False
        all_lines = text.splitlines()
        for number, line in enumerate(all_lines):
            bullet = "- " if line.lstrip().startswith("- ") else ""
            kept: List[str] = []
            sentences = split_sentences(line.strip()[len(bullet):] if bullet else line.strip())
            for position, sentence in enumerate(sentences):
                if not CITATION_RE.sub("", sentence).strip():
                    continue  # dòng chỉ có số trích dẫn
                is_last = number == len(all_lines) - 1 and position == len(sentences) - 1
                if truncated and is_last and not re.search(r"[.!?…:](?:\s*\[\d+\])*$", sentence):
                    result.repairs.append("bỏ câu cuối bị cắt giữa chừng")
                    continue
                key = re.sub(r"\W+", " ", CITATION_RE.sub("", sentence)).strip().lower()
                if len(key) > 20 and key in seen:
                    result.repairs.append("bỏ câu lặp")
                    continue
                seen.add(key)

                if self._confuses_reentry(sentence):
                    result.repairs.append("sửa câu nhầm 48 giờ vào vườn với thời gian chờ thu hái")
                    if not reentry_fixed:
                        kept.append(self._reentry_sentence(blocks))
                        reentry_fixed = True
                    continue
                if _LEGAL_CLAIM_RE.search(sentence) and self._lexicon.find_drugs(sentence):
                    result.repairs.append("bỏ câu khẳng định tình trạng pháp lý hiện nay của thuốc")
                    continue
                problem = self._problem_in(sentence, facts)
                if problem:
                    result.problems.append(problem)
                    continue
                states_verdict = plan.style == "yesno" and not kept and _VERDICT_RE.match(sentence)
                if not states_verdict and self._is_unsupported(sentence, blocks):
                    result.repairs.append(f"bỏ câu không có căn cứ: {sentence[:80]}")
                    continue
                kept.append(self._fix_citations(sentence, blocks, result))
            if kept:
                out_lines.append(bullet + " ".join(kept))
            elif not line.strip():
                out_lines.append("")
        result.text = self._drop_orphan_headers(out_lines)
        # Bỏ dấu phẩy thừa còn lại sau khi gỡ số nguồn: "tuổi 4 trở đi,, [1]"
        result.text = re.sub(r"(?<!\])[ ,]*,\s*(?=\[\d+\]\s*(?:\.|$))", " ", result.text, flags=re.MULTILINE)
        if result.is_empty and not result.problems and not result.repairs:
            result.problems.append("Câu trả lời quá ngắn. Phải nêu quy định hoặc dữ kiện trong TÀI LIỆU làm căn cứ.")
        return result

    # ---------------------------------------------------------------- từng phép kiểm
    def _problem_in(self, sentence: str, facts: _Facts) -> str:
        """Lỗi đầu tiên của câu so với tài liệu, viết thành lời nhắc để LLM sửa. Câu đúng trả về ""."""
        plan, blocks = facts.plan, facts.blocks
        foreign = self._foreign_drugs(sentence, facts.context.lower())
        if not _LIMIT_RE.search(sentence):
            foreign += self._foreign_subjects(sentence, plan, blocks, facts.context.lower())
        if foreign:
            return f"Không được nhắc tới {', '.join(foreign)} vì không có trong TÀI LIỆU."
        invented = _invented_scope(sentence, f"{facts.context} {facts.given}".lower())
        if invented:
            return f"TÀI LIỆU không ghi {', '.join(invented)}, bỏ điều kiện tự thêm này."
        wrong = self._foreign_numbers(sentence, facts.quantities, {value for value, _ in facts.quantities})
        if wrong:
            return f"Số liệu {', '.join(wrong)} không có trong TÀI LIỆU, chép lại đúng nguyên văn."
        misplaced = self._misplaced_numbers(sentence, plan.question, facts.rows, facts.outside_table)
        if misplaced:
            return misplaced
        borrowed = self._borrowed_numbers(sentence, blocks) if plan.style == "list" else ""
        borrowed = borrowed or self._shared_threshold(sentence, blocks) or _shared_plant_part(sentence, plan, blocks)
        if borrowed:
            return borrowed
        garbled = self._garbled_names(sentence, facts.context)
        if garbled:
            return f"Tên riêng {', '.join(garbled)} viết sai, chép lại đúng như TÀI LIỆU."
        return self._swapped_nutrient(sentence, facts.context)

    def _borrowed_numbers(self, sentence: str, blocks: Sequence[ContextBlock]) -> str:
        """Dòng nói về một loại sâu bệnh nhưng dùng số liệu chỉ có ở mục của loại khác."""
        subjects = self._lexicon.find_subjects(sentence)
        if len(subjects) != 1:
            return ""
        own = [b for b in blocks if b.chunk_id == subjects[0].chunk_id]
        if not own:
            return ""
        text = f"{own[0].title}\n{own[0].body}"
        wrong = self._foreign_numbers(sentence, set(quantities(text)) | _ALWAYS_KNOWN, {v for v, _ in quantities(text)})
        if not wrong:
            return ""
        return f"Số liệu {', '.join(wrong)} không thuộc mục {subjects[0].name}, chỉ dùng số liệu của chính mục đó."

    def _shared_threshold(self, sentence: str, blocks: Sequence[ContextBlock]) -> str:
        """Câu gộp nhiều loại sâu bệnh vào chung một ngưỡng phần trăm, trong khi có loại không được nêu ngưỡng đó."""
        bodies = {b.chunk_id: b.body for b in blocks}
        for clause in sentence.split(";"):
            levels = set(_PERCENT_RE.findall(clause))
            subjects = [s for s in self._lexicon.find_subjects(clause) if s.chunk_id in bodies]
            if len(levels) != 1 or len(subjects) < 2 or "mật độ" in clause.lower():
                continue
            level = levels.pop()
            lacking = [s.name for s in subjects if level not in _PERCENT_RE.findall(bodies[s.chunk_id])]
            if lacking and len(lacking) < len(subjects):
                return f"Mục {', '.join(lacking)} không nêu ngưỡng {level}%. Viết riêng từng loại theo đúng mục của nó."
        return ""

    @staticmethod
    def _confuses_reentry(sentence: str) -> bool:
        """
        Câu gắn 48 giờ với việc thu hái, hoặc gọi 48 giờ là 'thời gian cách ly'. Câu gộp cả hai khái niệm chỉ bằng
        dấu phẩy ("từ lần phun cuối đến khi thu hái, không vào vườn trong 48 giờ") cũng gây hiểu nhầm.
        """
        if not _REENTRY_RE.search(sentence) or not _HARVEST_RE.search(sentence):
            return False
        if _DISTINGUISH_RE.search(sentence):
            return False
        for clause in re.split(r"[;,.]|\bvà\b", sentence):
            if _REENTRY_RE.search(clause) and _HARVEST_RE.search(clause) and not _ENTER_RE.search(clause):
                return True
        return any(_REENTRY_RE.search(part) and _HARVEST_RE.search(part) for part in sentence.split(";"))

    @staticmethod
    def _reentry_sentence(blocks: Sequence[ContextBlock]) -> str:
        cite = next((f" [{b.index}]" for b in blocks if b.chunk_id == SAFETY_CHUNK_ID), "")
        return (
            f"Không vào vườn trong 48 giờ sau khi phun{cite}. Thời gian cách ly là khoảng khác, tính từ lần phun cuối "
            f"đến khi thu hái: phải theo nhãn thuốc, tài liệu không nêu số ngày{cite}."
        )

    def _foreign_drugs(self, sentence: str, context_lower: str) -> List[str]:
        names = self._lexicon.find_drugs(sentence)
        names += [m.group(1) for m in _DRUG_CODE_RE.finditer(sentence)]
        return [n for n in dict.fromkeys(names) if n.lower() not in context_lower]

    def _foreign_subjects(
        self, sentence: str, plan: QueryPlan, blocks: Sequence[ContextBlock], context_lower: str
    ) -> List[str]:
        """Sâu bệnh khác bị kéo vào câu trả lời dù không nằm trong các đoạn được đưa cho LLM."""
        allowed = {b.chunk_id for b in blocks} | {s.chunk_id for s in plan.subjects}
        return [
            s.name
            for s in self._lexicon.find_subjects(sentence)
            if s.chunk_id not in allowed and s.name.lower() not in context_lower
        ]

    @staticmethod
    def _foreign_numbers(sentence: str, known: Set[Tuple[str, str]], known_values: Set[str]) -> List[str]:
        wrong: List[str] = []
        for value, unit in quantities(normalize_vi(sentence)):
            if unit in _STRICT_UNITS:
                units_seen = {u for v, u in known if v == value}
                if (value, unit) in known or "" in units_seen:
                    continue
                # Cùng con số nhưng đơn vị trong tài liệu không thuộc nhóm đo lường thì chưa đủ để coi là sai
                if units_seen - _DRUG_UNITS and not units_seen & _STRICT_UNITS:
                    continue
                wrong.append(f"«{value} {unit}»")
            elif value not in known_values and value.replace(".", "").isdigit() and float(value) > 12:
                wrong.append(f"«{value}»")
        return wrong

    @staticmethod
    def _swapped_nutrient(sentence: str, context: str) -> str:
        """'bón 30kg urê' trong khi tài liệu ghi 30kg đạm nguyên chất (65kg urê)."""
        lowered = sentence.lower()
        for pure, nutrient, amount, product in pure_nutrients(context):
            if re.search(rf"\b{pure}\s?kg\s+(?:phân\s+)?{re.escape(product)}\b", lowered):
                return f"{pure}kg là lượng {nutrient} nguyên chất; nếu tính theo {product} thì là {amount}kg."
        return ""

    @staticmethod
    def _garbled_names(sentence: str, context: str) -> List[str]:
        """Tên không có trong tài liệu, kể cả khi bỏ chữ đầu (chữ đầu câu cũng viết hoa: "Giống Phúc Vân Tiên")."""

        def is_written(name: str) -> bool:
            return bool(re.search(rf"\b{re.escape(name)}(?!\w)", context))

        names = _PROPER_NAME_RE.findall(sentence)
        return [n for n in names if not is_written(n) and not is_written(n.split(" ", 1)[1])]

    @staticmethod
    def _misplaced_numbers(
        sentence: str, question: str, rows: Sequence[TableRow], outside_table: Set[Tuple[str, str]]
    ) -> str:
        """Con số có trong bảng nhưng thuộc dòng khác với loại phân, tuổi chè mà câu đang nói tới."""
        tokens = set(tokenize_vi(sentence))
        labels = {r.label for r in rows if r.label_tokens & tokens}
        if not labels:
            labels = {r.label for r in rows if r.label_tokens & set(tokenize_vi(question))}
        ages = ages_in(sentence) or ages_in(question)
        if not labels and not ages:
            return ""
        matching = [r for r in rows if (not labels or r.label in labels) and (not ages or r.age in ages)]
        allowed = {value for row in matching for value in row.values} | outside_table | set(quantities(question))
        in_table = {value for row in rows for value in row.values}
        wrong = [f"«{v} {u}»" for v, u in quantities(normalize_vi(sentence)) if (v, u) in in_table - allowed]
        if not matching or not wrong:
            return ""
        where = ", ".join(sorted(labels)) + (f" tuổi {', '.join(sorted(ages))}" if ages else "")
        return f"Số liệu {', '.join(wrong)} thuộc dòng khác trong bảng, không phải của {where.strip()}."

    def _support(self, sentence: str, block: ContextBlock) -> float:
        lexical = self.scorer.coverage(sentence, block.chunk_id).unigram
        numbers = {v for v, _ in quantities(sentence)}
        if not numbers:
            return lexical
        available = {v for v, _ in quantities(block.body)}
        return 0.6 * lexical + 0.4 * len(numbers & available) / len(numbers)

    def _is_unsupported(self, sentence: str, blocks: Sequence[ContextBlock]) -> bool:
        plain = CITATION_RE.sub("", sentence).strip()
        if _is_header(plain) or plain.endswith("?") or _LIMIT_RE.search(plain) or len(content_tokens(plain)) < 4:
            return False
        return max((self._support(plain, b) for b in blocks), default=0.0) < MIN_SUPPORT

    def _fix_citations(self, sentence: str, blocks: Sequence[ContextBlock], result: GuardResult) -> str:
        """Bỏ số nguồn không tồn tại hoặc trỏ sai đoạn, thêm số nguồn khi câu có căn cứ rõ mà thiếu."""
        cited = list(dict.fromkeys(int(n) for n in CITATION_RE.findall(sentence)))
        plain = re.sub(r"\s+([.,;:!?])", r"\1", re.sub(r"\s*\[\d{1,2}\]", "", sentence)).strip()
        if not cited and (_is_header(plain) or _LIMIT_RE.search(plain)):
            return sentence
        support = {b.index: self._support(plain, b) for b in blocks}
        best = max(support, key=lambda i: support[i], default=0)
        good = [i for i in cited if i in support and support[i] >= 0.6 * support[best]]
        if cited and good == cited:
            return sentence
        if cited:
            result.repairs.append("sửa số trích dẫn trỏ sai đoạn")
        if good:
            return re.sub(
                r"\s*\[(\d{1,2})\]", lambda m: m.group(0) if int(m.group(1)) in good else "", sentence
            )
        if best and (cited or support[best] >= CITE_SUPPORT):
            return _append_citation(plain, best)
        return plain

    @staticmethod
    def _drop_orphan_headers(lines: Sequence[str]) -> str:
        """Bỏ dòng dẫn kết thúc bằng ':' khi các ý bên dưới đã bị loại hết."""
        kept: List[str] = []
        for idx, line in enumerate(lines):
            following = next((ln for ln in lines[idx + 1 :] if ln.strip()), "")
            if _is_header(line) and (not following or _is_header(following)):
                continue
            kept.append(line)
        return re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip()


def states_only_limits(text: str) -> bool:
    """Cả câu trả lời chỉ nói tài liệu không có thông tin, không kèm kiến thức nào."""
    sentences = [s for line in text.splitlines() for s in split_sentences(line.strip())]
    return bool(sentences) and all(_LIMIT_RE.search(s) and not _NEAREST_FACT_RE.search(s) for s in sentences)


def renumber_citations(text: str, blocks: Sequence[ContextBlock]) -> Tuple[str, List[ContextBlock]]:
    """Chỉ giữ những nguồn thật sự được trích và đánh số lại 1, 2, 3... theo thứ tự xuất hiện."""
    by_index = {b.index: b for b in blocks}
    order = [i for i in dict.fromkeys(int(n) for n in CITATION_RE.findall(text)) if i in by_index]
    mapping = {old: new for new, old in enumerate(order, start=1)}
    renumbered = CITATION_RE.sub(lambda m: f"[{mapping[int(m.group(1))]}]" if int(m.group(1)) in mapping else "", text)
    return re.sub(r"(\[\d+\])(?:\s*\1)+", r"\1", renumbered), [by_index[i] for i in order]


def _extract_score(unit: str, plan: QueryPlan, question: Set[str], scorer: EvidenceScorer) -> float:
    """Mức sát câu hỏi của một câu trong tài liệu. Dòng bảng được ưu tiên theo loại phân, khác tuổi chè thì loại."""
    tokens = set(content_tokens(unit))
    if len(tokens) < 3:
        return 0.0
    row = _TABLE_ROW_RE.match(unit)
    if row:
        asked = ages_in(plan.question)
        if asked and not asked & ages_in(row.group("age")):
            return 0.0
        return 4.0 + 3.0 * sum(scorer.idf(t) for t in question & set(tokenize_vi(row.group("label"))))
    return sum(scorer.idf(t) for t in question & tokens)


def extract_answer(
    plan: QueryPlan, blocks: Sequence[ContextBlock], scorer: EvidenceScorer, max_units: int = 5
) -> str:
    """Trích những ý sát câu hỏi nhất, dùng khi LLM không trả lời được hoặc trả lời sai số liệu."""
    # Các đoạn đã đúng sâu bệnh được hỏi, nên chỉ so phần còn lại của câu hỏi
    names = {t for s in plan.subjects for t in content_tokens(s.name)}
    question = set(content_tokens(plan.search_text)) - names
    scored: List[Tuple[float, int, int, str]] = []
    for block in blocks[:4]:
        in_treatment = False
        for order, unit in enumerate(split_units(block.body)):
            in_treatment = in_treatment or bool(_TREATMENT_HEADING_RE.match(unit))
            score = _extract_score(unit, plan, question, scorer)
            if plan.asks_treatment and in_treatment and len(content_tokens(unit)) >= 3:
                score += 6.0
            if score > 0:
                scored.append((score, block.index, order, unit))
    best = max((score for score, *_ in scored), default=0.0)
    chosen = sorted((s for s in scored if s[0] >= 0.5 * best), key=lambda s: (-s[0], s[1], s[2]))[:max_units]
    picked = [(index, unit) for _, index, _, unit in sorted(chosen, key=lambda s: s[1:3])]
    if not picked and blocks:
        picked = [(blocks[0].index, unit) for unit in split_units(blocks[0].body)[:max_units]]
    # Câu hỏi không nêu tên sâu bệnh thì mỗi dòng phải cho biết đang trích mục nào
    titles = {b.index: b.title for b in blocks if not plan.subjects and b.chunk_id.startswith(("p3_", "supp_"))}

    def line(index: int, unit: str) -> str:
        name = f"**{titles[index]}:** " if index in titles else ""
        return f"- {name}{_append_citation(unit.lstrip('-+*• '), index)}"

    return "\n".join(line(index, unit) for index, unit in picked)
