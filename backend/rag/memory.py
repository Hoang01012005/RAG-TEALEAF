"""
Trí nhớ của một cuộc trò chuyện: đọc lại toàn bộ hội thoại thay vì chỉ vài tin gần nhất.

- Sổ vườn (GardenNotes): diện tích, tuổi chè, giống, nơi trồng, sâu bệnh, lần phun thuốc mà người dùng đã kể.
- recall: trả lời câu hỏi về chính cuộc trò chuyện ("nhà tôi mấy sào", "nãy giờ tôi hỏi gì").
- find_replay: "nói ngắn lại", "giải thích ý thứ hai" là làm lại câu hỏi trước theo cách khác.

Mọi thứ đều do mã đọc ra từ lời người dùng, không để LLM tự nhớ hay tự đoán.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field, replace
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from rag.farm_math import all_areas_in
from rag.places import places_in

Turn = Dict[str, str]

ME = r"(?:tôi|tui|tớ|mình|em|anh|chị|bác|cháu|chú|cô|chúng tôi|chúng em)"
_PLOT = r"(?:vườn|nương|đồi|chè|cây|ruộng)"
# "chè nhà tôi", "vườn của em", "nhà tôi có", "em đang trồng"
_OWN_RE = re.compile(
    rf"\b(?:nhà|gia đình|quê|{_PLOT})\s+(?:của\s+)?(?:nhà\s+)?{ME}\b"
    rf"|(?:^|[,.;]\s*|\b(?:nay|thì|là)\s+){ME}\s+(?:(?:hiện|đang|mới|vừa|nay|chỉ|đã|có)\s+)*(?:trồng|làm|có|ở|sống|phun|bị)\b"
    rf"|(?:^|[,.;]\s*)(?:nhà|vườn)\s+(?:(?:hiện|đang|mới)\s+)*(?:trồng|có)\b"
)
_SICK_TEA_RE = re.compile(r"^(?:cây\s+|vườn\s+|nương\s+|lá\s+)?chè\s+(?:(?:đang|lại|vừa|mới)\s+)*bị\b")
_NOT_MINE_RE = re.compile(rf"\b(?:nếu|giả sử|ví dụ|hàng xóm|người ta|bạn\s+(?:của\s+)?{ME})\b")
_CORRECTION_RE = re.compile(r"\bnhầm\b|\bnói lại là\b|\bkhông phải\b.*\bmà\b|\bchứ không phải\b")
_ASKING_RE = re.compile(
    r"\?|\b(?:gì|nào|sao|mấy|bao nhiêu|bao lâu|bao giờ|đâu|thế nào|có phải|phải không|đúng không|được không|không\W*$|chưa\W*$)\b|không\W*$"
)
_AGE_RE = re.compile(r"\btuổi\s+(\d{1,2})\b|\b(\d{1,2})\s+(?:năm\s+)?tuổi\b")
_YEARS_PLANTED_RE = re.compile(r"\b(?:được|trồng)\s+([1-9])\s+năm\b(?!\s+kinh nghiệm)")
_PERSON_AGE_RE = re.compile(rf"(?<!nhà )(?<!vườn )(?<!của )(?<!chè )(?<!cây )\b{ME}\s+(?:(?:năm nay|nay|đã|được|mới)\s+)*\d{{1,2}}\s+tuổi\b")
_VARIETY_RE = re.compile(
    r"\b(kim tuyên|phúc vân tiên|hùng đỉnh bạch|shan chất tiền|ph\s?\d{1,2}|ldp\s?\d|tb\s?\d{2}|bát tiên|keo am tích|trung du|shan(?: tuyết)?)\b"
)
_NOT_SICK_RE = re.compile(r"\b(?:không|chưa|hết|khỏi)\s+(?:bị\s+|mắc\s+|còn\s+)?")
_SICK_RE = re.compile(r"\b(?:bị|mắc|nhiễm|dính|có)\b")
_SPRAYED_RE = re.compile(
    r"\bphun\b.*\b(?:rồi|hôm qua|hôm kia|hôm nay|sáng nay|chiều qua|tuần trước|tháng trước|ngày trước|xong)\b|\b(?:đã|vừa|mới|hôm qua|sáng nay)\b.*\bphun\b"
)
_WHEN_RE = re.compile(
    r"\b(?:hôm qua|hôm kia|hôm nay|sáng nay|chiều qua|tuần trước|tháng trước|\d+\s+(?:ngày|tuần|tháng)\s+trước|cách đây\s+\d+\s+(?:ngày|tuần))\b"
)


def user_turns(history: Sequence[Turn]) -> List[Tuple[int, str]]:
    """Vị trí và nội dung các câu của người dùng."""
    return [(n, str(t.get("content") or "").strip()) for n, t in enumerate(history) if t.get("role") == "user" and t.get("content")]


def _proper(name: str) -> str:
    """"ph8" -> "PH8", "kim tuyên" -> "Kim Tuyên"."""
    return name.replace(" ", "").upper() if re.search(r"\d", name) else name.title()


@dataclass(frozen=True)
class GardenNotes:
    """Những điều người dùng đã kể về vườn của mình. Câu nói sau thay câu nói trước."""

    areas: Tuple[str, ...] = ()
    ages: Tuple[str, ...] = ()
    varieties: Tuple[str, ...] = ()
    places: Tuple[str, ...] = ()
    pests: Tuple[str, ...] = ()  # tên sâu bệnh, theo thứ tự đã kể
    sprayed: str = ""  # "phun Actara hôm qua"

    @property
    def describes_garden(self) -> bool:
        return bool(self.areas or self.ages or self.varieties)

    def summary(self) -> str:
        """Một dòng: "3 sào, chè tuổi 5, giống PH8, ở Phú Thọ"."""
        parts = [
            " và ".join(self.areas),
            f"chè tuổi {' và '.join(self.ages)}" if self.ages else "",
            f"giống {' và '.join(self.varieties)}" if self.varieties else "",
            f"ở {', '.join(self.places)}" if self.places else "",
            f"từng bị {', '.join(self.pests)}" if self.pests else "",
            f"đã {self.sprayed}" if self.sprayed else "",
        ]
        return ", ".join(p for p in parts if p)


def note_down(
    notes: GardenNotes, said: str, text: str, pests_in: Callable[[str], List[str]], drugs_in: Callable[[str], List[str]]
) -> GardenNotes:
    """Ghi thêm vào sổ những điều có trong một câu của người dùng. `said` là câu gốc, `text` là bản có dấu, chữ thường."""
    correcting = bool(_CORRECTION_RE.search(text))
    if _NOT_MINE_RE.search(text) or not (_OWN_RE.search(text) or _SICK_TEA_RE.search(text) or correcting):
        return notes
    ages = [a or b for a, b in _AGE_RE.findall(_PERSON_AGE_RE.sub(" ", text))]
    if not ages and re.search(r"\btrồng\b|\bchè\b", text):
        ages = _YEARS_PLANTED_RE.findall(text)
    found = {
        "areas": all_areas_in(text),
        "ages": ages,
        "varieties": [_proper(v) for v in _VARIETY_RE.findall(text)],
        "places": places_in(said if said.isascii() else text),
    }
    # "không phải 2 tuổi mà 3 tuổi": chỉ giữ giá trị nói sau; "3 tuổi chứ không phải 2 tuổi": giữ giá trị nói trước
    if correcting:
        found = {k: v[:1] if "chứ không phải" in text else v[-1:] for k, v in found.items()}
    update = {k: tuple(dict.fromkeys(v)) for k, v in found.items() if v}
    asking = bool(_ASKING_RE.search(text))
    if _SICK_RE.search(text) and not re.search(r"\bcó phải\b|\bphải không\b", text):
        pests = [p for p in pests_in(_healthy_parts_removed(text)) if p not in notes.pests]
        update["pests"] = (*notes.pests, *pests)
    if _SPRAYED_RE.search(text) and not asking:
        when = _WHEN_RE.search(text)
        update["sprayed"] = " ".join(["phun", " và ".join(drugs_in(text)) or "thuốc", when.group(0) if when else ""]).strip()
    return replace(notes, **update)


def _healthy_parts_removed(text: str) -> str:
    """Bỏ vế nói là không bị: "không bị phồng lá, chỉ bị rầy xanh" chỉ còn vế rầy xanh."""
    return " , ".join(part for part in re.split(r"[,.;]|\bmà\b|\bnhưng\b", text) if not _NOT_SICK_RE.search(part))


_STILL_SICK_RE = re.compile(r"\b(?:mà|nhưng|vẫn|không khỏi|không hết|chưa khỏi|chưa hết|không đỡ)\b")


def is_spraying_report(text: str) -> bool:
    """"tôi phun thuốc hôm qua rồi": kể lại việc đã làm, không hỏi gì."""
    return bool(_SPRAYED_RE.search(text)) and not (_ASKING_RE.search(text) or _STILL_SICK_RE.search(text)) and len(text.split()) <= 14


# --------------------------------------------------------------------------------------
# Câu hỏi về chính cuộc trò chuyện
# --------------------------------------------------------------------------------------
_LEAD = r"(?:(?:vậy|thế|à|ơ|này)\s+)?(?:(?:bạn|em|bot)\s+)?(?:(?:có|còn)\s+)*(?:(?:nhớ|biết)\s+)?(?:là\s+)?"
_TAIL = r"(?:\s+(?:nhỉ|vậy|thế|ạ|à|ấy|không|rồi|đấy|đó|hả|bạn|cơ|nhở|ta|nhé))*[\s?.!]*"
_MINE = rf"(?:(?:{_PLOT})\s+)?(?:của\s+)?(?:(?:nhà|gia đình|vườn)\s+)*{ME}"
_NOW = r"(?:(?:đang|hiện|có|được|nay|đã|vừa|mới)\s+)*"


def _without_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text.replace("đ", "d"))
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


class _Phrase:
    """Mẫu phải khớp trọn câu. Câu gõ thiếu dấu được so với bản không dấu của mẫu."""

    def __init__(self, pattern: str) -> None:
        self._accented = re.compile(pattern)
        self._plain = re.compile(_without_accents(pattern))

    def fullmatch(self, text: str) -> Optional[re.Match]:
        return self._accented.fullmatch(text) or self._plain.fullmatch(_without_accents(text))


def _whole(pattern: str) -> _Phrase:
    return _Phrase(_LEAD + pattern + _TAIL)


def _as_said(text: str, prepare: Callable[[str], str]) -> str:
    """Câu để so với các mẫu: gõ không dấu thì giữ nguyên (bộ thêm dấu chỉ biết từ trong tài liệu), còn lại thì chuẩn hóa."""
    return " ".join((text if text.isascii() else prepare(text)).lower().split())


_ASK_AREA_RE = _whole(
    rf"(?:{_MINE}\s+{_NOW}(?:trồng\s+|làm\s+|rộng\s+)?(?:được\s+)?(?:mấy|bao nhiêu)\s+(?:sào|sao|ha|héc ta|hecta|công|diện tích)(?:\s+(?:chè|đất))?"
    rf"|diện tích\s+{_MINE}\s+(?:là\s+)?bao nhiêu)"
)
_ASK_AGE_RE = _whole(rf"{_MINE}\s+{_NOW}(?:trồng\s+(?:được\s+)?(?:mấy|bao nhiêu)\s+năm|(?:mấy|bao nhiêu)\s+(?:năm\s+)?tuổi)")
_ASK_VARIETY_RE = _whole(rf"{_MINE}\s+{_NOW}(?:trồng|là)\s+(?:chè\s+)?(?:giống|loại)(?:\s+chè)?\s+(?:gì|nào)")
_ASK_PLACE_RE = _whole(rf"{_MINE}\s+{_NOW}(?:sống\s+|trồng\s+chè\s+|quê\s+)?ở\s+(?:đâu|tỉnh nào|chỗ nào|vùng nào)")
_ASK_PEST_RE = _whole(rf"{_MINE}\s+{_NOW}(?:bị|mắc)\s+(?:bệnh\s+|con\s+|sâu\s+)*(?:gì|nào)")
_ASK_SPRAY_RE = _whole(
    rf"(?:(?:hôm\s+\w+|lần trước|vừa rồi)\s+{_MINE}\s+{_NOW}phun\s+(?:thuốc\s+)?(?:gì|nào)"
    rf"|{_MINE}\s+(?:đã|vừa|mới)\s+phun\s+(?:thuốc\s+)?(?:gì|nào)|{_MINE}\s+{_NOW}phun\s+(?:thuốc\s+)?(?:hôm nào|khi nào|bao giờ|lúc nào))"
)
_ASK_ALL_RE = _whole(rf"(?:nhớ|biết)?\s*(?:những\s+)?(?:gì|thông tin gì)?\s*về\s+{_MINE}(?:\s+(?:gồm|có)?\s*(?:những\s+)?gì)?")
_ASK_FIRST_RE = _whole(rf"câu\s+(?:hỏi\s+)?(?:đầu tiên|đầu|thứ nhất)\s*(?:của\s+)?(?:(?:{ME}\s+)?(?:hỏi\s+)?|{ME}\s+)(?:là\s+)?(?:gì|câu gì|câu nào)")
_ASK_LAST_RE = _whole(
    rf"(?:câu\s+(?:hỏi\s+)?(?:trước|vừa rồi|vừa nãy|lúc nãy)\s*(?:của\s+)?(?:{ME}\s+)?(?:hỏi\s+)?(?:là\s+)?(?:gì|câu gì|câu nào)|{ME}\s+(?:vừa|mới)\s+hỏi\s+(?:câu\s+)?gì)"
)
_SO_FAR = r"(?:(?:từ\s+)?(?:nãy|lúc nãy|đầu)\s*(?:đến\s+|tới\s+)?(?:giờ|bây giờ)|hôm nay)"
_ASK_LIST_RE = _whole(
    rf"(?:{_SO_FAR}\s+(?:{ME}|chúng ta|mình)\s+(?:đã\s+)?(?:hỏi|nói)\s+(?:về\s+)?(?:được\s+)?(?:những\s+)?(?:câu\s+)?gì"
    rf"|{ME}\s+(?:đã\s+)?hỏi\s+(?:được\s+)?(?:những\s+(?:câu\s+)?gì|những câu nào|gì\s+{_SO_FAR})"
    r"|(?:tóm tắt|tổng kết|liệt kê)\s+(?:lại\s+)?(?:giúp\s+\w+\s+)?(?:cuộc trò chuyện|đoạn chat|(?:cuộc |đoạn )?hội thoại|(?:những|các)\s+(?:câu|điều)\s+(?:tôi|mình|em)\s+(?:đã\s+)?hỏi)(?:\s+(?:này|trên))?)"
)
_MAX_LISTED = 12
_COURTESY_RE = _Phrase(r"(?:(?:xin\s+)?(?:chào|hello|hi|alo)|(?:xin\s+|dạ\s+)?(?:cảm ơn|cám ơn|thanks?)|ok|oke|vâng|dạ|tạm biệt|bye)(?:\s+\w+){0,3}[\s.!]*")


def _asks_about_chat(text: str) -> bool:
    return any(p.fullmatch(text) for p in (_ASK_FIRST_RE, _ASK_LAST_RE, _ASK_LIST_RE))


def _quote(text: str) -> str:
    line = " ".join(text.split())
    return f"«{line[:140]}{'…' if len(line) > 140 else ''}»"


def recall(question: str, history: Sequence[Turn], notes: GardenNotes, prepare: Callable[[str], str]) -> Optional[str]:
    """Trả lời câu hỏi về điều đã nói trong cuộc trò chuyện. None nếu câu cần tra tài liệu."""
    text = _as_said(question, prepare)
    points = items_of(last_answer(history))
    nth = nth_asked(text)
    if nth and points and not is_pest_noun(nth[0]) and _ONLY_EXPLAIN_RE.fullmatch(nth[2]) and pick(points, nth[1]) is None:
        return f"Câu trả lời trước chỉ có {len(points)} ý. Bạn muốn hỏi ý nào?"
    if _asks_about_chat(text):
        asked = []
        for _, said in user_turns(history):
            line = _as_said(said, prepare)
            if not (_asks_about_chat(line) or _COURTESY_RE.fullmatch(line)):
                asked.append(said)
        if not asked:
            return "Bạn chưa hỏi câu nào trong cuộc trò chuyện này."
        if _ASK_FIRST_RE.fullmatch(text):
            return f"Câu đầu tiên của bạn là: {_quote(asked[0])}."
        if _ASK_LAST_RE.fullmatch(text):
            return f"Câu ngay trước của bạn là: {_quote(asked[-1])}."
        shown = asked[-_MAX_LISTED:]
        lead = "Trong cuộc trò chuyện này bạn đã nhắn" + (f" {len(asked)} câu, gần đây nhất là:" if len(asked) > len(shown) else ":")
        return "\n".join([lead, *(f"- {_quote(said)}" for said in shown)])
    # Câu có thể là hỏi tài liệu ("em trồng giống gì" = nên trồng giống gì) chỉ được coi là hỏi lại khi sổ có ghi
    for pattern, value, answer in (
        (_ASK_VARIETY_RE, notes.varieties, "Bạn đã cho biết vườn trồng giống {}."),
        (_ASK_PEST_RE, notes.pests, "Bạn đã kể vườn bị {}. Bạn muốn xem dấu hiệu hay cách phòng trừ?"),
        (_ASK_SPRAY_RE, (notes.sprayed,) if notes.sprayed else (), "Bạn đã kể là {}."),
    ):
        if value and pattern.fullmatch(text):
            return answer.format(" và ".join(value))
    for pattern, value, answer, missing in (
        (_ASK_AREA_RE, notes.areas, "Bạn đã cho biết vườn rộng {}.", "diện tích vườn"),
        (_ASK_AGE_RE, notes.ages, "Bạn đã cho biết chè tuổi {}.", "tuổi chè"),
        (_ASK_PLACE_RE, notes.places, "Bạn đã cho biết ở {}.", "nơi trồng"),
        (_ASK_ALL_RE, (notes.summary(),) if notes.summary() else (), "Những điều bạn đã kể về vườn: {}.", "gì về vườn của mình"),
    ):
        if pattern.fullmatch(text):
            return answer.format(" và ".join(value)) if value else f"Bạn chưa cho biết {missing} trong cuộc trò chuyện này."
    return None


# --------------------------------------------------------------------------------------
# Làm lại câu trả lời trước
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Replay:
    """Trả lời lại `question` (với hội thoại trước nó) theo yêu cầu mới."""

    question: str
    history: List[Turn] = field(default_factory=list)
    label: str = ""
    guide: str = ""  # thay cho hướng dẫn trả lời thường lệ
    ask: str = ""  # câu hỏi đưa cho LLM nếu khác `question`


_POLITE = r"(?:(?:bạn|em|bot)\s+)?(?:(?:có thể|hãy|làm ơn|giúp)\s+)?"
_FOR_ME = rf"(?:\s+(?:cho|giúp|với)(?:\s+{ME})?(?:\s+(?:hiểu|dễ hiểu|xem|nghe))?|\s+(?:đi|xem|với|nào|coi|được không|được chứ|nữa|xíu|chút|tí|một chút|câu trả lời|câu trên|vừa rồi))*"
_REPEAT_RE = _whole(rf"{_POLITE}(?:(?:vừa|mới)\s+(?:nói|trả lời)\s+(?:cái\s+)?gì|(?:nói|nhắc|trả lời)\s+lại{_FOR_ME})")
_SHORTER_RE = _whole(
    rf"{_POLITE}(?:(?:nói|viết|trả lời|tóm tắt|tóm)\s+)?(?:lại\s+)?(?:câu\s+(?:trên|trả lời)\s+)?(?:ngắn(?:\s+gọn)?(?:\s+(?:hơn|lại|thôi))*|gọn\s+(?:lại|hơn)|dài quá|tóm tắt\s+lại|tóm lại)(?:\s+(?:là|thì)\s+sao)?{_FOR_ME}"
)
_LONGER_RE = _whole(
    rf"{_POLITE}(?:(?:nói|giải thích|trả lời|kể)\s+)?(?:thêm\s+)?(?:rõ|chi tiết|cụ thể|kỹ|dễ hiểu)\s+(?:hơn|thêm){_FOR_ME}|{_POLITE}(?:chưa hiểu|không hiểu)(?:\s+lắm)?"
)
_ORDINALS = {"nhất": 1, "một": 1, "đầu tiên": 1, "hai": 2, "ba": 3, "tư": 4, "bốn": 4, "năm": 5, "sáu": 6, "bảy": 7, "cuối cùng": -1, "cuối": -1}
_POINT = r"ý|mục|bước|cách|điều|cái|việc|gạch đầu dòng|biện pháp|phần|dòng"
_PEST_NOUN = r"bệnh|con|sâu|loại|loài"
NTH_RE = re.compile(
    rf"\b(?P<noun>{_POINT}|{_PEST_NOUN})\s+(?:(?:số|thứ)\s+(?P<n>\d|nhất|hai|ba|tư|bốn|năm|sáu|bảy)|(?P<edge>đầu tiên|cuối cùng))\b"
    rf"(?:\s+(?:ở\s+trên|(?:trong|ở)\s+(?:danh sách|câu trả lời)(?:\s+(?:trên|đó|này|trước|vừa rồi))?|vừa\s+(?:nêu|nói)|bạn\s+(?:vừa\s+)?(?:nêu|nói)|trên))*"
)
_ITEM_RE = re.compile(r"^\s*(?:[-*•+]|\d+[.)])\s+(.+)$")
_CITATION_RE = re.compile(r"\s*\[\d+\]")


_PLAIN_NTH_RE = re.compile(_without_accents(NTH_RE.pattern))
_PLAIN_ORDINALS = {_without_accents(word): number for word, number in _ORDINALS.items()}
_ACCENTED_NOUN = {_without_accents(noun): noun for noun in f"{_POINT}|{_PEST_NOUN}".split("|")}


def nth_asked(text: str) -> Optional[Tuple[str, int, str]]:
    """"bệnh thứ hai trong danh sách trị sao" -> ("bệnh", 2, "trị sao"). None nếu câu không nhắc tới thứ tự."""
    text = text.lower()
    match = NTH_RE.search(text) or (_PLAIN_NTH_RE.search(text) if text.isascii() else None)
    if match is None:
        return None
    number = _without_accents(match.group("n") or match.group("edge"))
    rest = " ".join((text[: match.start()] + " " + text[match.end() :]).split())
    noun = _ACCENTED_NOUN[_without_accents(match.group("noun"))]
    return noun, int(number) if number.isdigit() else _PLAIN_ORDINALS[number], rest


def is_pest_noun(noun: str) -> bool:
    return re.fullmatch(_PEST_NOUN, noun) is not None


def last_answer(history: Sequence[Turn]) -> str:
    """Câu trả lời gần nhất, bỏ khối lưu ý an toàn và số nguồn."""
    for turn in reversed(history):
        if turn.get("role") == "assistant":
            lines = [ln for ln in str(turn.get("content") or "").splitlines() if not ln.startswith(">")]
            return _CITATION_RE.sub("", "\n".join(lines)).strip()
    return ""


def items_of(answer: str) -> List[str]:
    """Các gạch đầu dòng của một câu trả lời."""
    return [m.group(1).strip() for ln in answer.splitlines() if (m := _ITEM_RE.match(ln))]


def pick(items: Sequence, number: int):
    """Phần tử thứ `number` (tính từ 1, -1 là cuối); None nếu không có."""
    index = number - 1 if number > 0 else len(items) - 1
    return items[index] if 0 <= index < len(items) else None


def find_replay(question: str, history: Sequence[Turn], prepare: Callable[[str], str]) -> Optional[Replay]:
    """Yêu cầu làm lại câu trước: nhắc lại, ngắn hơn, rõ hơn, hoặc giải thích một ý trong câu trả lời."""
    text = _as_said(question, prepare)
    guide = label = point = ""
    if _REPEAT_RE.fullmatch(text):
        label = "nhắc lại"
    elif _SHORTER_RE.fullmatch(text):
        label = "nói ngắn gọn"
        guide = "Người hỏi muốn bản NGẮN: tối đa 3 gạch đầu dòng, mỗi dòng dưới 20 từ, chỉ giữ việc quan trọng nhất."
    elif _LONGER_RE.fullmatch(text):
        label = "nói rõ hơn"
        guide = "Người hỏi muốn bản RÕ HƠN: nêu bằng gạch đầu dòng, đủ mọi chi tiết tài liệu có về điều được hỏi, câu ngắn, từ dễ hiểu."
    else:
        nth = nth_asked(text)
        item = pick(items_of(last_answer(history)), nth[1]) if nth and not is_pest_noun(nth[0]) else None
        if item is None or not _ONLY_EXPLAIN_RE.fullmatch(nth[2]):
            return None
        label = f"giải thích ý «{item[:80].rstrip(' .')}{'…' if len(item) > 80 else ''}»"
        point = item[:300].rstrip(" .")
        guide = (
            "Viết 1 - 3 câu, chỉ giải thích đúng ý trong ngoặc «»: làm gì, khi nào, chi tiết đi kèm có trong tài liệu. "
            "Không nhắc tới các biện pháp khác, không tự thêm bước hay quy trình. Tài liệu không ghi thêm gì về ý đó thì nói rõ là tài liệu chỉ ghi như vậy."
        )
    for index, said in reversed(user_turns(history)):
        if not _is_replay_request(said, prepare):
            return Replay(said, list(history[:index]), label, guide, f"Giải thích rõ hơn ý «{point}» (thuộc câu trả lời cho: {said})" if point else "")
    return None


_ONLY_EXPLAIN_RE = _Phrase(
    rf"(?:{_POLITE}(?:giải thích|nói|làm rõ|kể|nghĩa)?\s*(?:thêm\s+)?(?:về\s+)?(?:là\s+)?(?:gì|sao|thế nào|như thế nào|nghĩa là gì)?\s*(?:rõ|chi tiết|cụ thể|kỹ)?\s*(?:hơn|thêm)?{_FOR_ME}{_TAIL})"
)


def _is_replay_request(said: str, prepare: Callable[[str], str]) -> bool:
    text = _as_said(said, prepare)
    nth = nth_asked(text)
    return any(p.fullmatch(text) for p in (_REPEAT_RE, _SHORTER_RE, _LONGER_RE)) or bool(nth and _ONLY_EXPLAIN_RE.fullmatch(nth[2]))
