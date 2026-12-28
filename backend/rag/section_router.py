"""
Đọc hiểu câu hỏi đời thường bằng LLM: LLM xem mục lục rồi chọn mục tài liệu cần mở, chưa viết câu trả lời.

Bộ truy xuất so khớp chữ và vector nên hay xếp sai thứ hạng khi người hỏi dùng từ khác tài liệu ("đọt chè cháy như bị
lửa táp"). Mục đúng thường vẫn nằm trong nhóm ứng viên đầu, vì vậy chỉ cần nhờ LLM chọn lại trong nhóm đó.
Câu đã nêu tên sâu bệnh, tên thuốc hoặc nối tiếp câu trước thì luật xử lý chắc chắn hơn, không cần bước này.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Mapping, Optional, Sequence, get_args

from rag.lexicon import Subject

logger = logging.getLogger("tea_leaf_rag.router")

GUIDE_PATH = Path(__file__).resolve().parents[1] / "data" / "processed" / "section_guide.json"
# Số ứng viên đưa cho LLM chọn, và số mục tối đa được mở
CANDIDATE_COUNT = 12
MAX_SECTIONS = 7

Kind = Literal["tra_cuu", "tim_loai", "dau_hieu", "thieu_y", "ngoai"]

ROUTER_INSTRUCTION = """Bạn giúp người trồng chè tra tài liệu. Câu hỏi có thể gõ không dấu, nói đời thường hoặc dùng từ địa phương. Hãy tìm trong MỤC LỤC những mục có thể chứa câu trả lời.

Trả JSON gồm:
- "y_hoi": nói lại điều người dùng muốn biết bằng một câu tiếng Việt phổ thông có dấu.
- "muc": số các mục cần mở, mục sát nhất đứng trước. Hỏi một việc hay một sâu bệnh: 1 - 2 mục. Hỏi "con nào, bệnh nào, thuốc nào" theo điều kiện (mùa, thời tiết, bộ phận bị hại): mọi mục thỏa điều kiện. Tả dấu hiệu trên cây: 1 - 3 mục giống nhất. Không có mục nào liên quan: để trống.
- "loai": "tra_cuu" (một việc hay một sâu bệnh cụ thể), "tim_loai" (tìm những sâu bệnh thỏa một điều kiện), "dau_hieu" (tả dấu hiệu để hỏi cây bị gì), "thieu_y" (câu trống nghĩa, không biết đang hỏi về việc gì hay dấu hiệu gì), "ngoai" (hỏi việc mục lục không có: giá bán, sức khỏe người, cây khác).

VÍ DỤ:
"""
# (câu hỏi, ý hỏi, các mục, loại). Số thứ tự của mục được điền theo mục lục khi dựng chỉ dẫn.
_EXAMPLES = (
    ("thuê người cuốc cỏ hay cứ để vậy", "Có cần làm sạch cỏ dại trong nương chè không?", ["pii_05_quan_ly_co_dai"], "tra_cuu"),
    ("tháng 6 hay gặp con gì phá", "Tháng 6 sâu nào hay gây hại chè?", ["p3_06_sau_rom"], "tim_loai"),
    (
        "canh nut ra vo troc tung mang",
        "Cành chè nứt ra, vỏ tróc từng mảng là bị gì?",
        ["p3_11_benh_dan_cao", "p3_12_benh_kho_canh"],
        "dau_hieu",
    ),
    ("em hỏi cái này chút", "Người dùng chưa nói muốn hỏi gì.", [], "thieu_y"),
    ("nương nhà tui dạo này xuống quá", "Nương chè kém đi nhưng chưa nói có dấu hiệu gì.", [], "thieu_y"),
    ("cá trong ao bị nổi đầu", "Cá nuôi trong ao bị nổi đầu thì làm sao?", [], "ngoai"),
)


SURVEY_INSTRUCTION = """Dưới đây là mô tả từng loại sâu bệnh hại chè trong tài liệu.

{descriptions}

Người dùng hỏi loại nào thỏa một điều kiện. Xét lần lượt từng loại và ghi:
- "có" nếu mô tả của chính loại đó ghi rõ điều được hỏi, kể cả khi dùng từ khác cùng nghĩa (hút nhựa = hút dịch, oi bức = nóng ẩm, sau Tết = tháng 2 - 3).
- "không" nếu mô tả không nhắc tới, chỉ gần giống, hoặc phải suy đoán."""
# Danh sách tên thuốc cuối mỗi mục không giúp trả lời "loại nào" mà làm chỉ dẫn dài thêm
_DRUG_LIST_RE = re.compile(
    r"(?:các loại thuốc|các thuốc|trừ sâu|trừ bệnh)(?: hại)?(?: bằng các thuốc)?(?: phòng trừ)?(?: như| sau)?:? [A-ZĐ0-9](?!.*\. Khi ).*$"
)


@dataclass(frozen=True)
class Reading:
    """Cách LLM hiểu câu hỏi: loại câu và các mục cần mở, mục sát nhất đứng trước."""

    kind: Kind
    sections: List[str] = field(default_factory=list)
    meaning: str = ""


def _plain_name(subject: Subject) -> str:
    """'bọ cánh tơ (bọ trĩ)' -> 'bọ cánh tơ'."""
    return re.sub(r"\s*\(.*", "", subject.name)


class SectionRouter:
    """Dựng mục lục, hỏi LLM và kiểm tra kết quả. `ask(system, prompt, schema)` là hàm gọi LLM do dịch vụ cung cấp."""

    def __init__(self, records: Sequence[Mapping[str, Any]], guide_path: Path = GUIDE_PATH) -> None:
        guide: Dict[str, str] = json.loads(guide_path.read_text(encoding="utf-8")) if guide_path.exists() else {}
        self._lines = {str(r["chunk_id"]): guide.get(str(r["chunk_id"])) or self._fallback_line(r) for r in records}
        self._descriptions = {str(r["chunk_id"]): self._describe(r) for r in records}
        self._number = {chunk_id: n for n, chunk_id in enumerate(self._lines, start=1)}
        self._instruction = ROUTER_INSTRUCTION + "\n".join(self._example(*ex) for ex in _EXAMPLES)

    def survey(
        self, question: str, subjects: Sequence[Subject], topic: str, ask: Callable[[str, str, Dict[str, Any]], str]
    ) -> Optional[List[str]]:
        """
        Câu "con nào, bệnh nào...": LLM xét từng loại một và ghi có hay không, nhờ vậy không bỏ sót như khi tự liệt kê.
        `topic` giới hạn ở nhóm sâu hoặc bệnh, để trống thì xét cả hai. Phần mô tả luôn giữ nguyên để LM Studio dùng lại
        được phần chỉ dẫn đã đọc. Trả về các mục khớp, hoặc None khi LLM không trả đúng khuôn.
        """
        descriptions = "\n".join(f"{_plain_name(s)}: {self._descriptions.get(s.chunk_id, '')}" for s in subjects)
        names = {_plain_name(s): s.chunk_id for s in subjects if topic in ("", s.topic)}
        schema = {
            "type": "object",
            "properties": {name: {"type": "string", "enum": ["có", "không"]} for name in names},
            "required": list(names),
            "additionalProperties": False,
        }
        reply = ask(SURVEY_INSTRUCTION.format(descriptions=descriptions), f"Câu hỏi: {question}", schema)
        try:
            ticks = json.loads(reply)
            return [chunk_id for name, chunk_id in names.items() if ticks[name] == "có"]
        except (ValueError, KeyError, TypeError):
            logger.warning("LLM không trả đúng khuôn khi xét từng loại sâu bệnh: %s", reply[:200])
            return None

    @staticmethod
    def _describe(record: Mapping[str, Any]) -> str:
        """Dấu hiệu, mùa vụ và biện pháp không dùng thuốc của một mục sâu bệnh, viết liền một đoạn."""
        body = " ".join(re.sub(r"[*#]", "", str(record.get("text") or "").split("]", 1)[-1]).split())
        return _DRUG_LIST_RE.sub("thuốc", body).strip(" -")

    @staticmethod
    def _fallback_line(record: Mapping[str, Any]) -> str:
        """Tài liệu mới chưa có trong mục lục viết tay: dùng tên mục và đoạn mở đầu."""
        title = str((record.get("metadata") or {}).get("section_title") or "")
        body = " ".join(str(record.get("text") or "").split("]", 1)[-1].split())
        return f"{title}: {body[:160]}".strip(": ")

    def _example(self, question: str, meaning: str, sections: Sequence[str], kind: str) -> str:
        numbers = [self._number[s] for s in sections if s in self._number]
        answer = json.dumps({"y_hoi": meaning, "muc": numbers, "loai": kind}, ensure_ascii=False)
        return f"Câu hỏi: {question}\n{answer}"

    def read(
        self, question: str, candidates: Sequence[str], ask: Callable[[str, str, Dict[str, Any]], str]
    ) -> Optional[Reading]:
        """Hỏi LLM câu này cần mở mục nào. Trả về None khi LLM không trả lời đúng khuôn, để dùng cách chọn thường."""
        candidates = [c for c in dict.fromkeys(candidates) if c in self._number]
        if not candidates:
            return None
        numbers = {self._number[c]: c for c in candidates}
        listing = "\n".join(f"{n}. {self._lines[c]}" for n, c in numbers.items())
        reply = ask(self._instruction, f"MỤC LỤC:\n{listing}\n\nCâu hỏi: {question}", self._schema(list(numbers)))
        try:
            data = json.loads(reply)
            kind, picked, meaning = data["loai"], data["muc"], str(data["y_hoi"])
            sections = [numbers[int(n)] for n in dict.fromkeys(picked) if int(n) in numbers][:MAX_SECTIONS]
        except (ValueError, KeyError, TypeError):
            logger.warning("LLM không trả đúng khuôn khi chọn mục: %s", reply[:200])
            return None
        if kind not in get_args(Kind) or (not sections and kind not in ("thieu_y", "ngoai")):
            return None
        return Reading(kind, sections, meaning)

    @staticmethod
    def _schema(numbers: List[int]) -> Dict[str, Any]:
        """Khuôn JSON: mục phải nằm trong nhóm ứng viên. Chọn mục trước, xếp loại sau để LLM không vội kết luận."""
        return {
            "type": "object",
            "properties": {
                "y_hoi": {"type": "string"},
                "muc": {"type": "array", "items": {"type": "integer", "enum": numbers}, "maxItems": MAX_SECTIONS},
                "loai": {"type": "string", "enum": list(get_args(Kind))},
            },
            "required": ["y_hoi", "muc", "loai"],
            "additionalProperties": False,
        }
