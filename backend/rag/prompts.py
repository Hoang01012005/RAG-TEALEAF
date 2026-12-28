"""Chỉ dẫn cho LLM: một bộ quy tắc chung ngắn và hướng dẫn riêng theo từng kiểu câu hỏi."""

from __future__ import annotations

import re
from typing import List, Optional, Sequence

from rag.context_builder import SAFETY_CHUNK_ID, ContextBlock
from rag.query_understanding import Diagnosis, QueryPlan

ABSTAIN_TOKEN = "KHÔNG_CÓ_THÔNG_TIN"

SYSTEM_INSTRUCTION = """Bạn là Tea Leaf AI, trợ lý tra cứu kỹ thuật cây chè xanh. Bạn chỉ được dùng thông tin trong phần TÀI LIỆU của lượt hỏi hiện tại.

Quy tắc:
1. Trả lời thẳng vào câu hỏi ngay ở câu đầu, bằng tiếng Việt, ngắn gọn. Không mở bài, không nhắc lại câu hỏi, không tổng kết.
2. Cuối mỗi ý ghi số đoạn đã dùng, ví dụ [1]. Chỉ dùng số đoạn có trong TÀI LIỆU.
3. Chép đúng con số, đơn vị, khoảng giá trị, tên thuốc và điều kiện đi kèm (tuổi chè, độ cao, vùng, tháng). Không tự tính, không đổi đơn vị, không thêm kiến thức ngoài tài liệu.
4. Điều được hỏi mà tài liệu không nói tới thì viết "Tài liệu không nêu ...". Không đoán, và không kết luận là điều đó không tồn tại. Nếu tài liệu có ghi điều gần nhất với câu hỏi (ví dụ màu khác, triệu chứng khác) thì nêu thêm điều đó.
5. Không chẩn đoán chắc chắn từ mô tả, không cam kết kết quả, không khẳng định thuốc nào đang được phép dùng hiện nay.
6. Không tự viết lời nhắc về an toàn thuốc, thời gian cách ly hay nguyên tắc 4 đúng, trừ khi câu hỏi hỏi đúng điều đó. Hệ thống sẽ tự thêm phần này."""

# "thuốc bột thì sao": giữ khía cạnh câu trước, đổi đối tượng
_WHAT_ABOUT_RE = re.compile(r"\bthì sao\W*$|^(?:còn|thế còn)\b")

# "không phun thuốc thì trị rầy bằng cách nào"; không khớp "không phun thuốc có sao không"
NO_PESTICIDE_RE = re.compile(
    r"\b(?:không|chẳng|khỏi|đừng)\s+(?:cần\s+|muốn\s+|phải\s+)?(?:phun|dùng|xịt)(?:\s+(?:đến\s+)?thuốc)?(?:\s+(?:trừ sâu|hoá học|hóa học))?"
    r"\s*,?\s*(?:thì|mà|vẫn|để)\b.*\b(?:trị|trừ|diệt|phòng|xử lý|chữa|làm)\b"
    r"|\b(?:trị|trừ|diệt|phòng|xử lý|chữa)\b.*\b(?:mà không|không cần|không dùng|không phun)\b.*\bthuốc\b"
)
_WHY_RE = re.compile(r"\b(?:tại sao|vì sao|sao (?:lại|phải|cần)|lý do|để làm gì)\b")

_STYLE_GUIDE = {
    "fact": (
        "Trả lời bằng 1 - 2 câu trọn ý, nêu đúng con số hoặc dữ kiện được hỏi kèm điều kiện áp dụng. "
        "Nếu tài liệu có nhiều trường hợp mà câu hỏi không nói rõ, nêu ngắn gọn từng trường hợp. "
        "Câu hỏi dạng \"A hay B\" thì nói rõ là bên nào rồi mới nêu chi tiết."
    ),
    "yesno": (
        "So điều người hỏi nêu (việc làm, con số, điều kiện) với quy định trong tài liệu, rồi viết hai câu. "
        "Câu 1: Có, Không hoặc Tài liệu không nêu; trái quy định hoặc ngoài mức cho phép là Không, có ngoại lệ thì nêu "
        "ngoại lệ; được làm nhưng kèm điều kiện là Có, nêu điều kiện; chỉ phải làm khi đạt một ngưỡng mà người hỏi chưa "
        "đạt là Không; tài liệu chỉ nói chuyện gần đó mà không nói đúng việc được hỏi thì là Tài liệu không nêu. "
        "Câu 2: chép đúng câu trong tài liệu nói về điều được hỏi để làm căn cứ, giữ đủ chi tiết "
        "(màu sắc, vật liệu, con số, điều kiện). Không thêm việc không được hỏi."
    ),
    "howto": "Nêu các việc cần làm bằng gạch đầu dòng ngắn, đủ mọi ý trong tài liệu về việc được hỏi "
    "và chi tiết đi kèm (con số, vị trí, điều kiện), không lặp ý. "
    "Đoạn nào chỉ nói về công việc khác thì bỏ qua cả đoạn.",
    "compare": (
        "So sánh bằng gạch đầu dòng, mỗi dòng một tiêu chí: bộ phận bị hại, dấu hiệu, thời điểm phát sinh, cách xử lý. "
        "Câu hỏi chỉ hỏi một khía cạnh thì chỉ so sánh khía cạnh đó. Mỗi dòng nêu cả hai bên; "
        "bên nào tài liệu không có thì ghi \"tài liệu không nêu\"."
    ),
    "compare_practice": (
        "Viết mỗi bên đúng một gạch đầu dòng, mở đầu bằng tên bên đó in đậm, rồi nêu những gì tài liệu có ghi: "
        "khi nào áp dụng, thời vụ, cách làm, con số cụ thể. Không liệt kê điều tài liệu không nêu."
    ),
    "list": (
        "Liệt kê mọi mục trong TÀI LIỆU thỏa điều câu hỏi nêu, mỗi mục một gạch đầu dòng kèm lý do ngắn. "
        "Bỏ qua mục không thỏa."
    ),
    "identify": (
        "Dòng đầu chỉ ghi tên sâu bệnh khớp nhất với mô tả, in đậm. Tiếp theo là hai gạch đầu dòng: "
        "\"Dấu hiệu khớp:\" những dấu hiệu giống mô tả; \"Kiểm tra thêm:\" các dấu hiệu và thời điểm còn lại của chính "
        "sâu bệnh đó. Chỉ nhắc sâu bệnh thứ hai khi dấu hiệu của nó cũng khớp."
    ),
    "overview": (
        "Giới thiệu ngắn bằng ba gạch đầu dòng: dấu hiệu nhận biết; thời điểm hoặc điều kiện phát sinh; cách phòng trừ."
    ),
}

def _diagnosis_lines(plan: QueryPlan, diagnosis: Optional[Diagnosis]) -> List[str]:
    if diagnosis is None or not plan.uses_diagnosis:
        return []
    names = " hoặc ".join(s.name for s in plan.subjects)
    return [f"Mô hình ảnh đã nhận diện: {names}. Không chẩn đoán lại, chỉ tra cứu theo kết quả này."]


def build_prompt(
    plan: QueryPlan,
    blocks: Sequence[ContextBlock],
    notes: Sequence[str] = (),
    diagnosis: Optional[Diagnosis] = None,
    allow_abstain: bool = False,
    corrections: Sequence[str] = (),
) -> str:
    """Ghép tài liệu, ghi chú đối chiếu, câu hỏi và cách trả lời thành một lượt hỏi."""
    sections = ["TÀI LIỆU:\n" + "\n\n".join(b.render() for b in blocks)]

    extra = list(notes)
    if any(b.chunk_id == SAFETY_CHUNK_ID for b in blocks):
        extra.append(
            "Hai khái niệm khác nhau: 48 giờ là thời gian không được VÀO VƯỜN sau khi phun; thời gian chờ THU HÁI tính "
            "từ lần phun cuối đến khi hái, tài liệu không nêu số ngày nên phải theo nhãn thuốc."
        )
    if plan.asks_personal_state:
        extra.append("Hệ thống không biết tình trạng thực tế của vườn người hỏi, chỉ nêu được khuyến cáo chung.")
    extra.extend(_diagnosis_lines(plan, diagnosis))
    if extra:
        sections.append("GHI CHÚ ĐỐI CHIẾU (đã kiểm tra, được dùng):\n" + "\n".join(f"- {n}" for n in extra))

    question = f"CÂU HỎI: {plan.rewrite_ask or plan.question}"
    if plan.is_follow_up:
        about = " và ".join(s.name for s in plan.subjects) or plan.context_label
        if _WHAT_ABOUT_RE.search(plan.text.lower()) and not plan.subjects:
            question += f"\n(Hỏi điều tương tự câu trước «{about}», nhưng cho đối tượng mới nêu trong câu này.)"
        else:
            question += f"\n(Câu hỏi nối tiếp, đang nói về: {about})"
    if plan.restored_question:
        question += f"\n(Viết có dấu: {plan.restored_question})"
    if plan.filled_in:
        question += f"\n(Cụ thể: {', '.join(plan.filled_in)})"
    question += "".join(f"\n({meaning})" for meaning in plan.term_meanings)
    sections.append(question)

    # So sánh hai kỹ thuật (đốn phớt, đốn lửng) không dùng các tiêu chí dành cho sâu bệnh
    style = "compare_practice" if plan.style == "compare" and not plan.subjects else plan.style
    guide = _STYLE_GUIDE.get(style, _STYLE_GUIDE["howto"])
    if _WHY_RE.search(plan.text.lower()):
        guide = "Nêu lý do được ghi trong tài liệu. Tài liệu không ghi lý do thì viết đúng một câu nói rõ điều đó."
    if len(plan.subjects) >= 2 and plan.style != "compare":
        guide += " Trả lời lần lượt từng đối tượng, mở đầu mỗi ý bằng tên đối tượng in đậm."
    if NO_PESTICIDE_RE.search(plan.text.lower()):
        guide += " Người hỏi không muốn dùng thuốc: chỉ nêu biện pháp canh tác, bỏ hẳn phần phun thuốc và tên thuốc."
    elif plan.style == "howto" and plan.subjects:
        guide += (
            " Nêu đủ cách phòng trừ, cả biện pháp canh tác lẫn thuốc, không kể lại dấu hiệu."
            if plan.asks_treatment
            else " Câu hỏi về tác hại hay dấu hiệu thì nêu đủ dấu hiệu từ nhẹ đến nặng."
        )
    if plan.style == "identify" and plan.asks_treatment:
        guide += " Thêm cách xử lý của mục khớp nhất."
    if plan.rewrite_guide:
        guide = plan.rewrite_guide
    if allow_abstain:
        guide += f" Nếu TÀI LIỆU hoàn toàn không nói tới điều được hỏi, chỉ viết đúng một dòng: {ABSTAIN_TOKEN}"
    sections.append(f"CÁCH TRẢ LỜI: {guide}")

    if corrections:
        sections.append(
            "BẢN NHÁP TRƯỚC BỊ LỖI, hãy viết lại và tránh các lỗi sau:\n" + "\n".join(f"- {c}" for c in corrections)
        )
    return "\n\n".join(sections)
