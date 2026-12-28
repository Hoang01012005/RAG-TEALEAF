"""
Các câu hỏi về việc phun thuốc mà trả lời sai có thể gây hại, nên do luật viết thay vì LLM:
- Người mang thai, cho con bú, trẻ em có được phun thuốc hoặc vào vườn mới phun không.
- Trời mưa, trời nắng gắt có phun được không, nên phun lúc nào trong ngày.
- Dùng chung hai loại thuốc.
- Thuốc diệt cỏ: tài liệu không nhắc tới, LLM từng tự thêm điều kiện "từ tuổi 4 trở đi".
"""

from __future__ import annotations

import re
from typing import List, Optional, Sequence, Tuple

from rag.context_builder import FOUR_RIGHTS_CHUNK_ID, SAFETY_CHUNK_ID

# (văn bản, kiểu trả lời, các đoạn được trích theo thứ tự [1], [2]...)
SprayReply = Tuple[str, str, List[str]]

_SPRAYING = r"(?:phun(?!\s+mưa)|xịt)"
# "bầu" trong nghề chè thường là bầu đất ươm cây, nên phải loại các cụm đó
_AT_RISK_RE = re.compile(
    r"\b(?:(?:có|mang|bà|mẹ|đang|vợ)\s+bầu(?!\s+(?:đất|cây|chè|ươm|giống))|(?:mang|có)\s+thai|thai\s+(?:phụ|nhi)|cho\s+con\s+bú"
    r"|trẻ\s+(?:em|con|nhỏ)|con\s+nít|em\s+bé|có\s+con\s+nhỏ)\b"
)
_CONTACT_RE = re.compile(rf"\b(?:{_SPRAYING}|thuốc)\b")
_ALLOWED_RE = re.compile(r"\b(?:được|nên|sao|hại|ảnh hưởng|gì)\b.*\b(?:không|chưa)\b|\bcó\b.*\bkhông\b|\b(?:nên|được)\s+không\b")
_WHICH_DRUG_RE = re.compile(r"\bthuốc\s+(?:gì|nào)\b")
_AFTER_SPRAY_RE = re.compile(rf"\b{_SPRAYING}\b(?:\s+thuốc)?\s+(?:xong|rồi)\b|\b(?:vừa|mới)\s+{_SPRAYING}\b")
_AFTER_RAIN_RE = re.compile(r"\b(?:sau|hết|tạnh|ngớt|khỏi)\s+(?:khi\s+|cơn\s+|trận\s+)?mưa\b")
_RAIN_RE = re.compile(r"(?<!phun )\bmưa\b")
_HEAT_RE = re.compile(r"\b(?:trời\s+nắng|nắng|giữa\s+trưa|buổi\s+trưa|ban\s+trưa|trưa)\b")
_TIME_OF_DAY_RE = re.compile(
    r"\b(?:lúc|giờ|buổi|thời điểm)\s+(?:nào|mấy|gì)\s+(?:trong|của)\s+ngày\b|\b(?:buổi|giờ)\s+nào\b|\bmấy\s+giờ\b"
    r"|\bsáng\s+hay\s+(?:là\s+)?(?:chiều|tối|trưa)\b"
)
_TOGETHER_RE = re.compile(r"\b(?:trộn|pha|hỗn hợp|kết hợp|chung|cùng|luôn)\b")
_HERBICIDE_RE = re.compile(r"\bthuốc\s+(?:diệt\s+|trừ\s+|phun\s+|cháy\s+)?cỏ\b|\bphun\s+(?:thuốc\s+)?(?:diệt\s+|trừ\s+)?cỏ\b")
_TIMING_LINE = "Khi trời mát, không mưa, sáng sớm hoặc chiều mát"
_TIMING = "nên phun khi trời mát, không mưa, vào sáng sớm hoặc chiều mát"


def spray_reply(text: str, drugs: Sequence[str], four_rights: str) -> Optional[SprayReply]:
    """`text` là câu hỏi chữ thường, `four_rights` là nội dung mục nguyên tắc 4 đúng để chắc chắn căn cứ vẫn còn."""
    if not _CONTACT_RE.search(text) and len(drugs) < 2:
        return None
    if _AT_RISK_RE.search(text):
        return (
            "Không nên. Người mang thai, đang cho con bú và trẻ em cần tránh pha, phun thuốc và tránh vào vườn mới phun. "
            "Đây là khuyến cáo an toàn chung, tài liệu của Tea Leaf AI không có mục riêng cho nhóm này.\n"
            "- Tài liệu chỉ ghi chung là không vào vườn trong 48 giờ sau khi phun [1].\n"
            "- Nếu đã tiếp xúc với thuốc, hãy hỏi bác sĩ và mang theo nhãn thuốc. Thấy mệt, chóng mặt, buồn nôn thì gọi 115.",
            "answer",
            [SAFETY_CHUNK_ID],
        )
    if _HERBICIDE_RE.search(text):
        return (
            "Tài liệu không nêu việc dùng thuốc diệt cỏ cho chè. Về cỏ dại, tài liệu chỉ ghi: thường xuyên kiểm tra, làm cỏ kết "
            "hợp cơ giới và thủ công [1]; diệt sạch cỏ dại xung quanh gốc [2].\n"
            "Nếu vẫn định dùng thuốc, bạn hỏi cán bộ bảo vệ thực vật xem loại nào được phép dùng cho cây chè.",
            "answer",
            ["pi_12_lam_co_pha_vang", "pii_05_quan_ly_co_dai"],
        )
    if len(drugs) >= 2 and _TOGETHER_RE.search(text) and "không tự ý hỗn hợp" in four_rights.lower():
        if not any("carbendazim" in d.lower() for d in drugs):  # mục bệnh dán cao có chỉ dẫn trộn riêng cho hoạt chất này
            names = " và ".join(drugs[:3])
            return (
                f"Không tự ý dùng chung {names}. Tài liệu ghi không tự ý hỗn hợp nhiều loại thuốc với nhau khi không có chỉ dẫn "
                "cụ thể [1], và không nêu chỉ dẫn nào cho các thuốc này. Tài liệu cũng không nêu phải cách bao lâu giữa hai lần "
                "phun khác thuốc. Bạn đọc nhãn từng loại hoặc hỏi cán bộ bảo vệ thực vật trước khi dùng.",
                "answer",
                [FOUR_RIGHTS_CHUNK_ID],
            )
    if not re.search(rf"\b{_SPRAYING}\b", text) or _WHICH_DRUG_RE.search(text) or _TIMING_LINE.lower() not in four_rights.lower():
        return None
    rain = _RAIN_RE.search(text) and not _AFTER_RAIN_RE.search(text)
    if rain and _AFTER_SPRAY_RE.search(text):
        return (
            f"Tài liệu không nêu phun xong gặp mưa thì có phải phun lại hay không, chỉ ghi {_TIMING} [1]. "
            "Bạn xem hướng dẫn trên nhãn thuốc trước khi phun lại, vì phun thêm có thể vượt liều.",
            "answer",
            [FOUR_RIGHTS_CHUNK_ID],
        )
    if _AFTER_SPRAY_RE.search(text):
        return None
    if rain and _ALLOWED_RE.search(text):
        return f"Không nên phun khi trời mưa. Tài liệu ghi {_TIMING} [1].", "answer", [FOUR_RIGHTS_CHUNK_ID]
    if _HEAT_RE.search(text) and _ALLOWED_RE.search(text):
        return f"Không nên phun lúc nắng nóng. Tài liệu ghi {_TIMING} [1].", "answer", [FOUR_RIGHTS_CHUNK_ID]
    if _TIME_OF_DAY_RE.search(text):
        return f"Tài liệu ghi {_TIMING} [1].", "answer", [FOUR_RIGHTS_CHUNK_ID]
    return None
