"""
Lưu ý an toàn thuốc bảo vệ thực vật do hệ thống tự thêm vào câu trả lời.

Phần này không giao cho LLM viết, vì sai một ý có thể gây hại: phiên bản trước nhiều lần ghi "chờ 48 giờ trước khi thu hái",
trong khi 48 giờ trong tài liệu là thời gian không được vào vườn, còn thời gian chờ thu hái phải theo nhãn thuốc.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

from rag.lexicon import DomainLexicon

# Hoạt chất tài liệu 2013 có nêu nhưng đã bị loại khỏi danh mục thuốc được phép sử dụng tại Việt Nam.
# Căn cứ: Quyết định 03/QĐ-BNN-BVTV của Bộ Nông nghiệp và Phát triển nông thôn, ký và có hiệu lực ngày 03/01/2017.
WITHDRAWN_DECISION = "Quyết định 03/QĐ-BNN-BVTV"
WITHDRAWN_DATE = "03/01/2017"
_WITHDRAWN: Dict[str, Tuple[str, ...]] = {
    "Carbendazim": ("carbendazim",),
    "Benlate (Benomyl)": ("benlate", "benomyl"),
    "Thiophanate-methyl": ("thiophanate",),
}
_SPRAY_RE = re.compile(r"\bphun\b[^.\n]*\bthuốc\b|\bthuốc\b[^.\n]*\b(?:phun|trừ|bvtv|bảo vệ thực vật|gốc đồng)\b")


def withdrawn_ingredients(text: str) -> List[str]:
    """Các hoạt chất đã bị loại khỏi danh mục được nhắc tới trong văn bản."""
    lowered = text.lower()
    return [label for label, names in _WITHDRAWN.items() if any(name in lowered for name in names)]


def withdrawn_notice(labels: List[str]) -> str:
    return (
        f"{' và '.join(labels)} đã bị loại khỏi danh mục thuốc được phép sử dụng tại Việt Nam từ ngày {WITHDRAWN_DATE} "
        f"({WITHDRAWN_DECISION}). Không dùng, dù tài liệu năm 2013 có nêu."
    )


def mentions_pesticide(text: str, lexicon: DomainLexicon) -> bool:
    return bool(lexicon.find_drugs(text) or _SPRAY_RE.search(text.lower()))


def safety_note(answer: str, lexicon: DomainLexicon, citation: Optional[int] = None) -> str:
    """Khối lưu ý đặt cuối câu trả lời có nhắc tới thuốc. `citation` là số nguồn của mục thời gian cách ly."""
    cite = f" [{citation}]" if citation else ""
    lines = [
        "> **An toàn khi dùng thuốc:** theo nguyên tắc 4 đúng, không vào vườn trong 48 giờ sau khi phun và chỉ thu hái "
        f"khi đã hết thời gian cách ly ghi trên nhãn{cite}."
    ]
    if lexicon.find_drugs(answer):
        lines.append(
            "> Tên thuốc lấy từ tài liệu năm 2013, cần đối chiếu Danh mục thuốc bảo vệ thực vật hiện hành trước khi mua."
        )
    withdrawn = withdrawn_ingredients(answer)
    if withdrawn:
        lines.append(f"> **Cảnh báo:** {withdrawn_notice(withdrawn)}")
    return "\n".join(lines)
