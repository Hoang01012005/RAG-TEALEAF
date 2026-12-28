"""
Câu xã giao: tự giới thiệu, hỏi thăm, khen, chê, cười. Đây không phải câu tra cứu nên trả lời ngay, không tìm tài liệu.

Mọi mẫu đều phải khớp TRỌN câu. "Tôi là Hoàng, chè nhà tôi bị phồng lá" vẫn là câu hỏi kỹ thuật và đi tiếp như thường.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Dict, Optional, Sequence

_ASK = "Bạn cần hỏi gì về cây chè thì cứ nhắn, hoặc gửi ảnh lá chè để nhận diện bệnh nhé."
_ME = r"(?:tôi|toi|tui|tớ|to|mình|minh|em|anh|chị|chi|cháu|chau|con|bác|bac|cô|co|chú|chu)"
_HELLO = r"(?:(?:xin\s+)?(?:chào|chao|hello|hi|hey|alo)(?:\s+(?:bạn|ban|em|ad|bot|cậu|mọi người))?[\s,.!]+)?"
_END = r"(?:\s+(?:nhé|nhe|nha|ạ|a|đây|day|đó|do|nè|ne))*[\s.!~)]*"
_NAMED_RE = re.compile(
    rf"{_HELLO}(?:tên\s+{_ME}|ten\s+{_ME}|{_ME}\s+(?:tên|ten))\s+(?:(?:là|la)\s+)?(?P<name>\w+(?:\s+\w+){{0,3}}?){_END}"
)
_I_AM_RE = re.compile(rf"{_HELLO}{_ME}\s+(?:là|la)\s+(?P<name>\w+(?:\s+\w+){{0,3}}?){_END}")
_ROLE_RE = re.compile(
    rf"{_HELLO}{_ME}\s+(?:đang\s+)?(?:là|la)\s+(?:(?:một|1)\s+)?(?:nông dân|nong dan|sinh viên|sinh vien|học sinh|hoc sinh|"
    rf"kỹ sư|ky su|giáo viên|giao vien|giảng viên|giang vien|cán bộ|can bo|chủ vườn|chu vuon|người|nguoi|dân|dan)\b[^?]*"
)
# Có một trong các từ này thì câu còn nhờ việc hoặc kể bệnh, không phải chỉ giới thiệu
_REQUEST_RE = re.compile(
    r"\b(?:gì|nào|sao|bao|mấy|không|ko|chưa|cách|hỏi|hoi|muốn|muon|cần|can|giúp|giup|nhờ|bị|bi|trị|tri|bệnh|benh|sâu|"
    r"thuốc|thuoc|nên|ai|đâu|thế|the)\b"
)
_WHO_AM_I_RE = re.compile(rf"(?:(?:bạn\s+)?(?:có\s+)?(?:biết|nhớ)\s+)?(?:{_ME}\s+(?:là ai|la ai|tên (?:là )?gì|ten (?:la )?gi)|tên\s+{_ME}\s+(?:là )?gì)"
                          r"(?:\s+(?:không|ko|k|vậy|thế))*[\s?.!]*")
_BOT_NAME_RE = re.compile(
    r"(?:thế\s+)?(?:tên\s+(?:của\s+)?(?:bạn|em|cậu|bot)\s+(?:là\s+)?gì|(?:bạn|em|cậu|bot)\s+tên\s+(?:là\s+)?gì"
    r"|(?:ban|em|bot)\s+ten\s+(?:la\s+)?gi|ten\s+(?:ban|bot)\s+(?:la\s+)?gi)(?:\s+(?:vậy|thế|nhỉ|đấy|vay|the))*[\s?.!]*"
)
_IS_BOT_RE = re.compile(
    r"(?:bạn|ban|em|cậu)\s+(?:có\s+phải\s+)?(?:là|la)\s+(?:người|robot|bot|chatbot|máy|ai|con người|trí tuệ nhân tạo)"
    r"(?:\s+(?:thật|hay|robot|máy|người|bot|à|hả|không|ko|phải))+[\s?.!]*"
)
_HOW_ARE_YOU_RE = re.compile(
    r"(?:(?:bạn|ban|em|cậu)\s+(?:có\s+)?(?:khỏe|khoẻ|khoe)(?:\s+(?:không|ko|k|khong))?|(?:khỏe|khoẻ)\s+(?:không|ko|k)(?:\s+bạn)?"
    r"|(?:bạn|cậu)\s+(?:thế nào|sao rồi)(?:\s+rồi)?)[\s?.!]*"
)
_LAUGH_RE = re.compile(r"(?:(?:ha|hi|he|hê|hí|há|kaka|lol|:\)+|:d|=\)+)[\s!.]*)+")
_PRAISE_RE = re.compile(
    r"(?:(?:bạn|em|bot|trả lời|câu trả lời)\s+)*(?:giỏi|hay|tuyệt|tuyệt vời|tốt|đỉnh|thông minh|xịn|chuẩn)"
    r"(?:\s+(?:quá|lắm|thật|ghê|vậy|thế|đấy|rồi|nhỉ))*[\s!.]*"
)
_COMPLAINT_RE = re.compile(
    r"(?:(?:bạn|em|bot|trả lời|câu trả lời|này)\s+)*(?:chán|ngu|dở|tệ|kém|vô dụng|sai|sai rồi|sai bét|không đúng|trật lất)"
    r"(?:\s+(?:quá|lắm|thật|ghê|vậy|thế|rồi|nhỉ|hết))*[\s!.]*"
)
_SURNAMES = "nguyễn trần lê phạm huỳnh hoàng phan vũ võ đặng bùi đỗ hồ ngô dương lý đoàn trịnh đinh mai lâm đào"
_GIVEN_NAMES = (
    "an anh ánh bảo bình cường châu chi chiến công cúc cương diễm diệp diệu dung dũng duy duyên đại đạt đông đức giang hà hải "
    "hạnh hào hằng hân hậu hiền hiếu hiệp hoa hòa hoài hoan hồng hợp huệ hùng huy huyền hưng hương hường khang khánh khoa khôi "
    "kiên kiệt kim lan liên linh loan long lộc lợi luân lương ly mạnh minh my mỹ nam nga ngân nghĩa ngọc nguyên nguyệt nhân nhật "
    "nhi nhung như ninh oanh phát phong phú phúc phương phượng quân quang quý quyên quỳnh sáng sơn tài tâm tân thái thanh thành "
    "thảo thắng thắm thịnh thoa thu thủy thúy thư thương tiến tín toàn trang trâm trí triều trinh trọng trung trúc trường tú tuấn "
    "tùng tuyết uyên vân việt vinh vy xuân yến"
)


def _plain(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text.lower().replace("đ", "d"))
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


_KNOWN_NAMES = frozenset(_plain(f"{_SURNAMES} {_GIVEN_NAMES}").split())


def _introduced_name(text: str) -> Optional[str]:
    """Tên người dùng vừa giới thiệu; "" khi có giới thiệu nhưng không chắc là tên riêng; None khi không phải."""
    head, comma, tail = text.rpartition(",")
    if comma and _ROLE_RE.fullmatch(f"tôi là {tail.strip()}") and not _REQUEST_RE.search(tail):
        text = head  # "em là Tuấn, sinh viên"
    match = _NAMED_RE.fullmatch(text) or _I_AM_RE.fullmatch(text)
    if match:
        words = match.group("name").split()
        if all(_plain(w) in _KNOWN_NAMES for w in words[:1] + words[-1:]):
            return " ".join(w.capitalize() for w in words)
        if match.re is _NAMED_RE and not _REQUEST_RE.search(match.group("name")):
            return " ".join(w.capitalize() for w in words)
    if _ROLE_RE.fullmatch(text) and not _REQUEST_RE.search(text):
        return ""
    return None


def social_reply(question: str, history: Optional[Sequence[Dict[str, str]]] = None) -> Optional[str]:
    """Lời đáp cho câu xã giao, None nếu câu cần tra tài liệu."""
    text = " ".join(unicodedata.normalize("NFC", question).lower().split())
    if _WHO_AM_I_RE.fullmatch(text):
        for turn in reversed(history or []):
            said = " ".join(unicodedata.normalize("NFC", str(turn.get("content") or "")).lower().split())
            name = _introduced_name(said) if turn.get("role") == "user" else None
            if name:
                return f"Bạn đã giới thiệu tên là {name}. {_ASK}"
        return f"Bạn chưa cho biết tên. {_ASK}"
    name = _introduced_name(text)
    if name is not None:
        return f"Chào {name or 'bạn'}! Tea Leaf AI là trợ lý tra cứu về cây chè. {_ASK}"
    if _BOT_NAME_RE.fullmatch(text):
        return f"Đây là Tea Leaf AI, trợ lý tra cứu kỹ thuật cây chè. {_ASK}"
    if _IS_BOT_RE.fullmatch(text):
        return f"Tea Leaf AI là phần mềm trả lời tự động, không phải người thật. {_ASK}"
    if _HOW_ARE_YOU_RE.fullmatch(text) and not history:
        return f"Cảm ơn bạn đã hỏi thăm, hệ thống vẫn hoạt động tốt. {_ASK}"
    if _PRAISE_RE.fullmatch(text):
        return f"Cảm ơn bạn! {_ASK}"
    if _COMPLAINT_RE.fullmatch(text):
        return (
            "Xin lỗi vì câu trả lời chưa giúp được bạn. Bạn cho biết chỗ chưa đúng, hoặc hỏi lại cụ thể hơn: "
            "tên bệnh, vị trí bị hại, màu sắc và hình dạng vết."
        )
    if _LAUGH_RE.fullmatch(text):
        return _ASK
    return None


_ABOUT_FARM_RE = re.compile(
    r"\b(?:chè|trà|cây|lá|búp|đọt|cành|gốc|rễ|vườn|nương|đồi|sâu|bệnh|bọ|rầy|nhện|thuốc|phân|đất|vết|đốm|màu|phun|xịt|bón|hái|"
    r"đốn|tưới|trồng|cỏ|ảnh)\b"
)


def is_idle_remark(text: str) -> bool:
    """Câu kể chuyện không hỏi gì và không nhắc tới cây cối: "hôm nay trời đẹp quá". Chỉ dùng khi tra tài liệu đã không ra."""
    lowered = text.lower()
    return "?" not in text and not _REQUEST_RE.search(lowered) and not _ABOUT_FARM_RE.search(lowered)
