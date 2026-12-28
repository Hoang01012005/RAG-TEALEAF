"""Tỉnh và vùng trồng chè. Tài liệu chỉ ghi thời vụ theo vùng, còn người hỏi thường nêu tên tỉnh."""

from __future__ import annotations

import re
import unicodedata
from typing import Dict, List

_PROVINCES: Dict[str, str] = {
    "Miền Bắc": "Thái Nguyên, Phú Thọ, Yên Bái, Lào Cai, Hà Giang, Tuyên Quang, Sơn La, Mộc Châu, Lai Châu, Điện Biên, "
    "Cao Bằng, Bắc Kạn, Lạng Sơn, Hòa Bình, Quảng Ninh, Hà Nội",
    "Bắc Trung Bộ": "Thanh Hóa, Nghệ An, Hà Tĩnh, Quảng Bình, Quảng Trị, Huế",
    "Tây Nguyên": "Bảo Lộc, Đà Lạt, Gia Lai, Kon Tum, Đắk Lắk, Đắk Nông",
}
_REGION_OF = {name.strip(): region for region, names in _PROVINCES.items() for name in names.split(",")}
_PLACE_RE = re.compile(r"\b(" + "|".join(map(re.escape, _REGION_OF)) + r")\b", re.IGNORECASE)
_BY_LOWER = {name.lower(): name for name in _REGION_OF}
# Lâm Đồng, Tây Nguyên và các miền có tên sẵn trong tài liệu nên không cần quy về vùng
_ANY_PLACE_RE = re.compile(
    r"\b(" + "|".join(map(re.escape, [*_REGION_OF, "Lâm Đồng", "Tây Nguyên", "Bắc Trung Bộ", "Miền Bắc", "Miền Trung", "Miền Nam"])) + r")\b",
    re.IGNORECASE,
)


def _plain(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text.lower().replace("đ", "d"))
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


_BY_PLAIN = {_plain(name): name for name in [*_REGION_OF, "Lâm Đồng", "Tây Nguyên"]}
# Gõ không dấu thì phải có "o", "tai", "tinh" đứng trước, vì "an", "hue"... dễ trùng chữ khác
_PLAIN_PLACE_RE = re.compile(r"\b(?:o|tai|tinh|que)\s+(?:tinh\s+)?(" + "|".join(map(re.escape, _BY_PLAIN)) + r")\b")


def places_in(text: str) -> List[str]:
    """Tên tỉnh, vùng trồng chè nêu trong câu, viết hoa đúng cách."""
    if text.isascii():
        return list(dict.fromkeys(_BY_PLAIN[m] for m in _PLAIN_PLACE_RE.findall(text.lower())))
    return list(dict.fromkeys(_BY_LOWER.get(m.lower(), m.title()) for m in _ANY_PLACE_RE.findall(text)))


def regions_of(text: str) -> List[str]:
    """Các vùng ứng với tên tỉnh có trong câu: "chè ở Thanh Hóa" -> ["Bắc Trung Bộ"]."""
    return list(dict.fromkeys(_REGION_OF[_BY_LOWER[m.lower()]] for m in _PLACE_RE.findall(text)))


def place_meanings(text: str) -> List[str]:
    """Câu giải thích tỉnh thuộc vùng nào trong tài liệu."""
    names = dict.fromkeys(_BY_LOWER[m.lower()] for m in _PLACE_RE.findall(text))
    return [f"{name} thuộc vùng {_REGION_OF[name]}." for name in names]
