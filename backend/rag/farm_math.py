"""
Quy đổi đơn vị dân gian và nhân sẵn định mức theo số tấn, số hecta người dùng nêu.
Tài liệu chỉ ghi mức cho 1 tấn búp hoặc 1 ha. LLM nhỏ hay tính sai hoặc ghép nhầm mức gốc với tổng,
nên các câu này do mã tính và viết, không qua LLM.
"""

from __future__ import annotations

import re
from typing import List, Tuple

_NUMBER = r"\d+(?:[.,]\d+)?"
# (mẫu nhận diện, lời giải nghĩa)
_FOLK_UNITS: Tuple[Tuple[re.Pattern, str], ...] = tuple(
    (re.compile(pattern, re.IGNORECASE), meaning)
    for pattern, meaning in (
        (r"(?<!\d )\bgang\s+tay\b", "Một gang tay dài khoảng 20cm."),
        (r"\b(?:mấy|vài)\s+tấc\b", "1 tấc bằng 10cm."),
        (r"\bnửa\s+(?:mét|thước)\b", "Nửa mét bằng 50cm."),
        (r"\bmẫu\s+tây\b", "1 mẫu tây bằng 1 ha."),
        (r"\bsào\b", "1 sào Bắc Bộ bằng 360m2, 1 sào Trung Bộ bằng 500m2; 1 ha bằng 10.000m2."),
        (
            r"^(?=.*\b(?:phun|xịt)\b).*(?:\btrưa\b|\bnắng\s+(?:gắt|to|nóng)\b)",
            "Buổi trưa hoặc lúc nắng gắt không phải trời mát, không phải sáng sớm hay chiều mát.",
        ),
        (
            r"\bkhông\s+(?:muốn\s+|cần\s+|phải\s+)?(?:dùng|xịt|phun|xài)\s+(?:tới\s+|đến\s+)?(?:thuốc|hóa chất|hoá chất)\b",
            "Câu này hỏi các biện pháp canh tác, thủ công: nêu những biện pháp phòng trừ khác thuốc có trong tài liệu.",
        ),
        (r"\b(?:mặc|đeo|mang)\s+gì\b|\bbảo hộ\b", "Câu này hỏi về đồ bảo hộ: quần áo, găng tay, khẩu trang, kính."),
        (
            r"\b(?:phun|xịt)\b.*\bmưa\b.*\blại\b|\bmưa\b.*\b(?:phun|xịt)\s+lại\b",
            "Tài liệu chỉ dặn chọn lúc không mưa để phun, không nói gặp mưa sau khi phun thì có phun lại hay không.",
        ),
        (r"\bcông\s+(?:đất|chè)\b", "1 công đất bằng 1.000m2; 1 ha bằng 10.000m2."),
    )
)
# "3 tấc", "2 gang tay": đổi sẵn ra cm để so được với số trong tài liệu
_COUNTED_UNITS = (
    (re.compile(rf"\b({_NUMBER})\s+(tấc)\b", re.IGNORECASE), 10),
    (re.compile(rf"\b({_NUMBER})\s+(gang(?:\s+tay)?)\b", re.IGNORECASE), 20),
)
_TONNES_RE = re.compile(rf"\b({_NUMBER})\s*tấn\b", re.IGNORECASE)
_HECTARES_RE = re.compile(rf"\b({_NUMBER})\s*(?:ha|héc\s*ta|hec\s*ta|hecta|mẫu\s+tây)\b", re.IGNORECASE)
_SMALL_AREA_RE = re.compile(rf"\b({_NUMBER})\s*(sào|công)\b(?!\s*(?:lao|nhân|thợ))", re.IGNORECASE)
# "+ 30kg đạm nguyên chất (65kg urê);" và "+ 5kg MgSO4."
_PER_TONNE_RE = re.compile(rf"^\+\s*(?:{_NUMBER}kg[^(\n]*\(({_NUMBER})kg ([^)\n]+)\)|({_NUMBER})kg (MgSO4))", re.MULTILINE)
_AMOUNT_ASKED_RE = re.compile(r"\b(?:bao nhiêu|mấy|lượng|cần)\b")
_VARIETY_RE = re.compile(r"kim tuyên|phúc vân tiên|hùng đỉnh bạch|ph\d+|ldp\d|shan chất tiền|tb\d+|phân chuồng|lân")
_PER_HECTARE_RE = re.compile(rf"([^\n.;:]*):\s*({_NUMBER})\s*-\s*({_NUMBER})\s*(vạn cây|tấn)/ha")


def _value(text: str) -> float:
    return float(text.replace(",", "."))


def _show(value: float) -> str:
    """Số viết kiểu Việt Nam: 3240 -> "3.240", 7.5 -> "7,5"."""
    whole, _, decimals = f"{value:,.2f}".partition(".")
    decimals = decimals.rstrip("0")
    return whole.replace(",", ".") + (f",{decimals}" if decimals else "")


def _show_range(low: float, high: float, unit: str) -> str:
    """Khoảng số lượng kèm đơn vị; dưới 1 vạn thì viết ra số cây, dưới 1 tấn thì viết ra kg."""
    small = {"vạn cây": (10_000, "cây"), "tấn": (1_000, "kg")}[unit]
    if high < 1:
        low, high, unit = low * small[0], high * small[0], small[1]
    return f"{_show(low)} - {_show(high)} {unit}"


def folk_unit_meanings(question: str) -> List[str]:
    """Giải nghĩa các đơn vị dân gian có trong câu hỏi."""
    counted = [
        f"{match.group(1)} {match.group(2)} bằng khoảng {_show(_value(match.group(1)) * size)}cm."
        for pattern, size in _COUNTED_UNITS
        for match in pattern.finditer(question)
    ]
    return counted + [meaning for pattern, meaning in _FOLK_UNITS if pattern.search(question)]


def scaled_amounts(question: str, body: str) -> List[str]:
    """
    Câu trả lời tính sẵn: định mức trong đoạn tài liệu nhân với số tấn hoặc số hecta nêu trong câu hỏi, kèm mức gốc.
    Để trống khi câu hỏi không nêu số lượng hoặc đoạn không có định mức tương ứng.
    """
    asked = question.lower()
    tonnes = _TONNES_RE.search(question)
    if tonnes and "1 tấn chè búp" in body and _AMOUNT_ASKED_RE.search(asked):
        count = _value(tonnes.group(1))
        rates = [(_value(m.group(1) or m.group(3)), m.group(2) or m.group(4)) for m in _PER_TONNE_RE.finditer(body)]
        rates = [(rate, name) for rate, name in rates if _names_product(asked, name)] or rates
        if count != 1 and rates:
            total = ", ".join(f"{_show(rate * count)}kg {name}" for rate, name in rates)
            base = ", ".join(f"{_show(rate)}kg {name}" for rate, name in rates)
            return [
                f"Tổng lượng cho {tonnes.group(1)} tấn chè búp tươi: {total}.",
                f"Mức gốc trong tài liệu cho 1 tấn chè búp tươi: {base}.",
            ]
    areas = _areas(question)
    if areas and _AMOUNT_ASKED_RE.search(asked):
        by_age = _table_amounts(asked, body, areas)
        if by_age:
            return by_age
        names = _VARIETY_RE.findall(asked)
        if areas[0][1] == 1 and not names:
            return []  # "1 ha bón bao nhiêu": định mức đã sẵn theo hecta, để LLM trả lời kèm điều kiện
        rates = _rates_for(body, names)
        return [
            f"{label.strip(' +-')}: {_show_range(_value(low) * hectares, _value(high) * hectares, unit)} "
            f"cho {area} (mức gốc {low} - {high} {unit}/ha)."
            for label, low, high, unit in rates
            for area, hectares in areas
        ]
    return []


_AGE_RE = re.compile(r"\btuổi\s+([1-9])\b|\b([1-9])\s+(?:năm\s+)?tuổi\b")
# Dòng bảng phân bón sau khi trải ra chữ: "- Tuổi chè: Tuổi 2 (...); Urê: lượng phân 130kg/ha, số lần bón 2 lần, thời gian bón: ..."
_AGE_ROW_RE = re.compile(
    rf"Tuổi chè: Tuổi (\d)\b[^;\n]*; ([^:\n]+): lượng phân ((?:[\d.]+|{_NUMBER})(?: - (?:[\d.]+|{_NUMBER}))?)kg/ha, "
    r"số lần bón (\d+) lần, thời gian bón: ([^.\n]+)"
)


def _table_amounts(question: str, body: str, areas: List[Tuple[str, float]]) -> List[str]:
    """Bảng phân bón theo tuổi chè (kg/ha) nhân với diện tích, đúng tuổi và loại phân được hỏi."""
    age = _AGE_RE.search(question)
    if age is None or areas[0][1] == 1:
        return []
    number = age.group(1) or age.group(2)
    rows = [match.groups()[1:] for match in _AGE_ROW_RE.finditer(body) if match.group(1) == number]
    lines = []
    for product, rate, times, months in [row for row in rows if _names_product(question, row[0])] or rows:
        bounds = [_value(bound.replace(".", "")) for bound in rate.split(" - ")]  # "15.000" là mười lăm nghìn
        for area, hectares in areas:
            total = " - ".join(dict.fromkeys(_show(round(bound * hectares, 1)) for bound in bounds))
            lines.append(f"{product} cho {area} chè tuổi {number}: {total}kg, bón {times} lần vào {months} (mức gốc {rate}kg/ha).")
    return lines


def amounts_for_age(question: str, body: str) -> List[str]:
    """
    "Chè tuổi 2 bón bao nhiêu urê" khi không nêu diện tích: chép đúng dòng của bảng. Chè từ tuổi 4 thì tài liệu tính theo
    sản lượng, nên nêu mức cho 1 tấn búp và nói rõ là không có mức theo diện tích.
    """
    asked = question.lower()
    age = _AGE_RE.search(asked)
    if age is None or not _RATE_ASKED_RE.search(asked) or _TONNES_RE.search(asked):
        return []
    number = age.group(1) or age.group(2)
    rows = [m.groups()[1:] for m in _AGE_ROW_RE.finditer(body) if m.group(1) == number]
    rows = [row for row in rows if _names_product(asked, row[0])] or ([] if _NAMED_FERTILISER_RE.search(asked) else rows)
    if rows:
        return [f"{name} cho chè tuổi {number}: {rate}kg/ha, bón {times} lần vào {months}." for name, rate, times, months in rows]
    if int(number) < 4 or "1 tấn chè búp" not in body:
        return []
    rates = [(m.group(1) or m.group(3), m.group(2) or m.group(4)) for m in _PER_TONNE_RE.finditer(body)]
    lines = [f"Chè từ tuổi 4 bón theo sản lượng: {rate}kg {name} cho mỗi tấn chè búp tươi." for rate, name in rates]
    if _NAMED_FERTILISER_RE.search(asked):
        lines = [line for line, (_, name) in zip(lines, rates) if _names_product(asked, name)]
    if lines:
        lines.append("Tài liệu không ghi mức theo diện tích cho chè từ tuổi 4. Bạn cho biết một năm hái được bao nhiêu tấn búp thì tính ra được tổng lượng.")
    return lines


_NAMED_FERTILISER_RE = re.compile(r"\b(?:urê|đạm|lân|kali|hữu cơ|phân chuồng|vi sinh|npk|mgso4)\b")
_RATE_ASKED_RE = re.compile(r"\b(?:bao nhiêu|mấy|lượng)\b(?!\s+(?:lần|đợt|tháng))")
_HEAD_HEIGHT_RE = re.compile(r"\b(?:quá|hơn|vượt|ngang|bằng|tới|đến)\s+(?:cả\s+)?đầu\s+(?:người|mình|tôi)\b")
_SKIFFING_RE = re.compile(
    r"cao hơn (\d+)cm \([^)]*< (\d+)m[^)]*\), trên (\d+)cm \([^)]*> \d+m[^)]*\) tiến hành đốn lửng\. Đốn cao cách mặt đất (\d+ - \d+)cm"
)


_LEAVES_PER_BUD_RE = re.compile(r"\b(?:mấy|bao nhiêu)\s+(?:lá|tôm)\b|\b1\s+tôm\s+(?:mấy|bao nhiêu)\b")
_YEAR3_RE = re.compile(r"hái 1 tôm (\d) lá, chừa lại (\d) lá", re.IGNORECASE)


def plucking_standard(question: str, body: str) -> List[str]:
    """"Hái mấy lá 1 tôm": LLM hay lẫn số lá hái với số lá chừa lại, nên lấy thẳng từ tài liệu."""
    text = question.lower()
    if not (_LEAVES_PER_BUD_RE.search(text) and "tôm" in text and "hái" in text) or "chừa" in text:
        return []
    seasons = _YEAR3_RE.findall(body)
    if len(seasons) != 3 or len({picked for picked, _ in seasons}) != 1:
        return []
    kept = [k for _, k in seasons]
    return [
        f"Chè tuổi 3: hái 1 tôm {seasons[0][0]} lá ở cả ba vụ; chừa lại {kept[0]} lá vụ Xuân, {kept[1]} lá vụ Hè, {kept[2]} lá vụ Thu.",
        "Chè tuổi 1 và 2: tài liệu không ghi số lá, chỉ ghi hái những búp cao trên 60cm so với mặt đất.",
        "Chè từ tuổi 4: hái theo mục hái chè kinh doanh.",
    ]


def head_high_pruning(question: str, body: str) -> List[str]:
    """"Chè cao quá đầu người có nên đốn không": cao như vậy là vượt mọi mức phải đốn lửng; LLM nhỏ hay tráo hai mức."""
    level = _SKIFFING_RE.search(body)
    if level is None or not _HEAD_HEIGHT_RE.search(question.lower()):
        return []
    low, altitude, high, cut = level.groups()
    return [
        f"Nên đốn lửng, vì chè cao ngang hoặc quá đầu người là đã vượt mức quy định: {low}cm ở vùng đất có độ cao dưới {altitude}m, "
        f"{high}cm ở vùng đất có độ cao trên {altitude}m.",
        f"Khi đốn lửng, đốn cao cách mặt đất {cut}cm.",
    ]


DENSITY_CHUNK_ID = "pi_06_giong_che_va_mat_do_trong"
_DENSITY_RE = re.compile(r"\bmật độ\s+(?:trồng|cây|chè)|\btrồng\b.*\bmật độ\b")
_OTHER_PLANT_RE = re.compile(r"\b(?:bóng|muồng|đậu|xen|dặm|dự phòng|phân xanh|sâu|rầy|nhện|bọ)\b")
_UNLISTED_VARIETY_RE = re.compile(r"\bgiống\s+(?!chè|cây|nào|khác|gì|này|đó|thì|là|bao|mấy)\w")
_DENSITY_LINE_RE = re.compile(r"(?:\+ Đối với các ([^:\n]+)|Mật độ trồng):\s*([\d,]+)\s*-\s*([\d,]+)\s*vạn cây/ha")


def _rates_for(body: str, names: List[str]) -> List[Tuple[str, str, str, str]]:
    """Định mức theo hecta của đúng giống hoặc loại phân được hỏi; không hỏi riêng thì lấy hết, ghi rõ vùng áp dụng."""
    rates = []
    for zone in re.split(r"(?=Vùng đất có độ cao)", body):
        place = re.match(r"Vùng đất có độ cao [<>] \d+m", zone)
        found = _PER_HECTARE_RE.findall(zone)
        if place:
            found = [(f"{label.strip(' +-')} ({place.group(0).lower()})", *rest) for label, *rest in found]
        exact = [rate for rate in found if any(name in rate[0].lower() for name in names)]
        if exact:
            return exact
        if place and any(name in zone.lower() for name in names):
            return [rate for rate in found if "khác" in rate[0]] or found  # giống có tên ở vùng này nhưng không có mức riêng
        rates += found
    return rates


def asks_density(text: str) -> bool:
    """Hỏi mật độ trồng hoặc số cây giống của chính cây chè, không phải cây che bóng hay mật độ sâu hại."""
    return bool(_DENSITY_RE.search(text.lower())) and not _OTHER_PLANT_RE.search(text.lower())


def planting_density(question: str, body: str) -> List[str]:
    """
    Mật độ trồng chè theo vùng và giống, chép từ tài liệu. LLM hay xếp nhầm giống vào mức của giống khác. Giống không có
    tên trong tài liệu thì trả về rỗng để LLM nói rõ là không có.
    """
    question = question.lower()
    if not asks_density(question) or "Mật độ trồng" not in body:
        return []
    names = _VARIETY_RE.findall(question)
    if names:
        lines = []
        for name in names:
            rates = _rates_for(body, [name])
            if len(rates) != 1:
                return []
            label, low, high, unit = rates[0]
            written = body[body.lower().index(name):][: len(name)]
            lines.append(f"Giống {written}, {label[label.rindex('(') + 1:-1]}: {low} - {high} {unit}/ha.")
        return lines
    if _UNLISTED_VARIETY_RE.search(question):
        return []
    lines = []
    for zone in re.split(r"(?=Vùng đất có độ cao)", body)[1:]:
        place = re.match(r"Vùng đất có độ cao [<>] \d+m", zone)
        varieties = re.search(r"các giống(?: như)?:\s*(.+)", zone)
        if place is None or varieties is None:
            return []
        names = re.sub(r"\(.*?\)", "", varieties.group(1)).strip(" .…")
        for label, low, high in _DENSITY_LINE_RE.findall(zone):
            group = label.strip() or f"giống {names}"
            lines.append(f"{place.group(0)}, {group}: {low} - {high} vạn cây/ha.")
    return lines


def area_in(text: str) -> str:
    """Diện tích nêu trong câu, giữ nguyên cách viết: "5 sào", "2 ha"."""
    match = _HECTARES_RE.search(text) or _SMALL_AREA_RE.search(text)
    return match.group(0) if match else ""


def all_areas_in(text: str) -> List[str]:
    """Mọi diện tích nêu trong câu theo thứ tự xuất hiện: "2 sào ... và 1 ha" -> ["2 sào", "1 ha"]."""
    found = [*_HECTARES_RE.finditer(text), *_SMALL_AREA_RE.finditer(text)]
    return [m.group(0) for m in sorted(found, key=lambda m: m.start())]


def _areas(question: str) -> List[Tuple[str, float]]:
    """Diện tích nêu trong câu, đổi ra hecta. Sào Bắc Bộ và Trung Bộ khác nhau nên tính cả hai."""
    match = _HECTARES_RE.search(question)
    if match:
        return [(f"{match.group(1)} ha", _value(match.group(1)))]
    match = _SMALL_AREA_RE.search(question)
    if match is None:
        return []
    count, unit = match.group(1), match.group(2).lower()
    if unit == "sào":
        return [(f"{count} sào Bắc Bộ", _value(count) * 0.036), (f"{count} sào Trung Bộ", _value(count) * 0.05)]
    return [(f"{count} công", _value(count) * 0.1)]


def _names_product(question: str, product: str) -> bool:
    """Câu hỏi có gọi tên loại phân này không: "urê", "supe lân", "kali"."""
    question = question.replace("đạm", "urê").replace("cơ bản", " ")  # "kiến thiết cơ bản" không phải phân hữu cơ
    return any(word in question for word in product.lower().split() if word not in ("hay", "đỏ", "clorua"))
