"""
Tiện ích xử lý tiếng Việt dùng chung cho truy xuất, hiểu câu hỏi và kiểm chứng câu trả lời:
- Chuẩn hóa Unicode NFC, vị trí dấu thanh (hoá -> hóa) và đơn vị đo (500 m -> 500m).
- Tách từ, bỏ dấu, lọc từ chức năng.
- Mở rộng từ viết tắt thường gặp khi nhắn tin (ntn, bn, ko...).
- Khôi phục dấu cho câu hỏi gõ không dấu bằng mô hình bigram học từ chính kho tài liệu.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Tuple

TOKEN_RE = re.compile(r"[0-9a-zA-ZÀ-ỹ]+(?:[.,-][0-9a-zA-ZÀ-ỹ]+)*")

# Kiểu đặt dấu cũ -> kiểu mới, chỉ áp dụng khi nguyên âm đứng cuối âm tiết (hoá -> hóa, nhưng toán giữ nguyên)
_TONE_PAIRS = {
    "oá": "óa", "oà": "òa", "oả": "ỏa", "oã": "õa", "oạ": "ọa",
    "oé": "óe", "oè": "òe", "oẻ": "ỏe", "oẽ": "õe", "oẹ": "ọe",
    "uý": "úy", "uỳ": "ùy", "uỷ": "ủy", "uỹ": "ũy", "uỵ": "ụy",
}
_TONE_RE = re.compile(
    r"(?<![qQ])(" + "|".join(_TONE_PAIRS) + r")(?![a-zA-ZÀ-ỹ])", flags=re.IGNORECASE
)
_UNIT_RE = re.compile(r"(?<=\d)\s+(?=(?:mm|cm|km|kg|m|g)\b)")
_PH_RE = re.compile(r"\bpHKCl\b", flags=re.IGNORECASE)

# Từ viết tắt khi nhắn tin. Không đưa vào đây những chữ dễ trùng ký hiệu kỹ thuật (N, P, K, WG, EC...)
SHORTHAND: Dict[str, str] = {
    "ko": "không", "kô": "không", "khg": "không", "hok": "không", "hem": "không",
    "dc": "được", "đc": "được", "ntn": "như thế nào", "ntnao": "như thế nào", "tnao": "thế nào",
    "bn": "bao nhiêu", "bnhieu": "bao nhiêu", "bnhiu": "bao nhiêu", "nhiu": "nhiêu",
    "bgio": "bao giờ", "lm": "làm", "lmj": "làm gì", "j": "gì", "gj": "gì", "z": "vậy",
    "vs": "với", "mk": "mình", "mik": "mình", "mn": "mọi người", "trc": "trước", "nx": "nữa",
    "cx": "cũng", "đag": "đang", "tgian": "thời gian", "đk": "điều kiện", "sd": "sử dụng",
    "ure": "urê", "cf": "cà phê", "cafe": "cà phê", "hecta": "ha", "hécta": "ha", "hec": "ha",
}


# Từ chức năng và từ để hỏi: không mang nội dung kỹ thuật nên không tính vào độ phủ bằng chứng
STOPWORDS = frozenset(
    """
    ai anh ạ à á ấy bác bạn bao bằng bây bên bị biết bởi cả các cách cái cần chắc chỉ chị chiếc cho chú chứ chưa chúng
    có còn cô của cũng cứ dạ do dù đã đang đâu đấy để đến đi đó đối được em gì giúp giùm hay hãy hả hẳn hỏi hoặc
    hơi hơn khi không là lại làm lắm lên lúc luôn mà mấy mình mọi một muốn này nào nãy nay nên nếu nhé nhỉ những như
    nhưng nhiêu nhất nó nói ở ơi phải qua quá ra rất rồi sao sẽ sự ta tại theo thấy thế thì thôi tôi tới trong từ tự
    và vào vậy vẫn về vì việc với vừa xem xin xong hiểu nhờ kiểu
    the a an is are what how to of in for on and or do does can i my it this that when which why
    """.split()
)

# Cụm từ hỏi han hoặc nói về bản thân tài liệu. Từng âm tiết riêng lẻ có thể mang nghĩa (giờ, giá, bảo...)
# nên phải bỏ theo cả cụm thay vì đưa vào danh sách từ chức năng.
_FILLER_RE = re.compile(
    r"\b(?:hướng dẫn|trả lời|giải thích|phân tích|mô tả|cho biết|cho hỏi|cho (?:tôi|mình|em) hỏi|bao giờ|bây giờ|dạng nào|"
    r"phần trăm|(?:trong |theo )?(?:cuốn |quyển )?(?:tài liệu|sổ tay)(?: này)?|(?:ở |tra )?(?:mục|phần) nào|viết tắt|"
    r"bảo (?:tôi|mình|em|là|rằng))\b",
    flags=re.IGNORECASE,
)


def remove_fillers(text: str) -> str:
    """Bỏ các cụm hỏi han không mang nội dung kỹ thuật khỏi câu."""
    return _FILLER_RE.sub(" ", text)


def content_tokens(text: str) -> List[str]:
    """Các âm tiết mang nội dung (bỏ cụm hỏi han, từ chức năng, từ để hỏi và số đứng riêng)."""
    return [
        t
        for t in tokenize_vi(remove_fillers(normalize_vi(text)))
        if t not in STOPWORDS and not t.replace(",", "").replace(".", "").replace("-", "").isdigit()
    ]


# Cách nói thường ngày -> từ dùng trong tài liệu
# (cách nói thường ngày, từ trong tài liệu, lời giải nghĩa cho LLM nếu từ trong tài liệu dễ bị hiểu sai)
_SYNONYMS: Tuple[Tuple[re.Pattern, str, str], ...] = tuple(
    (re.compile(pattern, flags=re.IGNORECASE), target, meaning)
    for pattern, target, meaning in (
        (r"\btrà\b(?!\s+(?:sữa|đá|đào|chanh|tắc))", "chè", ""),
        (r"\b(?:phủ|che|đậy)\s+gốc\b", "tủ gốc", "Trong tài liệu, «tủ» nghĩa là phủ lên mặt đất quanh gốc cây."),
        (r"\bthu\s+hoạch\b", "thu hái", ""),
        (r"\b(?:chỗ|nơi|xưởng|nhà|lò)\s+làm\s+(?:chè|trà)\b", "nơi chế biến chè", "Chỗ làm chè là nơi chế biến chè."),
        (r"\băn\s+(?:vào\s+)?(?:ban\s+)?đêm\b", "ban đêm ăn", "Ăn đêm là ban đêm mới ra ăn, ban ngày nằm im không hoạt động."),
        (
            r"\bchè\s+(?:đã\s+)?già(?:\s+cỗi)?\b(?=.*\b(?:cứu|phục hồi|cải tạo|làm sao|làm gì|xử lý)\b)",
            "chè già cỗi năng suất giảm đốn trẻ lại",
            "Với nương chè già, năng suất giảm, tài liệu nói ở mục đốn chè: đốn đau, đốn trẻ lại hoặc trồng chu kỳ mới.",
        ),
        (r"\b(?:cây\s+)?chè\s+con\b", "cây giống chè con", ""),
        (
            r"(?<!dự phòng )\b(?:(?:cần|mua|tốn|hết|trồng)\s+(?:được\s+|khoảng\s+)*)?(?:bao\s+nhiêu|mấy)\s+(?:(?:vạn|nghìn|ngàn)\s+)?"
            r"(?:(?:cây|bầu)\s+(?:(?:cây\s+)?giống|con|chè)(?:\s+(?:chè|giống|con))*|(?<=vạn )cây|(?<=nghìn )cây|(?<=ngàn )cây)\b",
            "cần bao nhiêu cây, mật độ trồng, giống chè",
            "Số cây giống cần mua tính theo mật độ trồng.",
        ),
        (r"\bxịt\b", "phun", ""),
        (
            r"\b(trồng|chè)\s+(?:được\s+|đã\s+)?([1-9])\s+năm(?:\s+tuổi)?\b(?!\s+(?:(?:một|1|mấy|bao nhiêu)\s+lần|đầu\b))",
            r"\1 chè tuổi \2",
            "Chè trồng được mấy năm thì tài liệu gọi là chè tuổi mấy.",
        ),
        (
            r"\bchè\s+(?:mới\s+trồng\s+)?(?:trong\s+)?năm\s+(?:đầu(?:\s+tiên)?|thứ\s+(?:nhất|1))\b",
            "chè tuổi 1",
            "Chè năm đầu là chè tuổi 1.",
        ),
        (r"\btrồng\s+(?:từ\s+)?năm\s+ngoái\b", "trồng chè tuổi 1", "Chè trồng năm ngoái là chè tuổi 1."),
        (r"(?<=\d)\s*tiếng\b(?!\s+(?:anh|việt))", " giờ", ""),
        (r"\b(mấy|bao nhiêu|vài|nửa)\s+tiếng\b(?!\s+(?:anh|việt))", r"\1 giờ", ""),
        (r"\bxanh\s+(?:dương|da trời|lam)\b", "xanh nước biển", "Tài liệu gọi màu này là «xanh nước biển»."),
        (r"\bthuốc\s+(?:trừ\s+)?cỏ\b", "diệt cỏ dại", ""),
        (r"\btrồng\b(?=.*\b(?:mùa|vụ)\s+(?:nào|gì)\b)", "thời vụ trồng", ""),
        (
            r"\b(đọt|ngọn)\s+(?:búp\s+)?(chè|non)\b",
            r"\1 búp \2",
            "Đọt chè, ngọn chè là búp và lá non ở đầu cành, không phải cành.",
        ),
        (
            r"\b(?:cháy\s+)?(?:như\s+(?:bị\s+)?(?:hơ\s+)?lửa(?:\s+(?:táp|đốt|thiêu))?|(?:bị\s+)?lửa\s+(?:táp|thiêu)|đen\s+thui|thui\s+đen)\b",
            "cháy thui đen",
            "Như lửa táp, đen thui nghĩa là bị cháy đen.",
        ),
        (
            r"\b(?:sống|bám|tụ|tụ tập)\s+(?:thành|theo)\s+(?:từng\s+)?(?:nhóm|bầy|đàn|đám|cụm)\b",
            "sống quần tụ",
            "«Quần tụ» trong tài liệu nghĩa là tụ lại sống thành nhóm.",
        ),
    )
)


def apply_synonyms(text: str) -> str:
    """Thay cách nói thường ngày bằng từ dùng trong tài liệu (trà -> chè, phủ gốc -> tủ gốc...)."""
    for pattern, target, _ in _SYNONYMS:
        text = pattern.sub(target, text)
    return text


def term_meanings(text: str) -> List[str]:
    """Lời giải nghĩa những từ chuyên môn mà câu hỏi đang nói bằng cách nói thường ngày."""
    return [meaning for pattern, _, meaning in _SYNONYMS if meaning and pattern.search(text)]


def fix_case(text: str) -> str:
    """"tÔi lÀ hoÀNG" -> "tôi là hoàng". Chữ viết hoa toàn bộ, viết hoa đầu từ và tên thuốc không dấu được giữ nguyên."""

    def fix(match: re.Match) -> str:
        word = match.group(0)
        is_mixed = word.isalpha() and not word.islower() and not word.isupper() and word != word.capitalize()
        is_brand = word.isascii() and (word[0].isupper() or len(word) == 2)  # MapWinner, SuperTox, pH
        return word.lower() if is_mixed and not is_brand else word

    return re.sub(r"[^\W_]+", fix, unicodedata.normalize("NFC", text))


def normalize_vi(text: str) -> str:
    """Đưa văn bản về dạng thống nhất để so khớp: NFC, vị trí dấu thanh, khoảng trắng, đơn vị đo."""
    if not text:
        return ""
    out = unicodedata.normalize("NFC", text)

    def _fix(match: re.Match) -> str:
        raw = match.group(1)
        fixed = _TONE_PAIRS[raw.lower()]
        return fixed.upper() if raw.isupper() else fixed

    out = _TONE_RE.sub(_fix, out)
    out = _PH_RE.sub("pH KCl", out)
    return _UNIT_RE.sub("", out)


# "7.1." đứng đầu dòng là số mục, không phải một câu
_SECTION_NUMBER_RE = re.compile(r"\d+(?:\.\d+)*\.")
_SENTENCE_BREAK_RE = re.compile(r"(?<=[.!?…])((?:\s*\[\d{1,2}\])*)\s+(?=[\"“«(*]*(\w))")


def split_sentences(text: str) -> List[str]:
    """Tách câu. Số trích dẫn đứng sau dấu chấm đi cùng câu trước; câu mới phải bắt đầu bằng chữ hoa hoặc chữ số."""
    parts: List[str] = []
    start = 0
    for match in _SENTENCE_BREAK_RE.finditer(text):
        if match.group(2).islower() or _SECTION_NUMBER_RE.fullmatch(text[start : match.start()].strip()):
            continue
        parts.append(text[start : match.end(1)].strip())
        start = match.end()
    parts.append(text[start:].strip())
    return [p for p in parts if p]


def strip_accents(text: str) -> str:
    """Bỏ dấu tiếng Việt (kể cả đ/Đ -> d/D) để hỗ trợ truy vấn không dấu."""
    replaced = text.replace("đ", "d").replace("Đ", "D")
    normalized = unicodedata.normalize("NFD", replaced)
    return "".join(ch for ch in normalized if unicodedata.category(ch) != "Mn")


def has_diacritics(text: str) -> bool:
    """True nếu văn bản có ít nhất một ký tự mang dấu tiếng Việt."""
    return strip_accents(text) != unicodedata.normalize("NFC", text)


def tokenize_vi(text: str, fold_accents: bool = False) -> List[str]:
    """Tách từ tiếng Việt/Anh/tên khoa học và giữ nguyên mã nồng độ thuốc (25wg, 3.6ec...)."""
    if not text:
        return []
    processed = normalize_vi(text)
    if fold_accents:
        processed = strip_accents(processed)
    return TOKEN_RE.findall(processed.lower())


def search_tokens(text: str) -> List[str]:
    """Âm tiết dùng cho BM25: bỏ cụm hỏi han và từ chức năng. Câu chỉ toàn từ chức năng thì giữ nguyên."""
    kept = [t for t in tokenize_vi(remove_fillers(normalize_vi(text))) if t not in STOPWORDS]
    return kept or tokenize_vi(text)


def expand_shorthand(text: str) -> str:
    """Mở rộng từ viết tắt khi nhắn tin, giữ nguyên phần còn lại của câu."""

    def _sub(match: re.Match) -> str:
        word = match.group(0)
        # Chữ viết hoa toàn bộ thường là ký hiệu kỹ thuật (EC, SC, DC...), không phải viết tắt
        if word.isupper():
            return word
        return SHORTHAND.get(word.lower(), word)

    expanded = re.sub(r"[0-9a-zA-ZÀ-ỹ]+", _sub, unicodedata.normalize("NFC", text))
    # "được k" là "được không"; chữ k đứng nơi khác có thể là kali
    return re.sub(r"\b(được|duoc|chưa|chua)\s+k\b", r"\1 không", expanded, flags=re.IGNORECASE)


# Mẫu câu hỏi thông dụng để mô hình khôi phục dấu biết cả những từ không có trong sách kỹ thuật
_COMMON_PHRASES: Tuple[str, ...] = (
    "là gì", "là con gì", "là bệnh gì", "bệnh gì", "con gì", "cái gì", "làm gì", "thuốc gì", "dùng thuốc gì",
    "phun thuốc gì", "thế nào", "như thế nào", "làm thế nào", "ra sao", "làm sao", "phải làm sao", "vì sao",
    "tại sao", "bao nhiêu", "bao nhiêu cây", "bao nhiêu phân", "bao nhiêu tấn", "bao lâu", "bao giờ", "khi nào",
    "lúc nào", "tháng mấy", "tháng nào", "vào tháng nào", "mùa nào", "mấy con", "mấy lần", "mấy tháng", "mấy lá",
    "mấy tấn", "mấy phút", "mấy giờ", "ở đâu", "chỗ nào", "loại nào", "cây nào", "giống nào", "có không",
    "được không", "có được không", "có nên không", "có cần không", "phải không", "không", "có phải", "có bị",
    "có vòng", "có nên", "có cần", "cần làm gì", "nên làm gì", "bị bệnh", "bị sâu", "bị vàng", "bị héo", "bị thối",
    "bị cháy", "bị rụng", "bị cong", "cách trị", "trị thế nào", "chữa thế nào", "chữa bệnh", "xử lý", "xử lý ra sao",
    "cách xử lý", "phòng trừ", "cách phòng trừ", "phòng bệnh", "triệu chứng", "dấu hiệu", "nguyên nhân", "biểu hiện",
    "búp chè bị quăn", "lá bị quăn", "bị quăn búp", "quăn queo", "buổi trưa", "giờ trưa", "trưa nắng", "trưa được không",
    "gây hại", "tác hại", "cách làm", "cách trồng", "cách bón", "cách hái", "cách pha", "cách phun", "cách tưới",
    "bón phân", "tưới nước", "hướng dẫn", "cho hỏi", "cho tôi hỏi", "cho mình hỏi", "giúp tôi", "giúp mình", "tôi",
    "mình", "bạn", "của tôi", "nhà tôi", "nhà mình", "vườn nhà tôi", "xin chào", "chào bạn", "cảm ơn", "cảm ơn bạn",
    "hôm nay", "bây giờ", "hiện nay", "năm nay", "tháng này", "tuần sau", "ngày mai", "giá", "giá bao nhiêu",
    "mua ở đâu", "bán ở đâu", "thời tiết", "cây chè", "lá chè", "búp chè", "nương chè", "vườn chè", "đồi chè",
    "trồng chè", "hái chè", "đốn chè", "chè bị", "lá bị", "cây bị", "trên lá", "dưới lá", "mặt lá", "mép lá",
    "chè con", "chè non", "chè già", "chè khô", "chè tươi", "chè xanh", "bảo quản chè", "sao chè", "vò chè",
    "phân biệt", "khác nhau", "giống nhau", "so với", "hay là", "thì sao", "còn", "thế còn", "vậy còn", "nó", "này",
    "đó", "kia", "bệnh này", "bệnh đó", "loại này", "con này", "cái này", "bị gì", "do đâu", "để làm gì", "nên", "cần",
    "phải", "đang", "đã", "sẽ", "rồi", "với", "và", "hoặc", "thì", "mà", "nhưng", "nếu", "khi", "sau khi", "trước khi",
    "trong", "ngoài", "trên", "dưới", "giữa", "đầu", "cuối", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám",
    "chín", "mười", "nhiều", "ít", "hơn", "nhất", "quá", "rất", "lắm", "tốt", "xấu", "nhanh", "chậm", "đúng", "sai",
    "người", "nông dân", "nước", "đất", "nắng", "mưa", "gió", "rét", "nóng", "lạnh", "sáng", "chiều", "tối", "đêm",
    "chưa", "chưa có", "tôi chưa", "muốn", "tôi muốn", "mình muốn", "muốn biết", "muốn hỏi", "biết", "không biết",
    "mua", "nên mua", "gần", "gần nhất", "tốt nhất", "mới nhất", "nhiều nhất", "đang bị", "hiện đang", "hãy", "dùng",
    "có dùng", "nên dùng", "dùng cho", "trong tài liệu", "phần trăm", "bao nhiêu phần trăm", "là bao nhiêu", "là do",
    "là của", "thuộc loại", "mấy ngày", "mấy cm", "mấy mét", "vị trí", "chỗ", "thấy", "tôi thấy", "mình thấy",
    "điện thoại", "số điện thoại", "dự báo", "thời tiết hôm nay", "giá chè", "giá phân", "giá vàng", "bảng giá",
    "sáng nay", "chiều nay", "tối nay", "tối qua", "hôm qua", "vụ tới", "năm ngoái", "viết", "kể chuyện", "bài thơ",
    "tính tổng", "hàm", "đặt cây", "đặt bầu", "đạt chuẩn", "đạt bao nhiêu", "đổi màu", "thay đổi", "chuyển màu",
    "mất bao lâu", "mất màu", "chắc chắn", "đảm bảo", "có phải là", "hay là do", "dễ bị", "hay bị", "lây lan",
    "nấu", "nấu ăn", "nấu phở", "phở bò", "món ăn", "nấu cơm", "bánh mì", "bóng đá", "thủ đô", "nước pháp", "vô địch",
    "cây con", "cây giống", "chọn đất", "chọn giống", "cỏ dại", "làm cỏ", "tủ gốc", "sâu bệnh", "sâu hại", "sâu gì",
    "nào dễ gặp", "gì dễ gặp", "dễ mắc bệnh gì", "hay gặp", "thường gặp", "những bệnh", "những loại sâu", "ở việt nam",
    "nước ta", "sâu nào hại chè", "bệnh nào hại chè", "lá chè có", "để tủ gốc", "để che bóng", "để ngừa", "để tối đa",
    "mấy tạ", "máy hái chè", "viết tắt", "để phòng bệnh", "gì để phòng",
    # Cách nhà nông tả dấu hiệu trên cây, sách kỹ thuật không viết theo lối này
    "đọt chè", "đọt chè non", "đọt non", "ngọn chè", "ngọn chè non", "ngọn non", "cháy đọt", "cháy lá", "cháy búp",
    "cháy đen", "cháy khô", "cháy như", "cháy như bị lửa táp", "lửa táp", "như lửa đốt", "như bị", "đen thui",
    "đen thui quéo lại", "quéo lại", "quéo đen", "quăn lại", "lửa táp là bị gì",
    "tập tính", "ngon nhất", "có lãi không",
)


class AccentRestorer:
    """
    Khôi phục dấu bằng mô hình bigram + Viterbi, học từ kho tài liệu và danh sách mẫu câu hỏi.
    Chỉ dùng làm tín hiệu bổ trợ: câu gốc của người dùng luôn được giữ lại song song.
    """

    _START = "<s>"

    def __init__(self, texts: Iterable[str]) -> None:
        self._unigram: Counter[str] = Counter()
        self._bigram: Counter[Tuple[str, str]] = Counter()
        self._starts = 0
        self._forms: Dict[str, set] = defaultdict(set)
        for text in texts:
            for line in text.splitlines():
                self._learn(line, weight=1)
        for phrase in _COMMON_PHRASES:
            self._learn(phrase, weight=2)
        self._total = max(1, sum(self._unigram.values()))

    def _learn(self, text: str, weight: int) -> None:
        tokens = tokenize_vi(text)
        for tok in tokens:
            self._unigram[tok] += weight
            self._forms[strip_accents(tok)].add(tok)
        # Ký hiệu đầu câu giúp phân biệt "Hái chè..." (hay đứng đầu câu) với "...hại chè"
        for a, b in zip([self._START, *tokens], tokens):
            self._bigram[(a, b)] += weight
        if tokens:
            self._starts += weight

    def _transition(self, prev: str, token: str) -> float:
        # Nội suy bigram với unigram để cặp chưa gặp vẫn có xác suất dương
        seen = self._starts if prev == self._START else self._unigram[prev]
        bigram = self._bigram[(prev, token)] / max(1, seen)
        unigram = (self._unigram[token] + 0.1) / self._total
        return math.log(0.55 * bigram + 0.45 * unigram)

    def restore(self, text: str) -> str:
        """Trả về câu đã khôi phục dấu. Câu có dấu sẵn hoặc câu tiếng Anh được giữ nguyên."""
        if has_diacritics(text):
            return text
        tokens = tokenize_vi(text)
        if not tokens:
            return text
        known = sum(1 for t in tokens if t in self._forms or any(ch.isdigit() for ch in t))
        if known / len(tokens) < 0.6:
            return text

        lattice: List[List[str]] = [sorted(self._forms.get(t, {t})) for t in tokens]
        best: List[Dict[str, Tuple[float, str]]] = [
            {cand: (self._transition(self._START, cand), "") for cand in lattice[0]}
        ]
        for idx in range(1, len(tokens)):
            column: Dict[str, Tuple[float, str]] = {}
            for cand in lattice[idx]:
                score, prev = max(
                    (best[idx - 1][p][0] + self._transition(p, cand), p) for p in lattice[idx - 1]
                )
                column[cand] = (score, prev)
            best.append(column)

        last = max(best[-1], key=lambda c: best[-1][c][0])
        path = [last]
        for idx in range(len(tokens) - 1, 0, -1):
            path.append(best[idx][path[-1]][1])
        return " ".join(reversed(path))
