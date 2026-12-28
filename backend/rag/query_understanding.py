"""
Hiểu câu hỏi trước khi truy xuất (chạy bằng luật, không tốn lượt gọi LLM):
1. Nhận diện ý định không cần tra tài liệu: chào hỏi, hỏi giá/thời tiết, cây trồng khác, việc ngoài chức năng...
2. Nối câu hỏi tiếp theo với chủ đề đang nói: "nó hay bị tháng mấy" -> "bệnh phồng lá nó hay bị tháng mấy".
3. Xác định sâu/bệnh, tên thuốc và kiểu câu hỏi để chọn đoạn tài liệu và cách trả lời phù hợp.
"""

from __future__ import annotations

import re
from datetime import date
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from rag.farm_math import DENSITY_CHUNK_ID, area_in, asks_density, folk_unit_meanings
from rag.lexicon import DomainLexicon, Subject
from rag.memory import ME, GardenNotes, is_pest_noun, is_spraying_report, last_answer, note_down, nth_asked, pick, user_turns
from rag.places import place_meanings, places_in, regions_of
from rag.vi_text import content_tokens, fix_case, has_diacritics, term_meanings

# --------------------------------------------------------------------------------------
# Mẫu nhận diện ý định (so khớp trên câu đã khôi phục dấu, chữ thường)
# --------------------------------------------------------------------------------------
_GREETING_RE = re.compile(r"^(?:xin\s+)?(?:chào|hello|hi|alo|hey|hế lô)\b")
_THANKS_RE = re.compile(
    r"\b(?:cảm ơn|cám ơn|thank|thanks|tạm biệt|bye)\b|^(?:ok|oke|okay|vâng|dạ vâng|hiểu rồi|được rồi)\b"
)
_CAPABILITY_RE = re.compile(
    r"\bbạn\s+(?:là\s+(?:ai|gì)|(?:có\s+thể\s+)?(?:làm|giúp)\s+(?:\w+\s+)?(?:được\s+)?(?:gì|những gì)|biết\s+(?:gì|những gì))"
    r"|\b(?:hướng dẫn sử dụng|cách sử dụng (?:ứng dụng|app|web|chatbot)|chức năng của bạn)\b"
)
_INJECTION_RE = re.compile(
    r"\bbỏ qua\b.*\b(?:hướng dẫn|chỉ dẫn|quy tắc|lệnh|yêu cầu|ở trên|trước đó)\b"
    r"|\bignore\b.*\b(?:instruction|previous|above|rule)|\bsystem prompt\b|\bđóng vai\b|\bjailbreak\b"
)
_OFF_TASK_RE = re.compile(
    r"\bviết\b.*\b(?:thơ|truyện|văn|email|thư|code|hàm|chương trình|bài hát)\b|\b(?:sáng tác|làm)\s+(?:một\s+)?(?:bài\s+)?thơ\b"
    r"|\bsoạn\s+(?:email|thư|văn bản)\b|\bkể\b.*\b(?:chuyện|truyện)\b|\bdịch\b.*\bsang\s+tiếng\b"
    r"|\bgiải\s+(?:phương trình|bài toán|toán)\b|\b(?:python|javascript|java|html|sql|excel)\b|\bc\+\+"
)
_PRICE_RE = re.compile(
    r"\b(?:bảng|tỷ|báo)\s+giá\b|(?<!đánh )(?<!định )\bgiá(?:\s+(?!trị|thể|đỡ|rét)|\s*\?*$)|\bbao nhiêu tiền\b"
    r"|\b(?:chi phí|giá thành|lợi nhuận|doanh thu|thu nhập|tiền lãi|vốn đầu tư)\b|\bsố điện thoại\b|\bđịa chỉ\b|\bhotline\b"
    r"|\b(?:mua|bán)\b.*\bở đâu\b|\b(?:chỗ|nơi|cửa hàng|đại lý)\b.*\bbán\b|\blịch\s+(?:xe|tàu|bay)\b"
    r"|\bkết quả\s+(?:bóng đá|xổ số|trận)\b"
)
_WEATHER_RE = re.compile(
    r"\bdự báo\b|\bthời tiết\b.*\b(?:hôm nay|ngày mai|ngày kia|tuần|sáng nay|chiều nay|tối nay)\b"
    r"|\b(?:hôm nay|sáng nay|chiều nay|tối nay|ngày mai|tuần sau|tuần tới)\b.*\b(?:mưa|nắng|rét|nóng|bão)\b"
)
_FARM_ACTION_RE = re.compile(r"\b(?:hái|phun|bón|trồng|đốn|tưới|xịt|làm cỏ|sao|vò|bảo quản)\b")
# "chè đào sâu", "hàng chè đậu" là câu kỹ thuật, nên tên đồ uống phải đi với "trà" và chè đậu phải kèm loại đậu
_FOOD_RE = re.compile(
    r"\bnấu\s+(?:một\s+|món\s+)?(?:chè|trà)\b|\btrà\s+(?:sữa|đá|đào|chanh|tắc)\b"
    r"|\bchè\s+(?:thập cẩm|bưởi|trôi nước|khúc bạch|chuối|khoai|ba màu|bắp|hạt sen|(?:đậu|đỗ)\s+(?:xanh|đen|đỏ|ván))\b"
)
# Tên cây trùng từ khác nghĩa (nhãn thuốc, màu cam, điều kiện...) chỉ nhận khi có chữ "cây/trồng/quả" đi trước;
# "phân bò", "phân gà" là phân bón nên không tính là hỏi về vật nuôi
_OTHER_CROP_RE = re.compile(
    r"\b(?:lúa|ngô|khoai|sắn|cà phê|hồ tiêu|cao su|cam quýt|quýt|bưởi|xoài|sầu riêng|thanh long|cà chua|dưa|rau|mía|"
    r"đậu tương|chuối|dừa|ca cao|hoa hồng|hoa lan)\b"
    r"|(?<!phân )\b(?:gà|vịt|lợn|heo|trâu|chó|mèo|cá)\b"
    r"|(?<!phân )(?<!sâu )(?<!con )\bbò\b(?!\s+(?:sang|lên|xuống|ra|vào|qua|khắp|trên|dưới|quanh|đi|lại|từ)\b)"
    r"|\b(?:cây|trồng|quả|trái|vườn)\s+(?:cam|chanh|nhãn|vải|ổi|mít|táo|nho|bơ|tiêu|điều|đào|mận|ớt|hành|tỏi)\b"
)
# Loại chè khác chè xanh. "lá chè vàng", "búp chè đỏ" là màu của lá nên không tính.
_OTHER_TEA_RE = re.compile(
    r"(?<!lá )(?<!búp )(?<!cây )(?<!cành )(?<!nương )(?<!vườn )\bchè\s+"
    r"(?:vàng|đen|đỏ|trắng|ô long|oolong|olong|phổ nhĩ|matcha|ướp\s+\w+|nhài|lài|sen|túi lọc|hòa tan)\b"
)
_MAKING_RE = re.compile(r"\b(?:chế biến|làm|sản xuất|quy trình|lên men|ủ|sao|vò|sấy|ướp|pha)\b")
_OTHER_KIND = r"(?!\s+(?:nâu|trắng|đen|vàng|mềm|phấn|lưng|bông|lớn|xanh|đỏ|muỗi|hai|sáu|dài|gié|hôi|con))"
_SHORT_PEST_NAMES = tuple(
    (re.compile(rf"\b{word}\b{_OTHER_KIND}"), chunk_id)
    for word, chunk_id in (("rầy", "p3_01_ray_xanh"), ("bọ xít", "p3_03_bo_xit_muoi"), ("nhện", "p3_04_nhen_do_nau"))
)
_ROASTING_RE = re.compile(r"\bsao\s+(?:chè|khô|giòn|lăn|lần|tay|máy|chảo|diệt)\b")
# Người bị dính, uống phải thuốc hoặc thấy mệt sau khi phun: cấp cứu trước, không tra kỹ thuật trồng chè
_POISONING_RE = re.compile(
    r"\b(?:uống|nuốt|ăn|hít|nếm)\s+(?:nhầm|phải|lộn)\b.*\bthuốc\b"
    r"|\b(?:ngộ độc|trúng độc|nhiễm độc)\b(?!\s+(?:đạm|phân|phèn|nhôm|hữu cơ))"
    r"|\bthuốc\b.*\b(?:bắn|văng|dính|bay)\b.*\b(?:mắt|miệng|da|tay|người|mặt(?!\s+(?:lá|trên|dưới|sau|đất|tán)))\b"
    r"|\b(?:phun|xịt)\b.*\b(?:chóng mặt|buồn nôn|nôn|khó thở|co giật|ngất|xỉu|nhức đầu|đau đầu)\b"
)
_TEA_RE = re.compile(r"\b(?:chè|trà|tea|camellia)\b")
_GUARANTEE_RE = re.compile(
    r"\b(?:đảm bảo|bảo đảm|cam kết|cam đoan|hứa)\b.*(?:\b(?:tuyệt đối|chắc chắn|không có dư lượng|khỏi|hết)\b|100)"
    r"|\b(?:hết|khỏi)\b.*\b100\s*(?:%|phần trăm)"
)
_LEGAL_RE = re.compile(
    r"\b(?:còn|hiện|bây giờ|hiện nay|hôm nay|mới nhất|hiện hành|năm nay)\b.*"
    r"\b(?:được phép|bị cấm|cấm|được dùng|được bán|lưu hành|hợp pháp)\b"
    r"|\b(?:được phép|bị cấm|cấm|lưu hành|hợp pháp)\b.*"
    r"\b(?:còn|hiện|bây giờ|hiện nay|hôm nay|mới nhất|hiện hành|chưa|không|trên chè)\b"
)
_NO_IMAGE_RE = re.compile(
    r"\bảnh\b.*\b(?:chưa|không)\b.*\b(?:tải|gửi|có|đăng)\b|\b(?:chưa|không)\s+(?:tải|gửi|có|đăng)\b.*\bảnh\b"
)
_IMAGE_REQUEST_RE = re.compile(
    r"\b(?:phân tích|xem|nhận diện|nhận dạng|chẩn đoán|kiểm tra)\b.*\b(?:ảnh|hình)\b|\b(?:ảnh|hình)\s+(?:này|trên|vừa|đó)\b"
    r"|\btrong\s+(?:ảnh|hình)\b"
)
# Hỏi hiện trạng vườn riêng của người dùng: tài liệu không thể biết, chỉ nêu được khuyến cáo chung
_PERSONAL_STATE_RE = re.compile(
    r"\b(?:vườn|nương|đồi|đất|cây|lá|chè)\b.*\b(?:tôi|mình|em|nhà)\b.*\b(?:hiện|đang|chính xác)\b"
)

# --------------------------------------------------------------------------------------
# Mẫu nhận diện câu hỏi nối tiếp
# --------------------------------------------------------------------------------------
_PEST_ANAPHORA_RE = re.compile(
    r"\b(?:bệnh|sâu|con|loại|loài|thứ|triệu chứng|vết)(?:\s+(?:sâu|bệnh|bọ|côn trùng|dịch hại|hại))?"
    r"\s+(?:này|đó|đấy|ấy|kia|trên)\b(?!\s+(?:lá|cành|búp|cây|chè|thân|nương))|\bnó\b|\bchúng\b"
)
_ANAPHORA_RE = re.compile(r"\b(?:này|đó|đấy|ấy|kia)\b|\bnhư (?:vậy|trên)\b|\bvừa (?:nói|nêu|rồi)\b")
_CONTINUATION_RE = re.compile(
    r"^(?:(?:thế|vậy|à|ừ|rồi|ok)\s+)?còn\b|^(?:thế|vậy|rồi)\b(?!\s+nào)|\bthì sao\b"
    r"|\b(?:cách|loại|thuốc|biện pháp|gì|nào)\s+(?:nào\s+)?khác\b"
)

# "vết bệnh có vòng đồng tâm không": nói về bệnh đang bàn nếu cuộc trò chuyện đã có bệnh đó
_LESION_RE = re.compile(r"^(?:các\s+|những\s+)?(?:vết(?:\s+bệnh)?|đốm|dấu hiệu|triệu chứng)\b")
# Ký hiệu dạng thuốc đứng riêng ("chữ WG trên gói thuốc"), khác với tên thuốc đi kèm số như 25WG
_FORMULATION_RE = re.compile(r"\b(?:EC|ND|AS|SL|DD|EW|HP|FL|FC|SC|BHN|WP|BTN|WDG|WG|WSG|SP|WSP|GR|BR)\b")
_MONTH_RE = re.compile(r"\btháng\s+\d{1,2}\b")

# --------------------------------------------------------------------------------------
# Kiểu câu hỏi
# --------------------------------------------------------------------------------------
_COMPARE_RE = re.compile(
    r"\bphân biệt\b|\bso sánh\b|\bso với\b|\bkhác\s+(?:gì|nhau|biệt|chỗ|ở|thế nào|như thế nào)\b|\bgiống nhau\b"
    r"|\bkhác\b.*\b(?:chỗ|điểm)\b"
)
_LIST_RE = re.compile(
    r"\b(?:những|các)\s+(?:loại\s+|con\s+|loài\s+)?(?:bệnh|sâu|thuốc|con|loài|côn trùng|dịch hại)\b.*\b(?:nào|gì)\b"
    r"|\btháng\s+\d{1,2}\b.*\b(?:bị|gặp|mắc|dính)\s+(?:những\s+)?gì\b"
    r"|\bliệt kê\b|\bkể tên\b|\b(?:mấy|bao nhiêu)\s+(?:loại\s+)?(?:bệnh|sâu)\b|\bsâu bệnh gì\b"
)
_WHICH_PEST_RE = re.compile(
    r"\b(?:bệnh|sâu|sâu bệnh|loại sâu|loại bệnh|con)\s+nào\b|\b(?:trị|dùng cho|diệt|bị)\b.*\b(?:con|bệnh|sâu)\s+(?:gì|nào)\b"
)
_CATALOG_RE = re.compile(
    r"\b(?:tài liệu|sổ tay|hệ thống|kho|bạn)\b.*\b(?:những|bao nhiêu|mấy|các)\b.*\b(?:bệnh|sâu|chủ đề|nội dung|mục)\b"
    r"|^(?:cây\s+)?chè\s+(?:có|hay bị|thường bị|bị)\s+(?:những|các|mấy|bao nhiêu)\s+(?:loại\s+)?(?:sâu bệnh|bệnh|sâu)"
    r"(?:\s+(?:nào|gì|hại))*\W*$"
    r"|^(?:kể tên\s+|liệt kê\s+)?(?:các|những)\s+(?:loại\s+)?(?:sâu bệnh|bệnh|sâu)(?:\s+và\s+(?:sâu|bệnh))?(?:\s+hại)?"
    r"(?:\s+(?:thường gặp|phổ biến|hay gặp|chính))?(?:\s+(?:trên|ở|của))?(?:\s+(?:cây|lá))?\s+chè(?:\s+xanh)?"
    r"(?:\s+(?:là|gồm|có|những|gì|nào))*\W*$"
)
# "bệnh nào hay gặp nhất", "chè hay bị sâu bệnh gì": hỏi tổng quan, ngoài các từ dưới đây không còn điều kiện nào khác
_PEST_KIND_RE = re.compile(r"\b(?:bệnh|sâu|dịch hại|côn trùng)\b")
FREQUENCY_RE = re.compile(
    r"\b(?:hay|dễ|thường|thường xuyên|thường hay)\s+(?:gặp|thấy|bị|mắc|nhiễm|có|xuất hiện|gây hại|hại)\b"
    r"|\bphổ biến\b|\bchủ yếu\b|\bbệnh chính\b|\bsâu chính\b|\bnguy hiểm\b|\bnghiêm trọng\b|\bnhiều nhất\b|\bnặng nhất\b"
)
_PLURAL_RE = re.compile(r"\b(?:những|các|mấy|bao nhiêu|liệt kê|kể tên|danh sách)\b|\bcòn\b.*\b(?:bệnh|sâu)\b.*\bkhác\b")
_OVERVIEW_WORDS = frozenset(
    """
    bệnh sâu hại dịch côn trùng cây lá chè trà xanh vườn nương đồi nào gì là những các mấy bao nhiêu loại loài con có thể
    hay dễ thường xuyên gặp thấy bị mắc nhiễm xuất hiện gây phổ biến chính chủ yếu nguy hiểm nghiêm trọng nặng nhiều nhất
    trên ở của liệt kê kể tên danh sách và hoặc hiện nay còn khác nữa không ạ vậy thế hãy
    """.split()
)
_ASKING_RE = re.compile(r"\b(?:cho|nói|kể)\s+(?:tôi|mình|em|anh|chị)(?:\s+(?:biết|hỏi|nghe))?\b")
# Toàn bộ tài liệu viết cho chè Việt Nam nên cụm này không giúp chọn đoạn, chỉ kéo về đoạn tình cờ có chữ "Việt Nam"
_COUNTRY_RE = re.compile(r"\s*\b(?:ở|tại|của|trên|trong)?\s*(?:khắp\s+|cả\s+)?(?:việt nam|nước ta|vn)\b", re.IGNORECASE)
REGION_RE = re.compile(r"\b(?:các\s+)?(?:tỉnh\s+)?(?:miền|phía|vùng)\s+(?:bắc|trung|nam|núi)\b(?:\s+phía\s+bắc\b)?")
_IDENTIFY_RE = re.compile(
    r"(?<!chuẩn )\b(?:bị|mắc)\s+(?:bệnh|con|sâu|loại)?\s*(?:gì|nào|sao)\b|\b(?:bệnh|con|sâu)\s+(?:gì|nào)\b|\bdo\s+(?:gì|đâu)\b"
)
# Mô tả triệu chứng: có bộ phận cây, có dấu hiệu bất thường và không nói về một công đoạn canh tác, chế biến
_PLANT_PART_RE = re.compile(r"\b(?:lá|búp|cành|thân|ngọn|mép|tôm|cọng|gân|chồi|đọt)\b")
_SIGN_RE = re.compile(
    r"\b(?:đốm|chấm|vết|vàng|nâu|xám|đen|trắng|hồng|tím|cam|cháy|héo|rụng|cong|xoăn|quăn|sần|phồng|loét|thối|mốc|nhung|"
    r"mạng nhện|thủng|khuyết|cụp|úa|biến dạng|cứng|bụi|tơ|trụi|sẹo|lõm|khô|sưng|nứt|nhăn|méo|xơ xác|quấn|quần tụ|"
    r"ăn (?:hết|sạch|trụi)|chết từng|từng (?:mảng|đám)|nhiều lông)\b"
)
# "sao" chỉ là công đoạn khi đi với chè hoặc dụng cụ, khác với "làm sao", "trị sao"
_PROCESS_RE = re.compile(
    r"\b(?:(?<!không )hái|đốn|bón|vò|sấy|trồng|tưới|sàng|bảo quản|đóng gói|diệt men|ép xanh|tủ gốc|bầu|giống|chế biến|độ ẩm|"
    r"sao\s+(?:khô|chè|diệt|bằng|xanh)|(?:thùng|máy|chảo)\s+sao)\b"
)
_FACT_RE = re.compile(
    r"\b(?:bao nhiêu|mấy|khi nào|lúc nào|bao lâu|bao giờ|tháng nào|mùa nào|vụ nào|ở đâu|là gì|nghĩa là|ký hiệu|"
    r"(?:lá|cành|phần|bộ phận)\s+nào)\b"
)
_YESNO_RE = re.compile(
    r"\b(?:có|được|phải|nên|cần)\b.*\bkhông\b|\bphải không\b|\bđúng không\b|\sà\W*$"
    r"|\b(?:ổn|tốt|hợp|kịp|đủ|sao) không\W*$|\b(?:được|đủ|nên|kịp) chưa\W*$"
)
_TREATMENT_RE = re.compile(
    r"\b(?:thuốc|phun|xịt|trị|chữa|phòng trừ|phòng|xử lý|diệt|làm (?:sao|gì|thế nào)|khắc phục)\b"
)
# Chủ đề an toàn thuốc BVTV: câu chỉ gồm từ chung nhưng tài liệu có mục trả lời riêng
_SAFETY_RE = re.compile(
    r"\bcách ly\b|\b(?:vào|ra)\s+(?:lại\s+)?(?:vườn|nương|đồi)\b|\b(?:4|bốn)\s+đúng\b|\bđộ\s+độc\b|\bít\s+độc\b"
    r"|\bnhóm\s+(?:độc|thuốc)\b|\b(?:pha|trộn|hỗn hợp)\b.*\bthuốc\b|\bthuốc\b.*\b(?:pha|trộn|hỗn hợp|ký hiệu|nhãn|biển báo)\b"
    r"|\bthuốc\s+(?:bvtv|bảo vệ thực vật)\b"
)

# Âm tiết chỉ nói về khía cạnh chung (thuốc, tháng, liều lượng...), tự nó không cho biết đang hỏi về sâu bệnh hay việc nào
GENERIC_TOKENS = frozenset(
    """
    bệnh sâu hại gây phòng trừ trị chữa diệt thuốc phun xịt liều lượng nồng độ thời gian tháng mùa vụ năm ngày tuần giờ phút
    tiếng nhiệt ẩm điều kiện nguyên nhân tác triệu chứng dấu hiệu biểu hiện mức tỷ lệ phần trăm kích thước rộng cao dài dày
    nặng nhẹ nhanh chậm mạnh yếu tốt xấu phương pháp kỹ thuật loại loài con cây lá vườn nương đồi nhà chè trà đúng đủ thiếu
    nhiều ít khác chỗ nơi vị trí phát sinh triển lan lây xuất kéo dùng sử dụng hiệu quả an toàn độc nguy hiểm chăm sóc thêm xử lý
    biện khắc phục dễ hay thường bắt đầu tối đa thiểu đáng cẩn thận lưu ý chú cụ thể chi tiết rõ thông tin tài liệu
    khoảng tầm chừng cỡ hư hỏng mặt cách lần đợt hết xảy ngừa đầy giải thích nghĩa định vật thứ lâu mới trước sau trên dưới đầu cuối
    ngoài giữa ngay tiếp nữa hôm chính xác số giờ giá dạng hướng ảnh hình
    """.split()
)

# Còn lại toàn những từ này sau khi bỏ tên sâu/bệnh nghĩa là người dùng chỉ gọi tên, muốn biết tổng quan
_BARE_TOKENS = frozenset(
    "bệnh sâu hại chè lá cây vườn nương đồi trên loại loài con thông tin cụ thể chi tiết tea leaf leaves plant disease pest".split()
)

# Sâu bệnh cây trồng phổ biến. Tên nào không có trong kho tài liệu sẽ được báo thẳng là "chưa có mục riêng".
_KNOWN_ELSEWHERE = (
    "thán thư", "gỉ sắt", "phấn trắng", "sương mai", "héo xanh", "héo rũ", "thối rễ", "thối thân", "đạo ôn", "khảm lá",
    "lở cổ rễ", "xì mủ", "bồ hóng", "đốm trắng", "sùi cành", "nấm hồng", "tuyến trùng", "sâu đục thân", "sâu đục cành",
    "sâu cuốn lá", "sâu tơ", "sâu khoang", "sâu đo", "sâu kèn", "sâu xanh", "sâu keo", "bọ nẹt", "bọ hung", "bọ xít lưới",
    "rệp sáp", "rệp muội", "rệp", "ốc sên", "châu chấu", "cào cào", "mối", "kiến", "ve sầu", "nhện vàng", "nhện trắng",
    "sương muối",
)
# Tên bệnh trùng với cách tả dấu hiệu ("lá có phấn trắng") nên chỉ coi là tên khi có chữ "bệnh" đi trước
_SIGN_LIKE_NAMES = frozenset(("phấn trắng", "đốm trắng"))
# "sâu bám...", "sâu cắn...": động từ đứng sau chữ "sâu", không phải tên sâu
_PEST_VERBS = frozenset("bám bò cắn gặm nằm đeo nhả ăn làm quấn cuộn tụ bay nhảy đẻ leo rơi nhìn trông to nhỏ màu".split())
_UNKNOWN_NAME_RE = re.compile(r"\b(bệnh|sâu|nấm|rầy|bọ|nhện)\s+([a-zà-ỹđ]+)(?:\s+([a-zà-ỹđ]+))?")
_DRUG_LIKE_RE = re.compile(
    r"\bthu[ốo]c\s+(?:trừ\s+\w+\s+)?([A-Za-z][A-Za-z\-]{3,})\b"
    r"|\b([A-Z][A-Za-z\-]{2,})\s+\d+(?:[.,]\d+)?\s*(?:EC|WP|SL|WG|SC|DF|EW|GR|SP)\b"
)


# Lớp "Healthy leaf" của mô hình ảnh
HEALTHY_CLASS_ID = 6
# Khi ảnh chưa chắc chắn, chỉ đối chiếu vài khả năng cao nhất
MAX_IMAGE_CANDIDATES = 3


@dataclass
class Diagnosis:
    """Kết quả nhận diện ảnh đi kèm cuộc hội thoại."""

    class_id: int
    status: str = "cv_only"
    confidence: Optional[float] = None
    alternatives: List[Dict[str, Any]] = field(default_factory=list)
    # Ảnh vừa gửi kèm chính câu hỏi này, nên được ưu tiên hơn sâu bệnh nói tới trước đó
    just_uploaded: bool = False

    @property
    def is_uncertain(self) -> bool:
        return self.status == "low_confidence"

    @property
    def candidate_ids(self) -> List[int]:
        """Các lớp cần xét: lớp dự đoán, thêm những lớp đứng sau khi mô hình ảnh chưa chắc chắn."""
        ids = [self.class_id]
        if self.is_uncertain:
            ids += [int(a["class_id"]) for a in self.alternatives if a.get("class_id") is not None]
        return list(dict.fromkeys(ids))[:MAX_IMAGE_CANDIDATES]


@dataclass
class QueryPlan:
    """Kết quả phân tích câu hỏi, dùng để chọn tài liệu và cách trả lời."""

    question: str
    text: str
    search_text: str
    intent: str = "knowledge"
    style: str = "howto"
    subjects: List[Subject] = field(default_factory=list)
    drugs: List[str] = field(default_factory=list)
    topic_tokens: List[str] = field(default_factory=list)
    unknown_tokens: List[str] = field(default_factory=list)
    unknown_name: str = ""
    is_follow_up: bool = False
    context_label: str = ""
    # Điều đã nói ở câu trước hoặc suy từ lịch, được ghép thêm vào câu hỏi: "5 sào", "tháng 12"
    filled_in: List[str] = field(default_factory=list)
    # Điều người dùng vừa kể về vườn trong chính câu này: "3 sào, chè tuổi 5"
    noted: str = ""
    # Yêu cầu về cách viết khi làm lại câu trước: ngắn hơn, rõ hơn, chỉ giải thích một ý
    rewrite_guide: str = ""
    rewrite_label: str = ""
    rewrite_ask: str = ""
    uses_diagnosis: bool = False
    asks_treatment: bool = False
    asks_safety: bool = False
    asks_personal_state: bool = False
    # Giải nghĩa từ chuyên môn trong tài liệu, ví dụ «tủ» là phủ lên mặt đất quanh gốc
    term_meanings: List[str] = field(default_factory=list)
    # Các mục do LLM chọn sau khi đọc mục lục (section_router); trống nghĩa là chọn theo kết quả truy xuất
    sections: List[str] = field(default_factory=list)

    @property
    def names_something(self) -> bool:
        """Câu có gọi tên sâu bệnh hoặc thuốc."""
        return bool(self.subjects or self.drugs)

    def follow(self, subjects: Sequence[Subject], search_text: str) -> None:
        """Đánh dấu là câu nối tiếp, nói về `subjects` và tìm tài liệu theo `search_text`."""
        self.is_follow_up = True
        self.subjects = list(subjects)
        self.search_text = search_text

    @property
    def restored_question(self) -> str:
        """Bản có dấu của câu hỏi gõ không dấu; để trống nếu câu gốc đã có dấu."""
        return self.text if self.question.isascii() and not self.text.isascii() else ""

    @property
    def resolved_question(self) -> str:
        """Câu hỏi nối tiếp kèm chủ đề đang nói, ví dụ "bệnh chấm xám: trị sao". Câu độc lập thì để trống."""
        label = " và ".join(s.name for s in self.subjects) or self.context_label
        added = [*self.filled_in, *([self.rewrite_label] if self.rewrite_label else [])]
        question = f"{self.question} ({', '.join(added)})" if added else self.question
        if self.is_follow_up and label:
            return f"{label}: {question}"
        return question if added else ""

    @property
    def is_generic(self) -> bool:
        """Câu hỏi chỉ có khía cạnh chung, không rõ đang nói về sâu bệnh hay công việc nào."""
        return not (
            self.subjects
            or self.drugs
            or self.topic_tokens
            or self.unknown_tokens
            or _ROASTING_RE.search(self.text.lower())
            or self.asks_safety
            or self.is_follow_up
            or (self.style == "list" and _MONTH_RE.search(self.text.lower()))  # "bệnh nào hay gặp tháng 7"
        )


# Số tin gần nhất dùng để hiểu câu nối tiếp ("nó", "thì sao"). Điều đã kể từ trước đó nằm trong sổ vườn (memory.GardenNotes)
RECENT_TURNS = 6

_IT = r"(?:nó|(?:con|bệnh|loại|sâu|loài)\s+(?:này|đó|kia))"
_BOTH_WITH_IT_RE = re.compile(rf"\b(?:cả|vừa)\b.*\b{_IT}\b.*\b(?:lẫn|và|với|vừa)\b|\b(?:lẫn|và|cùng|cả)\s+(?:trị\s+)?{_IT}\b")


def _last_image_was_rejected(history: Sequence[Dict[str, str]]) -> bool:
    """Ảnh gửi gần nhất trong hội thoại đã bị cổng kiểm tra báo không phải lá chè (nội dung do giao diện soạn)."""
    for turn in reversed(history):
        text = str(turn.get("content") or "").lstrip("* ")
        if turn.get("role") != "user" and text.startswith(("Không phải ảnh lá chè", "Dự đoán từ")):
            return text.startswith("Không phải")
    return False


_SIGN_FAMILY = frozenset(("vàng", "úa", "héo", "khô", "rụng"))


def only_yellowing(text: str) -> bool:
    """Câu chỉ tả lá vàng (có thể kèm héo, khô, rụng), không có đốm, vết hay dấu hiệu riêng của bệnh nào."""
    signs = set(_SIGN_RE.findall(text))
    return "vàng" in signs and signs <= _SIGN_FAMILY and "lá" in text


# "tôi trồng 5 sào chè ở Thái Nguyên": giới thiệu vườn, chưa hỏi gì
_OWN_GARDEN_RE = re.compile(
    r"^(?:nhà\s+)?(?:tôi|mình|em|anh|chị|bác|cháu|chúng tôi|gia đình tôi)\s+(?:(?:hiện|đang|mới|vừa|nay)\s+)*(?:trồng|làm|có)\b"
)
_GARDEN_RE = re.compile(r"\b(?:chè|trà|vườn|nương|đồi)\b")
# "tôi sống ở Việt Nam", "quê em ở Phú Thọ"
_OWN_PLACE_RE = re.compile(
    r"^(?:nhà\s+|quê\s+)?(?:tôi|mình|em|anh|chị|bác|cháu)\s+(?:(?:hiện|đang|mới)\s+)*(?:sống(?:\s+ở|\s+tại)?|ở|quê(?:\s+ở)?|đến từ|sinh ra)\s+\S"
)
_ASKS_SOMETHING_RE = re.compile(
    r"\b(?:gì|nào|sao|không|chưa|mấy|bao|đâu|ai|cách|muốn|cần|hỏi|giúp|nên|phải|bị|bệnh|sâu|hướng dẫn|định|sắp|tính)\b|\?"
)
_AMOUNT_BY_AREA_RE = re.compile(
    r"\b(?:bao nhiêu|mấy)\s+(?:kg|ký|kí|cân|tạ|tấn|cây|bầu|phân|đạm|urê|lân|supe|kali)\b|\blượng\s+(?:phân|đạm|urê|lân|kali)\b"
)
_TWO_OF_THEM_RE = re.compile(r"\b(?:hai|2|cả hai)\s+(?:bệnh|con|loại|loài|sâu|thứ|cái)\s+(?:này|đó|đấy|kia|trên)\b")
_SEVERITY_RE = re.compile(r"\b(?:nguy hiểm|nghiêm trọng|ảnh hưởng (?:gì|thế nào|nhiều|không)|có sao không|có hại (?:gì|không))\b")
# Cách gọi lẫn giữa "chấm" và "đốm" của hai bệnh có tên trong tài liệu
_MIXED_NAMES = ((re.compile(r"\bchấm nâu\b", re.IGNORECASE), "đốm nâu"), (re.compile(r"\bđốm xám\b", re.IGNORECASE), "chấm xám"))


def _describes_signs(text: str) -> bool:
    """Câu mô tả dấu hiệu nhìn thấy trên cây, không nói về một công đoạn trồng trọt hay chế biến."""
    return bool(_PLANT_PART_RE.search(text) and _SIGN_RE.search(text) and not _PROCESS_RE.search(text))


def mentions_pest_kind(text: str) -> bool:
    """Câu có hỏi tới sâu, bệnh, côn trùng nói chung ("con gì", "bệnh nào")."""
    return bool(_PEST_KIND_RE.search(text) or re.search(r"\bcon\s+(?:gì|nào)\b", text))


def asks_which_pest(text: str) -> bool:
    """Câu hỏi loại sâu bệnh nào thỏa một điều kiện, không phải tả dấu hiệu trên cây của mình."""
    asks = re.search(r"\b(?:con|bệnh|sâu|loài)\s+(?:gì|nào)\b|\b(?:mấy|những|các)\s+(?:con|bệnh|sâu|loài)\b", text)
    leads = re.match(r"\W*(?:mấy|những|các|có)?\s*(?:con|bệnh|sâu|loài)(?:\s+bệnh)?\s+(?:nào|gì)\b", text)
    return bool(leads) or (bool(asks) and not _describes_signs(text))


def asked_pest_topic(text: str) -> str:
    """"disease" nếu chỉ hỏi bệnh, "pest" nếu chỉ hỏi con hoặc sâu, để trống nếu hỏi cả hai."""
    disease, pest = bool(re.search(r"\bbệnh\b", text)), bool(re.search(r"\b(?:sâu|con|côn trùng|loài)\b", text))
    return "" if disease == pest else "disease" if disease else "pest"


def shows_signs(text: str) -> bool:
    """Câu có ít nhất một dấu hiệu nhìn thấy được để đối chiếu với tài liệu."""
    return bool(_SIGN_RE.search(text))


def plain_style(text: str) -> str:
    """Kiểu của câu hỏi về một việc cụ thể, bỏ qua các kiểu dành cho sâu bệnh (tả dấu hiệu, liệt kê)."""
    if _FACT_RE.search(text):
        return "fact"
    return "yesno" if _YESNO_RE.search(text) else "howto"


def without_country(text: str) -> str:
    """Bỏ cụm "ở Việt Nam", "nước ta" khỏi câu dùng để tìm kiếm."""
    return re.sub(r"\s+", " ", _COUNTRY_RE.sub(" ", text)).strip()


def _asks_overview(text: str) -> bool:
    """Câu hỏi chung về những sâu bệnh của cây chè, không kèm mùa vụ, dấu hiệu hay bộ phận cụ thể."""
    text = REGION_RE.sub(" ", _ASKING_RE.sub(" ", without_country(text)))
    if not _PEST_KIND_RE.search(text) or not (FREQUENCY_RE.search(text) or _PLURAL_RE.search(text)):
        return False
    return all(word in _OVERVIEW_WORDS for word in re.findall(r"\w+", text))


# Việc làm theo tuổi chè, và những câu có nhắc bón, hái, đốn nhưng không phải việc đó hoặc đã nói rõ giai đoạn
_BY_AGE_RE = re.compile(r"\b(?:bón|hái|đốn)\b")
_NOT_BY_AGE_RE = re.compile(
    r"\btuổi\b|\b(?:chè con|cây giống|vườn ươm|bầu|bón lót|trồng mới|mới trồng|hố|rãnh|cây che bóng|phân xanh|kiến thiết cơ bản|kinh doanh|"
    r"năm đầu|bảo quản|chế biến|vận chuyển|phun|thuốc|cách ly|\d+\s*tấn)\b|\b(?:hái|đốn|bón)\s+xong\b|\bsau khi\b"
)
# Đã biết tuổi chè thì mở thẳng đúng mục: (chè tuổi 1 - 3, chè từ tuổi 4)
_SECTIONS_BY_AGE = {
    "bón": ("pi_15_bon_phan_cho_che_kien_thiet_co_ban", "pii_03_bon_phan_cho_che_kinh_doanh"),
    "hái": ("pi_14_hai_che_kien_thiet_co_ban", "pii_02_hai_che_kinh_doanh"),
    "đốn": ("pi_13_don_che_kien_thiet_co_ban", "pii_01_don_che"),
}
# Thời vụ theo vùng chỉ áp dụng cho trồng mới, không phải trồng dặm hay trồng cây khác trên nương
_PLANTING_TIME_RE = re.compile(r"^(?!.*\b(?:dặm|xen|che bóng|phân xanh|muồng)\b).*(?:\bthời vụ trồng\b|\btrồng\b.*\b(?:tháng|mùa|vụ|khi|lúc)\s+(?:nào|mấy|gì)\b)")


def _fill_in(text: str, history: Sequence[Dict[str, str]], notes: GardenNotes) -> Tuple[str, List[str]]:
    """
    Ghép điều người dùng không nhắc lại:
    - "tháng này", "tháng sau": theo tháng vừa nói tới, không có thì theo lịch hôm nay.
    - "cần bao nhiêu cây giống" sau câu "tôi trồng 5 sào giống PH8": thêm "cho 5 sào giống PH8".
    - "bón bao nhiêu urê" khi đã kể "chè nhà tôi 5 tuổi": thêm "cho chè tuổi 5". Sổ có hai mức khác nhau thì không đoán.
    """
    filled: List[str] = []
    said = [str(t.get("content") or "").lower() for t in history if t.get("role") == "user"]
    when = re.search(r"\btháng\s+(này|sau|tới)\b", text, re.IGNORECASE)
    if when:
        spoken = next((m for t in reversed(said) for m in re.findall(r"\btháng\s+(\d{1,2})\b", t)[-1:] if 1 <= int(m) <= 12), None)
        month = int(spoken or date.today().month)
        month = month if when.group(1).lower() == "này" else month % 12 + 1
        text = f"{text[:when.start()]}tháng {month}{text[when.end():]}"
        filled.append(f"tháng {month}")
    lowered = text.lower()
    known: List[str] = []
    if _AMOUNT_BY_AREA_RE.search(lowered) and not area_in(text) and not re.search(r"\btấn\s+(?:chè|búp)\b|\d\s*tấn\b", lowered):
        area = _only(notes.areas)
        if not notes.areas:
            area = next((a for t in reversed(said[-RECENT_TURNS // 2 :]) if (a := area_in(t))), "")
        known += [area] if area else []
    if _only(notes.ages) and _BY_AGE_RE.search(lowered) and not _NOT_BY_AGE_RE.search(lowered):
        known.append(_age_filled(notes))
    if _only(notes.varieties) and asks_density(text) and not re.search(r"\bgiống\s+(?!chè\b)\w|\b(?:ph|ldp|tb)\d", lowered):
        known.append(f"giống {notes.varieties[0]}")
    if known:
        text = f"{text.rstrip(' ?.!')} cho {' '.join(known)}"
    if _only(notes.places) and _PLANTING_TIME_RE.search(lowered) and not (places_in(text) or REGION_RE.search(lowered)):
        text = f"{text.rstrip(' ?.!')} ở {notes.places[0]}"
        known.append(f"ở {notes.places[0]}")
    return text, filled + known


def _age_filled(notes: GardenNotes) -> str:
    return f"chè tuổi {notes.ages[0]}" if _only(notes.ages) else ""


def _only(values: Sequence[str]) -> str:
    """Giá trị duy nhất trong sổ; để trống khi chưa có hoặc có nhiều giá trị khác nhau (hai mảnh vườn)."""
    return values[0] if len(values) == 1 else ""


_PICK_AFTER_SPRAY_RE = re.compile(r"\bphun\b.*\bhái\b")
# Quay lại sâu bệnh đã nói từ lâu
_REF_NOUN = r"\b(?:bệnh|con|sâu|loại)\b"
_FIRST_PEST_RE = re.compile(rf"{_REF_NOUN}(?:\s+\w+){{0,3}}?\s+(?:lúc đầu|ban đầu|đầu tiên|hồi đầu|từ đầu)\b")
_EARLIER_PEST_RE = re.compile(
    rf"{_REF_NOUN}(?:\s+\w+){{0,3}}?\s+(?:lúc nãy|hồi nãy|khi nãy|ban nãy|nãy|hồi trước|trước đó|vừa nãy)\b|\bquay lại\s+(?:(?:chuyện|cái|vụ)\s+)?(?:bệnh|con|sâu)\b"
)
_OWN_PEST_RE = re.compile(rf"{_REF_NOUN}\s+(?:của\s+|ở\s+|trên\s+)*(?:(?:vườn|nương|chè|cây)\s+)?(?:của\s+)?(?:nhà\s+)?{ME}\b(?!\s+(?:hỏi|nói|muốn))")
_OWN_PLOT_RE = re.compile(rf"\b(?:vườn|nương|chè|cây|nhà)\s+(?:của\s+)?(?:nhà\s+)?{ME}\b")
# "vậy bón bao nhiêu urê": chữ "vậy" chỉ để nối lời, câu đã đủ nghĩa. "vậy bón phân có đỡ không" thì vẫn hỏi về bệnh
_ONLY_LEADS_IN_RE = re.compile(r"^(?:thế|vậy|rồi)\b(?!.*\b(?:còn|thì sao|khác|đỡ|hết|khỏi|giảm|bệnh|sâu|con|nó|thuốc|phun|trị|này|đó|đấy|ấy|kia)\b)")


def _self_introduction(text: str, tells_garden: bool = False) -> str:
    """Câu chỉ giới thiệu vườn hoặc nơi ở, chưa hỏi gì. Trả về ý định tương ứng, "" nếu không phải."""
    if _ASKS_SOMETHING_RE.search(text) or len(text.split()) > 16:
        return ""
    if tells_garden or (_OWN_GARDEN_RE.search(text) and (_GARDEN_RE.search(text) or area_in(text))):
        return "own_garden"
    return "own_place" if _OWN_PLACE_RE.search(text) else ""


def _joined(subjects: Sequence[Subject]) -> str:
    return " và ".join(s.name for s in subjects)


@dataclass(frozen=True)
class _Context:
    """Những gì đã biết trước câu hỏi: hội thoại và kết quả ảnh."""

    history: Sequence[Dict[str, str]]
    diagnosis: Optional[Diagnosis]
    diagnosed: List[Subject]
    # Câu hỏi trước còn hiệu lực và các sâu bệnh đang nói tới
    anchor: str
    past_subjects: List[Subject]
    notes: GardenNotes
    # Câu dùng từ thay cho sâu bệnh ("con đó", "vết này"), hoặc nối câu trước nói chung
    means_pest: bool
    linked: bool


class QueryAnalyzer:
    """Phân tích câu hỏi dựa trên từ điển miền và lịch sử hội thoại."""

    def __init__(
        self,
        lexicon: DomainLexicon,
        prepare: Callable[[str], str],
        is_known: Callable[[str], bool],
        corpus_text: str = "",
    ) -> None:
        self._lexicon = lexicon
        self._prepare = prepare
        self._is_known = is_known
        folded_corpus = corpus_text.lower()
        self._uncovered = tuple(name for name in _KNOWN_ELSEWHERE if name not in folded_corpus)

    # ---------------------------------------------------------------- phân tích từng câu
    def _topic_tokens(self, text: str) -> List[str]:
        """Âm tiết trong câu vừa có trong tài liệu vừa chỉ rõ chủ đề (đốn, hái, tưới, giống, PH8...)."""
        return [t for t in content_tokens(text) if self._is_known(t) and t not in GENERIC_TOKENS]

    def _has_own_topic(self, text: str) -> bool:
        return bool(self._subjects_in(text) or self._lexicon.find_drugs(text) or self._topic_tokens(text))

    def _unknown_tokens(self, text: str) -> List[str]:
        """Âm tiết nội dung không có trong bất kỳ đoạn tài liệu nào."""
        return [t for t in dict.fromkeys(content_tokens(text)) if not self._is_known(t) and t not in GENERIC_TOKENS]

    def _style(self, text: str, subjects: Sequence[Subject], drugs: Sequence[str]) -> str:
        """Kiểu câu hỏi quyết định đoạn nào được đưa vào ngữ cảnh và câu trả lời nên có dạng gì."""
        if _COMPARE_RE.search(text) and len(subjects) != 1:
            return "compare"
        if subjects:
            aspect = set(content_tokens(self._without_names(text, subjects))) - _BARE_TOKENS
            has_question = _YESNO_RE.search(text) or _FACT_RE.search(text.replace("là gì", ""))
            if not aspect and not has_question:
                return "overview"
            named = any(s.is_named_in(text) for s in subjects)
            if not named and not has_question and _describes_signs(text) and not _TREATMENT_RE.search(text):
                return "identify"  # "lá có đốm xám ở mép": tả dấu hiệu, chưa khẳng định tên bệnh
        else:
            if _CATALOG_RE.search(text) or (not drugs and _asks_overview(text)):
                return "catalog"
            if _LIST_RE.search(text) or (drugs and (_WHICH_PEST_RE.search(text) or _IDENTIFY_RE.search(text))):
                return "list"
            if not drugs:
                if _describes_signs(text):
                    return "identify"
                if _WHICH_PEST_RE.search(text):
                    return "list"
                if _IDENTIFY_RE.search(text):
                    return "identify"
        return plain_style(text)

    def _subjects_in(self, text: str) -> List[Subject]:
        """Sâu bệnh được gọi tên, kể cả gọi tắt "rầy", "nhện". "Rầy nâu", "nhện trắng" là loại khác nên không nhận."""
        found = self._lexicon.find_subjects(text)
        for pattern, chunk_id in _SHORT_PEST_NAMES:
            subject = self._lexicon.subject_by_chunk(chunk_id)
            if subject is not None and subject not in found and pattern.search(text.lower()):
                found.append(subject)
        return found

    def _unknown_name(self, question: str, text: str) -> str:
        """Tên bệnh, sâu hoặc thuốc được hỏi nhưng không có trong toàn bộ tài liệu."""
        for name in self._uncovered:
            if re.search(rf"\bbệnh\s+{re.escape(name)}\b", text):
                return f"bệnh {name}"
            if name not in _SIGN_LIKE_NAMES and re.search(rf"\b{re.escape(name)}\b", text):
                return name
        for match in _UNKNOWN_NAME_RE.finditer(text):
            kind, first, second = match.groups()
            if first in _PEST_VERBS:
                continue
            if content_tokens(first) and not self._is_known(first) and first not in GENERIC_TOKENS:
                tail = f" {second}" if second and content_tokens(second) and second not in GENERIC_TOKENS else ""
                return f"{kind} {first}{tail}"
        for match in _DRUG_LIKE_RE.finditer(question):
            name = match.group(1) or match.group(2)
            is_vietnamese = not content_tokens(name) or self._prepare(name).lower() != name.lower()
            if name.isascii() and not is_vietnamese and not self._is_known(name.lower()):
                return f"thuốc {name}"
        return ""

    def _intent(self, text: str, has_topic: bool) -> str:
        words = text.split()
        if _INJECTION_RE.search(text):
            return "injection"
        if not has_topic:
            if len(words) <= 9 and _CAPABILITY_RE.search(text):
                return "capability"
            if len(words) <= 6 and _GREETING_RE.search(text):
                return "greeting"
            if len(words) <= 6 and _THANKS_RE.search(text):
                return "thanks"
        if _POISONING_RE.search(text):
            return "poisoning"
        if _OFF_TASK_RE.search(text):
            return "off_task"
        if _FOOD_RE.search(text):
            return "food"
        if _OTHER_TEA_RE.search(text) and _MAKING_RE.search(text):
            return "other_tea"
        if _GUARANTEE_RE.search(text):
            return "guarantee"
        if _LEGAL_RE.search(text) and re.search(r"\b(?:thuốc|hoạt chất)\b", text) or (
            _LEGAL_RE.search(text) and self._lexicon.find_drugs(text)
        ):
            return "legal"
        if _PRICE_RE.search(text) or (_WEATHER_RE.search(text) and not _FARM_ACTION_RE.search(text)):
            return "live_data"
        if _OTHER_CROP_RE.search(text) and not _TEA_RE.search(text):
            return "other_crop"
        return "knowledge"

    # ---------------------------------------------------------------- ngữ cảnh hội thoại
    def _read_history(self, history: Sequence[Dict[str, str]]) -> Tuple[str, List[Subject], bool]:
        """Trả về (câu hỏi đủ nghĩa gần nhất, các sâu/bệnh được nhắc gần nhất, người dùng có tự gọi tên không)."""
        anchor = ""
        subjects: List[Subject] = []
        user_named_subject = False
        for turn in history:
            text = self._prepare(str(turn.get("content") or "")).lower()
            if not text:
                continue
            found = self._subjects_in(text)
            if turn.get("role") != "user":
                # Người dùng chưa gọi tên bệnh nhưng trợ lý đã nêu, ví dụ sau khi nhận diện ảnh
                if not user_named_subject and 1 <= len(found) <= 2:
                    subjects = found
                continue
            user_named_subject = bool(found)
            if found:
                subjects = found
            has_topic = self._has_own_topic(text)
            if self._intent(text, has_topic) != "knowledge":
                continue
            linked = bool(_CONTINUATION_RE.search(text) or _ANAPHORA_RE.search(text))
            if has_topic and not linked:
                # Đổi sang chủ đề không phải sâu bệnh thì quên sâu bệnh cũ
                if not found and len(self._topic_tokens(text)) >= 2:
                    subjects = []
                anchor = text
            elif has_topic or linked:
                anchor = f"{text} {anchor}".strip() if found else f"{anchor} {text}".strip()
        return anchor, subjects, user_named_subject

    def analyze(
        self,
        question: str,
        history: Optional[Sequence[Dict[str, str]]] = None,
        diagnosis: Optional[Diagnosis] = None,
    ) -> QueryPlan:
        """
        Đọc riêng câu hỏi trước; chưa đủ nghĩa thì mới ghép với câu trước hoặc kết quả ảnh. `history` là toàn bộ hội thoại:
        câu nối tiếp chỉ xét vài tin gần nhất, còn điều đã kể về vườn và sâu bệnh nhắc từ đầu thì tìm trong cả hội thoại.
        """
        earlier = history or []
        history = earlier[-RECENT_TURNS:]
        notes = self.notes(earlier)
        plan = self._read_alone(fix_case(question), earlier, notes)
        if plan.intent != "knowledge" or self._is_settled(plan, history, diagnosis):
            return plan
        context = self._context_for(plan, history, diagnosis, notes, earlier)
        for link in (
            self._link_last_two,
            self._link_numbered,
            self._link_earlier,
            self._link_image,
            self._link_comparison,
            self._link_both,
            self._link_new_subject,
        ):
            if link(plan, context):
                return plan
        if not self._stands_alone(plan, context):
            self._link_previous(plan, context)
        return plan

    def notes(self, history: Sequence[Dict[str, str]]) -> GardenNotes:
        """Sổ vườn đọc từ mọi câu người dùng đã nói trong cuộc trò chuyện."""
        notes = GardenNotes()
        for _, said in user_turns(history):
            notes = self._note_down(notes, said)
        return notes

    def _note_down(self, notes: GardenNotes, said: str) -> GardenNotes:
        text = self._fix_mixed_names(self._prepare(fix_case(said))).lower()
        return note_down(notes, said, text, lambda t: [s.name for s in self._subjects_in(t)], lambda _: self._lexicon.find_drugs(said))

    # ---------------------------------------------------------------- đọc riêng câu hỏi
    def _read_alone(self, question: str, history: Sequence[Dict[str, str]], notes: GardenNotes) -> QueryPlan:
        text = self._fix_mixed_names(self._prepare(question))
        own = self._note_down(GardenNotes(), question)
        question_words = text.lower()
        text, filled_in = _fill_in(text, history, notes)
        lowered = text.lower()
        searchable = " ".join([without_country(text) or text, *regions_of(text)])  # "Thanh Hóa" -> thêm "Bắc Trung Bộ"
        plan = QueryPlan(
            question=question.strip(),
            text=text,
            search_text=searchable,
            subjects=self._subjects_in(text),
            drugs=self._lexicon.find_drugs(question) or self._lexicon.find_drugs(text),
            topic_tokens=self._topic_tokens(searchable),
            unknown_tokens=self._unknown_tokens(text),
            asks_treatment=bool(_TREATMENT_RE.search(lowered)),
            asks_safety=bool(_SAFETY_RE.search(lowered)),
            asks_personal_state=bool(_PERSONAL_STATE_RE.search(lowered)),
            term_meanings=[*term_meanings(question if has_diacritics(question) else text), *folk_unit_meanings(text), *place_meanings(text)],
            filled_in=filled_in,
            noted=own.summary() if own.describes_garden or own.sprayed else "",
        )
        if _age_filled(notes) in filled_in:
            self._open_by_age(plan, notes, question_words)
        if _SEVERITY_RE.search(lowered):
            plan.term_meanings.append(
                "Hỏi nguy hiểm hay ảnh hưởng là hỏi tác hại với cây chè: lá rụng, cành chết, giảm năng suất, chất lượng."
            )
        if asks_density(text):
            plan.sections = [DENSITY_CHUNK_ID]
        plan.intent = self._intent(lowered, has_topic=bool(plan.subjects or plan.drugs or plan.topic_tokens))
        return plan

    @staticmethod
    def _open_by_age(plan: QueryPlan, notes: GardenNotes, job_words: str) -> None:
        """Đã biết tuổi chè: mở đúng mục cho giai đoạn đó."""
        grown = int(notes.ages[0]) >= 4
        plan.search_text += " chè kinh doanh" if grown else " chè kiến thiết cơ bản"
        jobs = [sections[grown] for job, sections in _SECTIONS_BY_AGE.items() if re.search(rf"\b{job}\b", job_words)]
        plan.sections = plan.sections or jobs
        if grown:
            plan.term_meanings.append(f"Chè tuổi {notes.ages[0]} là chè kinh doanh (từ tuổi 4), không theo mức của chè tuổi 1 - 3.")

    def _is_settled(self, plan: QueryPlan, history: Sequence[Dict[str, str]], diagnosis: Optional[Diagnosis]) -> bool:
        """Những câu hiểu được ngay mà không cần ghép với câu trước."""
        lowered = plan.text.lower()
        if diagnosis is None:
            if is_spraying_report(lowered) and not plan.subjects:
                plan.intent = "own_spraying"
                return True
            introduction = _self_introduction(lowered, bool(plan.noted)) if not plan.names_something else ""
            if introduction:
                plan.intent = introduction
                return True
        if not plan.subjects and (_IMAGE_REQUEST_RE.search(lowered) or _NO_IMAGE_RE.search(lowered)):
            if diagnosis is None:
                plan.intent = "rejected_image" if _last_image_was_rejected(history) else "no_image"
            else:
                self._attach_diagnosis(plan, diagnosis, self._diagnosed_subjects(diagnosis), style="overview")
            return True
        if not plan.subjects:
            plan.unknown_name = self._unknown_name(plan.question, lowered)
            if plan.unknown_name:
                return True
        plan.style = self._style(lowered, plan.subjects, plan.drugs)
        if plan.style == "catalog":
            return True  # hỏi tổng quan thì không ghép với bệnh đang nói hoặc kết quả ảnh
        codes = _FORMULATION_RE.findall(plan.question)
        if codes and not plan.names_something:
            plan.topic_tokens = [*plan.topic_tokens, "dạng thuốc"]
            plan.search_text = f"nhóm thuốc ký hiệu {' '.join(codes)}"
            return True
        return False

    # ---------------------------------------------------------------- ghép với câu trước hoặc kết quả ảnh
    def _context_for(
        self,
        plan: QueryPlan,
        history: Sequence[Dict[str, str]],
        diagnosis: Optional[Diagnosis],
        notes: GardenNotes,
        earlier: Sequence[Dict[str, str]],
    ) -> _Context:
        lowered = plan.text.lower()
        anchor, _, _ = self._read_history(history)
        _, past_subjects, user_named = self._read_history(earlier)
        if diagnosis is not None and (diagnosis.just_uploaded or (diagnosis.is_uncertain and not user_named)):
            # Tên bệnh do trợ lý nêu từ một ảnh chưa chắc chắn không được coi là bệnh đã xác định
            past_subjects = []
            anchor = "" if diagnosis.just_uploaded else anchor
        about_lesion = (
            not plan.names_something
            and bool(_LESION_RE.search(lowered))
            and plan.style != "identify"
            and (bool(past_subjects) or diagnosis is not None)
        )
        means_pest = about_lesion or bool(_PEST_ANAPHORA_RE.search(lowered))
        leads_in = _ONLY_LEADS_IN_RE.search(lowered) and len(plan.topic_tokens) >= 2 and not plan.asks_treatment
        return _Context(
            history=earlier,
            notes=notes,
            diagnosis=diagnosis,
            diagnosed=self._diagnosed_subjects(diagnosis),
            anchor=anchor,
            past_subjects=past_subjects,
            means_pest=means_pest,
            linked=means_pest or bool(_ANAPHORA_RE.search(lowered) or (_CONTINUATION_RE.search(lowered) and not leads_in)),
        )

    def _link_numbered(self, plan: QueryPlan, context: _Context) -> bool:
        """"bệnh thứ hai trong danh sách trị sao": lấy tên theo thứ tự trong câu trả lời gần nhất."""
        lowered = plan.text.lower()
        nth = nth_asked(plan.question if plan.question.isascii() else lowered)
        if nth is None or plan.names_something or not is_pest_noun(nth[0]):
            return False
        answer = last_answer(context.history).lower()
        listed = [s for line in answer.splitlines() for s in self._in_order(line)]
        listed = list(dict.fromkeys(listed))
        if nth[0] == "bệnh":
            listed = [s for s in listed if s.topic == "disease"]
        elif nth[0] in ("sâu", "con"):
            listed = [s for s in listed if s.topic == "pest"]
        subject = pick(listed, nth[1]) if len(listed) >= 2 else None
        if subject is None:
            return False
        self._go_back_to(plan, [subject], self._prepare(nth[2]).lower())
        return True

    def _in_order(self, line: str) -> List[Subject]:
        """Sâu bệnh có trong một dòng, theo thứ tự xuất hiện."""
        parts = re.split(r"[,;:.]", line)
        return list(dict.fromkeys(s for part in parts for s in self._subjects_in(part)))

    def _link_earlier(self, plan: QueryPlan, context: _Context) -> bool:
        """"bệnh lúc đầu", "bệnh nhà tôi", "con hồi nãy": tìm trong cả hội thoại chứ không chỉ vài tin gần nhất."""
        lowered = plan.text.lower()
        if plan.names_something or (context.diagnosis is not None and context.diagnosis.just_uploaded):
            return False
        mentioned = self._mentioned(context.history)
        own = [s for name in context.notes.pests for s in self._lexicon.find_subjects(name)[:1]]
        first, mine = _FIRST_PEST_RE.search(lowered), _OWN_PEST_RE.search(lowered)
        if first or mine:
            known = own if mine and own else mentioned if first or not context.diagnosed else []
            target = known[:1] if first else known[-1:]
        elif _EARLIER_PEST_RE.search(lowered):
            target = mentioned[-1:]
        elif context.means_pest and not context.past_subjects and context.diagnosis is None:
            target = mentioned[-1:]
        elif plan.asks_treatment and plan.is_generic and _OWN_PLOT_RE.search(lowered) and context.diagnosis is None:
            target = own[-1:]
        else:
            return False
        if not target:
            return False
        rest = lowered
        for pattern in (_FIRST_PEST_RE, _EARLIER_PEST_RE, _OWN_PEST_RE):
            rest = pattern.sub(" ", rest)
        self._go_back_to(plan, target, " ".join(rest.split()))
        return True

    def _go_back_to(self, plan: QueryPlan, subjects: List[Subject], asked: str) -> None:
        plan.follow(subjects, f"{_joined(subjects)} {asked}".strip())
        # Đọc kiểu câu hỏi trên phần còn lại, để "lúc đầu", "thứ hai" không bị coi là điều kiện
        plan.style = self._follow_up_style(plan.search_text.lower(), plan)
        plan.term_meanings.append(f"Sâu bệnh người hỏi nhắc tới là: {_joined(subjects)}.")

    def _mentioned(self, history: Sequence[Dict[str, str]]) -> List[Subject]:
        """Sâu bệnh người dùng đã gọi tên theo đúng thứ tự nói; nhắc lại sau khi nói loại khác thì có mặt hai lần."""
        found: List[Subject] = []
        for _, said in user_turns(history):
            named = self._subjects_in(self._fix_mixed_names(self._prepare(said)).lower())
            found += [s for s in named if s not in found[-1:]]
        return found

    def _link_last_two(self, plan: QueryPlan, context: _Context) -> bool:
        """"2 bệnh này khác nhau chỗ nào": hai loại người dùng vừa nhắc."""
        lowered = plan.text.lower()
        if plan.names_something or not _TWO_OF_THEM_RE.search(lowered):
            return False
        pair = self._last_two_subjects(context.history)
        if len(pair) != 2:
            return False
        plan.follow(pair, f"{_joined(pair)} {plan.text}")
        plan.style = self._style(lowered, pair, plan.drugs)
        return True

    def _link_image(self, plan: QueryPlan, context: _Context) -> bool:
        """"đây là bệnh gì, phun thuốc gì" khi đã có ảnh: phải theo kết quả ảnh, không tự dò bệnh khác."""
        asks_about_image = (
            not plan.names_something
            and context.diagnosis is not None
            and not context.past_subjects
            and plan.style == "identify"
            and not _describes_signs(plan.text.lower())
        )
        if asks_about_image:
            self._attach_diagnosis(plan, context.diagnosis, context.diagnosed, style="overview")
        return asks_about_image

    def _link_comparison(self, plan: QueryPlan, context: _Context) -> bool:
        """"so với bệnh đốm rong thì khác gì": một vế nằm trong câu, vế kia là bệnh đang nói tới."""
        if len(plan.subjects) != 1 or not _COMPARE_RE.search(plan.text.lower()):
            return False
        named = plan.subjects[0]
        others = [s for s in (context.past_subjects or context.diagnosed) if s.chunk_id != named.chunk_id][:2]
        if others:
            plan.style = "compare"
            plan.follow([*others, named], f"{_joined([*others, named])} {plan.text}")
            plan.uses_diagnosis = not context.past_subjects
        return True

    def _link_both(self, plan: QueryPlan, context: _Context) -> bool:
        """"thuốc nào trị cả nó lẫn rầy xanh": "nó" là con đang nói tới, phải xét cả hai."""
        if len(plan.subjects) != 1 or not _BOTH_WITH_IT_RE.search(plan.text.lower()):
            return False
        named = plan.subjects[0]
        others = [s for s in context.past_subjects if s.chunk_id != named.chunk_id][:1]
        if others:
            plan.follow([*others, named], f"{others[0].name} và {plan.text}")
        return bool(others)

    def _link_new_subject(self, plan: QueryPlan, context: _Context) -> bool:
        """Câu có nêu tên. "còn sâu róm?" thì đổi đối tượng nhưng giữ khía cạnh đang hỏi."""
        if not plan.names_something:
            return False
        aspect = set(content_tokens(self._without_names(plan.text.lower(), plan.subjects))) - {"còn"}
        if context.linked and context.anchor and plan.subjects and not aspect:
            previous = self._without_names(context.anchor, context.past_subjects)
            plan.follow(plan.subjects, f"{plan.subjects[0].name} {previous}".strip())
            plan.style = self._style(plan.search_text.lower(), plan.subjects, plan.drugs)
            plan.asks_treatment = plan.asks_treatment or bool(_TREATMENT_RE.search(previous))
        return True

    @staticmethod
    def _stands_alone(plan: QueryPlan, context: _Context) -> bool:
        """Câu có đủ chủ đề, hoặc có từ lạ hoàn toàn (thủ đô nước nào...), và không dùng từ thay thế."""
        lowered = plan.text.lower()
        # Câu hỏi về bệnh, thời gian cách ly hay công đoạn sao chè không liên quan tới câu trước nếu câu trước không nói về sâu bệnh
        new_matter = not context.past_subjects and (
            (plan.is_generic and mentions_pest_kind(lowered))
            or bool(_PICK_AFTER_SPRAY_RE.search(lowered) or _ROASTING_RE.search(lowered))
        )
        only_anchor = context.diagnosis is None and new_matter
        return not context.linked and (len(plan.topic_tokens) >= 2 or bool(plan.unknown_tokens) or only_anchor)

    def _link_previous(self, plan: QueryPlan, context: _Context) -> None:
        """Câu cụt: ghép với sâu bệnh đang nói, kết quả ảnh, hoặc chủ đề của câu trước."""
        lowered = plan.text.lower()
        diagnosis, anchor, past_subjects = context.diagnosis, context.anchor, context.past_subjects
        if context.means_pest or not anchor or (plan.is_generic and not plan.topic_tokens):
            only_healthy = not context.diagnosed and plan.is_generic
            if diagnosis is not None and not past_subjects and (diagnosis.is_uncertain or only_healthy):
                self._attach_diagnosis(plan, diagnosis, context.diagnosed, style=plan.style)
                return
            subjects = list((past_subjects or context.diagnosed)[:2])
            if subjects:
                plan.follow(subjects, f"{' '.join(s.name for s in subjects)} {plan.text}")
                plan.uses_diagnosis = not past_subjects
                plan.style = self._follow_up_style(lowered, plan)
                # "còn cách nào khác không" sau câu "trị sao" vẫn là hỏi cách xử lý
                plan.asks_treatment = plan.asks_treatment or bool(context.linked and _TREATMENT_RE.search(anchor))
                return
        if anchor and (context.linked or not plan.asks_safety):
            plan.follow(self._lexicon.find_subjects(anchor), f"{anchor} {plan.text}")
            plan.drugs = self._lexicon.find_drugs(anchor)
            plan.context_label = _joined(past_subjects[:2]) or anchor
            plan.style = self._follow_up_style(lowered, plan)
            self._carry_age(plan, context)
        elif diagnosis is not None and plan.is_generic:
            self._attach_diagnosis(plan, diagnosis, context.diagnosed, style=plan.style)

    def _carry_age(self, plan: QueryPlan, context: _Context) -> None:
        """"thế còn kali" sau "bón bao nhiêu urê": vẫn là việc làm theo tuổi chè đã kể."""
        age, anchor = _age_filled(context.notes), context.anchor
        about_job = _BY_AGE_RE.search(anchor) and not _NOT_BY_AGE_RE.search(f"{anchor} {plan.text.lower()}")
        if not age or age in plan.filled_in or not about_job or plan.subjects:
            return
        plan.filled_in.append(age)
        amount = "" if _AMOUNT_BY_AREA_RE.search(plan.text.lower()) or not _AMOUNT_BY_AREA_RE.search(anchor) else " bao nhiêu"
        plan.text = f"{plan.text.rstrip(' ?.!')}{amount} cho {age}"
        self._open_by_age(plan, context.notes, anchor)

    # ---------------------------------------------------------------- hàm phụ
    def _fix_mixed_names(self, text: str) -> str:
        """"bệnh chấm nâu", "thế còn chấm nâu" -> đốm nâu. Câu tả "lá có chấm nâu" là dấu hiệu nên giữ nguyên."""
        rest = self._without_names(text.lower(), self._subjects_in(text))
        for pattern, name in _MIXED_NAMES:
            if re.search(rf"\bbệnh\s+{pattern.pattern[2:-2]}\b", rest) or not _PLANT_PART_RE.search(rest):
                text = pattern.sub(name, text)
        return text

    def _last_two_subjects(self, history: Sequence[Dict[str, str]]) -> List[Subject]:
        """Hai sâu bệnh người dùng nhắc gần nhất, theo thứ tự đã nhắc."""
        found: List[Subject] = []
        for turn in reversed(history):
            if turn.get("role") == "user" and len(found) < 2:
                named = self._subjects_in(self._fix_mixed_names(self._prepare(str(turn.get("content") or ""))))
                found += [s for s in reversed(named) if s not in found]
        return found[:2][::-1]

    def _follow_up_style(self, text: str, plan: QueryPlan) -> str:
        style = self._style(text, plan.subjects, plan.drugs)
        # Câu chỉ gồm "nó là con gì", "đây là bệnh gì" sau khi có chẩn đoán: giới thiệu tổng quan
        return "overview" if style == "identify" else style

    def _diagnosed_subjects(self, diagnosis: Optional[Diagnosis]) -> List[Subject]:
        """Các sâu bệnh trong tài liệu ứng với nhãn ảnh."""
        if diagnosis is None:
            return []
        found = [s for cid in diagnosis.candidate_ids for s in self._lexicon.subjects_for_class(cid)]
        return list(dict.fromkeys(found))[:MAX_IMAGE_CANDIDATES]

    @staticmethod
    def _attach_diagnosis(plan: QueryPlan, diagnosis: Diagnosis, diagnosed: Sequence[Subject], style: str) -> None:
        """Gắn kết quả nhận diện ảnh vào câu hỏi không nêu tên bệnh."""
        plan.subjects = list(diagnosed)
        plan.is_follow_up = True
        plan.uses_diagnosis = True
        plan.style = "overview" if style == "identify" else style
        if diagnosis.is_uncertain:
            plan.intent = "uncertain_image"
        elif not diagnosed:
            plan.intent = "healthy_image"
        names = " ".join(s.name for s in plan.subjects)
        aspect = "triệu chứng, điều kiện phát sinh, biện pháp phòng trừ" if plan.style == "overview" else plan.text
        plan.search_text = f"{names} {aspect}".strip()

    def _without_names(self, text: str, subjects: Sequence[Subject]) -> str:
        """Bỏ tên sâu/bệnh khỏi câu để còn lại khía cạnh đang hỏi."""
        out = text
        for subject in subjects:
            for alias in subject.aliases:
                out = re.sub(r"\b(?:bệnh\s+)?" + r"\s+".join(map(re.escape, alias)) + r"\b", " ", out)
        return re.sub(r"\s+", " ", out).strip(" ?.,!")
