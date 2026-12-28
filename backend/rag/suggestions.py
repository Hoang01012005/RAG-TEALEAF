"""Câu hỏi gợi ý: giúp người dùng biết hỏi gì tiếp, và chỉ gợi ý những câu mà tài liệu trả lời được."""

from __future__ import annotations

import re
from typing import Dict, List, Sequence, Tuple

from rag.lexicon import Subject
from rag.query_understanding import QueryPlan
from rag.retriever import TeaLeafRetriever

MAX_SUGGESTIONS = 3

# Mỗi mục canh tác, an toàn thuốc, chế biến có một câu hỏi mẫu. Mục sâu bệnh được sinh theo tên.
EXAMPLE_QUESTIONS: Dict[str, str] = {
    "pi_01_chon_dat_trong_che": "Đất trồng chè cần độ pH và độ dốc bao nhiêu?",
    "pi_02_thiet_ke_he_thong_duong_doi_che": "Đường trục trong đồi chè rộng bao nhiêu?",
    "pi_03_thiet_ke_hang_che_va_dao_ho": "Rãnh trồng chè đào sâu và rộng bao nhiêu?",
    "pi_04_lam_dat_va_trong_cay_phan_xanh": "Gieo cây cốt khí giữa hàng chè vào tháng nào?",
    "pi_05_bon_phan_lot_truoc_khi_trong_che": "Bón lót trước khi trồng chè cần bao nhiêu phân chuồng?",
    "pi_06_giong_che_va_mat_do_trong": "Vùng cao trên 500 m nên trồng giống chè nào?",
    "pi_07_thoi_vu_trong_che": "Miền Bắc trồng chè vào tháng mấy?",
    "pi_08_tieu_chuan_cay_giong": "Cây giống chè đạt tiêu chuẩn cao bao nhiêu, có mấy lá thật?",
    "pi_09_ky_thuat_trong": "Đặt bầu chè xuống hốc thế nào cho đúng?",
    "pi_10_tu_goc_cho_che_moi_trong": "Tủ gốc cho chè mới trồng bằng vật liệu gì?",
    "pi_11_trong_dam": "Trồng dặm chè cần bao nhiêu cây dự phòng?",
    "pi_12_lam_co_pha_vang": "Khi nào cần phá váng cho nương chè?",
    "pi_13_don_che_kien_thiet_co_ban": "Đốn chè lần 1 cao bao nhiêu cm?",
    "pi_14_hai_che_kien_thiet_co_ban": "Chè 3 tuổi hái vụ Xuân chừa lại mấy lá?",
    "pi_15_bon_phan_cho_che_kien_thiet_co_ban": "Chè 2 tuổi bón bao nhiêu urê?",
    "pii_01_don_che": "Khi nào cần đốn đau nương chè?",
    "pii_02_hai_che_kinh_doanh": "Hái chè bằng máy cần chuẩn bị gì?",
    "pii_03_bon_phan_cho_che_kinh_doanh": "Chè kinh doanh bón phân mấy lần một năm?",
    "pii_04_tu_goc_va_ep_xanh": "Ép xanh cho chè làm thế nào?",
    "pii_05_quan_ly_co_dai": "Quản lý cỏ dại quanh gốc chè thế nào?",
    "pii_06_tuoi_nuoc_cho_che": "Nguồn nước nào không được dùng để tưới chè?",
    "p4_01_khai_niem_cach_ly": "Phun thuốc xong bao lâu mới được vào vườn chè?",
    "p4_02_phan_nhom_dang_thuoc": "Ký hiệu WP, EC trên bao bì thuốc nghĩa là gì?",
    "p4_03_phan_loai_do_doc": "Nhận biết nhóm độc của thuốc qua nhãn thế nào?",
    "p4_04_nguyen_tac_4_dung": "Nguyên tắc 4 đúng khi dùng thuốc là gì?",
    "pv_01_tieu_chuan_che_bup_tuoi_va_cach_bao_quan": "Chè búp tươi bảo quản được mấy giờ?",
    "pv_02_che_bien_che_xanh_part1": "Diệt men chè bằng thùng quay ở nhiệt độ nào?",
    "pv_02_che_bien_che_xanh_part2": "Sao khô chè ở nhiệt độ bao nhiêu?",
}
STARTER_QUESTIONS: Tuple[str, ...] = (
    "Bệnh phồng lá phòng trừ thế nào?",
    EXAMPLE_QUESTIONS["pi_15_bon_phan_cho_che_kien_thiet_co_ban"],
    EXAMPLE_QUESTIONS["pv_02_che_bien_che_xanh_part1"],
)
CARE_CHUNK_IDS: Tuple[str, ...] = (
    "pii_03_bon_phan_cho_che_kinh_doanh",
    "pii_01_don_che",
    "pii_02_hai_che_kinh_doanh",
)


def capitalize(text: str) -> str:
    return text[:1].upper() + text[1:]


def treatment_question(subject: Subject) -> str:
    return f"{capitalize(short_name(subject))} phòng trừ thế nào?"


def short_name(subject: Subject) -> str:
    """'bọ cánh tơ (bọ trĩ)' -> 'bọ cánh tơ'."""
    return re.sub(r"\s*\([^)]*\)", "", subject.name).strip()


def _subject_questions(subject: Subject, plan: QueryPlan, text: str) -> List[str]:
    """Các khía cạnh của sâu bệnh mà câu vừa rồi chưa hỏi tới."""
    asked = plan.text.lower()
    name = capitalize(short_name(subject))
    questions: List[str] = []
    if plan.style != "overview" and not re.search(r"\b(?:dấu hiệu|triệu chứng|biểu hiện|nhận biết)\b", asked):
        questions.append(f"{name} có dấu hiệu gì?")
    if re.search(r"\btháng\s+\d", text) and not re.search(r"\b(?:tháng|mùa|khi nào|lúc nào|thời điểm)\b", asked):
        questions.append(f"{name} hại mạnh vào tháng nào?")
    if plan.style != "overview" and not plan.asks_treatment:
        questions.append(treatment_question(subject))
    return questions


def suggest_follow_ups(plan: QueryPlan, retriever: TeaLeafRetriever, used_ids: Sequence[str]) -> List[str]:
    """
    Gợi ý sau một câu trả lời.
    - Hỏi về một sâu bệnh: các khía cạnh còn lại, rồi so sánh với sâu bệnh gần giống nhất.
    - Hỏi về nhiều sâu bệnh: cách phòng trừ từng loại, hoặc cách phân biệt.
    - Hỏi về kỹ thuật: câu hỏi mẫu của những mục có nội dung gần nhất.
    """
    lexicon = retriever.lexicon
    questions: List[str] = []
    if len(plan.subjects) == 1:
        subject = plan.subjects[0]
        chunk = retriever.get_chunk(subject.chunk_id)
        questions += _subject_questions(subject, plan, chunk.text if chunk else "")
        others = (lexicon.subject_by_chunk(cid) for cid in retriever.related_ids(subject.chunk_id))
        similar = next((o for o in others if o is not None and o.topic == subject.topic), None)
        if similar is not None:
            questions.append(f"Phân biệt {short_name(subject)} với {short_name(similar)}")
    elif plan.subjects:
        if plan.asks_treatment:
            first, second = plan.subjects[:2]
            questions.append(f"Phân biệt {short_name(first)} với {short_name(second)}")
        else:
            questions += [treatment_question(s) for s in plan.subjects]
    elif used_ids:
        related = [cid for cid in retriever.related_ids(used_ids[0]) if cid in EXAMPLE_QUESTIONS and cid not in used_ids]
        questions += [EXAMPLE_QUESTIONS[cid] for cid in related[:2]]
    return list(dict.fromkeys(questions))[:MAX_SUGGESTIONS]
