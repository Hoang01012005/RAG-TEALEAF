"""
Câu hỏi theo tháng ("tháng này nên làm gì cho chè", "tháng 3 chè hay bị gì"): tra thẳng các mốc tháng trong tài liệu.

Tháng không ghi cứng ở đây mà đọc từ đúng câu của tài liệu; câu nào không còn trong tài liệu thì việc đó tự biến mất.
"""

from __future__ import annotations

import re
from typing import Callable, Dict, List, Tuple

from rag.context_builder import months_in, split_units

_WORK_RE = re.compile(r"\b(?:làm|chăm sóc|chăm|việc)\s+(?:những\s+)?(?:(?:việc|chè|cho chè|cây chè|vườn chè)\s+)?(?:gì|nào|thế nào|như thế nào|ra sao|sao)\b")
_TROUBLE_RE = re.compile(r"\b(?:bị|mắc|gặp|sợ|lo)\s+(?:những\s+)?(?:gì|cái gì|vấn đề gì)\b")

# (nhóm chè, mục tài liệu, mẫu nhận ra câu gốc, việc cần làm)
_TASKS: Tuple[Tuple[str, str, str, str], ...] = (
    ("Chè kinh doanh", "pii_01_don_che", r"^\W*Thời vụ từ tháng", "đốn chè"),
    ("Chè kinh doanh", "pii_04_tu_goc_va_ep_xanh", r"^\W*Ép xanh: Kết thúc", "đốn phớt rồi vùi cành lá chè đốn làm phân (ép xanh)"),
    ("Chè kinh doanh", "pii_02_hai_che_kinh_doanh", r"rà sửa tán", "rà sửa tán bằng máy đốn, ngay sau lứa hái"),
    ("Chè kinh doanh", "pii_03_bon_phan_cho_che_kinh_doanh", r"^\W*Lần \d \(tháng", "bón phân {detail}"),
    ("Chè 1 - 3 tuổi", "pi_13_don_che_kien_thiet_co_ban", r"^\W*Thời vụ: Tháng", "đốn tạo hình, trời rét quá thì đốn muộn lại"),
    ("Chè 1 - 3 tuổi", "pi_15_bon_phan_cho_che_kien_thiet_co_ban", r"Urê: lượng phân", "bón urê"),
    ("Chè 1 - 3 tuổi", "pi_15_bon_phan_cho_che_kien_thiet_co_ban", r"Supe lân: lượng phân", "bón supe lân"),
    ("Chè 1 - 3 tuổi", "pi_15_bon_phan_cho_che_kien_thiet_co_ban", r"Kali clorua: lượng phân", "bón kali clorua"),
    ("Chè 1 - 3 tuổi", "pi_15_bon_phan_cho_che_kien_thiet_co_ban", r"Hữu cơ[^:]*: lượng phân", "bón phân hữu cơ nếu có"),
    ("Trồng mới", "pi_04_lam_dat_va_trong_cay_phan_xanh", r"^\W*Thời vụ làm đất", "làm đất, xong trước khi trồng ít nhất 1 tháng"),
    ("Trồng mới", "pi_04_lam_dat_va_trong_cay_phan_xanh", r"^\W*Thời vụ gieo", "gieo cây phân xanh"),
    ("Trồng mới", "pi_07_thoi_vu_trong_che", r"^\W*Vụ Xuân: Tháng", "trồng chè vụ Xuân ở miền núi phía Bắc, khi độ ẩm đất trên 80%"),
    ("Trồng mới", "pi_07_thoi_vu_trong_che", r"^\W*Vụ Thu: Tháng", "trồng chè vụ Thu ở miền núi phía Bắc"),
    ("Trồng mới", "pi_07_thoi_vu_trong_che", r"Bắc Trung Bộ.*tháng", "trồng chè vụ Thu ở Bắc Trung Bộ"),
    ("Trồng mới", "pi_07_thoi_vu_trong_che", r"Tây Nguyên.*[Tt]háng", "trồng chè ở Tây Nguyên (Lâm Đồng)"),
)


def asks_month_work(text: str) -> bool:
    return bool(_WORK_RE.search(text))


def asks_month_trouble(text: str) -> bool:
    return bool(_TROUBLE_RE.search(text))


def month_tasks(month: int, body_of: Callable[[str], str]) -> Tuple[List[str], List[str]]:
    """Các việc của tháng, xếp theo nhóm chè. Trả về (các dòng, các mục được trích theo thứ tự [1], [2]...)."""
    groups: Dict[str, List[str]] = {}
    sources: List[str] = []
    for group, chunk_id, pattern, task in _TASKS:
        units = [u for u in split_units(body_of(chunk_id)) if re.search(pattern, u) and month in months_in(u)]
        if not units:
            continue
        if chunk_id not in sources:
            sources.append(chunk_id)
        detail = units[0].split(":", 1)[-1].strip(" .").replace("Bón ", "")
        if "{detail}" in task:
            detail = f"{detail} của lượng cả năm"
        groups.setdefault(group, []).append(f"{task.format(detail=detail)} [{sources.index(chunk_id) + 1}]")
    return [f"- **{group}:** {'; '.join(tasks)}." for group, tasks in groups.items()], sources
