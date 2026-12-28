"""
Tiền xử lý và làm sạch dữ liệu từ:
1. data/raw/ttr21_che_2013.pdf (trang 9..46) dùng PyMuPDF (pymupdf)
2. data/raw/bo_sung_dom_rong.md (tài liệu bổ sung Bệnh đốm rong - đủ 7/7 lớp Vision)

Xuất ra: data/processed/cleaned_sections.json
"""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pymupdf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_PDF_PATH = PROJECT_ROOT / "data" / "raw" / "ttr21_che_2013.pdf"
SUPP_MD_PATH = PROJECT_ROOT / "data" / "raw" / "bo_sung_dom_rong.md"
OUT_JSON_PATH = PROJECT_ROOT / "data" / "processed" / "cleaned_sections.json"

CONTENT_START_PAGE = 9   # 1-indexed
CONTENT_END_PAGE = 46    # 1-indexed

SECTION_HEADING_RE = re.compile(r"^(\d+)\.\s+(.+)$")
SUBSECTION_HEADING_RE = re.compile(r"^(?:[a-z]\)|\*|\d+\.\d+\.)\s+")
PART_ROMAN_RE = re.compile(r"^(I|II|III|IV|V)\.\s+(.+)$")


def normalize_text(text: str) -> str:
    """Chuẩn hóa Unicode NFC, thay NBSP và dọn khoảng trắng dư thừa."""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\xa0", " ").replace("\u200b", "")
    # Gộp nhiều khoảng trắng liên tiếp nhưng giữ 1 khoảng trắng
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def normalize_span_text(span: Dict[str, Any]) -> Tuple[str, bool]:
    """
    Lọc và chuẩn hóa 1 span văn bản theo font signature đã kiểm chứng:
    - Bỏ ElleFutura (running header/footer & số trang)
    - Bỏ SegoeUI-Italic (chú thích hình ảnh xen giữa văn bản)
    - Chuyển superscript '0' (size <= 7.0, flags & 1) thành ký hiệu độ '°'
    - Chuẩn hóa gạch đầu dòng TimesNewRomanPS-BoldMT '-'
    Trả về (text, is_kept).
    """
    font = span.get("font", "")
    size = float(span.get("size", 0.0))
    flags = int(span.get("flags", 0))
    raw_text = span.get("text", "")

    if "ElleFutura" in font:
        return "", False
    if "SegoeUI-Italic" in font:
        return "", False

    text = unicodedata.normalize("NFC", raw_text).replace("\xa0", " ").replace("\u200b", "")
    if not text:
        return "", False

    # Xử lý ký hiệu độ bị lưu dạng superscript '0' (ví dụ 25^0, 250 - 260^0C)
    if size <= 7.0 and (flags & 1) and text.strip() == "0":
        return "°", True

    if "TimesNewRomanPS-BoldMT" in font and text.strip() == "-":
        return "- ", True

    return text, True


def bbox_intersects(b1: Tuple[float, float, float, float], b2: Tuple[float, float, float, float], pad: float = 2.0) -> bool:
    """Kiểm tra hai bounding box (x0, y0, x1, y1) có giao nhau không."""
    x0, y0, x1, y1 = b1
    tx0, ty0, tx1, ty1 = b2
    return not (x1 < tx0 - pad or x0 > tx1 + pad or y1 < ty0 - pad or y0 > ty1 + pad)


def format_p21_fertilizer_table(table_rows: List[List[Optional[str]]]) -> str:
    """
    Chuyển bảng bón phân Trang 21 thành bảng Markdown dễ đọc cho RAG & LLM.
    Mỗi hàng trong bảng gốc gộp nhiều loại phân bằng newline -> tách từng dòng cụ thể.
    """
    md_lines = [
        "Bảng định mức bón phân cho chè kiến thiết cơ bản (kg/ha):",
        "| Tuổi chè | Loại phân | Lượng phân (kg/ha) | Số lần bón | Thời gian bón (tháng) |",
        "| :--- | :--- | :---: | :---: | :--- |",
    ]
    for row in table_rows[1:]:
        cleaned_cells = [normalize_text((cell or "").replace("\n", " / ")) for cell in row]
        # Nếu cột Loại phân có nhiều dòng, tách từng dòng ghép song song theo chỉ số
        raw_cols = [(cell or "").splitlines() for cell in row]
        age_text = normalize_text(" ".join(raw_cols[0]))
        sub_count = max(len(raw_cols[1]), len(raw_cols[2]), len(raw_cols[3]), len(raw_cols[4]))
        if sub_count > 1 and len(raw_cols[1]) == sub_count:
            for idx in range(sub_count):
                fert = normalize_text(raw_cols[1][idx])
                amt = normalize_text(raw_cols[2][idx]) if idx < len(raw_cols[2]) else ""
                times = normalize_text(raw_cols[3][idx]) if idx < len(raw_cols[3]) else ""
                months = normalize_text(raw_cols[4][idx]) if idx < len(raw_cols[4]) else ""
                md_lines.append(f"| {age_text} | {fert} | {amt} | {times} | {months} |")
        else:
            md_lines.append("| " + " | ".join(cleaned_cells) + " |")
    return "\n".join(md_lines)


def extract_page_items(page: pymupdf.Page, page_num: int) -> List[Dict[str, Any]]:
    """
    Trích xuất danh sách các dòng sạch theo thứ tự từ trên xuống dưới của 1 trang PDF,
    đồng thời chèn bảng đã format (nếu trang có bảng).
    Mỗi item: {"type": "part"|"section_start"|"line"|"table", "text": str, "is_bold": bool, "y0": float, "page": int}
    """
    table_bboxes: List[Tuple[float, float, float, float]] = []
    table_items: List[Dict[str, Any]] = []

    found_tables = page.find_tables()
    for tbl in found_tables.tables:
        bbox = tuple(tbl.bbox)
        table_bboxes.append(bbox)
        rows = tbl.extract()
        if page_num == 21 and rows:
            table_md = format_p21_fertilizer_table(rows)
            table_items.append({
                "type": "table",
                "text": table_md,
                "is_bold": False,
                "y0": bbox[1],
                "page": page_num,
            })

    text_dict = page.get_text("dict")
    items: List[Dict[str, Any]] = []

    for block in text_dict.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            l_bbox = tuple(line.get("bbox", (0, 0, 0, 0)))
            if any(bbox_intersects(l_bbox, tb) for tb in table_bboxes):
                continue

            parts: List[str] = []
            has_minion = False
            is_line_bold_heading = False
            first_meaningful_span = True

            for span in line.get("spans", []):
                txt, keep = normalize_span_text(span)
                if not keep:
                    continue
                font = span.get("font", "")
                size = float(span.get("size", 0.0))

                if "MinionPro-Bold" in font and size >= 13.0:
                    has_minion = True

                if first_meaningful_span and txt.strip():
                    first_meaningful_span = False
                    if ("OpenSans-Bold" in font or "Arial-BoldMT" in font) and "Italic" not in font and size >= 10.0:
                        is_line_bold_heading = True

                parts.append(txt)

            raw_line = "".join(parts)
            # Dọn khoảng trắng trước dấu độ (°), dấu phẩy, dấu chấm
            raw_line = re.sub(r"\s+°", "°", raw_line)
            clean_line = normalize_text(raw_line)
            if not clean_line:
                continue

            item_type = "line"
            if has_minion:
                item_type = "part"
            elif is_line_bold_heading and SECTION_HEADING_RE.match(clean_line):
                item_type = "section_start"

            items.append({
                "type": item_type,
                "text": clean_line,
                "is_bold": is_line_bold_heading,
                "y0": l_bbox[1],
                "page": page_num,
            })

    items.extend(table_items)
    items.sort(key=lambda x: x["y0"])
    return items


def merge_body_lines(lines: List[str]) -> str:
    """
    Nối các dòng mềm bị ngắt cuối dòng/cuối trang thành đoạn hoàn chỉnh.
    Giữ ngắt dòng khi bắt đầu bullet (-, +, •, *), tiểu mục (a), 7.1.), hoặc bảng Markdown (|).
    """
    merged: List[str] = []
    for line in lines:
        s = line.strip()
        if not s:
            continue

        # Chuẩn hóa chuỗi quy trình chế biến trang 44 (nối bằng mũi tên)
        if s.startswith("Nguyên liệu tươi") and "Sao diệt" in s:
            s = (
                "Nguyên liệu tươi → Bảo quản kết hợp hong héo nhẹ → Sao diệt men "
                "→ Làm nguội → Vò rũ tơi → Sấy khô → Sàng phân loại → Thành phẩm → Bao gói, bảo quản."
            )

        is_new_block = (
            s.startswith(("- ", "+ ", "• ", "* "))
            or s.startswith("|")
            or s.startswith("Bảng định mức")
            or bool(SUBSECTION_HEADING_RE.match(s))
            or (s.endswith(":") and len(s) < 60)
        )

        # Kiểm tra dòng trước đã kết thúc câu hoặc là dòng bảng/tiêu đề chưa
        if not merged:
            merged.append(s)
            continue

        prev = merged[-1]
        if (
            is_new_block
            or prev.startswith("|")
            or prev.endswith(":")
            or (prev.endswith((".", "!", "?")) and (s[0].isupper() or s[0].isdigit()))
        ):
            merged.append(s)
        else:
            # Nếu đang nối tiếp dòng quy trình trang 44 đã tách ở trên
            if "→" in prev and s.startswith(("men ", "Thành phẩm")):
                merged[-1] = prev
            else:
                merged[-1] = f"{prev} {s}"

    # Hậu xử lý nhẹ dấu câu dính khoảng trắng hoặc '250 .'
    result_lines: List[str] = []
    for ln in merged:
        ln = re.sub(r"\s+([.,;:!?])", r"\1", ln)
        ln = re.sub(r"\s+°C", "°C", ln)
        ln = re.sub(r"(\d)\s+°", r"\1°", ln)
        ln = re.sub(r"\s{2,}", " ", ln)
        # Tách tiêu đề tiểu mục a), b), c) nếu bị dính cùng dòng với nội dung tiếp theo
        ln = re.sub(r"^([a-z]\)\s+[^\n:]{3,45})\s+(Cứ |Lượng )", r"\1\n\2", ln)
        result_lines.append(ln)
    return "\n".join(result_lines)


def parse_pdf_sections(pdf_path: Path) -> List[Dict[str, Any]]:
    """Đọc toàn bộ trang 9..46 của PDF và tái tạo cây Part -> Section nối xuyên trang."""
    doc = pymupdf.open(str(pdf_path))
    all_items: List[Dict[str, Any]] = []
    for pno in range(CONTENT_START_PAGE, CONTENT_END_PAGE + 1):
        all_items.extend(extract_page_items(doc[pno - 1], pno))

    sections: List[Dict[str, Any]] = []
    current_part_id = ""
    current_part_title = ""
    current_sec: Optional[Dict[str, Any]] = None

    def flush_section() -> None:
        nonlocal current_sec
        if current_sec is None:
            return
        body = merge_body_lines(current_sec["raw_lines"])
        # Gộp chuỗi quy trình trang 44 nếu bị ngắt dòng trước khi nối
        if current_sec["section_num"] == 2 and current_sec["part_id"] == "V":
            body = re.sub(
                r"Nguyên liệu tươi\s+Bảo quản kết hợp hong héo nhẹ\s+Sao diệt\s+men\s+Làm nguội\s+Vò rũ tơi\s+Sấy khô\s+Sàng phân loại\s+Thành phẩm\s+Bao gói\s*,?\s*bảo quản\.?",
                "Nguyên liệu tươi → Bảo quản kết hợp hong héo nhẹ → Sao diệt men → Làm nguội → Vò rũ tơi → Sấy khô → Sàng phân loại → Thành phẩm → Bao gói, bảo quản.",
                body,
            )
        sections.append({
            "source": pdf_path.name,
            "is_supplemental": False,
            "part_id": current_sec["part_id"],
            "part_title": current_sec["part_title"],
            "section_num": current_sec["section_num"],
            "section_title": current_sec["section_title"],
            "pages": sorted(set(current_sec["pages"])),
            "body": body,
        })
        current_sec = None

    i = 0
    n = len(all_items)
    while i < n:
        item = all_items[i]

        if item["type"] == "part":
            flush_section()
            # Gộp các dòng MinionPro-Bold liên tiếp (VD Phần III và IV nằm trên 2 dòng)
            part_texts = [item["text"]]
            while i + 1 < n and all_items[i + 1]["type"] == "part" and all_items[i + 1]["page"] == item["page"]:
                i += 1
                part_texts.append(all_items[i]["text"])
            full_part = normalize_text(" ".join(part_texts))
            m = PART_ROMAN_RE.match(full_part)
            if m:
                current_part_id = m.group(1)
                current_part_title = full_part
            else:
                current_part_title = full_part
            i += 1
            continue

        if item["type"] == "section_start":
            flush_section()
            title_parts = [item["text"]]
            pages = [item["page"]]
            # Kiểm tra dòng tiếp theo có phải phần nối của tiêu đề nhiều dòng không (VD mục 8, 11, 12 Phần III)
            while i + 1 < n:
                nxt = all_items[i + 1]
                nt = nxt["text"]
                if (
                    nxt["type"] == "line"
                    and nxt["page"] == item["page"]
                    and not nt.startswith(("-", "+", "•", "*", "a)", "b)", "c)"))
                    and not SECTION_HEADING_RE.match(nt)
                    and not SUBSECTION_HEADING_RE.match(nt)
                    and (
                        nxt["is_bold"]
                        or "Yamamoto)" in nt
                        or "Steinm)" in nt
                        or "Imperfecta" in nt
                        or "Petch)" in nt
                    )
                ):
                    i += 1
                    title_parts.append(nt)
                else:
                    break

            full_title = normalize_text(" ".join(title_parts))
            m_sec = SECTION_HEADING_RE.match(full_title)
            sec_num = int(m_sec.group(1)) if m_sec else 0
            current_sec = {
                "part_id": current_part_id,
                "part_title": current_part_title,
                "section_num": sec_num,
                "section_title": full_title,
                "pages": pages,
                "raw_lines": [],
            }
            i += 1
            continue

        # Nội dung thường hoặc bảng
        if current_sec is not None:
            current_sec["pages"].append(item["page"])
            if item["type"] == "table":
                current_sec["raw_lines"].extend(item["text"].splitlines())
            else:
                current_sec["raw_lines"].append(item["text"])

        i += 1

    flush_section()
    return sections


def parse_supplemental_markdown(md_path: Path) -> List[Dict[str, Any]]:
    """Đọc file bổ sung Bệnh đốm rong (bo_sung_dom_rong.md) thành section chuẩn hóa."""
    raw = md_path.read_text(encoding="utf-8")
    # Bỏ frontmatter YAML ở đầu file
    body_text = re.sub(r"^---\s*\n.*?\n---\s*\n", "", raw, flags=re.DOTALL).strip()
    lines = body_text.splitlines()
    title = "Bệnh đốm rong (tảo đỏ) hại chè (Cephaleuros virescens Kunze)"
    content_lines: List[str] = []
    for ln in lines:
        if ln.startswith("# ") and len(content_lines) == 0:
            title = ln[2:].strip()
        else:
            content_lines.append(ln)

    clean_body = "\n".join(content_lines).strip()
    return [
        {
            "source": md_path.name,
            "is_supplemental": True,
            "part_id": "SUPP",
            "part_title": "Tài liệu bổ sung chuyên môn (Phủ lớp Tea algal leaf spot)",
            "section_num": 1,
            "section_title": title,
            "pages": [],
            "body": clean_body,
        }
    ]


def run_ingest() -> List[Dict[str, Any]]:
    """Chạy toàn bộ pha Ingest & Cleaning và ghi ra cleaned_sections.json."""
    if not RAW_PDF_PATH.exists():
        raise FileNotFoundError(f"Không tìm thấy PDF nguồn: {RAW_PDF_PATH}")
    if not SUPP_MD_PATH.exists():
        raise FileNotFoundError(f"Không tìm thấy tài liệu bổ sung: {SUPP_MD_PATH}")

    pdf_sections = parse_pdf_sections(RAW_PDF_PATH)
    supp_sections = parse_supplemental_markdown(SUPP_MD_PATH)
    all_sections = pdf_sections + supp_sections

    OUT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON_PATH.write_text(
        json.dumps(all_sections, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return all_sections


if __name__ == "__main__":
    sections = run_ingest()
    print(f"Đã trích xuất và làm sạch {len(sections)} sections -> {OUT_JSON_PATH}")
    by_part: Dict[str, int] = {}
    for s in sections:
        by_part[s["part_id"]] = by_part.get(s["part_id"], 0) + 1
    print("Thống kê theo Part:", by_part)
    for s in sections:
        if s["part_id"] in ("III", "SUPP") or (s["part_id"] == "I" and s["section_num"] == 15):
            print(f"  [{s['part_id']}.{s['section_num']}] pages={s['pages']} len={len(s['body'])} | {s['section_title']}")
