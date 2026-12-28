"""
Tạo semantic chunks (section-aware) từ data/processed/cleaned_sections.json
và gắn metadata ánh xạ đủ 7/7 lớp Vision trong config.py (cộng thêm Blister_Blight).

Xuất ra:
- data/processed/chunks.jsonl
- data/processed/chunk_summary.md
"""

from __future__ import annotations

import json
import re
import statistics
import sys
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import CLASS_MAPPING  # noqa: E402

IN_SECTIONS_PATH = PROJECT_ROOT / "data" / "processed" / "cleaned_sections.json"
OUT_CHUNKS_PATH = PROJECT_ROOT / "data" / "processed" / "chunks.jsonl"
OUT_SUMMARY_PATH = PROJECT_ROOT / "data" / "processed" / "chunk_summary.md"

MAX_GENERAL_CHUNK_CHARS = 1600

# Danh sách hoạt chất/thuốc cũ cần cảnh báo đối chiếu Danh mục thuốc BVTV hiện hành
DEPRECATED_CHEMICAL_PATTERNS: List[Tuple[str, str]] = [
    ("Carbendazim", r"\bcarbendazim\b"),
    ("Benlate / Benomyl", r"\b(?:benlate|benomyl)\b"),
    ("Chlorpyrifos", r"\bchlorpyrifos\b"),
    ("Fipronil", r"\bfipronil\b"),
    ("2,4-D", r"\b2,4-d\b"),
]

# Từ khóa nhận diện thông tin thuốc BVTV
PESTICIDE_INFO_RE = re.compile(
    r"(?:thuốc\s+(?:bvtv|bảo vệ thực vật|trừ\s+(?:sâu|bệnh|nhện|nấm)|hóa học|phòng trừ|benlate)"
    r"|phun\s+(?:thuốc|trừ|dung dịch|\d+\s*lít)"
    r"|dùng thuốc\s+[A-Z]|thời gian cách ly|độ độc|nguyên tắc 4 đúng"
    r"|\b\d+(?:[.,]\d+)?\s*(?:EC|WP|SL|WG|SC|DF|EW|GR|SP|BTN|ND)\b)",
    flags=re.IGNORECASE,
)

# Bảng ánh xạ cho Phần III (1..12) và Tài liệu bổ sung (SUPP.1)
DISEASE_METADATA_MAP: Dict[Tuple[str, int], Dict[str, Any]] = {
    ("SUPP", 1): {
        "slug": "benh_dom_rong",
        "topic": "disease",
        "vision_class_ids": [0],
        "vision_class_keys": ["tea_algal_leaf_spot", "leaf_red_rust"],
        "aliases": [
            "bệnh đốm rong", "benh dom rong", "đốm tảo", "dom tao",
            "tảo đỏ", "tao do", "gỉ đỏ lá chè", "gi do la che",
            "tea algal leaf spot", "leaf red rust", "cephaleuros virescens",
        ],
    },
    ("III", 1): {
        "slug": "ray_xanh",
        "topic": "pest",
        "vision_class_ids": [5],
        "vision_class_keys": ["green_mirid_bug"],
        "aliases": [
            "rầy xanh", "ray xanh", "empoasca flavescens",
            "bọ xít xanh", "bo xit xanh", "green mirid bug",
        ],
    },
    ("III", 2): {
        "slug": "bo_canh_to",
        "topic": "pest",
        "vision_class_ids": [5],
        "vision_class_keys": ["green_mirid_bug"],
        "aliases": [
            "bọ cánh tơ", "bo canh to", "bọ trĩ", "bo tri",
            "physothrips setiventris", "bọ xít xanh", "green mirid bug",
        ],
    },
    ("III", 3): {
        "slug": "bo_xit_muoi",
        "topic": "pest",
        "vision_class_ids": [3],
        "vision_class_keys": ["helopeltis", "tea_mosquito_bug"],
        "aliases": [
            "bọ xít muỗi", "bo xit muoi", "helopeltis",
            "helopeltis theivora", "tea mosquito bug",
        ],
    },
    ("III", 4): {
        "slug": "nhen_do_nau",
        "topic": "pest",
        "vision_class_ids": [4],
        "vision_class_keys": ["red_spider", "red_spider_mite"],
        "aliases": [
            "nhện đỏ", "nhen do", "nhện đỏ nâu", "nhen do nau",
            "red spider", "red spider mite", "oligonychus coffeae",
        ],
    },
    ("III", 5): {
        "slug": "sau_chum",
        "topic": "pest",
        "vision_class_ids": [],
        "vision_class_keys": [],
        "aliases": ["sâu chùm", "sau chum", "andraca bipunctata"],
    },
    ("III", 6): {
        "slug": "sau_rom",
        "topic": "pest",
        "vision_class_ids": [],
        "vision_class_keys": [],
        "aliases": ["sâu róm", "sau rom", "euproctis pseudoconspersa"],
    },
    ("III", 7): {
        "slug": "benh_phong_la",
        "topic": "disease",
        "vision_class_ids": [],
        "vision_class_keys": ["blister_blight"],
        "aliases": [
            "bệnh phồng lá", "benh phong la", "phồng lá chè",
            "blister blight", "exobasidium vexans",
        ],
    },
    ("III", 8): {
        "slug": "benh_thoi_bup",
        "topic": "disease",
        "vision_class_ids": [],
        "vision_class_keys": [],
        "aliases": [
            "bệnh thối búp", "benh thoi bup", "thối búp chè",
            "colletotrichum theae-sinensis", "collectotrichum theae-sinensis",
        ],
    },
    ("III", 9): {
        "slug": "benh_cham_xam",
        "topic": "disease",
        "vision_class_ids": [2],
        "vision_class_keys": ["gray_blight"],
        "aliases": [
            "bệnh chấm xám", "benh cham xam", "đốm xám", "dom xam",
            "gray blight", "pestalozzia theae", "pestalotiopsis theae",
        ],
    },
    ("III", 10): {
        "slug": "benh_dom_nau",
        "topic": "disease",
        "vision_class_ids": [1],
        "vision_class_keys": ["brown_blight"],
        "aliases": [
            "bệnh đốm nâu", "benh dom nau", "thối nâu lá", "thoi nau la",
            "cháy lá nâu", "brown blight", "colletotrichum camellia", "colletotrichum camelliae",
        ],
    },
    ("III", 11): {
        "slug": "benh_dan_cao",
        "topic": "disease",
        "vision_class_ids": [],
        "vision_class_keys": [],
        "aliases": [
            "bệnh dán cao", "benh dan cao", "nấm cao", "nam cao",
            "septobasidium theae",
        ],
    },
    ("III", 12): {
        "slug": "benh_kho_canh",
        "topic": "disease",
        "vision_class_ids": [],
        "vision_class_keys": [],
        "aliases": [
            "bệnh khô cành", "benh kho canh", "loét cành chè", "loet canh che",
            "physalospora neglecta", "marcophoma theicola", "macrophoma theicola",
        ],
    },
}


def slugify_vi(text: str, max_len: int = 42) -> str:
    """Chuyển tiêu đề tiếng Việt sang slug ASCII an toàn cho chunk_id."""
    text = text.replace("đ", "d").replace("Đ", "D")
    nfkd = unicodedata.normalize("NFKD", text)
    ascii_str = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    ascii_str = re.sub(r"^\d+\.\s*", "", ascii_str).lower()
    ascii_str = re.sub(r"[^a-z0-9]+", "_", ascii_str).strip("_")
    return ascii_str[:max_len].strip("_")


def strip_diacritics(text: str) -> str:
    text = text.replace("đ", "d").replace("Đ", "D")
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch)).lower()


def detect_deprecated_chemicals(text: str) -> List[str]:
    found: List[str] = []
    for label, pattern in DEPRECATED_CHEMICAL_PATTERNS:
        if re.search(pattern, text, flags=re.IGNORECASE):
            found.append(label)
    return found


def build_context_header(sec: Dict[str, Any], sub_label: Optional[str] = None) -> str:
    if sec.get("is_supplemental"):
        base = f"[Tài liệu bổ sung nông học | {sec['section_title']}"
    else:
        pages_str = ", ".join(str(p) for p in sec.get("pages", []))
        base = f"[{sec['part_title']} | {sec['section_title']} | Trang {pages_str}"
    if sub_label:
        base += f" | {sub_label}"
    return base + "]"


def build_chunk_record(
    chunk_id: str,
    sec: Dict[str, Any],
    body: str,
    topic: str,
    vision_class_ids: List[int],
    vision_class_keys: List[str],
    aliases: List[str],
    sub_label: Optional[str] = None,
) -> Dict[str, Any]:
    header = build_context_header(sec, sub_label=sub_label)
    full_text = f"{header}\n{body.strip()}"
    has_pest_info = bool(PESTICIDE_INFO_RE.search(full_text)) or topic == "pesticide_safety"
    deprecated = detect_deprecated_chemicals(full_text)

    # Luôn kèm dạng không dấu của section_title vào aliases để hỗ trợ lookup
    clean_title = re.sub(r"^\d+\.\s*", "", sec["section_title"]).strip()
    merged_aliases = list(dict.fromkeys(aliases + [clean_title.lower(), strip_diacritics(clean_title)]))

    return {
        "chunk_id": chunk_id,
        "source": sec["source"],
        "is_supplemental": bool(sec.get("is_supplemental", False)),
        "part_id": sec["part_id"],
        "part_title": sec["part_title"],
        "section_title": sec["section_title"],
        "sub_section": sub_label,
        "topic": topic,
        "pages": sec.get("pages", []),
        "vision_class_ids": vision_class_ids,
        "vision_class_keys": vision_class_keys,
        "aliases": merged_aliases,
        "has_pesticide_info": has_pest_info,
        "deprecated_chemicals_mentioned": deprecated,
        "char_count": len(full_text),
        "word_count": len(full_text.split()),
        "text": full_text,
    }


def split_long_section(sec: Dict[str, Any], max_chars: int = MAX_GENERAL_CHUNK_CHARS) -> List[Tuple[Optional[str], str]]:
    """
    Tách section dài (> max_chars) theo tiểu mục ('* ...', 'a) ...', '## ...')
    sao cho mỗi phần giữ được tiêu đề ngữ cảnh con và kích thước cân đối.
    """
    body = sec["body"].strip()
    if len(body) <= max_chars:
        return [(None, body)]

    lines = body.splitlines()
    blocks: List[Tuple[str, List[str]]] = []
    cur_heading = ""
    cur_lines: List[str] = []

    for ln in lines:
        s = ln.strip()
        is_sub = bool(re.match(r"^(?:\*\s+.+?:|[a-z]\)\s+.+|##\s+.+)$", s))
        if is_sub and cur_lines:
            blocks.append((cur_heading, cur_lines))
            cur_heading = s.lstrip("#* ").rstrip(":")
            cur_lines = [ln]
        else:
            if is_sub and not cur_heading:
                cur_heading = s.lstrip("#* ").rstrip(":")
            cur_lines.append(ln)
    if cur_lines:
        blocks.append((cur_heading, cur_lines))

    if len(blocks) <= 1:
        return [(None, body)]

    # Nhóm các block nhỏ liên tiếp lại để tránh tạo chunk quá vụn (< 400 ký tự)
    grouped: List[Tuple[Optional[str], str]] = []
    acc_labels: List[str] = []
    acc_texts: List[str] = []

    for lbl, b_lines in blocks:
        b_text = "\n".join(b_lines).strip()
        candidate_len = sum(len(x) for x in acc_texts) + len(b_text)
        if acc_texts and candidate_len > max_chars:
            sub_lbl = " / ".join(dict.fromkeys([x for x in acc_labels if x])) or None
            grouped.append((sub_lbl, "\n".join(acc_texts).strip()))
            acc_labels = [lbl] if lbl else []
            acc_texts = [b_text]
        else:
            if lbl:
                acc_labels.append(lbl)
            acc_texts.append(b_text)

    if acc_texts:
        sub_lbl = " / ".join(dict.fromkeys([x for x in acc_labels if x])) or None
        grouped.append((sub_lbl, "\n".join(acc_texts).strip()))

    return grouped


def build_chunks(sections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Áp dụng chiến lược chunking theo từng Phần của tài liệu."""
    chunks: List[Dict[str, Any]] = []

    # Tổ chức tra cứu Phần IV để gộp thông minh 1+2 và 3+4+5
    part4_by_num: Dict[int, Dict[str, Any]] = {
        s["section_num"]: s for s in sections if s["part_id"] == "IV"
    }
    handled_p4 = False

    for sec in sections:
        pid = sec["part_id"]
        snum = sec["section_num"]

        # 1. Phần III & Tài liệu bổ sung: giữ 1 chunk trọn vẹn cho mỗi đối tượng sâu/bệnh
        if (pid, snum) in DISEASE_METADATA_MAP:
            meta = DISEASE_METADATA_MAP[(pid, snum)]
            prefix = "supp" if pid == "SUPP" else "p3"
            cid = f"{prefix}_{snum:02d}_{meta['slug']}"
            chunks.append(
                build_chunk_record(
                    chunk_id=cid,
                    sec=sec,
                    body=sec["body"],
                    topic=meta["topic"],
                    vision_class_ids=meta["vision_class_ids"],
                    vision_class_keys=meta["vision_class_keys"],
                    aliases=meta["aliases"],
                )
            )
            continue

        # 2. Phần IV: gộp theo nhóm chủ đề an toàn BVTV
        if pid == "IV":
            if handled_p4:
                continue
            handled_p4 = True

            # Nhóm 1: Khái niệm + Thời gian cách ly
            s1, s2 = part4_by_num[1], part4_by_num[2]
            merged_12_sec = {
                "source": s1["source"],
                "is_supplemental": False,
                "part_id": "IV",
                "part_title": s1["part_title"],
                "section_num": 1,
                "section_title": "1. Khái niệm & 2. Thời gian cách ly thuốc BVTV",
                "pages": sorted(set(s1["pages"] + s2["pages"])),
            }
            body_12 = f"{s1['section_title']}\n{s1['body']}\n\n{s2['section_title']}\n{s2['body']}"
            chunks.append(
                build_chunk_record(
                    chunk_id="p4_01_khai_niem_cach_ly",
                    sec=merged_12_sec,
                    body=body_12,
                    topic="pesticide_safety",
                    vision_class_ids=[],
                    vision_class_keys=[],
                    aliases=[
                        "thời gian cách ly", "thoi gian cach ly", "cách ly 48 giờ",
                        "thuốc bảo vệ thực vật", "thuoc bvtv",
                    ],
                )
            )

            # Nhóm 2: Phân nhóm dạng thuốc (3. Nước + 4. Bột + 5. Hạt)
            s3, s4, s5 = part4_by_num[3], part4_by_num[4], part4_by_num[5]
            merged_345_sec = {
                "source": s3["source"],
                "is_supplemental": False,
                "part_id": "IV",
                "part_title": s3["part_title"],
                "section_num": 3,
                "section_title": "3-5. Phân nhóm dạng thuốc BVTV (Nước, Bột, Hạt)",
                "pages": sorted(set(s3["pages"] + s4["pages"] + s5["pages"])),
            }
            body_345 = (
                f"{s3['section_title']}\n{s3['body']}\n\n"
                f"{s4['section_title']}\n{s4['body']}\n\n"
                f"{s5['section_title']}\n{s5['body']}"
            )
            chunks.append(
                build_chunk_record(
                    chunk_id="p4_02_phan_nhom_dang_thuoc",
                    sec=merged_345_sec,
                    body=body_345,
                    topic="pesticide_safety",
                    vision_class_ids=[],
                    vision_class_keys=[],
                    aliases=[
                        "nhóm thuốc nước", "nhóm thuốc bột", "nhóm thuốc hạt",
                        "ký hiệu EC WP SL WG SC", "ky hieu thuoc bvtv",
                    ],
                )
            )

            # Nhóm 3: Độ độc của thuốc (mục 6)
            s6 = part4_by_num[6]
            chunks.append(
                build_chunk_record(
                    chunk_id="p4_03_phan_loai_do_doc",
                    sec=s6,
                    body=s6["body"],
                    topic="pesticide_safety",
                    vision_class_ids=[],
                    vision_class_keys=[],
                    aliases=[
                        "độ độc thuốc bvtv", "do doc thuoc", "nhóm i ii iii iv",
                        "vạch màu độ độc", "nhận dạng độ độc",
                    ],
                )
            )

            # Nhóm 4: Nguyên tắc 4 đúng (mục 7)
            s7 = part4_by_num[7]
            chunks.append(
                build_chunk_record(
                    chunk_id="p4_04_nguyen_tac_4_dung",
                    sec=s7,
                    body=s7["body"],
                    topic="pesticide_safety",
                    vision_class_ids=[],
                    vision_class_keys=[],
                    aliases=[
                        "nguyên tắc 4 đúng", "nguyen tac 4 dung", "dùng đúng thuốc",
                        "dùng đúng lúc", "dùng đúng liều lượng", "dùng đúng kỹ thuật",
                        "cách pha thuốc", "cách phun thuốc",
                    ],
                )
            )
            continue

        # 3. Phần I, II, V: tách nhẹ nếu quá dài, gắn ánh xạ Healthy leaf cho Phần II
        if pid == "I":
            topic = "cultivation"
            v_ids, v_keys, aliases = [], [], []
        elif pid == "II":
            topic = "care_prevention"
            # Liên kết chăm sóc chè kinh doanh với lớp Healthy leaf (class_id=6)
            v_ids = [6]
            v_keys = ["healthy_leaf", "healthy_leaves"]
            aliases = ["lá chè khỏe mạnh", "healthy leaf", "chăm sóc chè kinh doanh", "phòng bệnh chè"]
        elif pid == "V":
            topic = "processing"
            v_ids, v_keys, aliases = [], [], []
        else:
            topic = "cultivation"
            v_ids, v_keys, aliases = [], [], []

        parts = split_long_section(sec, max_chars=MAX_GENERAL_CHUNK_CHARS)
        slug = slugify_vi(sec["section_title"])
        for part_idx, (sub_lbl, sub_body) in enumerate(parts, start=1):
            suffix = f"_part{part_idx}" if len(parts) > 1 else ""
            cid = f"p{pid.lower()}_{snum:02d}_{slug}{suffix}"
            chunks.append(
                build_chunk_record(
                    chunk_id=cid,
                    sec=sec,
                    body=sub_body,
                    topic=topic,
                    vision_class_ids=v_ids,
                    vision_class_keys=v_keys,
                    aliases=aliases,
                    sub_label=sub_lbl,
                )
            )

    return chunks


def write_summary_markdown(chunks: List[Dict[str, Any]], out_path: Path) -> None:
    """Tạo file chunk_summary.md phục vụ kiểm tra trực quan chất lượng chunking."""
    char_lens = [c["char_count"] for c in chunks]
    word_lens = [c["word_count"] for c in chunks]

    by_topic: Dict[str, int] = {}
    for c in chunks:
        by_topic[c["topic"]] = by_topic.get(c["topic"], 0) + 1

    lines: List[str] = [
        "# Tổng hợp kết quả Chunking dữ liệu RAG Chè Xanh (Đủ 7/7 lớp Vision)",
        "",
        "## 1. Thống kê tổng quan",
        f"- **Tổng số chunks:** `{len(chunks)}`",
        f"- **Độ dài ký tự (chars):** Min `{min(char_lens)}` · Median `{int(statistics.median(char_lens))}` · Max `{max(char_lens)}`",
        f"- **Độ dài từ (words):** Min `{min(word_lens)}` · Median `{int(statistics.median(word_lens))}` · Max `{max(word_lens)}`",
        f"- **Phân bố theo topic:** `{json.dumps(by_topic, ensure_ascii=False)}`",
        "",
        "## 2. Bảng ánh xạ 7/7 lớp Vision (`config.py`) + lớp Assam mở rộng",
        "| Class ID | Tên lớp Vision | Tên tiếng Việt | Chunk IDs ánh xạ | Nguồn |",
        "| :---: | :--- | :--- | :--- | :--- |",
    ]

    for cls_info in CLASS_MAPPING:
        cid = cls_info["class_id"]
        matched = [c for c in chunks if cid in c["vision_class_ids"]]
        c_ids_str = ", ".join(f"`{c['chunk_id']}`" for c in matched) or "*(Chưa có)*"
        sources_str = ", ".join(sorted(set(c["source"] for c in matched)))
        lines.append(
            f"| **{cid}** | `{cls_info['disease']}` | {cls_info['disease_vi']} | {c_ids_str} | `{sources_str}` |"
        )

    blister = [c for c in chunks if "blister_blight" in c["vision_class_keys"]]
    lines.append(
        f"| *Assam* | `Blister_Blight` | Bệnh phồng lá chè | "
        + ", ".join(f"`{c['chunk_id']}`" for c in blister)
        + " | `ttr21_che_2013.pdf` |"
    )

    lines.extend([
        "",
        "## 3. Cảnh báo hoạt chất/thuốc BVTV cũ (tài liệu 2013)",
        "| Chunk ID | Mục | Hóa chất cũ phát hiện |",
        "| :--- | :--- | :--- |",
    ])
    for c in chunks:
        if c["deprecated_chemicals_mentioned"]:
            lines.append(
                f"| `{c['chunk_id']}` | {c['section_title']} | {', '.join(c['deprecated_chemicals_mentioned'])} |"
            )

    lines.extend([
        "",
        "## 4. Danh sách toàn bộ Chunks",
        "| # | Chunk ID | Topic | Pages | Chars | Words | BVTV | Preview |",
        "| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :--- |",
    ])
    for idx, c in enumerate(chunks, start=1):
        pages_str = ",".join(str(p) for p in c["pages"]) if c["pages"] else "Supp"
        preview = c["text"].splitlines()[1] if len(c["text"].splitlines()) > 1 else c["text"]
        preview = preview[:90].replace("|", "/")
        bvtv_flag = "Yes" if c["has_pesticide_info"] else "No"
        lines.append(
            f"| {idx} | `{c['chunk_id']}` | `{c['topic']}` | {pages_str} | {c['char_count']} | {c['word_count']} | {bvtv_flag} | {preview}... |"
        )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_chunking() -> List[Dict[str, Any]]:
    if not IN_SECTIONS_PATH.exists():
        raise FileNotFoundError(f"Chưa có file {IN_SECTIONS_PATH}. Hãy chạy python rag/ingest.py trước.")
    sections = json.loads(IN_SECTIONS_PATH.read_text(encoding="utf-8"))
    chunks = build_chunks(sections)

    with OUT_CHUNKS_PATH.open("w", encoding="utf-8") as f:
        for ch in chunks:
            f.write(json.dumps(ch, ensure_ascii=False) + "\n")

    write_summary_markdown(chunks, OUT_SUMMARY_PATH)
    return chunks


if __name__ == "__main__":
    chunks = run_chunking()
    print(f"Đã tạo {len(chunks)} chunks -> {OUT_CHUNKS_PATH}")
    print(f"Đã tạo báo cáo tổng hợp -> {OUT_SUMMARY_PATH}")
