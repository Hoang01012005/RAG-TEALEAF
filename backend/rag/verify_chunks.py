"""
Kiểm định chất lượng dữ liệu đã xử lý & chunking trong data/processed/chunks.jsonl.
Kiểm tra:
1. Không lọt running header/footer hay chú thích ảnh
2. Không còn lỗi ký hiệu độ ('250.', '250 - 260 0C')
3. Toàn bộ 12 mục Phần III (bao gồm các mục cắt ngang trang) giữ đủ triệu chứng + phòng trừ
4. Bảng bón phân Trang 21 sạch và không trùng lặp
5. Đủ 7/7 class_id (0..6) theo config.py + Blister_Blight
6. Phát hiện đúng hóa chất cũ (Carbendazim, Benlate)
"""

from __future__ import annotations

import json
import re
import statistics
import sys
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import CLASS_MAPPING  # noqa: E402

CHUNKS_PATH = PROJECT_ROOT / "data" / "processed" / "chunks.jsonl"


def load_chunks() -> List[Dict]:
    if not CHUNKS_PATH.exists():
        raise FileNotFoundError(f"Không tìm thấy {CHUNKS_PATH}")
    chunks = []
    with CHUNKS_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                chunks.append(json.loads(line))
    return chunks


def verify() -> None:
    chunks = load_chunks()
    assert len(chunks) > 0, "Danh sách chunk rỗng!"

    # 1. Không trùng chunk_id
    chunk_ids = [c["chunk_id"] for c in chunks]
    assert len(chunk_ids) == len(set(chunk_ids)), "Phát hiện chunk_id bị trùng!"

    # 2. Kiểm tra sạch header/footer và chú thích ảnh
    forbidden_substrings = [
        "KỸ THUẬT SẢN XUẤT VÀ CHẾ BIẾN CHÈ XANH",
        "QUY MÔ HỘ VÀ NHÓM HỘ GIA ĐÌNH",
        "Trứng bọ xít",
        "Bọ xít trưởng thành",
        "Vết bệnh phồng lá mới",
        "Nương chè bị rầy xanh gây hại",
        "Triệu chứng lá chè bị hại bởi nhện đỏ nâu",
        "Trưởng thành sâu chùm",
    ]
    for c in chunks:
        for bad in forbidden_substrings:
            assert bad not in c["text"], f"Phát hiện text rác '{bad}' trong chunk {c['chunk_id']}"

    # 3. Kiểm tra chuẩn hóa ký hiệu độ C và độ dốc
    all_text = "\n".join(c["text"] for c in chunks)
    assert "250 - 260°C" in all_text, "Thiếu '250 - 260°C' sau chuẩn hóa!"
    assert "Không quá 25°." in all_text, "Thiếu 'Không quá 25°.' sau chuẩn hóa!"
    assert not re.search(r"\b260\s*0C\b", all_text), "Vẫn còn lỗi '260 0C'!"

    # 4. Kiểm tra đủ 12 mục Phần III và các mục xuyên trang có cả Biện pháp phòng trừ
    p3_chunks = [c for c in chunks if c["part_id"] == "III"]
    assert len(p3_chunks) == 12, f"Phần III phải có đủ 12 chunks, hiện có {len(p3_chunks)}"

    cross_page_diseases = {
        "p3_07_benh_phong_la": [34, 35],
        "p3_08_benh_thoi_bup": [35, 36],
        "p3_09_benh_cham_xam": [36],
        "p3_12_benh_kho_canh": [38, 39],
    }
    by_id = {c["chunk_id"]: c for c in chunks}
    for cid, expected_pages in cross_page_diseases.items():
        assert cid in by_id, f"Thiếu chunk {cid}"
        ch = by_id[cid]
        assert "Biện pháp phòng trừ" in ch["text"], f"{cid} thiếu phần 'Biện pháp phòng trừ'"
        for p in expected_pages:
            assert p in ch["pages"], f"{cid} thiếu trang {p} (hiện có {ch['pages']})"

    # Kiểm tra riêng Bệnh chấm xám phải giữ nguyên đoạn đầu sang trang 37 hay không (kết thúc ở trang 36 vì trang 37 chỉ là caption ảnh!)
    assert "Daconil 75WP, 500SC" in by_id["p3_09_benh_cham_xam"]["text"], "Bệnh chấm xám thiếu danh sách thuốc!"

    # 5. Kiểm tra bảng bón phân Trang 21 không trùng dòng và có định dạng Markdown
    p1_15 = [c for c in chunks if c["chunk_id"].startswith("pi_15_")]
    assert len(p1_15) == 1, "Mục I.15 phải là 1 chunk"
    t15 = p1_15[0]["text"]
    assert "| Tuổi chè | Loại phân |" in t15, "Thiếu bảng Markdown ở I.15!"
    assert t15.count("15.000 - 20.000") == 1, "Dữ liệu bảng I.15 bị trùng lặp!"

    # 6. Kiểm tra phủ đủ 7/7 lớp Vision theo config.py + Blister_Blight
    covered_ids = set()
    covered_keys = set()
    for c in chunks:
        covered_ids.update(c["vision_class_ids"])
        covered_keys.update(c["vision_class_keys"])

    expected_ids = {item["class_id"] for item in CLASS_MAPPING}
    assert covered_ids == expected_ids, f"Chưa phủ đủ 7/7 class_id! Thiếu: {expected_ids - covered_ids}"
    assert "blister_blight" in covered_keys, "Thiếu key mở rộng blister_blight!"

    # 7. Kiểm tra nhận diện hóa chất cũ (Carbendazim, Benlate) và cờ has_pesticide_info
    assert "Carbendazim" in by_id["p3_11_benh_dan_cao"]["deprecated_chemicals_mentioned"], (
        "Không phát hiện Carbendazim trong Bệnh dán cao!"
    )
    assert "Benlate / Benomyl" in by_id["p3_12_benh_kho_canh"]["deprecated_chemicals_mentioned"], (
        "Không phát hiện Benlate trong Bệnh khô cành!"
    )
    assert by_id["p3_12_benh_kho_canh"]["has_pesticide_info"] is True, (
        "Bệnh khô cành có nhắc thuốc Benlate nên has_pesticide_info phải là True!"
    )

    # 8. Báo cáo thống kê
    char_lens = [c["char_count"] for c in chunks]
    word_lens = [c["word_count"] for c in chunks]
    print("=" * 65)
    print("VERIFY CHUNKS: ALL ASSERTIONS PASSED (100%)")
    print("=" * 65)
    print(f"Tổng số chunks : {len(chunks)}")
    print(f"Độ dài (chars) : min={min(char_lens)}, median={int(statistics.median(char_lens))}, max={max(char_lens)}")
    print(f"Độ dài (words) : min={min(word_lens)}, median={int(statistics.median(word_lens))}, max={max(word_lens)}")
    print("Phủ 7/7 lớp Vision:")
    for item in CLASS_MAPPING:
        cid = item["class_id"]
        matched = [c["chunk_id"] for c in chunks if cid in c["vision_class_ids"]]
        print(f"  class_id={cid} ({item['disease']:20s}) -> {matched}")
    blister = [c["chunk_id"] for c in chunks if "blister_blight" in c["vision_class_keys"]]
    print(f"  Assam ext  (Blister_Blight      ) -> {blister}")


if __name__ == "__main__":
    verify()
