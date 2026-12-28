"""
Kiểm định toàn diện hệ thống Indexing & Retrieval cho RAG Chè Xanh:
1. Kiểm tra cấu trúc ChromaDB index (41 chunks, index_meta.json, hóa chất cũ)
2. Kiểm tra độ chính xác Metadata Filtering (7/7 class_id, blister_blight, topic, has_pesticide_info)
3. Kiểm tra Cross-topic (strict_class_filter=False) và Safety Context (include_safety_chunks=True)
4. Benchmark 18 câu hỏi thực tế so sánh 3 chế độ: vector, bm25, hybrid (Recall@1, @3, @5, MRR)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import CLASS_MAPPING, settings  # noqa: E402
from rag.retriever import TeaLeafRetriever  # noqa: E402


def _configure_utf8_stdio() -> None:
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if stream is not None and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


EXPECTED_CLASS_CHUNKS: Dict[int, List[str]] = {
    0: ["supp_01_benh_dom_rong"],
    1: ["p3_10_benh_dom_nau"],
    2: ["p3_09_benh_cham_xam"],
    3: ["p3_03_bo_xit_muoi"],
    4: ["p3_04_nhen_do_nau"],
    5: ["p3_01_ray_xanh", "p3_02_bo_canh_to"],
    6: [
        "pii_01_don_che",
        "pii_02_hai_che_kinh_doanh",
        "pii_03_bon_phan_cho_che_kinh_doanh",
        "pii_04_tu_goc_va_ep_xanh",
        "pii_05_quan_ly_co_dai",
        "pii_06_tuoi_nuoc_cho_che",
    ],
}

BENCHMARK_QUERIES: List[Tuple[str, str]] = [
    ("bệnh đốm rong trên lá chè trị thế nào", "supp_01_benh_dom_rong"),
    ("benh dom rong tao do la che", "supp_01_benh_dom_rong"),
    ("Tea algal leaf spot Cephaleuros", "supp_01_benh_dom_rong"),
    ("bệnh đốm nâu trên lá chè dùng thuốc gì", "p3_10_benh_dom_nau"),
    ("Brown Blight treatment", "p3_10_benh_dom_nau"),
    ("bệnh chấm xám hại chè có triệu chứng gì", "p3_09_benh_cham_xam"),
    ("Gray Blight Pestalotiopsis", "p3_09_benh_cham_xam"),
    ("bọ xít muỗi chích búp non", "p3_03_bo_xit_muoi"),
    ("Helopeltis theivora", "p3_03_bo_xit_muoi"),
    ("nhen do nau lam la chuyen mau hung do", "p3_04_nhen_do_nau"),
    ("rầy xanh hại búp chè", "p3_01_ray_xanh"),
    ("bọ cánh tơ bọ trĩ hại chè", "p3_02_bo_canh_to"),
    ("bệnh phồng lá chè Blister Blight", "p3_07_benh_phong_la"),
    ("thời gian cách ly sau khi phun thuốc 48 giờ", "p4_01_khai_niem_cach_ly"),
    ("nguyên tắc 4 đúng khi phun thuốc bảo vệ thực vật", "p4_04_nguyen_tac_4_dung"),
    ("nhiệt độ sao diệt men chè xanh bằng thùng quay", "pv_02_che_bien_che_xanh_part1"),
    ("độ pH và độ dốc đất trồng chè", "pi_01_chon_dat_trong_che"),
    ("bón phân cho chè kiến thiết cơ bản 2 tuổi", "pi_15_bon_phan_cho_che_kien_thiet_co_ban"),
]


def verify_index_and_filters(retriever: TeaLeafRetriever) -> None:
    # 1. Kiểm tra index & index_meta.json
    assert retriever.chunk_count == 41, f"Kỳ vọng 41 chunks trong index, hiện có {retriever.chunk_count}"
    meta_path = (PROJECT_ROOT / settings.RAG_VECTOR_STORE_DIR).parent / "index_meta.json"
    assert meta_path.exists(), f"Thiếu file {meta_path}"
    index_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert index_meta.get("chunk_count") == 41, f"index_meta.json sai chunk_count: {index_meta}"
    assert int(index_meta.get("embedding_dim", 0)) > 0, "embedding_dim không hợp lệ"

    # Kiểm tra deserialize metadata & cờ hóa chất cũ
    by_id = {rec["chunk_id"]: rec["metadata"] for rec in retriever._records}
    assert "Carbendazim" in by_id["p3_11_benh_dan_cao"]["deprecated_chemicals_mentioned"]
    assert "Benlate / Benomyl" in by_id["p3_12_benh_kho_canh"]["deprecated_chemicals_mentioned"]
    assert isinstance(by_id["pi_01_chon_dat_trong_che"]["pages"], list)

    # 2. Kiểm tra 7/7 class_id qua get_by_class_id và search(class_id=...)
    expected_ids = {item["class_id"] for item in CLASS_MAPPING}
    assert set(EXPECTED_CLASS_CHUNKS.keys()) == expected_ids

    for cid, expected_list in EXPECTED_CLASS_CHUNKS.items():
        direct_hits = retriever.get_by_class_id(cid)
        direct_ids = sorted(h.chunk_id for h in direct_hits)
        assert direct_ids == sorted(expected_list), (
            f"get_by_class_id({cid}) sai: {direct_ids} != {sorted(expected_list)}"
        )

        search_hits = retriever.search("triệu chứng và cách xử lý", top_k=10, mode="hybrid", class_id=cid)
        search_ids = sorted(h.chunk_id for h in search_hits)
        assert search_ids == sorted(expected_list), (
            f"search(class_id={cid}) sai: {search_ids} != {sorted(expected_list)}"
        )

    # Kiểm tra class_id=6 truy vấn 'bón phân'
    healthy_fert = retriever.search("bón phân", top_k=3, mode="hybrid", class_id=6)
    assert healthy_fert and healthy_fert[0].chunk_id == "pii_03_bon_phan_cho_che_kinh_doanh", (
        f"Query 'bón phân' với class_id=6 xếp hạng #1 sai: {[h.chunk_id for h in healthy_fert]}"
    )

    # Kiểm tra vision_class_key='blister_blight'
    blister_hits = retriever.search("bệnh hại búp non", top_k=5, mode="hybrid", vision_class_key="blister_blight")
    assert [h.chunk_id for h in blister_hits] == ["p3_07_benh_phong_la"], (
        f"Filter blister_blight sai: {[h.chunk_id for h in blister_hits]}"
    )

    # Kiểm tra topic='pesticide_safety'
    safety_hits = retriever.search("sử dụng thuốc an toàn", top_k=10, mode="hybrid", topic="pesticide_safety")
    assert sorted(h.chunk_id for h in safety_hits) == [
        "p4_01_khai_niem_cach_ly",
        "p4_02_phan_nhom_dang_thuoc",
        "p4_03_phan_loai_do_doc",
        "p4_04_nguyen_tac_4_dung",
    ]

    # Kiểm tra tổ hợp topic='disease' + has_pesticide_info=True
    combo_hits = retriever.search(
        "phòng trừ bệnh",
        top_k=10,
        mode="hybrid",
        topic="disease",
        has_pesticide_info=True,
    )
    assert len(combo_hits) == 7
    assert all(
        h.metadata["topic"] == "disease" and h.metadata["has_pesticide_info"] is True
        for h in combo_hits
    )

    # Kiểm tra tổ hợp không khớp -> []
    empty_hits = retriever.search("chè xanh", top_k=5, mode="hybrid", class_id=0, topic="processing")
    assert empty_hits == [], f"Tổ hợp không khớp phải trả về [], nhận được: {empty_hits}"

    # 3. Kiểm tra Cross-topic & Safety Context
    cross_hits = retriever.search(
        "phun thuốc xong bao lâu được vào vườn và thu hái",
        top_k=3,
        mode="hybrid",
        class_id=3,
        strict_class_filter=False,
    )
    cross_ids = [h.chunk_id for h in cross_hits]
    assert "p3_03_bo_xit_muoi" in cross_ids and "p4_01_khai_niem_cach_ly" in cross_ids, (
        f"Cross-topic class_id=3 thiếu kết quả kỳ vọng: {cross_ids}"
    )

    safety_aug_hits = retriever.search(
        "cách trị bệnh đốm nâu",
        top_k=3,
        mode="hybrid",
        class_id=1,
        include_safety_chunks=True,
    )
    safety_aug_ids = [h.chunk_id for h in safety_aug_hits]
    for required_id in ("p3_10_benh_dom_nau", "p4_01_khai_niem_cach_ly", "p4_04_nguyen_tac_4_dung"):
        assert required_id in safety_aug_ids, f"Thiếu safety/class chunk {required_id}: {safety_aug_ids}"


def run_benchmark(retriever: TeaLeafRetriever) -> None:
    modes = ("vector", "bm25", "hybrid")
    metrics: Dict[str, Dict[str, float]] = {}
    misses_by_mode: Dict[str, List[Tuple[str, str, List[str]]]] = {m: [] for m in modes}

    total = len(BENCHMARK_QUERIES)
    for mode in modes:
        r1 = 0
        r3 = 0
        r5 = 0
        mrr = 0.0
        for query, expected_id in BENCHMARK_QUERIES:
            hits = retriever.search(query=query, top_k=5, mode=mode)  # type: ignore[arg-type]
            hit_ids = [h.chunk_id for h in hits]
            if expected_id in hit_ids:
                rank = hit_ids.index(expected_id) + 1
                mrr += 1.0 / rank
                if rank == 1:
                    r1 += 1
                if rank <= 3:
                    r3 += 1
                if rank <= 5:
                    r5 += 1
                if rank > 1:
                    misses_by_mode[mode].append((query, expected_id, hit_ids[:3]))
            else:
                misses_by_mode[mode].append((query, expected_id, hit_ids[:3]))

        metrics[mode] = {
            "recall_1": r1 / total,
            "recall_3": r3 / total,
            "recall_5": r5 / total,
            "mrr": mrr / total,
        }

    print("\n" + "=" * 72)
    print(f"BENCHMARK RETRIEVAL ({total} queries)")
    print("=" * 72)
    print(f"{'Mode':<10} | {'Recall@1':>9} | {'Recall@3':>9} | {'Recall@5':>9} | {'MRR':>9}")
    print("-" * 72)
    for mode in modes:
        m = metrics[mode]
        print(
            f"{mode:<10} | {m['recall_1']:>8.2%} | {m['recall_3']:>8.2%} | "
            f"{m['recall_5']:>8.2%} | {m['mrr']:>9.4f}"
        )

    for mode in modes:
        if misses_by_mode[mode]:
            print(f"\n[{mode}] Các truy vấn không đứng #1:")
            for q, exp, got in misses_by_mode[mode]:
                print(f"  - {q!r} -> expected={exp}, top3={got}")

    hybrid_m = metrics["hybrid"]
    assert hybrid_m["recall_1"] >= 0.90, (
        f"Hybrid Recall@1 = {hybrid_m['recall_1']:.2%} (< 90%)"
    )
    assert hybrid_m["recall_3"] == 1.00, (
        f"Hybrid Recall@3 = {hybrid_m['recall_3']:.2%} (< 100%)"
    )


def main() -> None:
    _configure_utf8_stdio()
    retriever = TeaLeafRetriever()
    verify_index_and_filters(retriever)
    run_benchmark(retriever)
    print("\n" + "=" * 72)
    print("VERIFY RETRIEVAL: ALL ASSERTIONS PASSED (100%)")
    print("=" * 72)


if __name__ == "__main__":
    main()
