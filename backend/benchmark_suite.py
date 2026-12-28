"""
Bộ Benchmark toàn diện cho hệ thống Tea Leaf AI:
1. RAG Benchmark (30 câu hỏi phân theo 5 nhóm): đo Recall@1, Recall@3, Recall@5, MRR, NDCG@5, độ trễ (ms),
   kiểm định lọc metadata 7/7 lớp Vision và cơ chế an toàn BVTV.
2. CV Multi-Model Benchmark (DenseNet121, ResNet50, ViT-B/16, Ensemble): đo số tham số, dung lượng checkpoint,
   thời gian nạp mô hình, độ trễ suy luận CPU (Mean / P50 / P95 ms) cho cả TTA=False và TTA=True.
   Nếu truyền --image-dir <thư_mục_TeaLeafBD>, tự động tính Accuracy, Macro-F1 và Confusion Matrix 7x7.

Chạy:
    python benchmark_suite.py --runs 10
    python benchmark_suite.py --runs 10 --image-dir D:\\path\\to\\TeaLeafBD_test
"""

from __future__ import annotations

import argparse
import io
import json
import math
import statistics
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import CLASS_MAPPING, settings  # noqa: E402
from model_loader import MODEL_SPECS, TeaLeafModelLoader  # noqa: E402
from rag.retriever import TeaLeafRetriever  # noqa: E402

BENCHMARK_DIR = PROJECT_ROOT / "data" / "benchmark"
QUERIES_PATH = BENCHMARK_DIR / "rag_benchmark_queries.json"
OUT_JSON_PATH = BENCHMARK_DIR / "benchmark_results.json"
OUT_MD_PATH = BENCHMARK_DIR / "benchmark_report.md"

CATEGORY_LABELS = {
    "vi_accented": "Tiếng Việt có dấu (8 câu)",
    "vi_no_accent": "Tiếng Việt không dấu (6 câu)",
    "bilingual_scientific": "Song ngữ / Tên khoa học (6 câu)",
    "cultivation_processing": "Canh tác & Chế biến (5 câu)",
    "pesticide_safety": "An toàn thuốc BVTV (5 câu)",
}


def _configure_utf8_stdio() -> None:
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if stream is not None and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _create_sample_image_bytes() -> bytes:
    img = Image.new("RGB", (300, 300), color=(240, 248, 240))
    draw = ImageDraw.Draw(img)
    draw.ellipse([50, 40, 250, 260], fill=(34, 139, 34), outline=(0, 100, 0), width=3)
    draw.line([150, 40, 150, 260], fill=(46, 117, 34), width=4)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def _percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * pct
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (idx - lo)


def _compute_ndcg_at_k(hit_ids: List[str], expected_set: set[str], k: int = 5) -> float:
    dcg = 0.0
    for rank_idx, cid in enumerate(hit_ids[:k], start=1):
        if cid in expected_set:
            dcg += 1.0 / math.log2(rank_idx + 1)
    ideal_hits = min(len(expected_set), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    return (dcg / idcg) if idcg > 0 else 0.0


def run_rag_benchmark() -> Dict[str, Any]:
    queries = json.loads(QUERIES_PATH.read_text(encoding="utf-8"))
    retriever = TeaLeafRetriever()

    # Warmup lazy-loaded embedding model để không tính thời gian tải model vào query #1
    t_warm = time.perf_counter()
    _ = retriever.embedder.embed_query("lá chè")
    embedder_warmup_ms = round((time.perf_counter() - t_warm) * 1000, 2)

    modes = ("vector", "bm25", "hybrid")
    overall: Dict[str, Any] = {}
    per_category: Dict[str, Dict[str, Any]] = {}
    misses_by_mode: Dict[str, List[Dict[str, Any]]] = {m: [] for m in modes}

    for mode in modes:
        r1 = r3 = r5 = 0
        mrr_sum = 0.0
        ndcg_sum = 0.0
        latencies: List[float] = []
        cat_buckets: Dict[str, Dict[str, Any]] = defaultdict(
            lambda: {"total": 0, "r1": 0, "r3": 0, "r5": 0, "mrr": 0.0, "ndcg": 0.0, "lat": []}
        )

        for item in queries:
            q = item["query"]
            cat = item["category"]
            expected = set(item["expected_chunks"])

            t0 = time.perf_counter()
            hits = retriever.search(query=q, top_k=5, mode=mode)  # type: ignore[arg-type]
            elapsed_ms = (time.perf_counter() - t0) * 1000
            latencies.append(elapsed_ms)

            hit_ids = [h.chunk_id for h in hits]
            matched_ranks = [i + 1 for i, cid in enumerate(hit_ids) if cid in expected]
            best_rank = min(matched_ranks) if matched_ranks else None
            ndcg = _compute_ndcg_at_k(hit_ids, expected, k=5)
            rr = (1.0 / best_rank) if best_rank is not None else 0.0

            b = cat_buckets[cat]
            b["total"] += 1
            b["mrr"] += rr
            b["ndcg"] += ndcg
            b["lat"].append(elapsed_ms)

            mrr_sum += rr
            ndcg_sum += ndcg

            if best_rank is not None:
                if best_rank == 1:
                    r1 += 1
                    b["r1"] += 1
                if best_rank <= 3:
                    r3 += 1
                    b["r3"] += 1
                if best_rank <= 5:
                    r5 += 1
                    b["r5"] += 1
            if best_rank != 1:
                misses_by_mode[mode].append(
                    {
                        "id": item["id"],
                        "category": cat,
                        "query": q,
                        "expected": item["expected_chunks"],
                        "top3_got": hit_ids[:3],
                        "actual_rank": best_rank,
                    }
                )

        n = len(queries)
        overall[mode] = {
            "total_queries": n,
            "recall_1": round(r1 / n, 4),
            "recall_3": round(r3 / n, 4),
            "recall_5": round(r5 / n, 4),
            "mrr": round(mrr_sum / n, 4),
            "ndcg_5": round(ndcg_sum / n, 4),
            "avg_latency_ms": round(statistics.mean(latencies), 2),
            "p95_latency_ms": round(_percentile(latencies, 0.95), 2),
        }

        per_category[mode] = {}
        for cat, b in cat_buckets.items():
            cnt = b["total"]
            per_category[mode][cat] = {
                "total": cnt,
                "recall_1": round(b["r1"] / cnt, 4),
                "recall_3": round(b["r3"] / cnt, 4),
                "recall_5": round(b["r5"] / cnt, 4),
                "mrr": round(b["mrr"] / cnt, 4),
                "ndcg_5": round(b["ndcg"] / cnt, 4),
                "avg_latency_ms": round(statistics.mean(b["lat"]), 2),
            }

    # Audit lọc metadata 7/7 lớp Vision + Safety Context
    class_coverage = {}
    for item in CLASS_MAPPING:
        cid = item["class_id"]
        direct = retriever.get_by_class_id(cid)
        class_coverage[str(cid)] = {
            "disease": item["disease"],
            "disease_vi": item["disease_vi"],
            "mapped_chunks": [h.chunk_id for h in direct],
        }

    safety_test = retriever.search(
        query="cách trị bệnh đốm nâu",
        top_k=3,
        mode="hybrid",
        class_id=1,
        include_safety_chunks=True,
    )
    safety_ids = [h.chunk_id for h in safety_test]

    return {
        "chunk_count": retriever.chunk_count,
        "embedding_model": retriever.embedding_model,
        "embedder_warmup_ms": embedder_warmup_ms,
        "overall": overall,
        "per_category": per_category,
        "misses_by_mode": misses_by_mode,
        "class_coverage_7_of_7": class_coverage,
        "safety_context_audit": {
            "query": "cách trị bệnh đốm nâu (class_id=1, include_safety_chunks=True)",
            "returned_chunks": safety_ids,
            "has_p4_01": "p4_01_khai_niem_cach_ly" in safety_ids,
            "has_p4_04": "p4_04_nguyen_tac_4_dung" in safety_ids,
        },
    }


def _folder_size_mb(path: Path) -> float:
    if path.is_file():
        return round(path.stat().st_size / (1024 * 1024), 2)
    if path.is_dir():
        total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
        return round(total / (1024 * 1024), 2)
    return 0.0


def _evaluate_image_dir(loader: TeaLeafModelLoader, image_dir: Path) -> Dict[str, Any]:
    """Đánh giá Accuracy, Macro-F1 và Confusion Matrix nếu người dùng cung cấp thư mục TeaLeafBD (7 lớp)."""
    class_folders: List[Tuple[int, Path]] = []
    sub_dirs = sorted([d for d in image_dir.iterdir() if d.is_dir()], key=lambda p: p.name.lower())

    for cls_info in CLASS_MAPPING:
        cid = cls_info["class_id"]
        target_name = cls_info["folder_name"].lower()
        disease_name = cls_info["disease"].lower()
        matched = None
        for d in sub_dirs:
            dn = d.name.lower()
            if dn == target_name or disease_name in dn or dn in target_name:
                matched = d
                break
        if matched is not None:
            class_folders.append((cid, matched))

    if len(class_folders) != 7:
        raise ValueError(
            f"Cần đủ 7 thư mục lớp TeaLeafBD trong '{image_dir}', mới khớp được {len(class_folders)} lớp."
        )

    samples: List[Tuple[int, Path]] = []
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    for cid, folder in class_folders:
        for img_path in sorted(folder.rglob("*")):
            if img_path.is_file() and img_path.suffix.lower() in exts:
                samples.append((cid, img_path))

    if not samples:
        raise ValueError(f"Không tìm thấy ảnh hợp lệ trong '{image_dir}'.")

    results: Dict[str, Any] = {"total_images": len(samples), "models": {}}
    modes = [*list(loader.models.keys())]
    if len(loader.models) >= 2:
        modes.append("ensemble")

    for mode in modes:
        cm = [[0 for _ in range(7)] for _ in range(7)]
        correct = 0
        for true_cid, img_path in samples:
            pred = loader.predict(img_path.read_bytes(), img_path.name, model_key=mode)
            pred_cid = pred.class_id
            cm[true_cid][pred_cid] += 1
            if pred_cid == true_cid:
                correct += 1

        f1_list: List[float] = []
        prec_list: List[float] = []
        rec_list: List[float] = []
        per_class: Dict[str, Any] = {}
        for c in range(7):
            tp = cm[c][c]
            fp = sum(cm[r][c] for r in range(7) if r != c)
            fn = sum(cm[c][k] for k in range(7) if k != c)
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
            prec_list.append(prec)
            rec_list.append(rec)
            f1_list.append(f1)
            per_class[str(c)] = {
                "disease_vi": CLASS_MAPPING[c]["disease_vi"],
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
                "support": sum(cm[c]),
            }

        results["models"][mode] = {
            "accuracy": round(correct / len(samples), 4),
            "macro_precision": round(sum(prec_list) / 7, 4),
            "macro_recall": round(sum(rec_list) / 7, 4),
            "macro_f1": round(sum(f1_list) / 7, 4),
            "per_class": per_class,
            "confusion_matrix": cm,
        }

    return results


def run_cv_benchmark(runs: int, image_dir: Optional[Path]) -> Dict[str, Any]:
    loader = TeaLeafModelLoader()
    t_load0 = time.perf_counter()
    loader.load_all_models(preferred_device=settings.DEVICE)
    total_load_ms = round((time.perf_counter() - t_load0) * 1000, 2)

    specs_summary: Dict[str, Any] = {}
    for key, net in loader.models.items():
        params = sum(p.numel() for p in net.parameters())
        specs_summary[key] = {
            "name": MODEL_SPECS[key]["name"],
            "params_m": round(params / 1_000_000, 2),
            "disk_size_mb": _folder_size_mb(Path(loader.model_paths[key])),
        }

    sample_bytes = _create_sample_image_bytes()
    modes = list(loader.models.keys())
    if len(loader.models) >= 2:
        modes.append("ensemble")

    latency_results: Dict[str, Dict[str, Any]] = {}
    original_tta = settings.PREDICT_USE_TTA
    try:
        for use_tta in (False, True):
            settings.PREDICT_USE_TTA = use_tta
            tta_key = "tta_2view" if use_tta else "single_view"
            latency_results[tta_key] = {}

            for mode in modes:
                # 2 warmup runs
                _ = loader.predict(sample_bytes, "warmup.jpg", model_key=mode)
                _ = loader.predict(sample_bytes, "warmup.jpg", model_key=mode)

                times_ms: List[float] = []
                last_pred = None
                for _ in range(runs):
                    t0 = time.perf_counter()
                    last_pred = loader.predict(sample_bytes, "bench.jpg", model_key=mode)
                    times_ms.append((time.perf_counter() - t0) * 1000)

                latency_results[tta_key][mode] = {
                    "runs": runs,
                    "mean_ms": round(statistics.mean(times_ms), 2),
                    "p50_ms": round(_percentile(times_ms, 0.50), 2),
                    "p95_ms": round(_percentile(times_ms, 0.95), 2),
                    "min_ms": round(min(times_ms), 2),
                    "max_ms": round(max(times_ms), 2),
                    "sample_top_class": last_pred.class_id if last_pred else None,
                    "sample_confidence": last_pred.confidence if last_pred else None,
                }
    finally:
        settings.PREDICT_USE_TTA = original_tta

    classification_eval = None
    if image_dir is not None:
        classification_eval = _evaluate_image_dir(loader, image_dir)

    return {
        "device": str(loader.device),
        "total_load_ms": total_load_ms,
        "models_meta": specs_summary,
        "latency": latency_results,
        "classification_eval": classification_eval,
    }


def render_markdown_report(payload: Dict[str, Any]) -> str:
    lines: List[str] = [
        "# Kết quả Bộ Benchmark Hệ thống Tea Leaf AI",
        "",
        f"- **Thời gian chạy:** `{payload['generated_at']}`",
        f"- **Thiết bị CV:** `{payload.get('cv', {}).get('device', 'N/A')}` | **Embedding:** `{payload.get('rag', {}).get('embedding_model', 'N/A')}`",
        "",
    ]

    rag = payload.get("rag")
    if rag:
        lines.extend([
            "## 1. Benchmark Truy xuất RAG (30 câu hỏi, 5 nhóm)",
            "",
            f"- Tổng số chunks: **{rag['chunk_count']}** | Thời gian nạp lazy embedding ban đầu: **{rag['embedder_warmup_ms']} ms**",
            "",
            "| Chế độ truy xuất | Recall@1 | Recall@3 | Recall@5 | MRR | NDCG@5 | Độ trễ TB (ms) | P95 (ms) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for mode in ("vector", "bm25", "hybrid"):
            m = rag["overall"][mode]
            lines.append(
                f"| **{mode.upper()}** | {m['recall_1']:.2%} | {m['recall_3']:.2%} | "
                f"{m['recall_5']:.2%} | {m['mrr']:.4f} | {m['ndcg_5']:.4f} | "
                f"{m['avg_latency_ms']:.2f} | {m['p95_latency_ms']:.2f} |"
            )

        lines.extend([
            "",
            "### Phân tích chi tiết Hybrid vs Vector vs BM25 theo từng nhóm câu hỏi (Recall@1 / MRR)",
            "",
            "| Nhóm câu hỏi | Vector R@1 (MRR) | BM25 R@1 (MRR) | Hybrid R@1 (MRR) | Hybrid R@3 |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ])
        for cat_key, cat_title in CATEGORY_LABELS.items():
            v = rag["per_category"]["vector"].get(cat_key, {})
            b = rag["per_category"]["bm25"].get(cat_key, {})
            h = rag["per_category"]["hybrid"].get(cat_key, {})
            lines.append(
                f"| {cat_title} | {v.get('recall_1', 0):.2%} ({v.get('mrr', 0):.3f}) | "
                f"{b.get('recall_1', 0):.2%} ({b.get('mrr', 0):.3f}) | "
                f"**{h.get('recall_1', 0):.2%} ({h.get('mrr', 0):.3f})** | {h.get('recall_3', 0):.2%} |"
            )

        lines.extend([
            "",
            f"- **Kiểm định Safety Context (Phần IV):** `p4_01={rag['safety_context_audit']['has_p4_01']}`, `p4_04={rag['safety_context_audit']['has_p4_04']}`",
            "",
        ])

    cv = payload.get("cv")
    if cv:
        lines.extend([
            "## 2. Benchmark Đa Mô Hình CV (DenseNet121, ResNet50, ViT-B/16, Ensemble)",
            "",
            f"- Tổng thời gian nạp cả 3 mô hình: **{cv['total_load_ms']} ms**",
            "",
            "| Mô hình | Tham số (M) | Dung lượng (MB) | Single-View Mean (ms) | Single-View P95 (ms) | TTA 2-View Mean (ms) | TTA 2-View P95 (ms) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        s_lat = cv["latency"]["single_view"]
        t_lat = cv["latency"]["tta_2view"]
        for key in s_lat.keys():
            if key == "ensemble":
                total_params = round(sum(v["params_m"] for v in cv["models_meta"].values()), 2)
                total_mb = round(sum(v["disk_size_mb"] for v in cv["models_meta"].values()), 2)
                label = "**Ensemble (3 mô hình)**"
            else:
                total_params = cv["models_meta"][key]["params_m"]
                total_mb = cv["models_meta"][key]["disk_size_mb"]
                label = cv["models_meta"][key]["name"]
            lines.append(
                f"| {label} | {total_params} | {total_mb} | "
                f"{s_lat[key]['mean_ms']:.2f} | {s_lat[key]['p95_ms']:.2f} | "
                f"{t_lat[key]['mean_ms']:.2f} | {t_lat[key]['p95_ms']:.2f} |"
            )

        if cv.get("classification_eval"):
            ce = cv["classification_eval"]
            lines.extend([
                "",
                f"### Kết quả phân loại trên tập ảnh kiểm thử ({ce['total_images']} ảnh)",
                "",
                "| Mô hình | Accuracy | Macro Precision | Macro Recall | Macro F1 |",
                "| :--- | :---: | :---: | :---: | :---: |",
            ])
            for mode, metrics in ce["models"].items():
                lines.append(
                    f"| {mode} | {metrics['accuracy']:.2%} | {metrics['macro_precision']:.2%} | "
                    f"{metrics['macro_recall']:.2%} | {metrics['macro_f1']:.2%} |"
                )

    return "\n".join(lines) + "\n"


def main() -> None:
    _configure_utf8_stdio()
    parser = argparse.ArgumentParser(description="Chạy bộ Benchmark toàn diện cho Tea Leaf AI (RAG + CV).")
    parser.add_argument("--runs", type=int, default=10, help="Số lần chạy đo độ trễ mỗi mô hình CV (mặc định: 10)")
    parser.add_argument("--image-dir", type=str, default="", help="Thư mục ảnh test TeaLeafBD 7 lớp (tuỳ chọn)")
    parser.add_argument("--skip-rag", action="store_true", help="Bỏ qua benchmark RAG")
    parser.add_argument("--skip-cv", action="store_true", help="Bỏ qua benchmark CV")
    args = parser.parse_args()

    payload: Dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }

    if not args.skip_rag:
        print(">>> Đang chạy RAG Benchmark (30 câu hỏi, 3 chế độ)...")
        payload["rag"] = run_rag_benchmark()

    if not args.skip_cv:
        img_dir = Path(args.image_dir) if args.image_dir else None
        print(f">>> Đang chạy CV Multi-Model Benchmark (runs={args.runs})...")
        payload["cv"] = run_cv_benchmark(runs=args.runs, image_dir=img_dir)

    BENCHMARK_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    md_report = render_markdown_report(payload)
    OUT_MD_PATH.write_text(md_report, encoding="utf-8")

    print("\n" + md_report)
    print(f"Đã lưu kết quả JSON tại: {OUT_JSON_PATH}")
    print(f"Đã lưu báo cáo Markdown tại: {OUT_MD_PATH}")


if __name__ == "__main__":
    main()
