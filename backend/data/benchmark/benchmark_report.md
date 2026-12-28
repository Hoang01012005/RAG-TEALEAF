# Kết quả Bộ Benchmark Hệ thống Tea Leaf AI

- **Thời gian chạy:** `2026-12-10T03:40:12.281353+00:00`
- **Thiết bị CV:** `cpu` | **Embedding:** `intfloat/multilingual-e5-small`

## 1. Benchmark Truy xuất RAG (30 câu hỏi, 5 nhóm)

- Tổng số chunks: **41** | Thời gian nạp lazy embedding ban đầu: **10848.93 ms**

| Chế độ truy xuất | Recall@1 | Recall@3 | Recall@5 | MRR | NDCG@5 | Độ trễ TB (ms) | P95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **VECTOR** | 80.00% | 96.67% | 96.67% | 0.8833 | 0.9052 | 14.37 | 17.54 |
| **BM25** | 90.00% | 100.00% | 100.00% | 0.9444 | 0.9587 | 0.55 | 0.72 |
| **HYBRID** | 90.00% | 100.00% | 100.00% | 0.9500 | 0.9631 | 13.58 | 18.47 |

### Phân tích chi tiết Hybrid vs Vector vs BM25 theo từng nhóm câu hỏi (Recall@1 / MRR)

| Nhóm câu hỏi | Vector R@1 (MRR) | BM25 R@1 (MRR) | Hybrid R@1 (MRR) | Hybrid R@3 |
| :--- | :---: | :---: | :---: | :---: |
| Tiếng Việt có dấu (8 câu) | 100.00% (1.000) | 75.00% (0.875) | **87.50% (0.938)** | 100.00% |
| Tiếng Việt không dấu (6 câu) | 33.33% (0.583) | 100.00% (1.000) | **83.33% (0.917)** | 100.00% |
| Song ngữ / Tên khoa học (6 câu) | 66.67% (0.833) | 100.00% (1.000) | **100.00% (1.000)** | 100.00% |
| Canh tác & Chế biến (5 câu) | 100.00% (1.000) | 80.00% (0.867) | **80.00% (0.900)** | 100.00% |
| An toàn thuốc BVTV (5 câu) | 100.00% (1.000) | 100.00% (1.000) | **100.00% (1.000)** | 100.00% |

- **Kiểm định Safety Context (Phần IV):** `p4_01=True`, `p4_04=True`

## 2. Benchmark Đa Mô Hình CV (DenseNet121, ResNet50, ViT-B/16, Ensemble)

- Tổng thời gian nạp cả 3 mô hình: **2520.59 ms**

| Mô hình | Tham số (M) | Dung lượng (MB) | Single-View Mean (ms) | Single-View P95 (ms) | TTA 2-View Mean (ms) | TTA 2-View P95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| DenseNet121 | 6.96 | 27.14 | 51.07 | 59.31 | 70.32 | 82.79 |
| ResNet50 | 23.52 | 89.98 | 36.77 | 39.60 | 62.69 | 68.54 |
| ViT-B/16 | 85.8 | 327.35 | 111.91 | 121.80 | 196.78 | 202.89 |
| **Ensemble (3 mô hình)** | 116.28 | 444.47 | 201.10 | 238.87 | 333.53 | 355.58 |
