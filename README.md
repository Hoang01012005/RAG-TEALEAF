# RAG TEALEAF

Ứng dụng web hỗ trợ người trồng chè, gồm hai phần:

- **Chatbot RAG tiếng Việt**: trả lời câu hỏi về kỹ thuật trồng, sâu bệnh và thuốc bảo vệ thực vật dựa trên tài liệu, có ghi nguồn. Tài liệu không đủ thì từ chối trả lời.
- **Nhận diện bệnh lá chè qua ảnh**: phân loại 7 nhãn (6 loại sâu bệnh và lá khỏe) bằng DenseNet121, ResNet50, ViT-B/16. Ảnh không phải lá chè bị chặn trước khi phân loại.

## Cấu trúc

```text
backend/               FastAPI
  main.py              các endpoint /predict, /chat, /health...
  model_loader.py      nạp mô hình ảnh và suy luận
  leaf_gate.py         cổng chặn ảnh không phải lá chè
  rag/                 toàn bộ quy trình RAG
  data/processed/      tài liệu đã làm sạch và chia đoạn
  data/leaf_gate/      cổng chặn ảnh: số đo, giới hạn, mã huấn luyện
  data/benchmark/      bộ câu hỏi, mã chạy đo và bảng kết quả
frontend/              React + TypeScript + Vite + Tailwind
start_all.ps1          mở backend và frontend trên Windows
```

Quy trình RAG từng bước và tài liệu API: [backend/README.md](backend/README.md).

## Cài đặt

Đã chạy với Python 3.11 và Node.js 24.

### 1. Backend

```powershell
cd backend
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
python -m rag.indexer --rebuild
```

Lệnh cuối tạo kho vector từ `data/processed/chunks.jsonl`. Lần đầu sẽ tải mô hình `intfloat/multilingual-e5-small`.

### 2. Trọng số mô hình ảnh

| Tệp | Trong kho | Ghi chú |
|:---|:---:|:---|
| `best_densenet121 (1).pth` | Có | Đủ để nhận diện ảnh |
| `best_resnet50/`, `best_vit_b16/` | Không | Khoảng 420 MB, đặt vào `backend/`. Thiếu thì ứng dụng tự bỏ qua |
| `data/leaf_gate/dinov2_small.safetensors` | Không | Tải bằng lệnh dưới. Thiếu thì ảnh không phải lá chè **không bị chặn** |

Chạy trong thư mục `backend`:

```powershell
curl.exe -L -o data/leaf_gate/dinov2_small.safetensors https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m/resolve/main/model.safetensors
```

### 3. Mô hình ngôn ngữ cho chatbot

Chọn một trong hai:

- **LM Studio (mặc định)**: nạp `qwen3.5-4b` với context 8192, mở server ở cổng 1234.
- **Gemini**: trong `backend/.env`, đặt `LLM_PROVIDER=gemini` và điền `GEMINI_API_KEY`.

### 4. Frontend

```powershell
cd frontend
npm install
```

## Chạy

Từ thư mục gốc, trong cửa sổ đã kích hoạt môi trường ảo:

```powershell
.\start_all.ps1
```

- Web: http://localhost:5173
- Tài liệu API: http://127.0.0.1:8000/docs

## Kiểm thử

Chạy trong thư mục `backend`:

```powershell
python -m unittest test_rag_pipeline   # phần RAG, không cần LM Studio
python test_api.py                     # toàn bộ API, cần đủ trọng số ở bước 2
```

## Nguồn tài liệu

- *Kỹ thuật sản xuất và chế biến chè xanh, quy mô hộ và nhóm hộ gia đình*, Trung tâm Khuyến nông Quốc gia và Solidaridad, NXB Nông Nghiệp, Hà Nội, 2013. Kho không kèm tệp PDF; muốn chạy lại `rag/ingest.py` thì đặt tệp vào `backend/data/raw/ttr21_che_2013.pdf`.
- `backend/data/raw/bo_sung_dom_rong.md`: phần bổ sung về bệnh đốm rong.

## Giới hạn

- Câu trả lời chỉ dựa trên hai tài liệu (41 đoạn). Trước khi dùng thuốc, cần đối chiếu nhãn thuốc và danh mục thuốc hiện hành.
- Bộ câu hỏi đo chatbot do nhóm phát triển soạn với trợ lý AI, chưa phải đánh giá độc lập từ nông dân.
- Mô hình ảnh huấn luyện trên bộ TeaLeafBD, chưa được đo trên ảnh lá chè chụp ở Việt Nam.
