import sys
import io
import json
import argparse
from pathlib import Path
from PIL import Image, ImageDraw

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

def create_sample_leaf_image() -> bytes:
    """Tạo một ảnh mẫu giả lập lá chè xanh để kiểm thử API."""
    img = Image.new("RGB", (300, 300), color=(240, 248, 240))
    draw = ImageDraw.Draw(img)
    
    # Vẽ hình elip giả lập chiếc lá chè xanh
    draw.ellipse([50, 40, 250, 260], fill=(34, 139, 34), outline=(0, 100, 0), width=3)
    # Vẽ gân lá chính
    draw.line([150, 40, 150, 260], fill=(46, 117, 34), width=4)
    # Vẽ các gân lá phụ
    draw.line([150, 100, 90, 80], fill=(46, 117, 34), width=2)
    draw.line([150, 100, 210, 80], fill=(46, 117, 34), width=2)
    draw.line([150, 150, 80, 130], fill=(46, 117, 34), width=2)
    draw.line([150, 150, 220, 130], fill=(46, 117, 34), width=2)
    draw.line([150, 200, 100, 190], fill=(46, 117, 34), width=2)
    draw.line([150, 200, 200, 190], fill=(46, 117, 34), width=2)
    
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95)
    return buf.getvalue()

def run_in_memory_tests():
    """Kiểm thử trực tiếp toàn diện FastAPI app bằng TestClient trong bộ nhớ."""
    from unittest.mock import MagicMock, patch
    from fastapi.testclient import TestClient
    from config import settings
    from main import app
    
    print("=" * 60)
    print("BẮT ĐẦU KIỂM THỬ TÍCH HỢP (IN-MEMORY TESTCLIENT)")
    print("=" * 60)
    
    with TestClient(app) as client:
        # 1. Test GET /
        print("\n[1] Kiểm tra GET / ...")
        res = client.get("/")
        print(f"Status: {res.status_code}")
        print("Response:", json.dumps(res.json(), indent=2, ensure_ascii=False))
        assert res.status_code == 200, f"Expected 200, got {res.status_code}"
        assert "chat" in res.json().get("endpoints", {}), "Thiếu endpoint chat!"
        
        # 2. Test GET /health
        print("\n[2] Kiểm tra GET /health ...")
        res = client.get("/health")
        print(f"Status: {res.status_code}")
        print("Response:", json.dumps(res.json(), indent=2, ensure_ascii=False))
        assert res.status_code == 200, f"Expected 200, got {res.status_code}"
        assert res.json().get("model_loaded") is True, "Model chưa được nạp!"
        assert set(["densenet121", "resnet50", "vit_b16"]).issubset(set(res.json().get("models_loaded", [])))
        assert res.json().get("rag_loaded") is True, "RAG chưa được nạp!"
        assert res.json().get("rag_chunk_count") == 41, "Số lượng chunk RAG phải là 41!"

        # 2b. Test GET /models
        print("\n[2b] Kiểm tra GET /models ...")
        res = client.get("/models")
        assert res.status_code == 200
        models_data = res.json()
        print("Models:", [f"{m['id']}(loaded={m['loaded']})" for m in models_data.get("models", [])])
        loaded_ids = {m["id"] for m in models_data.get("models", []) if m["loaded"]}
        assert {"ensemble", "densenet121", "resnet50", "vit_b16"}.issubset(loaded_ids)
        
        # 3. Test GET /classes
        print("\n[3] Kiểm tra GET /classes ...")
        res = client.get("/classes")
        print(f"Status: {res.status_code}")
        data = res.json()
        print(f"Tổng số lớp: {data.get('total_classes')}")
        for cls in data.get("classes", []):
            print(f"  - ID {cls['class_id']}: {cls['disease']} ({cls['disease_vi']})")
        assert res.status_code == 200, f"Expected 200, got {res.status_code}"
        assert data.get("total_classes") == 7, "Số lớp không phải là 7!"
        
        # 4. Test POST /predict với ảnh hợp lệ cho cả 4 chế độ (densenet121, resnet50, vit_b16, ensemble)
        print("\n[4] Kiểm tra POST /predict?verify=false cho DenseNet121, ResNet50, ViT-B/16 và Ensemble...")
        photos = Path(__file__).resolve().parent / "data" / "leaf_gate" / "anh_thu"
        sample_img_bytes = (photos / "la_che.jpg").read_bytes()
        for model_key in ("densenet121", "resnet50", "vit_b16", "ensemble"):
            files = {
                "file": ("sample_leaf.jpg", sample_img_bytes, "image/jpeg")
            }
            res = client.post(f"/predict?model={model_key}&verify=false", files=files)
            assert res.status_code == 200, f"[{model_key}] Expected 200, got {res.status_code}: {res.text}"
            pred = res.json()
            print(f"  - {model_key}: class={pred['class_id']} ({pred['disease_vi']}) conf={pred['confidence']} votes={len(pred.get('per_model_predictions', []))}")
            assert pred.get("success") is True
            assert pred.get("model_used") == model_key
            assert pred.get("cv_class_id") == pred.get("class_id")
            assert pred.get("confidence_margin") is not None
            if model_key == "ensemble":
                assert len(pred.get("per_model_predictions", [])) == 3
            else:
                assert pred.get("per_model_predictions", []) == []

        print("\n[4b] Kiểm tra từ chối ảnh không phải lá chè (lá cà phê, hình vẽ, ảnh trơn)...")
        blank = io.BytesIO()
        Image.new("RGB", (300, 300), "white").save(blank, "PNG")
        for name, content, mime in (
            ("la_ca_phe.jpg", (photos / "la_ca_phe.jpg").read_bytes(), "image/jpeg"),
            ("hinh_ve.jpg", create_sample_leaf_image(), "image/jpeg"),
            ("trang.png", blank.getvalue(), "image/png"),
        ):
            row = client.post("/predict", files={"file": (name, content, mime)}).json()
            assert row["is_tea_leaf"] is False and row["verification_status"] == "not_tea_leaf", (name, row)
            assert row["class_id"] == -1 and row["all_probabilities"] == [] and row["verification_reason"], row

        bad_model_res = client.post(
            "/predict?model=unknown_model&verify=false",
            files={"file": ("sample_leaf.jpg", sample_img_bytes, "image/jpeg")},
        )
        assert bad_model_res.status_code == 400, f"Expected 400 for invalid model, got {bad_model_res.status_code}"
        
        # 5. Test POST /predict với định dạng không hợp lệ (.txt)
        print("\n[5] Kiểm tra POST /predict bắt lỗi định dạng không hợp lệ (.txt)...")
        bad_files = {
            "file": ("notes.txt", b"Day la file van ban", "text/plain")
        }
        res = client.post("/predict", files=bad_files)
        print(f"Status: {res.status_code} (Mong đợi 415)")
        print("Response:", res.json())
        assert res.status_code == 415, f"Expected 415, got {res.status_code}"
        
        # 6. Test POST /predict với file ảnh hỏng
        print("\n[6] Kiểm tra POST /predict bắt lỗi file ảnh bị hỏng...")
        corrupt_files = {
            "file": ("corrupt.jpg", b"corrupted image content", "image/jpeg")
        }
        res = client.post("/predict", files=corrupt_files)
        print(f"Status: {res.status_code} (Mong đợi 400)")
        print("Response:", res.json())
        assert res.status_code == 400, f"Expected 400, got {res.status_code}"

        # 7. Test GET /knowledge
        print("\n[7] Kiểm tra GET /knowledge ...")
        res = client.get("/knowledge")
        print(f"Status: {res.status_code}")
        kb = res.json()
        print(f"Documents: {kb.get('total_documents')}, Chunks: {kb.get('total_chunks')}")
        assert res.status_code == 200, f"Expected 200, got {res.status_code}"
        assert kb.get("total_chunks") == 41
        assert kb.get("total_documents") == 2

        # 8. Test POST /rag/search
        print("\n[8] Kiểm tra POST /rag/search ...")
        res = client.post(
            "/rag/search",
            json={"query": "bệnh đốm rong trên lá chè trị thế nào", "top_k": 3, "mode": "hybrid"},
        )
        print(f"Status: {res.status_code}")
        rag_res = res.json()
        print(f"Total hits: {rag_res.get('total_hits')}, top1: {rag_res['results'][0]['chunk_id']}")
        assert res.status_code == 200, f"Expected 200, got {res.status_code}"
        assert rag_res["results"][0]["chunk_id"] == "supp_01_benh_dom_rong"

        # 9. Test POST /chat khi chọn Gemini nhưng thiếu GEMINI_API_KEY
        print("\n[9] Kiểm tra POST /chat khi chọn gemini nhưng thiếu GEMINI_API_KEY ...")
        original_provider = settings.LLM_PROVIDER
        original_key = settings.GEMINI_API_KEY
        try:
            settings.LLM_PROVIDER = "gemini"
            settings.GEMINI_API_KEY = ""
            res = client.post("/chat", json={"question": "Cách trị bệnh đốm rong?"})
            print(f"Status: {res.status_code} (Mong đợi 503)")
            assert res.status_code == 503, f"Expected 503, got {res.status_code}"
        finally:
            settings.LLM_PROVIDER = original_provider
            settings.GEMINI_API_KEY = original_key

        # 10. Test POST /chat với LM Studio (mock httpx.Client + strip <think>)
        print("\n[10] Kiểm tra POST /chat với LM Studio (mock + lọc <think>) ...")
        fake_response = MagicMock()
        fake_response.status_code = 200
        fake_response.json.return_value = {
            "choices": [
                {
                    "message": {
                        "content": (
                            "<think>Đang suy luận nội bộ...</think>\n"
                            "Bệnh dán cao hại chè cần cắt bỏ cành bệnh [1]. "
                            "Lưu ý đối chiếu danh mục thuốc BVTV hiện hành [2]."
                        )
                    }
                }
            ]
        }
        fake_http_client = MagicMock()
        fake_http_client.__enter__.return_value = fake_http_client
        fake_http_client.__exit__.return_value = False
        fake_http_client.post.return_value = fake_response

        try:
            settings.LLM_PROVIDER = "lmstudio"
            with patch("rag.generator.httpx.Client", return_value=fake_http_client):
                res = client.post(
                    "/chat",
                    json={
                        "question": "Cách xử lý bệnh dán cao hại chè Carbendazim",
                        "top_k": 3,
                        "history": [
                            {"role": "assistant", "content": "Lời chào đầu"},
                            {"role": "user", "content": "Câu hỏi 1"},
                            {"role": "assistant", "content": "Trả lời 1"},
                            {"role": "user", "content": "Câu hỏi bị trùng cuối"},
                        ],
                    },
                )
            print(f"Status: {res.status_code}")
            chat_data = res.json()
            print("Provider:", chat_data.get("provider_used"), "Warnings:", chat_data.get("deprecated_chemical_warnings"))
            assert res.status_code == 200, f"Expected 200, got {res.status_code}"
            assert chat_data.get("provider_used") == "lmstudio"
            assert "<think>" not in chat_data.get("answer", "")
            assert len(chat_data["sources"]) > 0
            assert "Carbendazim" in chat_data.get("deprecated_chemical_warnings", [])

            sent_payload = fake_http_client.post.call_args.kwargs["json"]
            sent_roles = [m["role"] for m in sent_payload["messages"]]
            assert sent_roles == ["system", "user", "assistant", "user"], (
                f"Vai trò gửi sang LM Studio phải xen kẽ chuẩn: {sent_roles}"
            )
        finally:
            settings.LLM_PROVIDER = original_provider

        # 11. Test whitespace-only validation & unclosed <think> stripping
        print("\n[11] Kiểm tra từ chối query/question toàn khoảng trắng & lọc <think> chưa đóng ...")
        from rag.generator import _strip_think_tags
        assert _strip_think_tags("Trả lời cuối <think>đang nghĩ dở") == "Trả lời cuối"
        assert client.post("/rag/search", json={"query": "   "}).status_code == 422
        assert client.post("/chat", json={"question": "   "}).status_code == 422

        print("\n[12] Kiểm tra nhãn CV khi client cũ yêu cầu verify=true...")
        with patch("vision_verifier.vision_verifier.verify_and_fuse") as verify:
            for suffix in ("", "?verify=true", "?verify=false"):
                result = client.post("/predict" + suffix, files={
                    "file": ("leaf.jpg", sample_img_bytes, "image/jpeg")
                })
                assert result.status_code == 200, result.text
                row = result.json()
                assert row["verification_status"] in ("cv_only", "low_confidence")
                assert row["is_tea_leaf"] is True
                assert row["class_id"] == row["cv_class_id"] == pred["class_id"]
                assert row["confidence"] == row["cv_confidence"] == pred["confidence"]
                assert not row.get("vlm_model_used")
            verify.assert_not_called()

        print("\n[13] Kiểm tra Evidence Gate chặn câu hỏi ngoài bộ dữ liệu (không gọi LLM, ẩn nguồn)...")
        try:
            settings.LLM_PROVIDER = "lmstudio"
            with patch("rag.generator.httpx.Client") as mock_client_cls:
                for ood_q in (
                    "viết hàm python sắp xếp mảng",
                    "bệnh đạo ôn trên cây lúa trị thuốc gì",
                ):
                    ood_res = client.post("/chat", json={"question": ood_q})
                    assert ood_res.status_code == 200, ood_res.text
                    ood_data = ood_res.json()
                    assert ood_data.get("evidence_sufficient") is False, f"Phải chặn: {ood_q}"
                    assert ood_data.get("sources") == [], f"Phải ẩn nguồn khi từ chối: {ood_q}"
                    assert ood_data.get("provider_used") == "evidence_gate"
                mock_client_cls.assert_not_called()
        finally:
            settings.LLM_PROVIDER = original_provider

        print("\n[14] Kiểm tra câu hỏi ngắn hợp lệ ('đốm rong') & lọc chặt theo class_id=0...")
        try:
            settings.LLM_PROVIDER = "lmstudio"
            with patch("rag.generator.httpx.Client", return_value=fake_http_client):
                short_res = client.post("/chat", json={"question": "đốm rong", "top_k": 3})
                assert short_res.status_code == 200, short_res.text
                short_data = short_res.json()
                assert short_data.get("evidence_sufficient") is True
                assert short_data["sources"][0]["chunk_id"] == "supp_01_benh_dom_rong"

                cls_res = client.post(
                    "/chat",
                    json={
                        "question": "Triệu chứng và cách xử lý?",
                        "class_id": 0,
                        "strict_class_filter": True,
                        "top_k": 3,
                    },
                )
                assert cls_res.status_code == 200, cls_res.text
                cls_data = cls_res.json()
                cls_chunk_ids = [s["chunk_id"] for s in cls_data["sources"]]
                assert "supp_01_benh_dom_rong" in cls_chunk_ids
                # Chỉ giữ đúng bệnh lớp 0 + các chunk an toàn Phần IV, không lẫn bệnh khác
                assert all(
                    cid == "supp_01_benh_dom_rong" or cid.startswith("p4_")
                    for cid in cls_chunk_ids
                ), f"Không được lẫn chunk bệnh khác: {cls_chunk_ids}"
        finally:
            settings.LLM_PROVIDER = original_provider

        print("\n" + "=" * 60)
        print("TẤT CẢ CÁC BƯỚC KIỂM THỬ ĐÃ THÀNH CÔNG 100%!")
        print("=" * 60)

def run_live_tests(base_url: str, image_path: str = None):
    """Kiểm thử qua HTTP khi máy chủ Uvicorn đang chạy trên máy."""
    import requests
    print("=" * 60)
    print(f"KIỂM THỬ LIVE SERVER TẠI: {base_url}")
    print("=" * 60)
    
    # 1. GET /
    print("\n[1] Gửi GET / ...")
    r = requests.get(f"{base_url}/")
    print(f"Status: {r.status_code}")
    print("Response:", json.dumps(r.json(), indent=2, ensure_ascii=False))
    
    # 2. GET /health
    print("\n[2] Gửi GET /health ...")
    r = requests.get(f"{base_url}/health")
    print(f"Status: {r.status_code}")
    print("Response:", json.dumps(r.json(), indent=2, ensure_ascii=False))
    
    # 3. GET /classes
    print("\n[3] Gửi GET /classes ...")
    r = requests.get(f"{base_url}/classes")
    print(f"Status: {r.status_code}")
    print("Response:", json.dumps(r.json(), indent=2, ensure_ascii=False))
    
    # 4. POST /predict
    print("\n[4] Gửi POST /predict ...")
    if image_path:
        print(f"Đang đọc ảnh từ file: {image_path}")
        with open(image_path, "rb") as f:
            img_bytes = f.read()
        filename = image_path.split("/")[-1].split("\\")[-1]
    else:
        print("Không có ảnh chỉ định, tự tạo ảnh mẫu giả lập lá chè...")
        img_bytes = create_sample_leaf_image()
        filename = "sample_leaf.jpg"
        
    files = {"file": (filename, img_bytes, "image/jpeg")}
    r = requests.post(f"{base_url}/predict", files=files)
    print(f"Status: {r.status_code}")
    print("Response:", json.dumps(r.json(), indent=2, ensure_ascii=False))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Script kiểm thử Backend nhận diện bệnh lá chè.")
    parser.add_argument("--url", type=str, default="", help="URL máy chủ đang chạy (VD: http://127.0.0.1:8000)")
    parser.add_argument("--image", type=str, default="", help="Đường dẫn file ảnh kiểm thử thực tế")
    args = parser.parse_args()
    
    if args.url:
        run_live_tests(args.url.rstrip("/"), args.image if args.image else None)
    else:
        run_in_memory_tests()
