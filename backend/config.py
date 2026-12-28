import os
from pathlib import Path
from typing import Any, Dict, List, Optional
from pydantic_settings import BaseSettings

BASE_DIR = Path(__file__).resolve().parent

class Settings(BaseSettings):
    """Cấu hình ứng dụng nhận diện bệnh lá chè."""
    APP_NAME: str = "Tea Leaf Disease Recognition API"
    APP_VERSION: str = "1.0.0"
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    # Phục vụ trực tiếp bản build frontend/dist từ FastAPI (dùng khi public 1 link qua Cloudflare Tunnel)
    SERVE_FRONTEND: bool = False
    # Chế độ public: ẩn /docs, /redoc, /openapi.json khỏi người dùng bên ngoài
    PUBLIC_MODE: bool = False

    # Đường dẫn file/thư mục checkpoint các mô hình CV
    MODEL_PATH: str = os.getenv("MODEL_PATH", "best_densenet121 (1).pth")
    RESNET50_MODEL_PATH: str = "best_resnet50"
    VIT_B16_MODEL_PATH: str = "best_vit_b16"
    DEFAULT_CV_MODEL: str = "ensemble"  # 'ensemble', 'densenet121', 'resnet50', hoặc 'vit_b16'
    
    # Thiết bị chạy suy luận: 'cpu', 'cuda', hoặc 'auto'
    DEVICE: str = os.getenv("DEVICE", "cpu")
    
    # Giới hạn kích thước file ảnh tải lên (MB)
    MAX_FILE_SIZE_MB: int = int(os.getenv("MAX_FILE_SIZE_MB", "10"))

    # Phân loại ảnh bằng mô hình CV và TTA
    PREDICT_USE_TTA: bool = True
    PREDICT_CONFIDENCE_THRESHOLD: float = 0.65
    PREDICT_MARGIN_THRESHOLD: float = 0.15

    # Cổng kiểm tra "ảnh có phải lá chè không", chạy trước mô hình phân loại bệnh
    LEAF_GATE_ENABLED: bool = True
    LEAF_GATE_PATH: str = "data/leaf_gate"
    LEAF_GATE_THRESHOLD: Optional[float] = None  # None: dùng ngưỡng lưu kèm trọng số
    VLM_MAX_IMAGE_SIDE: int = 768
    VLM_TIMEOUT_SECONDS: int = 60
    
    # Các định dạng ảnh hợp lệ
    ALLOWED_EXTENSIONS: set = {"jpg", "jpeg", "png", "webp"}
    ALLOWED_MIME_TYPES: set = {
        "image/jpeg",
        "image/png",
        "image/webp",
        "image/pjpeg",
        "image/x-png"
    }
    
    # CORS Origins (mặc định mở cho Android app và web client)
    CORS_ORIGINS: List[str] = ["*"]

    # Cấu hình RAG Indexing & Retrieval
    RAG_CHUNKS_PATH: str = "data/processed/chunks.jsonl"
    RAG_VECTOR_STORE_DIR: str = "data/vector_store/chroma"
    RAG_COLLECTION_NAME: str = "tea_leaf_rag"
    RAG_EMBEDDING_MODEL: str = "intfloat/multilingual-e5-small"
    RAG_DEVICE: str = "cpu"
    RAG_DEFAULT_TOP_K: int = 5

    # Cổng đánh giá bằng chứng: kết hợp điểm vector với độ phủ nội dung câu hỏi (0..1)
    RAG_EVIDENCE_GATE_ENABLED: bool = True
    RAG_GATE_MIN_VECTOR: float = 0.85
    RAG_GATE_MIN_COVERAGE: float = 0.30
    RAG_GATE_STRONG_COVERAGE: float = 0.45

    # Nhờ LLM đọc mục lục và chọn mục cần mở cho câu hỏi không nêu tên sâu bệnh hay tên thuốc
    RAG_LLM_ROUTER_ENABLED: bool = True
    # Độ phủ từ mức này trở lên thì mục truy xuất đã chắc chắn, không cần LLM đọc lại (đo trên 183 câu: đúng 55/55)
    RAG_ROUTER_TRUST_COVERAGE: float = 0.80
    # LLM lỗi hoặc trả lời sai số liệu thì trích nguyên văn tài liệu thay vì báo lỗi
    RAG_EXTRACTIVE_FALLBACK: bool = True
    # Số câu trả lời giữ trong bộ nhớ đệm (0 = tắt)
    RAG_ANSWER_CACHE_SIZE: int = 128
    # Số lượt gọi LLM chạy cùng lúc; câu hỏi đến sau xếp hàng tối đa chừng này giây
    LLM_MAX_CONCURRENCY: int = 2
    LLM_QUEUE_TIMEOUT_SECONDS: int = 60

    # Cấu hình LLM Provider ('lmstudio' hoặc 'gemini')
    LLM_PROVIDER: str = "lmstudio"

    # Cấu hình LM Studio (OpenAI-compatible Local Server)
    LMSTUDIO_BASE_URL: str = "http://127.0.0.1:1234/v1"
    LMSTUDIO_API_KEY: str = "lm-studio"
    LMSTUDIO_MODEL: str = "qwen3.5-4b"
    # Mô hình đọc được ảnh, chỉ dùng cho vision_verifier.py; mô hình hỏi đáp ở trên không nhận ảnh
    LMSTUDIO_VISION_MODEL: str = "qwen/qwen3-vl-4b"
    LMSTUDIO_TEMPERATURE: float = 0.0
    LMSTUDIO_MAX_TOKENS: int = 640
    LMSTUDIO_TIMEOUT_SECONDS: int = 90
    # Mức suy luận gửi cho LM Studio; "none" tắt phần suy nghĩ của mô hình như Qwen3.5, để trống thì không gửi
    LMSTUDIO_REASONING_EFFORT: str = "none"

    # Cấu hình Gemini LLM
    GEMINI_API_KEY: str = ""
    GEMINI_MODEL: str = "gemini-2.5-flash"
    GEMINI_TEMPERATURE: float = 0.2
    GEMINI_MAX_OUTPUT_TOKENS: int = 1024

    class Config:
        env_file = str(BASE_DIR / ".env")
        env_file_encoding = "utf-8"
        extra = "ignore"

settings = Settings()

# Danh mục 7 lớp bệnh lá chè được xác thực 100% từ notebook huấn luyện gốc:
# Dataset: TeaLeafBD (Kaggle: bmshahriaalam/tealeafbd-tea-leaf-disease-detection)
# Thứ tự index dựa theo sắp xếp alphabet thư mục: sorted(os.listdir(DATA_DIR))
CLASS_MAPPING: List[Dict[str, Any]] = [
    {
        "class_id": 0,
        "disease": "Tea algal leaf spot",
        "disease_vi": "Bệnh đốm rong (tảo) lá chè",
        "folder_name": "1. Tea algal leaf spot",
        "description": "Bệnh do tảo Cephaleuros virescens gây ra. Xuất hiện các đốm nhung màu cam nâu hoặc xanh xám hình tròn, làm giảm quang hợp của cây chè."
    },
    {
        "class_id": 1,
        "disease": "Brown Blight",
        "disease_vi": "Bệnh thối nâu lá chè",
        "folder_name": "2. Brown Blight",
        "description": "Bệnh do nấm Colletotrichum camelliae gây ra. Vết bệnh màu nâu loang dần từ mép lá hoặc chóp lá vào trong, mép vết bệnh có viền nâu thẫm."
    },
    {
        "class_id": 2,
        "disease": "Gray Blight",
        "disease_vi": "Bệnh chấm xám lá chè",
        "folder_name": "3. Gray Blight",
        "description": "Bệnh do nấm Pestalotiopsis theae gây ra. Các vết đốm màu xám tro viền nâu đậm có vòng tròn đồng tâm và chấm đen li ti (ổ nấm)."
    },
    {
        "class_id": 3,
        "disease": "Helopeltis",
        "disease_vi": "Bọ xít muỗi hại chè",
        "folder_name": "4. Helopeltis",
        "description": "Tác hại do bọ xít muỗi Helopeltis theivora chích hút nhựa búp non và lá non. Vết chích tạo các đốm chấm úng nước sau biến thành màu nâu đen khô cứng."
    },
    {
        "class_id": 4,
        "disease": "Red spider",
        "disease_vi": "Nhện đỏ hại chè",
        "folder_name": "5. Red spider",
        "description": "Nhện đỏ Oligonychus coffeae chích hút dịch tế bào biểu bì, làm mặt trên lá chuyển sang màu nâu đỏ đồng, lá khô ráp và dễ rụng."
    },
    {
        "class_id": 5,
        "disease": "Green mirid bug",
        "disease_vi": "Bọ xít xanh / Bọ cánh tơ hại chè",
        "folder_name": "6. Green mirid bug",
        "description": "Rầy xanh / bọ xít xanh chích hút búp chè non và gân chính của lá non, khiến mép lá bị xoăn lại, cháy khô hình vòm cung."
    },
    {
        "class_id": 6,
        "disease": "Healthy leaf",
        "disease_vi": "Lá chè khỏe mạnh",
        "folder_name": "7. Healthy leaf",
        "description": "Lá chè xanh tốt tự nhiên, không có dấu hiệu nhiễm nấm bệnh, tảo hay vết thương do sâu bọ chích hút."
    }
]

# Từ điển tra cứu nhanh theo class_id
CLASS_LOOKUP: Dict[int, Dict[str, Any]] = {item["class_id"]: item for item in CLASS_MAPPING}
