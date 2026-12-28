from typing import List, Optional, Dict, Literal
from pydantic import BaseModel, Field, field_validator

# Trạng thái kết quả nhận diện ảnh
VerificationStatus = Literal["verified", "vlm_corrected", "not_tea_leaf", "uncertain", "cv_only", "low_confidence"]

class AppInfoResponse(BaseModel):
    """Schema thông tin backend tại endpoint GET /"""
    app_name: str = Field(..., description="Tên ứng dụng")
    version: str = Field(..., description="Phiên bản API")
    status: str = Field(..., description="Trạng thái dịch vụ")
    architecture: str = Field(..., description="Kiến trúc mô hình mạng")
    num_classes: int = Field(..., description="Số lượng lớp phân loại")
    device_configured: str = Field(..., description="Cấu hình thiết bị")
    docs_url: str = Field(..., description="Đường dẫn tài liệu Swagger UI")
    endpoints: Dict[str, str] = Field(..., description="Danh sách các endpoint chính")

class HealthResponse(BaseModel):
    """Schema trạng thái server tại endpoint GET /health"""
    status: str = Field(..., description="Trạng thái hệ thống: healthy / degraded")
    model_loaded: bool = Field(..., description="Mô hình CV đã nạp vào bộ nhớ hay chưa")
    model_path: str = Field(..., description="Đường dẫn file mô hình")
    device: str = Field(..., description="Thiết bị tính toán đang sử dụng (cpu/cuda)")
    torch_version: str = Field(..., description="Phiên bản PyTorch")
    cuda_available: bool = Field(..., description="Khả năng hỗ trợ CUDA của máy chủ")
    uptime_seconds: float = Field(..., description="Thời gian server hoạt động (giây)")
    models_loaded: List[str] = Field(default_factory=list, description="Danh sách mô hình CV đã nạp")
    default_model: str = Field("", description="Mô hình CV mặc định")
    rag_loaded: bool = Field(False, description="Hệ thống Hybrid RAG đã nạp hay chưa")
    rag_chunk_count: int = Field(0, description="Tổng số chunks trong chỉ mục RAG")
    llm_provider: str = Field("", description="Nhà cung cấp LLM đang chọn (lmstudio/gemini)")
    llm_configured: bool = Field(False, description="Nhà cung cấp LLM đã sẵn sàng cấu hình hay chưa")
    llm_model: str = Field("", description="Tên model LLM đang cấu hình")
    gemini_configured: bool = Field(False, description="Đã cấu hình GEMINI_API_KEY hay chưa")
    gemini_model: str = Field("", description="Tên mô hình Gemini được cấu hình")

class ClassInfo(BaseModel):
    """Schema thông tin một lớp bệnh"""
    class_id: int = Field(..., description="Chỉ số lớp (0-6)")
    disease: str = Field(..., description="Tên bệnh tiếng Anh chuẩn dataset")
    disease_vi: str = Field(..., description="Tên bệnh tiếng Việt")
    folder_name: str = Field(..., description="Tên thư mục gốc trong dataset")
    description: str = Field(..., description="Mô tả triệu chứng bệnh")

class ClassesResponse(BaseModel):
    """Schema danh sách các lớp tại endpoint GET /classes"""
    total_classes: int = Field(..., description="Tổng số lớp")
    classes: List[ClassInfo] = Field(..., description="Chi tiết từng lớp bệnh")

class ClassProbability(BaseModel):
    """Schema xác suất của từng lớp"""
    class_id: int = Field(..., description="Chỉ số lớp (0-6)")
    disease: str = Field(..., description="Tên bệnh tiếng Anh")
    disease_vi: str = Field(..., description="Tên bệnh tiếng Việt")
    confidence: float = Field(..., description="Độ tin cậy xác suất (0.0 - 1.0)")

class PerModelPrediction(BaseModel):
    """Dự đoán riêng của từng mô hình thành phần khi chạy chế độ Ensemble"""
    model_id: str
    model_name: str
    class_id: int
    disease: str
    disease_vi: str
    confidence: float


class ModelOptionInfo(BaseModel):
    """Thông tin một lựa chọn mô hình CV tại GET /models"""
    id: str
    name: str
    description: str
    loaded: bool
    is_default: bool


class ModelsResponse(BaseModel):
    """Danh sách mô hình CV hỗ trợ tại GET /models"""
    default_model: str
    models: List[ModelOptionInfo]


class PredictionResponse(BaseModel):
    """Schema kết quả nhận diện tại endpoint POST /predict"""
    success: bool = Field(True, description="Thành công hay thất bại")
    filename: str = Field(..., description="Tên file ảnh đã gửi")
    class_id: int = Field(..., description="Chỉ số lớp dự đoán cuối cùng (0-6, hoặc -1 nếu chưa xác định/không phải lá chè)")
    disease: str = Field(..., description="Tên bệnh tiếng Anh dự đoán")
    disease_vi: str = Field(..., description="Tên bệnh tiếng Việt")
    confidence: float = Field(..., description="Độ tin cậy cuối cùng (0.0 - 1.0)")
    all_probabilities: List[ClassProbability] = Field(..., description="Xác suất tất cả 7 lớp xếp từ cao đến thấp")
    inference_time_ms: float = Field(..., description="Tổng thời gian xử lý (mili-giây)")
    device_used: str = Field(..., description="Thiết bị thực hiện suy luận CV")
    model_used: str = Field("densenet121", description="Mã mô hình CV đã sử dụng (ensemble, densenet121, resnet50, vit_b16)")
    model_display_name: str = Field("DenseNet121", description="Tên hiển thị của mô hình CV đã sử dụng")
    per_model_predictions: List[PerModelPrediction] = Field(
        default_factory=list,
        description="Kết quả từng mô hình thành phần khi chạy chế độ ensemble",
    )
    is_tea_leaf: Optional[bool] = Field(None, description="Cổng kiểm tra ảnh: True là lá chè, False là không phải, None khi cổng tắt")
    tea_leaf_score: Optional[float] = Field(None, description="Điểm giống lá chè (0-1) do cổng kiểm tra ảnh chấm")
    verification_status: VerificationStatus = Field("cv_only", description="Trạng thái kiểm chứng kết quả")
    visual_observation: Optional[str] = Field(None, description="Mô tả trực quan vết bệnh trên ảnh từ Vision LLM")
    verification_reason: Optional[str] = Field(None, description="Lý do xác nhận hoặc hiệu chỉnh kết quả")
    vlm_model_used: Optional[str] = Field(None, description="Tên model Vision LLM đã kiểm chứng")
    cv_class_id: Optional[int] = Field(None, description="Class ID do mô hình CV dự đoán")
    cv_disease_vi: Optional[str] = Field(None, description="Tên bệnh do mô hình CV dự đoán")
    cv_confidence: Optional[float] = Field(None, description="Độ tin cậy của mô hình CV")
    confidence_margin: Optional[float] = Field(None, description="Chênh lệch xác suất giữa Top-1 và Top-2 của mô hình CV")

class ErrorDetailResponse(BaseModel):
    """Schema thông báo lỗi chuẩn JSON"""
    detail: str = Field(..., description="Chi tiết lỗi")
    error_code: Optional[str] = Field(None, description="Mã định danh lỗi")


class RagSourceItem(BaseModel):
    """Một đoạn tài liệu được truy xuất từ Hybrid RAG"""
    chunk_id: str
    rank: int
    score: float
    vector_score: Optional[float] = None
    bm25_score: Optional[float] = None
    retrieval_source: str
    document_title: str
    document_type: str
    source: str
    part_title: str
    section_title: str
    topic: str
    pages: List[int] = Field(default_factory=list)
    has_pesticide_info: bool = False
    deprecated_chemicals: List[str] = Field(default_factory=list)
    excerpt: str


class RagSearchRequest(BaseModel):
    """Yêu cầu tìm kiếm trực tiếp trên Hybrid RAG"""
    query: str = Field(..., min_length=1, description="Từ khóa hoặc câu hỏi cần tra cứu")
    top_k: int = Field(5, ge=1, le=20, description="Số đoạn kiến thức cần trả về")
    mode: Literal["hybrid", "vector", "bm25"] = Field("hybrid", description="Chế độ truy xuất")
    class_id: Optional[int] = Field(None, ge=0, le=6, description="Lọc theo nhãn bệnh Vision (0-6)")
    vision_class_key: Optional[str] = Field(None, description="Lọc theo khóa lớp Vision (VD: blister_blight)")
    topic: Optional[str] = Field(None, description="Lọc theo chủ đề")
    part_id: Optional[str] = Field(None, description="Lọc theo phần tài liệu (I, II, III, IV, V, SUPP)")
    has_pesticide_info: Optional[bool] = Field(None, description="Lọc các đoạn có thông tin thuốc BVTV")
    strict_class_filter: bool = Field(True, description="Chỉ giữ các đoạn khớp class_id hay mở rộng chéo chủ đề")
    include_safety_chunks: bool = Field(False, description="Tự động bổ sung hướng dẫn an toàn BVTV Phần IV")

    @field_validator("query")
    @classmethod
    def validate_query_non_empty(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("Từ khóa tìm kiếm không được để trống.")
        return stripped


class RagSearchResponse(BaseModel):
    """Kết quả tìm kiếm Hybrid RAG"""
    query: str
    mode: str
    total_hits: int
    latency_ms: float
    results: List[RagSourceItem]


class ChatHistoryItem(BaseModel):
    """Một lượt hội thoại trước đó"""
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1)

    @field_validator("content")
    @classmethod
    def validate_content_non_empty(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("Nội dung hội thoại không được để trống.")
        return stripped


class DiagnosisCandidate(BaseModel):
    """Một lớp có xác suất đứng sau lớp dự đoán"""
    class_id: int = Field(..., ge=0, le=6)
    confidence: Optional[float] = Field(None, ge=0, le=1)


class DiagnosisContext(BaseModel):
    """Kết quả nhận diện ảnh gần nhất, giúp chatbot thận trọng hơn khi mô hình ảnh chưa chắc chắn"""
    status: VerificationStatus = Field("cv_only", description="verification_status do /predict trả về")
    confidence: Optional[float] = Field(None, ge=0, le=1, description="Độ tin cậy của lớp dự đoán")
    alternatives: List[DiagnosisCandidate] = Field(default_factory=list, description="Các lớp có xác suất kế tiếp")
    just_uploaded: bool = Field(False, description="Ảnh vừa gửi kèm chính câu hỏi này")


class ChatRequest(BaseModel):
    """Yêu cầu hỏi đáp RAG + LLM"""
    question: str = Field(..., min_length=1, description="Câu hỏi về bệnh hoặc kỹ thuật trồng chè")
    history: List[ChatHistoryItem] = Field(default_factory=list, description="Lịch sử hội thoại gần nhất")
    class_id: Optional[int] = Field(None, ge=0, le=6, description="Ngữ cảnh nhãn bệnh vừa nhận diện (0-6)")
    diagnosis: Optional[DiagnosisContext] = Field(None, description="Độ chắc chắn của nhãn ảnh, đi kèm class_id")
    topic: Optional[str] = Field(None, description="Lọc theo chủ đề cụ thể")
    top_k: int = Field(3, ge=1, le=10, description="Số đoạn tài liệu đưa vào ngữ cảnh")
    mode: Literal["hybrid", "vector", "bm25"] = Field("hybrid", description="Chế độ truy xuất RAG")
    include_safety_chunks: bool = Field(True, description="Bổ sung hướng dẫn an toàn BVTV khi có nhắc thuốc")
    strict_class_filter: bool = Field(False, description="Giới hạn cứng theo class_id hay cho phép mở rộng chéo chủ đề")

    @field_validator("question")
    @classmethod
    def validate_question_non_empty(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("Câu hỏi không được để trống.")
        return stripped


class ChatResponse(BaseModel):
    """Phản hồi hỏi đáp RAG + LLM"""
    answer: str
    sources: List[RagSourceItem]
    deprecated_chemical_warnings: List[str] = Field(default_factory=list)
    provider_used: str = ""
    model_used: str
    retrieval_mode: str
    latency_ms: float
    evidence_sufficient: bool = Field(
        True,
        description="Cổng đánh giá bằng chứng xác định bộ dữ liệu sẵn có đủ thông tin để LLM trả lời hay không",
    )
    answer_type: Literal["answer", "excerpt", "clarify", "no_evidence", "smalltalk"] = Field(
        "answer",
        description="answer: trả lời; excerpt: trích nguyên văn; clarify: cần hỏi lại; no_evidence: từ chối; smalltalk: xã giao",
    )
    suggestions: List[str] = Field(default_factory=list, description="Câu hỏi gợi ý mà tài liệu trả lời được")
    resolved_question: Optional[str] = Field(None, description="Câu hỏi nối tiếp sau khi ghép với chủ đề đang nói")
    cached: bool = Field(False, description="Câu trả lời lấy từ bộ nhớ đệm")


class KnowledgeDocumentItem(BaseModel):
    """Thông tin tóm tắt một nguồn tài liệu trong kho tri thức"""
    id: str
    title: str
    document_type: str
    description: str
    pages: int
    chunks: int
    topics: List[str]
    status: str


class KnowledgeResponse(BaseModel):
    """Tổng quan kho tri thức RAG tại endpoint GET /knowledge"""
    collection_name: str
    embedding_model: str
    total_chunks: int
    total_documents: int
    topics: Dict[str, int]
    built_at: Optional[str] = None
    documents: List[KnowledgeDocumentItem]
