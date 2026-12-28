import time
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Query, UploadFile, HTTPException, status
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

import torch

from config import BASE_DIR, settings, CLASS_MAPPING
from schemas import (
    AppInfoResponse,
    HealthResponse,
    ClassesResponse,
    ModelsResponse,
    PredictionResponse,
    ErrorDetailResponse,
    RagSearchRequest,
    RagSearchResponse,
    ChatRequest,
    ChatResponse,
    KnowledgeResponse,
)
from model_loader import model_loader
from rag.generator import (
    rag_service,
    GeminiNotConfiguredError,
    LLMGenerationError,
)

# Cấu hình logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("tea_leaf_api.main")

# Biến ghi nhận thời điểm khởi động máy chủ
server_start_time: float = time.time()

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Quản lý vòng đời ứng dụng FastAPI:
    - Khởi động: Nạp mô hình DenseNet121 một lần duy nhất vào bộ nhớ.
    - Tắt máy chủ: Thu dọn tài nguyên và bộ nhớ GPU (nếu có).
    """
    global server_start_time
    server_start_time = time.time()
    logger.info("==================================================")
    logger.info(f"Đang khởi động {settings.APP_NAME} v{settings.APP_VERSION}")
    logger.info(f"Đường dẫn checkpoint mô hình: {settings.MODEL_PATH}")
    logger.info(f"Cấu hình thiết bị ưu tiên: {settings.DEVICE}")
    logger.info("==================================================")
    
    try:
        model_loader.load_all_models(preferred_device=settings.DEVICE)
        logger.info("Các mô hình CV đã nạp thành công vào bộ nhớ: %s", list(model_loader.models.keys()))
    except Exception as e:
        logger.critical(f"LỖI NGHIÊM TRỌNG khi nạp mô hình CV: {e}", exc_info=True)
        # Server vẫn khởi động nhưng /health sẽ báo degraded và /predict trả mã lỗi 503

    try:
        rag_service.load()
        logger.info(
            "Hybrid RAG sẵn sàng (%d chunks). LLM provider: %s (model=%s, configured=%s)",
            rag_service.chunk_count,
            rag_service.active_provider,
            rag_service.active_model,
            rag_service.is_llm_configured(),
        )
    except Exception as e:
        logger.critical(f"LỖI NGHIÊM TRỌNG khi nạp RAG: {e}", exc_info=True)

    yield

    logger.info("Đang tắt ứng dụng và giải phóng tài nguyên...")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    logger.info("Ứng dụng đã dừng hoàn tất.")

# Thư mục bản build Frontend (frontend/dist) khi bật SERVE_FRONTEND=true
FRONTEND_DIST_DIR: Path = (BASE_DIR.parent / "frontend" / "dist").resolve()
SERVE_FRONTEND_ACTIVE: bool = settings.SERVE_FRONTEND and (FRONTEND_DIST_DIR / "index.html").is_file()

# Khởi tạo FastAPI App
app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="Backend API phân loại và nhận diện bệnh lá chè kết hợp Hybrid RAG.",
    lifespan=lifespan,
    docs_url=None if settings.PUBLIC_MODE else "/docs",
    redoc_url=None if settings.PUBLIC_MODE else "/redoc",
    openapi_url=None if settings.PUBLIC_MODE else "/openapi.json",
)

# Cấu hình CORS Middleware để hỗ trợ gọi từ Android Emulator (10.0.2.2), thiết bị thật (IP LAN) và Web
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=("*" not in settings.CORS_ORIGINS),
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc: HTTPException):
    """Bắt lỗi HTTP và trả JSON có cấu trúc rõ ràng."""
    return JSONResponse(
        status_code=exc.status_code,
        content={"detail": exc.detail, "error_code": f"HTTP_{exc.status_code}"}
    )

@app.exception_handler(Exception)
async def general_exception_handler(request, exc: Exception):
    """Bắt các ngoại lệ chưa lường trước, tránh rò rỉ stacktrace ra ngoài và ghi log."""
    logger.error(f"Ngoại lệ chưa xử lý: {exc}", exc_info=True)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": f"Lỗi máy chủ nội bộ: {str(exc)}", "error_code": "INTERNAL_SERVER_ERROR"}
    )

# ==============================================================================
# ENDPOINTS
# ==============================================================================

@app.get(
    "/api/info",
    response_model=AppInfoResponse,
    summary="Thông tin Backend",
    tags=["General"]
)
async def get_api_info() -> AppInfoResponse:
    """Trả về thông tin cơ bản về hệ thống backend, kiến trúc mô hình và các endpoint."""
    loaded_names = ", ".join(model_loader.models.keys()) if model_loader.models else "DenseNet121"
    return AppInfoResponse(
        app_name=settings.APP_NAME,
        version=settings.APP_VERSION,
        status="running",
        architecture=loaded_names,
        num_classes=len(CLASS_MAPPING),
        device_configured=settings.DEVICE,
        docs_url="" if settings.PUBLIC_MODE else f"http://127.0.0.1:{settings.PORT}/docs",
        endpoints={
            "info": "GET /api/info",
            "health": "GET /health",
            "classes": "GET /classes",
            "models": "GET /models",
            "predict": "POST /predict",
            "knowledge": "GET /knowledge",
            "rag_search": "POST /rag/search",
            "chat": "POST /chat",
            "docs": "" if settings.PUBLIC_MODE else "GET /docs"
        }
    )

if not SERVE_FRONTEND_ACTIVE:
    @app.get(
        "/",
        response_model=AppInfoResponse,
        summary="Thông tin Backend",
        tags=["General"]
    )
    async def get_root() -> AppInfoResponse:
        return await get_api_info()

@app.get(
    "/health",
    response_model=HealthResponse,
    summary="Kiểm tra trạng thái server và mô hình",
    tags=["Monitoring"]
)
async def health_check() -> HealthResponse:
    """Kiểm tra tình trạng hoạt động của server, mô hình CV và hệ thống RAG."""
    uptime = time.time() - server_start_time
    is_cv_ready = model_loader.is_loaded and bool(model_loader.models)
    is_rag_ready = rag_service.is_loaded and (rag_service.retriever is not None)

    return HealthResponse(
        status="healthy" if (is_cv_ready and is_rag_ready) else "degraded",
        model_loaded=is_cv_ready,
        model_path=model_loader.model_path or settings.MODEL_PATH,
        device=str(model_loader.device) if is_cv_ready else "none",
        torch_version=torch.__version__,
        cuda_available=torch.cuda.is_available(),
        uptime_seconds=round(uptime, 2),
        models_loaded=list(model_loader.models.keys()),
        default_model=model_loader.resolved_default_model() if is_cv_ready else "",
        rag_loaded=is_rag_ready,
        rag_chunk_count=rag_service.chunk_count,
        llm_provider=rag_service.active_provider,
        llm_configured=rag_service.is_llm_configured(),
        llm_model=rag_service.active_model,
        gemini_configured=rag_service.is_gemini_configured(),
        gemini_model=settings.GEMINI_MODEL,
    )

@app.get(
    "/models",
    response_model=ModelsResponse,
    summary="Danh sách các mô hình CV hỗ trợ",
    tags=["Metadata"]
)
async def get_models() -> ModelsResponse:
    """Trả về danh sách các mô hình nhận diện lá chè khả dụng (ensemble, densenet121, resnet50, vit_b16)."""
    return ModelsResponse(
        default_model=model_loader.resolved_default_model(),
        models=model_loader.list_available_models(),
    )

@app.get(
    "/classes",
    response_model=ClassesResponse,
    summary="Danh sách 7 lớp bệnh lá chè",
    tags=["Metadata"]
)
async def get_classes() -> ClassesResponse:
    """
    Trả về danh mục 7 lớp bệnh lá chè chính xác 100% từ tập dữ liệu huấn luyện TeaLeafBD.
    Bao gồm chỉ số class_id, tên tiếng Anh, tên tiếng Việt và mô tả triệu chứng.
    """
    return ClassesResponse(
        total_classes=len(CLASS_MAPPING),
        classes=CLASS_MAPPING
    )

@app.post(
    "/predict",
    response_model=PredictionResponse,
    responses={
        400: {"model": ErrorDetailResponse, "description": "Dữ liệu ảnh không hợp lệ hoặc bị hỏng"},
        413: {"model": ErrorDetailResponse, "description": "Dung lượng file vượt quá giới hạn cho phép"},
        415: {"model": ErrorDetailResponse, "description": "Định dạng file không được hỗ trợ"},
        503: {"model": ErrorDetailResponse, "description": "Mô hình chưa sẵn sàng"}
    },
    summary="Nhận diện bệnh lá chè từ ảnh",
    tags=["Inference"]
)
async def predict_tea_leaf(
    file: UploadFile = File(..., description="File ảnh lá chè cần phân loại (.jpg, .jpeg, .png, .webp)"),
    model: Optional[str] = Query(
        None,
        description="Chọn mô hình CV: ensemble, densenet121, resnet50, vit_b16",
    ),
) -> PredictionResponse:
    """
    Nhận file ảnh lá chè dạng multipart/form-data, kiểm tra tính hợp lệ và trả về kết quả dự đoán.
    
    Quy trình xử lý:
    1. Kiểm tra mô hình đã nạp hay chưa (nếu chưa nạp, trả về HTTP 503).
    2. Kiểm tra phần mở rộng và MIME type của file ảnh (HTTP 415 nếu không hợp lệ).
    3. Đọc dữ liệu byte và kiểm tra dung lượng tối đa (HTTP 413 nếu vượt quá giới hạn).
    4. Kiểm tra ảnh có phải lá chè không; nếu không, trả class_id = -1, verification_status = "not_tea_leaf".
    5. Chuyển đổi ảnh sang RGB, Resize về 224x224 và chuẩn hóa ImageNet theo đúng pipeline huấn luyện.
    6. Chạy suy luận qua mạng DenseNet121 bằng `torch.inference_mode()`.
    7. Tính toán Softmax để trả về nhãn cao nhất cùng xác suất chi tiết của cả 7 lớp.
    """
    try:
        # 1. Kiểm tra trạng thái mô hình
        if not model_loader.is_loaded or model_loader.model is None:
            logger.error("Yêu cầu suy luận nhưng mô hình chưa được nạp vào bộ nhớ!")
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Mô hình nhận diện chưa được nạp hoặc đang gặp sự cố khởi động."
            )

        filename = file.filename or "unknown.jpg"
        logger.info(f"Nhận yêu cầu nhận diện cho file: '{filename}', Content-Type: '{file.content_type}'")

        # 2. Kiểm tra phần mở rộng file (Extension)
        file_ext = filename.split(".")[-1].lower() if "." in filename else ""
        if file_ext not in settings.ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                detail=f"Định dạng đuôi file '.{file_ext}' không được hỗ trợ. Vui lòng gửi ảnh định dạng: {', '.join(settings.ALLOWED_EXTENSIONS)}"
            )

        # 3. Kiểm tra MIME type nếu client gửi kèm
        if file.content_type and file.content_type.lower() not in settings.ALLOWED_MIME_TYPES:
            raise HTTPException(
                status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                detail=f"MIME type '{file.content_type}' không được hỗ trợ. Chỉ chấp nhận các định dạng ảnh: JPEG, PNG, WEBP."
            )

        # 4. Đọc dữ liệu ảnh có giới hạn dung lượng (tránh đọc toàn bộ file quá lớn vào RAM)
        max_bytes = settings.MAX_FILE_SIZE_MB * 1024 * 1024
        try:
            image_bytes = await file.read(max_bytes + 1)
        except Exception as e:
            logger.error(f"Lỗi khi đọc file '{filename}': {e}")
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Không thể đọc nội dung file tải lên: {str(e)}"
            )

        if not image_bytes:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="File ảnh rỗng (dung lượng 0 byte)."
            )

        if len(image_bytes) > max_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"Kích thước file vượt quá giới hạn cho phép là {settings.MAX_FILE_SIZE_MB} MB."
            )

        # 5. Thực hiện suy luận bằng mô hình CV đã chọn (+ TTA) trên threadpool
        try:
            prediction = await run_in_threadpool(
                model_loader.predict,
                image_bytes=image_bytes,
                filename=filename,
                model_key=model,
            )
            # The classifier owns the final label and confidence, even for legacy ?verify=true.
            return prediction
        except ValueError as ve:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(ve)
            )
        except Exception as exc:
            logger.error(f"Lỗi khi thực hiện suy luận ảnh '{filename}': {exc}", exc_info=True)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Lỗi máy chủ trong quá trình suy luận mô hình: {str(exc)}"
            )
    finally:
        await file.close()


@app.get(
    "/knowledge",
    response_model=KnowledgeResponse,
    responses={503: {"model": ErrorDetailResponse, "description": "Kho tri thức RAG chưa sẵn sàng"}},
    summary="Thông tin kho tài liệu tri thức RAG",
    tags=["RAG"]
)
async def get_knowledge() -> KnowledgeResponse:
    """Trả về danh mục tài liệu, số chunks và cấu hình embedding đang nạp trong RAG."""
    if not rag_service.is_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Hệ thống RAG chưa được nạp hoặc đang gặp sự cố khởi động."
        )
    summary = rag_service.get_knowledge_summary()
    return KnowledgeResponse(**summary)


@app.post(
    "/rag/search",
    response_model=RagSearchResponse,
    responses={
        400: {"model": ErrorDetailResponse, "description": "Tham số tìm kiếm không hợp lệ"},
        503: {"model": ErrorDetailResponse, "description": "Hệ thống RAG chưa sẵn sàng"},
    },
    summary="Truy xuất trực tiếp các đoạn tài liệu từ Hybrid RAG",
    tags=["RAG"]
)
async def search_rag(payload: RagSearchRequest) -> RagSearchResponse:
    """Tìm kiếm các đoạn tri thức liên quan bằng Hybrid RAG (ChromaDB + Dual-BM25 + RRF)."""
    if not rag_service.is_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Hệ thống RAG chưa được nạp hoặc đang gặp sự cố khởi động."
        )
    try:
        result = await run_in_threadpool(
            rag_service.search,
            query=payload.query,
            top_k=payload.top_k,
            mode=payload.mode,
            class_id=payload.class_id,
            vision_class_key=payload.vision_class_key,
            topic=payload.topic,
            part_id=payload.part_id,
            has_pesticide_info=payload.has_pesticide_info,
            strict_class_filter=payload.strict_class_filter,
            include_safety_chunks=payload.include_safety_chunks,
        )
        return RagSearchResponse(**result)
    except ValueError as ve:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(ve))


@app.post(
    "/chat",
    response_model=ChatResponse,
    responses={
        502: {"model": ErrorDetailResponse, "description": "Lỗi kết nối LLM (LM Studio / Gemini)"},
        503: {"model": ErrorDetailResponse, "description": "RAG hoặc LLM chưa sẵn sàng cấu hình"},
    },
    summary="Hỏi đáp tư vấn bệnh lá chè bằng Hybrid RAG + LLM (LM Studio / Gemini)",
    tags=["RAG"]
)
async def chat_with_rag(payload: ChatRequest) -> ChatResponse:
    """Truy xuất ngữ cảnh từ Hybrid RAG và gọi LM Studio hoặc Gemini để tạo câu trả lời kèm trích dẫn."""
    if not rag_service.is_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Hệ thống RAG chưa được nạp hoặc đang gặp sự cố khởi động."
        )
    try:
        history_dicts = [{"role": h.role, "content": h.content} for h in payload.history]
        result = await run_in_threadpool(
            rag_service.generate_answer,
            question=payload.question,
            history=history_dicts,
            class_id=payload.class_id,
            diagnosis=payload.diagnosis.model_dump() if payload.diagnosis else None,
            topic=payload.topic,
            top_k=payload.top_k,
            mode=payload.mode,
            include_safety_chunks=payload.include_safety_chunks,
            strict_class_filter=payload.strict_class_filter,
        )
        return ChatResponse(**result)
    except GeminiNotConfiguredError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc))
    except LLMGenerationError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc))


if SERVE_FRONTEND_ACTIVE:
    _assets_dir = FRONTEND_DIST_DIR / "assets"
    if _assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=str(_assets_dir)), name="frontend-assets")

    _BLOCKED_SPA_PREFIXES = ("api/", "docs", "redoc", "openapi.json")

    @app.get("/", include_in_schema=False)
    async def serve_frontend_index():
        return FileResponse(FRONTEND_DIST_DIR / "index.html")

    @app.get("/{full_path:path}", include_in_schema=False)
    async def serve_frontend_spa(full_path: str):
        clean_rel = full_path.lstrip("/")
        if clean_rel.startswith(_BLOCKED_SPA_PREFIXES):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not Found")
        if clean_rel:
            candidate = (FRONTEND_DIST_DIR / clean_rel).resolve()
            if candidate.is_relative_to(FRONTEND_DIST_DIR) and candidate.is_file():
                return FileResponse(candidate)
        return FileResponse(FRONTEND_DIST_DIR / "index.html")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=False
    )
