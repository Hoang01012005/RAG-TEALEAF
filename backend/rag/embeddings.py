"""
Module quản lý Embedding cho hệ thống RAG Chè Xanh.
Sử dụng SentenceTransformers (mặc định: intfloat/multilingual-e5-small) với tự động
gắn tiền tố E5 ('passage: ' / 'query: ') và chuẩn hóa vector L2.
"""

from __future__ import annotations

import threading
from typing import Dict, List, Optional, Tuple

import torch

from config import settings


def _resolve_device(device: Optional[str]) -> str:
    """Giải quyết thiết bị suy luận ('auto', 'cpu', 'cuda')."""
    target = (device or settings.RAG_DEVICE or "cpu").strip().lower()
    if target == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return target


class EmbeddingService:
    """Dịch vụ tạo vector embedding cho tài liệu và câu truy vấn."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        device: Optional[str] = None,
    ) -> None:
        self.model_name: str = (model_name or settings.RAG_EMBEDDING_MODEL).strip()
        self.device: str = _resolve_device(device)
        self._model = None
        self._lock = threading.Lock()

    @property
    def model(self):
        """Lazy-load SentenceTransformer để tránh tốn RAM/thời gian khi không dùng vector search."""
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from sentence_transformers import SentenceTransformer

                    try:
                        # Đã tải về máy thì nạp thẳng, không cần Internet
                        self._model = SentenceTransformer(self.model_name, device=self.device, local_files_only=True)
                    except (OSError, ValueError):
                        self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    def warm_up(self) -> None:
        """Nạp mô hình và chạy thử một câu để người hỏi đầu tiên không phải chờ."""
        self.embed_query("khởi động")

    @property
    def dimension(self) -> int:
        """Trả về số chiều của vector embedding."""
        dim = self.model.get_sentence_embedding_dimension()
        if dim is None:
            raise ValueError(f"Không xác định được số chiều của model '{self.model_name}'.")
        return int(dim)

    @property
    def uses_e5_prefix(self) -> bool:
        """Các mô hình họ E5 yêu cầu tiền tố 'passage: ' và 'query: '."""
        return "e5" in self.model_name.lower()

    def embed_documents(self, texts: List[str], batch_size: int = 16) -> List[List[float]]:
        """Tạo embedding chuẩn hóa L2 cho danh sách đoạn văn bản."""
        if not texts:
            return []
        prepared = [f"passage: {t}" for t in texts] if self.uses_e5_prefix else list(texts)
        vectors = self.model.encode(
            prepared,
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return vectors.tolist()

    def embed_query(self, query: str) -> List[float]:
        """Tạo embedding chuẩn hóa L2 cho 1 câu truy vấn."""
        prepared = f"query: {query}" if self.uses_e5_prefix else query
        vector = self.model.encode(
            prepared,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return vector.tolist()


_SERVICE_CACHE: Dict[Tuple[str, str], EmbeddingService] = {}
_CACHE_LOCK = threading.Lock()


def get_embedding_service(
    model_name: Optional[str] = None,
    device: Optional[str] = None,
) -> EmbeddingService:
    """Lấy singleton EmbeddingService theo cặp (model_name, device) để tái sử dụng trong RAM."""
    resolved_name = (model_name or settings.RAG_EMBEDDING_MODEL).strip()
    resolved_device = _resolve_device(device)
    key = (resolved_name, resolved_device)
    with _CACHE_LOCK:
        if key not in _SERVICE_CACHE:
            _SERVICE_CACHE[key] = EmbeddingService(
                model_name=resolved_name,
                device=resolved_device,
            )
        return _SERVICE_CACHE[key]
