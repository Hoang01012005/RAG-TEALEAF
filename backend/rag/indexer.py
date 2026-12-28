"""
Module xây dựng Vector Index bền vững (ChromaDB) từ data/processed/chunks.jsonl.
Chạy CLI:
    python -m rag.indexer --rebuild
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from config import settings
from rag.embeddings import get_embedding_service

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _resolve_path(path_value: Optional[str | Path], default_rel: str) -> Path:
    p = Path(path_value) if path_value is not None else Path(default_rel)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def _configure_utf8_stdio() -> None:
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if stream is not None and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def load_chunks(chunks_path: Path) -> List[Dict[str, Any]]:
    """Đọc toàn bộ chunks từ file JSONL và kiểm tra tính hợp lệ của chunk_id."""
    if not chunks_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file chunks: {chunks_path}")

    chunks: List[Dict[str, Any]] = []
    seen_ids = set()
    with chunks_path.open("r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            chunk = json.loads(line)
            cid = str(chunk.get("chunk_id", "")).strip()
            if not cid:
                raise ValueError(f"Dòng {line_no} trong {chunks_path} thiếu chunk_id hợp lệ.")
            if cid in seen_ids:
                raise ValueError(f"Phát hiện chunk_id bị trùng: '{cid}' (dòng {line_no}).")
            seen_ids.add(cid)
            chunks.append(chunk)

    if not chunks:
        raise ValueError(f"File chunks '{chunks_path}' không có dữ liệu.")
    return chunks


def build_embedding_text(chunk: Dict[str, Any]) -> str:
    """
    Kết hợp nội dung gốc của chunk với aliases (tên tiếng Anh, tên khoa học, không dấu)
    đặt ngay sau dòng tiêu đề để tránh bị cắt bởi giới hạn token của encoder với chunk dài.
    """
    base_text = str(chunk.get("text", "")).strip()
    aliases = chunk.get("aliases") or []
    unique_aliases: List[str] = []
    seen = set()
    for alias in aliases:
        a = str(alias).strip()
        if a and a.lower() not in seen:
            seen.add(a.lower())
            unique_aliases.append(a)

    if not unique_aliases:
        return base_text

    alias_line = f"Từ khóa liên quan: {', '.join(unique_aliases)}"
    if "\n" in base_text:
        header, body = base_text.split("\n", 1)
        return f"{header}\n{alias_line}\n{body}"
    return f"{base_text}\n{alias_line}"


def serialize_metadata(chunk: Dict[str, Any]) -> Dict[str, Any]:
    """
    Chuyển metadata của chunk sang kiểu nguyên thủy phẳng (str, int, float, bool)
    tương thích 100% với ChromaDB (không chứa list hoặc None).
    """
    vision_ids = [int(x) for x in (chunk.get("vision_class_ids") or [])]
    vision_id_set = set(vision_ids)

    meta: Dict[str, Any] = {
        "chunk_id": str(chunk["chunk_id"]),
        "source": str(chunk.get("source") or ""),
        "is_supplemental": bool(chunk.get("is_supplemental", False)),
        "part_id": str(chunk.get("part_id") or ""),
        "part_title": str(chunk.get("part_title") or ""),
        "section_title": str(chunk.get("section_title") or ""),
        "sub_section": str(chunk.get("sub_section") or ""),
        "topic": str(chunk.get("topic") or ""),
        "has_pesticide_info": bool(chunk.get("has_pesticide_info", False)),
        "char_count": int(chunk.get("char_count", len(chunk.get("text", "")))),
        "word_count": int(chunk.get("word_count", 0)),
        "pages_json": json.dumps(chunk.get("pages") or [], ensure_ascii=False),
        "vision_class_ids_json": json.dumps(vision_ids, ensure_ascii=False),
        "vision_class_keys_json": json.dumps(chunk.get("vision_class_keys") or [], ensure_ascii=False),
        "aliases_json": json.dumps(chunk.get("aliases") or [], ensure_ascii=False),
        "deprecated_chemicals_json": json.dumps(
            chunk.get("deprecated_chemicals_mentioned") or [], ensure_ascii=False
        ),
    }

    for cid in range(7):
        meta[f"has_class_{cid}"] = cid in vision_id_set

    return meta


def deserialize_metadata(meta: Dict[str, Any]) -> Dict[str, Any]:
    """Khôi phục metadata gốc từ bản ghi phẳng của ChromaDB."""
    sub_section = meta.get("sub_section", "")
    return {
        "chunk_id": str(meta.get("chunk_id", "")),
        "source": str(meta.get("source", "")),
        "is_supplemental": bool(meta.get("is_supplemental", False)),
        "part_id": str(meta.get("part_id", "")),
        "part_title": str(meta.get("part_title", "")),
        "section_title": str(meta.get("section_title", "")),
        "sub_section": sub_section if sub_section else None,
        "topic": str(meta.get("topic", "")),
        "pages": json.loads(meta.get("pages_json", "[]")),
        "vision_class_ids": json.loads(meta.get("vision_class_ids_json", "[]")),
        "vision_class_keys": json.loads(meta.get("vision_class_keys_json", "[]")),
        "aliases": json.loads(meta.get("aliases_json", "[]")),
        "has_pesticide_info": bool(meta.get("has_pesticide_info", False)),
        "deprecated_chemicals_mentioned": json.loads(
            meta.get("deprecated_chemicals_json", "[]")
        ),
        "char_count": int(meta.get("char_count", 0)),
        "word_count": int(meta.get("word_count", 0)),
    }


def _compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def build_index(
    chunks_path: Optional[str | Path] = None,
    persist_dir: Optional[str | Path] = None,
    collection_name: Optional[str] = None,
    embedding_model: Optional[str] = None,
    device: Optional[str] = None,
    rebuild: bool = False,
) -> Dict[str, Any]:
    """
    Nạp chunks.jsonl, tạo embedding chuẩn hóa L2 và lưu bền vững vào ChromaDB.
    """
    import chromadb

    t0 = time.perf_counter()
    resolved_chunks = _resolve_path(chunks_path, settings.RAG_CHUNKS_PATH)
    resolved_persist = _resolve_path(persist_dir, settings.RAG_VECTOR_STORE_DIR)
    resolved_collection = (collection_name or settings.RAG_COLLECTION_NAME).strip()

    chunks = load_chunks(resolved_chunks)
    resolved_persist.mkdir(parents=True, exist_ok=True)

    embedder = get_embedding_service(model_name=embedding_model, device=device)
    embedding_texts = [build_embedding_text(c) for c in chunks]
    documents = [str(c["text"]) for c in chunks]
    ids = [str(c["chunk_id"]) for c in chunks]
    metadatas = [serialize_metadata(c) for c in chunks]

    embeddings = embedder.embed_documents(embedding_texts, batch_size=16)
    embedding_dim = len(embeddings[0]) if embeddings else embedder.dimension

    client = chromadb.PersistentClient(path=str(resolved_persist))
    if rebuild:
        existing_names = [c.name for c in client.list_collections()]
        if resolved_collection in existing_names:
            client.delete_collection(name=resolved_collection)

    collection = client.get_or_create_collection(
        name=resolved_collection,
        metadata={"hnsw:space": "cosine"},
    )

    collection.upsert(
        ids=ids,
        embeddings=embeddings,
        documents=documents,
        metadatas=metadatas,
    )

    removed_stale = 0
    if not rebuild:
        current_id_set = set(ids)
        stored = collection.get(include=[])
        stale_ids = [sid for sid in (stored.get("ids") or []) if sid not in current_id_set]
        if stale_ids:
            collection.delete(ids=stale_ids)
            removed_stale = len(stale_ids)

    meta_path = resolved_persist.parent / "index_meta.json"
    try:
        chunks_path_label = str(resolved_chunks.relative_to(PROJECT_ROOT)).replace("\\", "/")
    except ValueError:
        chunks_path_label = str(resolved_chunks)

    index_meta = {
        "embedding_model": embedder.model_name,
        "embedding_dim": embedding_dim,
        "device_used": embedder.device,
        "collection_name": resolved_collection,
        "chunk_count": len(chunks),
        "chunks_path": chunks_path_label,
        "chunks_sha256": _compute_file_sha256(resolved_chunks),
        "built_at": datetime.now(timezone.utc).isoformat(),
    }
    meta_path.write_text(json.dumps(index_meta, ensure_ascii=False, indent=2), encoding="utf-8")

    elapsed = round(time.perf_counter() - t0, 3)
    return {
        "chunk_count": len(chunks),
        "collection_count": collection.count(),
        "removed_stale": removed_stale,
        "embedding_model": embedder.model_name,
        "embedding_dim": embedding_dim,
        "collection_name": resolved_collection,
        "persist_dir": str(resolved_persist),
        "meta_path": str(meta_path),
        "elapsed_seconds": elapsed,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Xây dựng ChromaDB Vector Index cho RAG Chè Xanh.")
    parser.add_argument("--rebuild", action="store_true", help="Xóa collection cũ và tạo lại từ đầu.")
    parser.add_argument("--chunks", type=str, default=None, help="Đường dẫn tới chunks.jsonl.")
    parser.add_argument("--persist-dir", type=str, default=None, help="Thư mục lưu ChromaDB.")
    parser.add_argument("--collection", type=str, default=None, help="Tên ChromaDB collection.")
    parser.add_argument("--model", type=str, default=None, help="Tên model SentenceTransformer.")
    parser.add_argument("--device", type=str, default=None, help="Thiết bị: cpu, cuda, auto.")
    return parser.parse_args()


if __name__ == "__main__":
    _configure_utf8_stdio()
    args = _parse_args()
    stats = build_index(
        chunks_path=args.chunks,
        persist_dir=args.persist_dir,
        collection_name=args.collection,
        embedding_model=args.model,
        device=args.device,
        rebuild=args.rebuild,
    )
    print("=" * 65)
    print("RAG INDEXING COMPLETED")
    print("=" * 65)
    for k, v in stats.items():
        print(f"  {k:18s}: {v}")
