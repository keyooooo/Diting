from pathlib import Path


def _collection_name(kb_id: int | None) -> str:
    """知识库 ID → Milvus collection 名称。无知识库时使用默认。"""
    return f"kb_{kb_id}" if kb_id else "default"


def sanitize_filename(filename: str) -> str:
    """Strip path components and reject empty, null-byte, or path-traversal filenames."""
    if not filename or "\x00" in filename:
        raise ValueError("Invalid filename")

    normalized = filename.replace("\\", "/")
    parts = [part for part in normalized.split("/") if part]
    if not parts or any(part == ".." for part in parts):
        raise ValueError("Invalid filename: path traversal is not allowed")

    clean = Path(normalized).name.strip()
    if not clean or clean in {".", ".."}:
        raise ValueError("Invalid filename")

    return clean


def escape_milvus_str(value: str) -> str:
    """Escape backslashes and double quotes for safe Milvus filter expressions."""
    return value.replace("\\", "\\\\").replace('"', '\\"')
