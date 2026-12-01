"""文档加载和分片服务"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from langchain_community.document_loaders import (
    Docx2txtLoader,
    PyPDFLoader,
    TextLoader,
    UnstructuredExcelLoader,
    UnstructuredMarkdownLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)


class DocumentLoader:
    """支持多格式文档加载及三层递归父子分块。"""

    LOADER_MAPPING: dict[str, tuple[type, dict[str, Any]]] = {
        ".txt": (TextLoader, {"encoding": "utf-8"}),
        ".pdf": (PyPDFLoader, {}),
        ".docx": (Docx2txtLoader, {}),
        ".doc": (Docx2txtLoader, {}),
        ".xls": (UnstructuredExcelLoader, {}),
        ".xlsx": (UnstructuredExcelLoader, {}),
        ".md": (UnstructuredMarkdownLoader, {}),
    }

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        self.configs = {
            1: {"size": max(1200, chunk_size * 2), "overlap": max(240, chunk_overlap * 2)},
            2: {"size": max(600, chunk_size), "overlap": max(120, chunk_overlap)},
            3: {"size": max(300, chunk_size // 2), "overlap": max(60, chunk_overlap // 2)},
        }
        self.splitters = {
            level: self._create_splitter(cfg["size"], cfg["overlap"])
            for level, cfg in self.configs.items()
        }

    def _create_splitter(self, size: int, overlap: int) -> RecursiveCharacterTextSplitter:
        return RecursiveCharacterTextSplitter(
            chunk_size=size,
            chunk_overlap=overlap,
            add_start_index=True,
            separators=["\n\n", "\n", "。", "！", "？", "，", "、", " ", ""],
        )

    def _get_loader(self, file_path: Path):
        """根据后缀名决定使用哪个加载器。"""
        suffix = file_path.suffix.lower()
        if suffix not in self.LOADER_MAPPING:
            return None
        loader_class, kwargs = self.LOADER_MAPPING[suffix]
        return loader_class(str(file_path), **kwargs)

    def load_document(
        self,
        file_path: str | Path,
        filename: str | None = None,
        collection_name: str = "default",
    ) -> list[dict[str, Any]]:
        """加载单个文件 -> 提取 metadata -> 三层递归分块 -> 返回带父子关系的 chunk 列表。"""
        path = Path(file_path)
        loader = self._get_loader(path)
        if not loader:
            logger.warning("不支持的文件格式：%s", path.name)
            return []

        try:
            raw_docs = loader.load()
            logger.info("成功加载：%s，生成 %d 个原始 Document 对象", path.name, len(raw_docs))
        except Exception as e:
            logger.error("加载失败：%s，错误：%s", path.name, e)
            return []

        file_name = filename or path.name
        file_type = path.suffix.lower()
        file_path_str = str(path)

        all_chunks: list[dict[str, Any]] = []
        for raw_doc in raw_docs:
            page_content = raw_doc.page_content or ""
            metadata = raw_doc.metadata or {}

            # PyPDFLoader 的页码在 "page" 字段（0-indexed），其他 loader 默认 0
            page_number = metadata.get("page", 0)
            if not isinstance(page_number, int):
                page_number = 0

            base_doc = {
                "collection_name": collection_name,
                "filename": file_name,
                "file_type": file_type,
                "file_path": file_path_str,
                "page_number": page_number,
            }

            chunks = self._split_page_to_three_levels(
                text=page_content,
                base_doc=base_doc,
                page_global_chunk_idx=len(all_chunks),
            )
            all_chunks.extend(chunks)

        logger.info("文件 %s 分块完成，共生成 %d 个层级块", file_name, len(all_chunks))
        return all_chunks

    def load_documents_from_folder(
        self,
        folder_path: str | Path,
        collection_name: str = "default",
    ) -> list[dict[str, Any]]:
        """遍历文件夹并加载所有支持的文档。"""
        all_docs: list[dict[str, Any]] = []
        folder = Path(folder_path)
        if not folder.is_dir():
            logger.error("路径不存在或不是文件夹: %s", folder_path)
            return []

        for file_path in folder.iterdir():
            if file_path.is_file():
                docs = self.load_document(file_path, collection_name=collection_name)
                all_docs.extend(docs)

        return all_docs

    def _build_chunk_id(
        self,
        filename: str,
        page_number: int,
        level: int,
        idx: int,
        collection_name: str = "default",
    ) -> str:
        """构建跨知识库隔离的唯一 Chunk ID。"""
        return f"{collection_name}::{filename}::p{page_number}::l{level}::n{idx}"

    def _split_page_to_three_levels(
        self,
        text: str,
        base_doc: dict[str, Any],
        page_global_chunk_idx: int = 0,
    ) -> list[dict[str, Any]]:
        """处理单页文本的三层递归切分。"""
        if not text:
            return []

        state = {
            "level_counters": {level: 0 for level in self.configs},
            "global_idx": page_global_chunk_idx,
        }

        return self._recursive_split(
            text=text,
            base_doc=base_doc,
            current_level=1,
            parent_id="",
            root_id="",
            state=state,
        )

    def _recursive_split(
        self,
        text: str,
        base_doc: dict[str, Any],
        current_level: int,
        parent_id: str,
        root_id: str,
        state: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """利用递归实现 N 层父子块切分。"""
        if current_level not in self.splitters or not text:
            return []

        all_chunks: list[dict[str, Any]] = []
        collection_name = str(base_doc.get("collection_name") or "default")
        filename = str(base_doc.get("filename") or "unknown")
        page_number = int(base_doc.get("page_number") or 0)

        splitter = self.splitters[current_level]
        docs = splitter.create_documents([text], [base_doc])

        for doc in docs:
            chunk_text = (doc.page_content or "").strip()
            if not chunk_text:
                continue

            current_counter = state["level_counters"][current_level]
            state["level_counters"][current_level] += 1

            current_id = self._build_chunk_id(
                filename=filename,
                page_number=page_number,
                level=current_level,
                idx=current_counter,
                collection_name=collection_name,
            )

            actual_root_id = root_id if root_id else current_id

            chunk_dict = {
                **base_doc,
                "collection_name": collection_name,
                "text": chunk_text,
                "chunk_id": current_id,
                "parent_chunk_id": parent_id,
                "root_chunk_id": actual_root_id,
                "chunk_level": current_level,
                "chunk_idx": state["global_idx"],
            }
            all_chunks.append(chunk_dict)
            state["global_idx"] += 1

            child_chunks = self._recursive_split(
                text=chunk_text,
                base_doc=base_doc,
                current_level=current_level + 1,
                parent_id=current_id,
                root_id=actual_root_id,
                state=state,
            )
            all_chunks.extend(child_chunks)

        return all_chunks
