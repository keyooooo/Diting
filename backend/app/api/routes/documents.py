"""文档管理 HTTP 路由：将编排逻辑委托给 DocumentService，保持前端契约 100% 兼容。"""

from __future__ import annotations

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, UploadFile

from app.api.deps import _collection_name
from app.core.security import require_admin
from app.models import User
from app.schemas import (
    DocumentDeleteJobResponse,
    DocumentDeleteResponse,
    DocumentDeleteStartResponse,
    DocumentInfo,
    DocumentListResponse,
    DocumentUploadJobResponse,
    DocumentUploadResponse,
    DocumentUploadStartResponse,
)
from app.services.document_service import (
    document_service,
    is_supported_document,
    sanitize_filename,
)

router = APIRouter()


@router.get("/documents", response_model=DocumentListResponse)
async def list_documents(kb_id: int | None = None, _: User = Depends(require_admin)):
    """获取已上传的文档列表（管理员）。"""
    try:
        collection_name = _collection_name(kb_id)
        stats = document_service.list_documents(collection_name=collection_name)
        return DocumentListResponse(documents=[DocumentInfo(**item) for item in stats])
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"获取文档列表失败: {e}") from e


@router.post("/documents/upload/async", response_model=DocumentUploadStartResponse)
async def upload_document_async(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    kb_id: int | None = Form(None),
    _: User = Depends(require_admin),
):
    """轻量版异步上传：安全落盘后立即返回 job_id，后台继续解析和向量化。"""
    raw_filename = file.filename or ""
    try:
        collection_name = _collection_name(kb_id)
        safe_filename, file_path = document_service.resolve_upload_path(
            raw_filename, collection_name=collection_name
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e

    if not is_supported_document(safe_filename):
        raise HTTPException(status_code=400, detail="仅支持 PDF、TXT、MarkDown、Word 和 Excel 文档")

    job = document_service.upload_jobs.create_job(safe_filename)
    try:
        document_service.upload_jobs.update_step(
            job["job_id"], "upload", 1, "running", "正在保存文件到服务器"
        )
        await document_service.save_upload_file(file, file_path)
        document_service.upload_jobs.complete_step(
            job["job_id"], "upload", "文件已上传，等待后台处理"
        )
    except Exception as e:
        document_service.upload_jobs.fail_job(job["job_id"], "upload", f"文件保存失败: {e}")
        raise HTTPException(status_code=500, detail=f"文件保存失败: {e}") from e

    background_tasks.add_task(
        document_service.process_upload_job,
        job["job_id"],
        str(file_path),
        safe_filename,
        collection_name=collection_name,
    )
    return DocumentUploadStartResponse(
        job_id=job["job_id"],
        filename=safe_filename,
        message="文件已上传，正在后台解析和向量化入库",
    )


@router.get("/documents/upload/jobs/{job_id}", response_model=DocumentUploadJobResponse)
async def get_upload_job(job_id: str, _: User = Depends(require_admin)):
    job = document_service.upload_jobs.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="上传任务不存在或已过期")
    return DocumentUploadJobResponse(**job)


@router.get("/documents/upload/jobs", response_model=list[DocumentUploadJobResponse])
async def list_upload_jobs(_: User = Depends(require_admin)):
    jobs = document_service.upload_jobs.list_jobs()
    jobs.sort(key=lambda item: item.get("created_at", ""), reverse=True)
    return [DocumentUploadJobResponse(**job) for job in jobs]


@router.delete("/documents/delete/async/{filename}", response_model=DocumentDeleteStartResponse)
async def delete_document_async(
    filename: str,
    background_tasks: BackgroundTasks,
    kb_id: int | None = None,
    _: User = Depends(require_admin),
):
    """轻量版异步删除：立即返回 job_id，实际删除在后台执行。"""
    try:
        safe_filename = sanitize_filename(filename)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e

    collection_name = _collection_name(kb_id)
    job = document_service.create_delete_job(safe_filename)
    background_tasks.add_task(
        document_service.process_delete_job,
        job["job_id"],
        safe_filename,
        collection_name=collection_name,
    )
    return DocumentDeleteStartResponse(
        job_id=job["job_id"],
        filename=safe_filename,
        message=f"正在删除 {safe_filename}",
    )


@router.get("/documents/delete/jobs/{job_id}", response_model=DocumentDeleteJobResponse)
async def get_delete_job(job_id: str, _: User = Depends(require_admin)):
    job = document_service.delete_jobs.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="删除任务不存在或已过期")
    return DocumentDeleteJobResponse(**job)


@router.post("/documents/upload", response_model=DocumentUploadResponse)
async def upload_document(
    file: UploadFile = File(...),
    kb_id: int | None = Form(None),
    _: User = Depends(require_admin),
):
    """同步上传文档并完成解析、父块入库与向量化（管理员）。"""
    raw_filename = file.filename or ""
    try:
        collection_name = _collection_name(kb_id)
        safe_filename, file_path = document_service.resolve_upload_path(
            raw_filename, collection_name=collection_name
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e

    if not is_supported_document(safe_filename):
        raise HTTPException(status_code=400, detail="仅支持 PDF、TXT、MarkDown、Word 和 Excel 文档")

    try:
        await document_service.save_upload_file(file, file_path)
        result = document_service.ingest_file_sync(
            file_path,
            safe_filename,
            collection_name=collection_name,
        )
        return DocumentUploadResponse(
            filename=result["filename"],
            chunks_processed=result["leaf_count"],
            message=(
                f"成功上传并处理 {result['filename']}，叶子分块 {result['leaf_count']} 个，"
                f"父级分块 {result['parent_count']} 个（存入 PostgreSQL）"
            ),
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"文档上传失败: {e}") from e


@router.delete("/documents/{filename}", response_model=DocumentDeleteResponse)
async def delete_document(
    filename: str,
    kb_id: int | None = None,
    _: User = Depends(require_admin),
):
    """删除文档在 Milvus 中的向量及父级分块（保留本地文件，管理员）。"""
    try:
        safe_filename = sanitize_filename(filename)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e

    try:
        collection_name = _collection_name(kb_id)
        result = document_service.delete_document_sync(
            safe_filename, collection_name=collection_name
        )
        return DocumentDeleteResponse(
            filename=result["filename"],
            chunks_deleted=result["chunks_deleted"],
            message=f"成功删除文档 {result['filename']} 的向量数据（本地文件已保留）",
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"删除文档失败: {e}") from e
