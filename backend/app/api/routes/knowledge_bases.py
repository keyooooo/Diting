import logging
import shutil

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.api.deps import _collection_name
from app.core.config import get_settings
from app.core.security import get_current_user, get_db, require_admin
from app.models import Document, KnowledgeBase, User
from app.rag.milvus_client import MilvusManager
from app.rag.parent_chunk_store import ParentChunkStore
from app.schemas import KnowledgeBaseCreate, KnowledgeBaseInfo, KnowledgeBaseListResponse

logger = logging.getLogger(__name__)
milvus_manager = MilvusManager()

router = APIRouter()


@router.post("/knowledge-bases", response_model=KnowledgeBaseInfo)
async def create_knowledge_base(
    body: KnowledgeBaseCreate,
    current_user: User = Depends(require_admin),
    db: Session = Depends(get_db),
):
    kb = KnowledgeBase(
        name=body.name,
        description=body.description or "",
        created_by=current_user.id,
    )
    db.add(kb)
    db.commit()
    db.refresh(kb)
    return KnowledgeBaseInfo(
        id=kb.id,
        name=kb.name,
        description=kb.description,
        created_by=kb.created_by,
        created_at=kb.created_at.isoformat(),
    )


@router.get("/knowledge-bases", response_model=KnowledgeBaseListResponse)
async def list_knowledge_bases(
    _: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    kbs = db.query(KnowledgeBase).order_by(KnowledgeBase.created_at.desc()).all()
    return KnowledgeBaseListResponse(
        knowledge_bases=[
            KnowledgeBaseInfo(
                id=kb.id,
                name=kb.name,
                description=kb.description,
                created_by=kb.created_by,
                created_at=kb.created_at.isoformat(),
            )
            for kb in kbs
        ]
    )


@router.delete("/knowledge-bases/{kb_id}")
async def delete_knowledge_base(
    kb_id: int,
    _: User = Depends(require_admin),
    db: Session = Depends(get_db),
):
    kb = db.query(KnowledgeBase).filter(KnowledgeBase.id == kb_id).first()
    if not kb:
        raise HTTPException(status_code=404, detail="知识库不存在")

    kb_name = kb.name
    collection_name = _collection_name(kb_id)

    # (b) Delete PG Document rows for this KB and the KB record itself
    try:
        db.query(Document).filter(Document.collection_name == collection_name).delete(synchronize_session=False)
        db.delete(kb)
        db.commit()
    except Exception as exc:
        db.rollback()
        logger.warning("Failed to delete KB %s or its Document rows: %s", collection_name, exc)
        raise

    # (a) Drop Milvus collection
    try:
        milvus_manager.drop_collection(collection_name)
    except Exception as exc:
        logger.warning("Failed to drop Milvus collection %s during KB deletion: %s", collection_name, exc)

    # (c) Delete ParentChunks (PostgreSQL + Redis cache)
    try:
        ParentChunkStore().delete_by_collection(collection_name, db_session=db)
    except Exception as exc:
        logger.warning("Failed to delete parent chunks for %s during KB deletion: %s", collection_name, exc)

    # (d) Remove local upload directory if it exists
    kb_upload_dir = get_settings().resolved_upload_dir / collection_name
    if kb_upload_dir.exists():
        try:
            shutil.rmtree(kb_upload_dir)
        except Exception as exc:
            logger.warning("Failed to remove upload directory %s during KB deletion: %s", kb_upload_dir, exc)

    return {"message": f"知识库 {kb_name} 已删除"}
