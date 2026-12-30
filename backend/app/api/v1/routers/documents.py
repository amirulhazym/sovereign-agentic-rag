"""REST router for async document upload, status polling, deletion, and chunk inspection."""

from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, Depends, File, Response, UploadFile, status

from app.core.config import Settings
from app.core.dependencies import (
    get_ingestion_executor,
    get_ingestion_service,
    get_settings,
    get_sqlite_repo,
    get_vector_repo,
    require_kb_write_auth,
)
from app.core.exceptions import PayloadTooLargeError
from app.repositories.qdrant_repo import VectorRepository
from app.repositories.sqlite_repo import SQLiteRepository
from app.schemas.workspace import (
    DeleteResourceResponse,
    DocumentChunksResponse,
    DocumentChunkView,
    DocumentRead,
)
from app.services.chunking import HierarchicalChunker
from app.services.ingestion import DocumentIngestionService, UploadDispatchResult
from app.services.ingestion_jobs import DurableIngestionExecutor

router = APIRouter(prefix="/api/v1", tags=["documents"])


@router.post(
    "/collections/{collection_id}/documents",
    response_model=UploadDispatchResult,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(require_kb_write_auth)],
    summary="Upload document for async background ingestion",
)
async def upload_document(
    collection_id: str,
    background_tasks: BackgroundTasks,
    response: Response,
    file: Annotated[UploadFile, File(...)],
    ingestion_service: Annotated[DocumentIngestionService, Depends(get_ingestion_service)],
    ingestion_executor: Annotated[DurableIngestionExecutor, Depends(get_ingestion_executor)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> UploadDispatchResult:
    """Validate size & SHA-256 deduplicate upload, dispatching durable job via BackgroundTasks."""
    file_bytes = await file.read(settings.max_upload_bytes + 1)
    if len(file_bytes) > settings.max_upload_bytes:
        raise PayloadTooLargeError(settings.max_upload_bytes)
    filename = file.filename or "uploaded_document.txt"
    result = await ingestion_service.prepare_upload(
        collection_id=collection_id,
        filename=filename,
        file_bytes=file_bytes,
    )
    if result.deduplicated:
        response.status_code = status.HTTP_200_OK
        return result

    job = await ingestion_executor.enqueue(
        collection_id=collection_id,
        doc_id=result.document.doc_id,
        revision=result.document.content_hash,
        filename=filename,
        file_bytes=file_bytes,
    )
    background_tasks.add_task(
        ingestion_executor.resume_job,
        job_id=job.job_id,
    )
    return result


@router.delete(
    "/collections/{collection_id}/documents/{doc_id}",
    response_model=DeleteResourceResponse,
    dependencies=[Depends(require_kb_write_auth)],
    summary="Delete document from both Qdrant vector index and SQLite storage",
)
async def delete_document(
    ingestion_service: Annotated[DocumentIngestionService, Depends(get_ingestion_service)],
    collection_id: str,
    doc_id: str,
    sqlite_repo: Annotated[SQLiteRepository, Depends(get_sqlite_repo)],
    vector_repo: Annotated[VectorRepository, Depends(get_vector_repo)],
) -> DeleteResourceResponse:
    """Remove all ChildChunk vectors from Qdrant and cascade-delete SQLite document & parents."""
    await sqlite_repo.delete_document(collection_id, doc_id)
    await vector_repo.delete_document(collection_id, doc_id)
    await ingestion_service.prune_graph(collection_id, doc_id)
    return DeleteResourceResponse(deleted=True, resource_id=doc_id)


@router.get(
    "/documents/{doc_id}/status",
    response_model=DocumentRead,
    summary="Poll document ingestion lifecycle status",
)
async def get_document_status(
    doc_id: str,
    sqlite_repo: Annotated[SQLiteRepository, Depends(get_sqlite_repo)],
) -> DocumentRead:
    """Return current PENDING / INDEXING / READY / FAILED status for an uploaded document."""
    return await sqlite_repo.get_document(doc_id)


@router.get(
    "/documents/{doc_id}/chunks",
    response_model=DocumentChunksResponse,
    dependencies=[Depends(require_kb_write_auth)],
    summary="Inspect persisted ParentChunks and derived ChildChunk + Breadcrumb splits",
)
async def get_document_chunks(
    doc_id: str,
    sqlite_repo: Annotated[SQLiteRepository, Depends(get_sqlite_repo)],
) -> DocumentChunksResponse:
    """Power the /studio Knowledge Base Chunk Inspector with Parent & Child hierarchy."""
    doc = await sqlite_repo.get_document(doc_id)
    parents = await sqlite_repo.list_document_parent_chunks(doc_id)
    chunker = HierarchicalChunker()
    views: list[DocumentChunkView] = []
    total_children = 0
    for parent in parents:
        children = chunker._slice_children(
            parent=parent,
            doc_type=doc.doc_type,
            language=doc.language,
        )
        total_children += len(children)
        views.append(DocumentChunkView(parent=parent, children=children))
    return DocumentChunksResponse(
        document=doc,
        parent_count=len(parents),
        child_count=total_children,
        chunks=views,
    )
