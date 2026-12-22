import logging
from pathlib import Path
from datetime import datetime, timezone
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Form, HTTPException, Query, UploadFile
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.ai.services.knowledge_answer import Answer, AnswerError, ComparisonAnswer
from app.services.knowledge_qa import ask
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from app.api.v1.upload_validation import validate_document_content
from app.ai.services.knowledge_embedder import (
    MAX_BATCH_SIZE, MODEL, EmbeddingError, TransientEmbeddingError,
)
from app.core.storage import MAX_UPLOAD_SIZE_BYTES
from app.database.session import get_db
from app.dependencies.authentication import get_current_user
from app.ingestion.pipeline import DocumentParsingError
from app.models.knowledge_document import KnowledgeDocument, KnowledgeDocumentVersion
from app.models.knowledge_embedding_job import KnowledgeEmbeddingJob
from app.models.user import User
from app.models.workspace import Workspace
from app.schemas.knowledge_document import (
    BulkEmbeddingStatus, KnowledgeEmbeddingProgress,
    KnowledgeDocumentResponse, KnowledgeIngestionResponse, KnowledgeVersionResponse,
    VersionMetadata,
)
from app.services.knowledge_ingestion_service import (
    KnowledgeSourceError, get_version, ingest_version, ingestion_status,
)
from app.services.knowledge_embedding_service import embed_next_batch, embedding_progress
from app.services.document_storage import (
    DocumentStorageError, EmptyUploadError, UnsupportedFileExtensionError,
    UploadTooLargeError, save_upload,
)
from app.services.knowledge_document_service import (
    append_version, can_access_knowledge, find_document,
)


logger = logging.getLogger(__name__)
router = APIRouter(
    prefix="/workspaces/{workspace_id}/knowledge-documents",
    tags=["Knowledge documents"],
    responses={
        401: {"description": "Authentication required"},
        403: {"description": "Workspace permission denied"},
        404: {"description": "Workspace or knowledge document not found"},
    },
)
DB = Annotated[Session, Depends(get_db)]
CurrentUser = Annotated[User, Depends(get_current_user)]
Offset = Annotated[int, Query(ge=0)]
Limit = Annotated[int, Query(ge=1, le=100)]
UPLOAD_ERRORS = {
    409: {"description": "Conflicting upload"},
    413: {"description": "File exceeds 25 MB"},
    415: {"description": "Unsupported or invalid document format"},
    500: {"description": "Upload failed"},
}


def require_access(db: Session, workspace_id: UUID, user: User, *, upload: bool):
    workspace = db.get(Workspace, workspace_id)
    if workspace is None:
        raise HTTPException(404, "Workspace not found.")
    if not can_access_knowledge(db, workspace, user.id, upload=upload):
        raise HTTPException(403, "Knowledge access denied.")


class KnowledgeQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    question: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=10, strict=True)
    adjacent: bool = False


class KnowledgeResponse(BaseModel):
    answer: ComparisonAnswer | Answer
    sources: dict[int, dict]


@router.post("/ask", responses={502: {"description": "Answer unavailable"},
                                 503: {"description": "Embedding unavailable"}})
def ask_knowledge(workspace_id: UUID, body: KnowledgeQuestion, db: DB,
                  user: CurrentUser) -> KnowledgeResponse:
    """Ask about latest workspace manuals. Passage numbers map to cited sources."""
    require_access(db, workspace_id, user, upload=False)
    try:
        result = ask(db, body.question, workspace_id=workspace_id, limit=body.top_k,
                     adjacent=body.adjacent)
    except EmbeddingError:
        raise HTTPException(503, "Knowledge search unavailable.") from None
    except AnswerError:
        raise HTTPException(502, "Unable to verify a knowledge answer.") from None
    answer = result["answer"]
    return KnowledgeResponse(answer=answer, sources={
        claim.passage: result["rows"][claim.passage - 1].source for claim in answer.claims
    })


def version_metadata(
    metadata: Annotated[str, Form(
        description='Optional JSON, e.g. {"source_revision":"2","attributes":{"domains":["storage"]}}',
        max_length=32000,
    )] = "{}",
) -> VersionMetadata:
    try:
        return VersionMetadata.model_validate_json(metadata)
    except ValidationError as exc:
        raise HTTPException(422, detail=exc.errors(include_input=False, include_context=False)) from None


async def store_version(
    db: Session, user: User, workspace_id: UUID, file: UploadFile,
    metadata: VersionMetadata, *, document_id: UUID | None = None,
    title: str = "", document_type: str = "",
) -> KnowledgeVersionResponse:
    require_access(db, workspace_id, user, upload=True)
    if document_id and not find_document(db, workspace_id, document_id):
        raise HTTPException(404, "Knowledge document not found.")
    filename = Path((file.filename or "").replace("\\", "/")).name
    if not filename or len(filename) > 255 or "\x00" in filename:
        raise HTTPException(422, "Invalid filename.")
    if file.size is not None and file.size > MAX_UPLOAD_SIZE_BYTES:
        raise HTTPException(413, "File exceeds 25 MB.")
    content_type = validate_document_content(file)
    stored = None
    try:
        stored = await save_upload(file, knowledge=True)
        if document_id is None:
            document = KnowledgeDocument(
                workspace_id=workspace_id, title=title, document_type=document_type
            )
            db.add(document)
            db.flush()
        else:
            # Serialize version allocation only after the file has been written.
            document = find_document(db, workspace_id, document_id, lock=True)
            if document is None:
                raise HTTPException(404, "Knowledge document not found.")
        version = append_version(
            db, document=document, user_id=user.id, stored=stored, filename=filename,
            content_type=content_type, metadata=metadata,
        )
        response = KnowledgeVersionResponse.model_validate(version)
        db.commit()
        stored = None
        return response
    except UploadTooLargeError:
        raise HTTPException(413, "File exceeds 25 MB.") from None
    except (EmptyUploadError, UnsupportedFileExtensionError):
        raise HTTPException(415, "Invalid document.") from None
    except IntegrityError:
        raise HTTPException(409, "Knowledge upload conflict.") from None
    except (OSError, DocumentStorageError, SQLAlchemyError):
        raise HTTPException(500, "Unable to save knowledge document.") from None
    finally:
        if stored is not None:
            db.rollback()
            try:
                stored.storage_path.unlink(missing_ok=True)
            except OSError:
                logger.error("Failed to clean up uncommitted knowledge upload.")


@router.post("", status_code=201, responses=UPLOAD_ERRORS)
async def upload_document(
    workspace_id: UUID, db: DB, user: CurrentUser, file: UploadFile,
    title: Annotated[str, Form(max_length=500, pattern=r"\S")],
    document_type: Annotated[str, Form(max_length=100, pattern=r"\S")],
    metadata: Annotated[VersionMetadata, Depends(version_metadata)],
) -> KnowledgeVersionResponse:
    """Create a workspace knowledge document with its first PDF, DOCX or XLSX version."""
    return await store_version(
        db, user, workspace_id, file, metadata,
        title=title.strip(), document_type=document_type.strip(),
    )


@router.get("", response_model=list[KnowledgeDocumentResponse])
def list_documents(
    workspace_id: UUID, db: DB, user: CurrentUser, offset: Offset = 0, limit: Limit = 20,
):
    """List workspace knowledge documents, newest first."""
    require_access(db, workspace_id, user, upload=False)
    return db.scalars(
        select(KnowledgeDocument).where(KnowledgeDocument.workspace_id == workspace_id)
        .order_by(KnowledgeDocument.created_at.desc(), KnowledgeDocument.id.desc())
        .offset(offset).limit(limit)
    ).all()


@router.post("/{document_id}/versions", status_code=201, responses=UPLOAD_ERRORS)
async def upload_version(
    workspace_id: UUID, document_id: UUID, db: DB, user: CurrentUser, file: UploadFile,
    metadata: Annotated[VersionMetadata, Depends(version_metadata)],
) -> KnowledgeVersionResponse:
    """Append a new file and metadata without replacing historical versions."""
    return await store_version(db, user, workspace_id, file, metadata, document_id=document_id)


@router.get("/{document_id}/versions", response_model=list[KnowledgeVersionResponse])
def list_versions(
    workspace_id: UUID, document_id: UUID, db: DB, user: CurrentUser,
    offset: Offset = 0, limit: Limit = 20,
):
    """List version metadata in descending version order."""
    require_access(db, workspace_id, user, upload=False)
    if not find_document(db, workspace_id, document_id):
        raise HTTPException(404, "Knowledge document not found.")
    return db.scalars(
        select(KnowledgeDocumentVersion)
        .where(KnowledgeDocumentVersion.knowledge_document_id == document_id)
        .order_by(KnowledgeDocumentVersion.version.desc()).offset(offset).limit(limit)
    ).all()


INGESTION_PATH = "/{document_id}/versions/{version_id}/ingestion"


@router.get(INGESTION_PATH)
def read_ingestion_status(
    workspace_id: UUID, document_id: UUID, version_id: UUID, db: DB, user: CurrentUser,
) -> KnowledgeIngestionResponse:
    """Return persisted block and passage counts without reading the file."""
    require_access(db, workspace_id, user, upload=False)
    version = get_version(db, workspace_id, document_id, version_id, lock=False)
    if version is None:
        raise HTTPException(404, "Knowledge version not found.")
    return ingestion_status(db, version)


@router.post(
    INGESTION_PATH,
    responses={
        409: {"description": "Version busy or stored source unavailable"},
        422: {"description": "File cannot be parsed into text"},
        500: {"description": "Ingestion failed"},
    },
)
def ingest_knowledge_version(
    workspace_id: UUID, document_id: UUID, version_id: UUID, db: DB, user: CurrentUser,
) -> KnowledgeIngestionResponse:
    """Extract and store passages once. Repeating the request returns existing counts."""
    require_access(db, workspace_id, user, upload=True)
    try:
        version = get_version(db, workspace_id, document_id, version_id, lock=True)
        if version is None:
            raise HTTPException(404, "Knowledge version not found.")
        result = ingest_version(db, version)
        db.commit()
        return result
    except (KnowledgeSourceError, OSError):
        db.rollback()
        raise HTTPException(409, "Stored knowledge file unavailable or changed.") from None
    except (DocumentParsingError, ValueError):
        db.rollback()
        raise HTTPException(422, "Unable to extract text from this file.") from None
    except SQLAlchemyError as exc:
        db.rollback()
        if getattr(getattr(exc, "orig", None), "sqlstate", None) == "55P03":
            raise HTTPException(409, "Knowledge version is busy.") from None
        raise HTTPException(500, "Unable to store extracted content.") from None


EMBEDDINGS_PATH = "/{document_id}/versions/{version_id}/embeddings"


@router.get(EMBEDDINGS_PATH)
def read_embedding_progress(
    workspace_id: UUID, document_id: UUID, version_id: UUID, db: DB, user: CurrentUser,
) -> KnowledgeEmbeddingProgress:
    """Check vector coverage for this version without contacting Gemini."""
    require_access(db, workspace_id, user, upload=False)
    version = get_version(db, workspace_id, document_id, version_id, lock=False)
    if version is None:
        raise HTTPException(404, "Knowledge version not found.")
    return embedding_progress(db, version)


@router.post(
    EMBEDDINGS_PATH,
    responses={
        409: {"description": "Ingestion required or version busy"},
        500: {"description": "Storage error"},
        502: {"description": "Invalid embedding response or provider failure"},
        503: {"description": "Temporary embedding provider failure"},
    },
)
def generate_embeddings(
    workspace_id: UUID, document_id: UUID, version_id: UUID, db: DB, user: CurrentUser,
    batch_size: Annotated[int, Query(ge=1, le=MAX_BATCH_SIZE)] = 8,
) -> KnowledgeEmbeddingProgress:
    """Send one batch of pending passages to Gemini. Repeat to resume. May use paid quota."""
    require_access(db, workspace_id, user, upload=True)
    try:
        version = get_version(db, workspace_id, document_id, version_id, lock=True)
        if version is None:
            raise HTTPException(404, "Knowledge version not found.")
        job = db.get(KnowledgeEmbeddingJob, version_id)
        if job and job.status in ("queued", "retrying"):
            raise HTTPException(409, "Bulk embedding is already active.")
        result = embed_next_batch(db, version, batch_size)
        if not result.total_chunks:
            raise HTTPException(409, "Ingest this knowledge version first.")
        db.commit()
        return result
    except TransientEmbeddingError:
        db.rollback()
        raise HTTPException(503, "Embedding service temporarily unavailable.") from None
    except EmbeddingError:
        db.rollback()
        raise HTTPException(502, "Embedding generation failed.") from None
    except SQLAlchemyError as exc:
        db.rollback()
        if getattr(getattr(exc, "orig", None), "sqlstate", None) == "55P03":
            raise HTTPException(409, "Knowledge version is busy.") from None
        raise HTTPException(500, "Unable to store embeddings.") from None


BULK_PATH = EMBEDDINGS_PATH + "/bulk"


def _bulk_version(
    db: Session, workspace_id: UUID, document_id: UUID, version_id: UUID, *, lock: bool = False
) -> KnowledgeDocumentVersion:
    # Allow an in-flight batch to finish before changing the job.
    version = get_version(
        db, workspace_id, document_id, version_id, lock=lock, nowait=False
    )
    if version is None:
        raise HTTPException(404, "Knowledge version not found.")
    return version


@router.post(BULK_PATH, status_code=202, responses={409: {"description": "No work or active job"}})
def queue_bulk_embeddings(
    workspace_id: UUID, document_id: UUID, version_id: UUID, db: DB, user: CurrentUser,
    chunk_limit: Annotated[int, Query(ge=1, le=2147483647, description="Maximum NEW passages to embed")],
    batch_size: Annotated[int, Query(ge=1, le=MAX_BATCH_SIZE)] = 8,
) -> BulkEmbeddingStatus:
    """Queue pending passages for Gemini. Each new run has its own limit and may use paid quota."""
    require_access(db, workspace_id, user, upload=True)
    version = _bulk_version(db, workspace_id, document_id, version_id, lock=True)
    job = db.get(KnowledgeEmbeddingJob, version_id)
    if job and job.status in ("queued", "retrying"):
        raise HTTPException(409, "Bulk embedding is already active.")
    progress = embedding_progress(db, version)
    if not progress.remaining_chunks:
        raise HTTPException(409, "No pending passages. Check ingestion and embedding status.")
    if job is None:
        job = KnowledgeEmbeddingJob(version_id=version_id)
        db.add(job)
    job.requested_by = user.id
    job.model_name = MODEL
    job.batch_size = batch_size
    job.chunk_limit = min(chunk_limit, progress.remaining_chunks)
    job.status = "queued"
    job.processed = job.failures = 0
    job.error_code = None
    job.next_attempt_at = datetime.now(timezone.utc)
    db.commit()
    return BulkEmbeddingStatus.model_validate(job)


@router.get(BULK_PATH)
def bulk_status(
    workspace_id: UUID, document_id: UUID, version_id: UUID, db: DB, user: CurrentUser,
) -> BulkEmbeddingStatus:
    """Inspect the most recent run. GET /embeddings shows overall coverage."""
    require_access(db, workspace_id, user, upload=False)
    _bulk_version(db, workspace_id, document_id, version_id)
    job = db.get(KnowledgeEmbeddingJob, version_id)
    if not job:
        raise HTTPException(404, "No bulk run for this version.")
    return BulkEmbeddingStatus.model_validate(job)


@router.post(BULK_PATH + "/pause")
def pause_bulk_embeddings(
    workspace_id: UUID, document_id: UUID, version_id: UUID, db: DB, user: CurrentUser,
) -> BulkEmbeddingStatus:
    """Pause after any current batch. Start a new bounded run to continue."""
    require_access(db, workspace_id, user, upload=True)
    _bulk_version(db, workspace_id, document_id, version_id, lock=True)
    job = db.get(KnowledgeEmbeddingJob, version_id)
    if not job:
        raise HTTPException(404, "No bulk run for this version.")
    if job.status in ("queued", "retrying"):
        job.status = "paused"
        job.next_attempt_at = None
        db.commit()
    return BulkEmbeddingStatus.model_validate(job)
