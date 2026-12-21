"""Process one explicitly queued batch per transaction."""

from datetime import datetime, timedelta, timezone
import logging
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.ai.services.knowledge_embedder import MODEL, EmbeddingError, TransientEmbeddingError
from app.models.knowledge_document import KnowledgeDocument, KnowledgeDocumentVersion
from app.models.knowledge_embedding_job import KnowledgeEmbeddingJob
from app.models.user import User
from app.models.workspace import Workspace
from app.services.knowledge_document_service import can_access_knowledge
from app.services.knowledge_embedding_service import embed_next_batch


MAX_FAILURES = 5
logger = logging.getLogger("knowledge_embedding")


def process_next_batch(
    db: Session, *, version_id: UUID | None = None
) -> KnowledgeEmbeddingJob | None:
    """Lock job and version together. A crash rolls back both progress and vectors."""
    statement = (
        select(KnowledgeEmbeddingJob, KnowledgeDocumentVersion, Workspace, User)
        .select_from(KnowledgeEmbeddingJob)
        .join(KnowledgeDocumentVersion)
        .join(KnowledgeDocument)
        .join(Workspace)
        .join(User, User.id == KnowledgeEmbeddingJob.requested_by)
        .where(
            KnowledgeEmbeddingJob.status.in_(("queued", "retrying")),
            KnowledgeEmbeddingJob.next_attempt_at <= func.now(),
        )
        .order_by(KnowledgeEmbeddingJob.next_attempt_at, KnowledgeEmbeddingJob.version_id)
        .limit(1)
        .with_for_update(of=[KnowledgeEmbeddingJob, KnowledgeDocumentVersion], skip_locked=True)
    )
    if version_id is not None:
        statement = statement.where(KnowledgeEmbeddingJob.version_id == version_id)
    row = db.execute(statement).first()
    if row is None:
        return None
    job, version, workspace, user = row
    job.next_attempt_at = None
    if not user.is_active or not can_access_knowledge(db, workspace, user.id, upload=True):
        job.status, job.error_code = "failed", "access_revoked"
        return job
    if job.model_name != MODEL:
        job.status, job.error_code = "failed", "model_changed"
        return job
    logger.info(
        "Starting batch %s | version=%s | model=%s | %s/%s chunks saved",
        job.processed // job.batch_size + 1, version.id, MODEL, job.processed, job.chunk_limit,
    )
    try:
        result = embed_next_batch(db, version, min(job.batch_size, job.chunk_limit - job.processed))
    except TransientEmbeddingError as exc:
        job.failures += 1
        job.error_code = "provider_unavailable"
        if job.failures >= MAX_FAILURES:
            job.status = "failed"
        else:
            job.status = "retrying"
            delay = max(exc.retry_after or 0, 30 * 2 ** (job.failures - 1))
            job.next_attempt_at = datetime.now(timezone.utc) + timedelta(seconds=delay)
    except EmbeddingError:
        job.status, job.error_code = "failed", "provider_error"
    else:
        job.processed += result.processed_this_request
        job.error_code, job.failures = None, 0
        if not result.remaining_chunks or job.processed == job.chunk_limit:
            job.status = "completed"
        else:
            job.status = "queued"
            job.next_attempt_at = datetime.now(timezone.utc)
    return job
