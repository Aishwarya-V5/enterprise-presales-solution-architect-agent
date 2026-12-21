from sqlalchemy import and_, func, insert, select
from sqlalchemy.orm import Session

from app.ai.services.knowledge_embedder import MODEL, embed_passages
from app.models.knowledge_document import KnowledgeDocumentVersion
from app.models.knowledge_embedding import EMBEDDING_DIMENSIONS, KnowledgeEmbedding
from app.models.knowledge_ingestion import KnowledgeChunk, KnowledgeExtractedBlock
from app.schemas.knowledge_document import KnowledgeEmbeddingProgress
from app.services.knowledge_filter import eligible_chunk


def _chunks(version_id, *columns):
    return (
        select(*columns)
        .select_from(KnowledgeChunk)
        .join(KnowledgeExtractedBlock)
        .outerjoin(KnowledgeEmbedding, and_(
            KnowledgeEmbedding.chunk_id == KnowledgeChunk.id,
            KnowledgeEmbedding.model_name == MODEL,
        ))
        .where(KnowledgeExtractedBlock.version_id == version_id)
    )


def embedding_progress(
    db: Session, version: KnowledgeDocumentVersion, *, processed: int = 0
) -> KnowledgeEmbeddingProgress:
    eligibility = _chunks(
        version.id, KnowledgeEmbedding.chunk_id, eligible_chunk().label("eligible")
    ).subquery()
    total, done, eligible, searchable = db.execute(select(
        func.count(), func.count(eligibility.c.chunk_id),
        func.count().filter(eligibility.c.eligible),
        func.count(eligibility.c.chunk_id).filter(eligibility.c.eligible),
    )).one()
    if not total:
        status = "requires_ingestion"
    elif not eligible:
        status = "no_eligible_chunks"
    elif searchable == eligible:
        status = "complete"
    else:
        status = "partial" if searchable else "pending"
    return KnowledgeEmbeddingProgress(
        knowledge_document_id=version.knowledge_document_id, version_id=version.id,
        model_name=MODEL, dimensions=EMBEDDING_DIMENSIONS, total_chunks=total,
        embedded_chunks=done, remaining_chunks=eligible - searchable,
        excluded_chunks=total - eligible, searchable_chunks=searchable,
        processed_this_request=processed, status=status,
    )


def embed_next_batch(
    db: Session, version: KnowledgeDocumentVersion, batch_size: int
) -> KnowledgeEmbeddingProgress:
    """The caller locks the version for one bounded request and owns the commit."""
    rows = db.execute(
        _chunks(version.id, KnowledgeChunk.id, KnowledgeChunk.content)
        .where(KnowledgeEmbedding.chunk_id.is_(None), eligible_chunk())
        .order_by(KnowledgeExtractedBlock.sequence, KnowledgeChunk.start_offset)
        .limit(batch_size)
    ).all()
    if rows:
        vectors = embed_passages([row.content for row in rows])
        db.execute(insert(KnowledgeEmbedding), [
            dict(chunk_id=row.id, model_name=MODEL, embedding=vector)
            for row, vector in zip(rows, vectors, strict=True)
        ])
    return embedding_progress(db, version, processed=len(rows))
