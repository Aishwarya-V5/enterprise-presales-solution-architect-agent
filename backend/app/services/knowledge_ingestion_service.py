from hashlib import file_digest
from pathlib import Path
from threading import Lock
from uuid import UUID, uuid4

from sqlalchemy import delete, func, insert, select
from sqlalchemy.orm import Session

from app.ingestion.chunking import split_block_text
from app.ingestion.pipeline import parse_document
from app.models.knowledge_document import KnowledgeDocument, KnowledgeDocumentVersion
from app.models.knowledge_ingestion import KnowledgeChunk, KnowledgeExtractedBlock
from app.schemas.knowledge_document import KnowledgeIngestionResponse
from app.services import document_storage


class KnowledgeSourceError(Exception):
    """The stored file is missing or does not match its upload metadata."""


# PyMuPDF must not run concurrently in multiple request threads.
_pdf_lock = Lock()
CHUNK_CHARS = 2000
CHUNK_OVERLAP = 200
BATCH_SIZE = 500


def get_version(
    db: Session, workspace_id: UUID, document_id: UUID, version_id: UUID, *,
    lock: bool, nowait: bool = True,
) -> KnowledgeDocumentVersion | None:
    query = (
        select(KnowledgeDocumentVersion)
        .join(KnowledgeDocument)
        .where(
            KnowledgeDocument.workspace_id == workspace_id,
            KnowledgeDocument.id == document_id,
            KnowledgeDocumentVersion.id == version_id,
        )
    )
    if lock:
        query = query.with_for_update(of=KnowledgeDocumentVersion, nowait=nowait)
    return db.scalar(query)


def ingestion_status(
    db: Session, version: KnowledgeDocumentVersion
) -> KnowledgeIngestionResponse:
    # One consistent snapshot. Both tables are populated in a single transaction.
    blocks, chunks = db.execute(
        select(
            func.count(KnowledgeExtractedBlock.id.distinct()),
            func.count(KnowledgeChunk.id),
        )
        .select_from(KnowledgeExtractedBlock)
        .outerjoin(KnowledgeChunk)
        .where(KnowledgeExtractedBlock.version_id == version.id)
    ).one()
    return KnowledgeIngestionResponse(
        knowledge_document_id=version.knowledge_document_id,
        version_id=version.id,
        version=version.version,
        status="ingested" if chunks else "pending",
        block_count=blocks,
        chunk_count=chunks,
    )


def verified_path(version: KnowledgeDocumentVersion) -> Path:
    root = document_storage.DOCUMENT_STORAGE_PATH.resolve()
    directory = root / "knowledge"
    path = directory / version.storage_key
    if path.resolve().parent != directory or path.is_symlink() or not path.is_file():
        raise KnowledgeSourceError
    with path.open("rb") as stream:
        if (path.stat().st_size != version.file_size_bytes
                or file_digest(stream, "sha256").hexdigest() != version.checksum_sha256):
            raise KnowledgeSourceError
    return path


def ingest_version(
    db: Session, version: KnowledgeDocumentVersion, *, force: bool = False
) -> KnowledgeIngestionResponse:
    """Caller holds the version lock and owns the transaction."""
    current = ingestion_status(db, version)
    if current.status == "ingested" and not force:
        return current

    path = verified_path(version)
    if path.suffix.lower() == ".pdf":
        with _pdf_lock:
            parsed = parse_document(path)
    else:
        parsed = parse_document(path)
    if not parsed.blocks:
        raise ValueError("No extractable content.")

    existing_parser_versions = db.scalars(
        select(KnowledgeExtractedBlock.parser_version).where(
            KnowledgeExtractedBlock.version_id == version.id
        ).distinct()
    ).all()
    if current.status == "ingested" and set(existing_parser_versions) == {parsed.parser_version}:
        return current

    if existing_parser_versions:
        from app.models.knowledge_embedding_job import KnowledgeEmbeddingJob
        active_job = db.scalar(
            select(KnowledgeEmbeddingJob.id).where(
                KnowledgeEmbeddingJob.version_id == version.id,
                KnowledgeEmbeddingJob.status.in_(("queued", "retrying")),
            )
        )
        if active_job is not None:
            raise KnowledgeSourceError(
                "Pause the active embedding job before re-ingesting this version."
            )
        db.execute(
            delete(KnowledgeExtractedBlock).where(
                KnowledgeExtractedBlock.version_id == version.id
            )
        )

    blocks, chunks = [], []

    def flush_batch():
        if blocks:
            db.execute(insert(KnowledgeExtractedBlock), blocks)
            blocks.clear()
        if chunks:
            db.execute(insert(KnowledgeChunk), chunks)
            chunks.clear()

    for block in parsed.blocks:
        if "\x00" in block.content:
            raise ValueError("Invalid text.")
        block_id = uuid4()
        location = block.source.model_dump(mode="json", exclude_none=True)
        location["filename"] = version.original_filename
        blocks.append(dict(
            id=block_id, version_id=version.id, sequence=block.sequence,
            block_type=block.block_type, content=block.content, source_location=location,
            parser_version=parsed.parser_version,
            extraction_metadata={
                **block.metadata.model_dump(mode="json", exclude_none=True),
                "document_title": parsed.document_title,
                "document_type": parsed.document_type,
                "parser_version": parsed.parser_version,
                "extraction_warnings": parsed.extraction_warnings,
            },
        ))
        for span in split_block_text(
            block.content,
            block_type="table" if block.block_type == "table" else "text",
            max_chars=CHUNK_CHARS,
            overlap_chars=CHUNK_OVERLAP,
        ):
            chunks.append(dict(
                block_id=block_id, start_offset=span.start_offset,
                end_offset=span.end_offset, content=span.content,
            ))
            if len(chunks) >= BATCH_SIZE:
                flush_batch()
    flush_batch()
    return ingestion_status(db, version)


def rechunk_version(db: Session, version: KnowledgeDocumentVersion, *, apply=False):
    """Reconcile derived spans under a caller-held version lock, preserving exact matches."""
    from app.models.knowledge_embedding_job import KnowledgeEmbeddingJob

    job = db.get(KnowledgeEmbeddingJob, version.id)
    if job and job.status in ("queued", "retrying"):
        raise KnowledgeSourceError("Pause the active embedding job first.")
    blocks = db.scalars(select(KnowledgeExtractedBlock).where(
        KnowledgeExtractedBlock.version_id == version.id
    ).order_by(KnowledgeExtractedBlock.sequence)).all()
    if not blocks:
        raise KnowledgeSourceError("Ingest the document first.")
    old = {
        (c.block_id, c.start_offset, c.end_offset, c.content): c.id
        for c in db.scalars(select(KnowledgeChunk).join(KnowledgeExtractedBlock).where(
            KnowledgeExtractedBlock.version_id == version.id
        ))
    }
    existing = len(old)
    additions = []
    for block in blocks:
        for span in split_block_text(
            block.content,
            block_type="table" if block.block_type == "table" else "text",
            max_chars=CHUNK_CHARS,
            overlap_chars=CHUNK_OVERLAP,
        ):
            if old.pop((block.id, *span), None) is None:
                additions.append(dict(
                    block_id=block.id, start_offset=span.start_offset,
                    end_offset=span.end_offset, content=span.content,
                ))
    if apply:
        # Removed spans cascade to their now-invalid vectors, within this transaction.
        obsolete = list(old.values())
        for start in range(0, len(obsolete), BATCH_SIZE):
            db.execute(delete(KnowledgeChunk).where(
                KnowledgeChunk.id.in_(obsolete[start:start + BATCH_SIZE])
            ))
        for start in range(0, len(additions), BATCH_SIZE):
            db.execute(insert(KnowledgeChunk), additions[start:start + BATCH_SIZE])
    return {"reused": existing - len(old), "obsolete": len(old), "new": len(additions)}
