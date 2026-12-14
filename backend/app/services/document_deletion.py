
import logging
from datetime import datetime, timezone
from uuid import UUID, uuid4

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.models.document import Document
from app.models.document_deletion_job import DocumentDeletionJob
from app.services.document_storage import (
    DocumentStorageError,
    get_quarantined_document,
    move_to_quarantine,
    permanently_delete_quarantined,
)

logger = logging.getLogger(__name__)


class DocumentDeletionError(Exception):
    """Base exception for document deletion failures."""


class DocumentDeletionConflictError(DocumentDeletionError):
    """A deletion job already exists for this document."""


class DocumentDeletionManualReviewError(DocumentDeletionError):
    """Filesystem state is ambiguous and requires human intervention."""


def delete_document_safely(
    db: Session,
    document: Document,
) -> UUID:
    """
    Persist deletion intent.

    Actual filesystem deletion is performed asynchronously by the worker.
    """
    job = DocumentDeletionJob(
        document_id=document.id,
        storage_key=document.storage_key,
        quarantine_key=f"{uuid4().hex}.quarantine",
        status="pending",
        attempts=0,
        manual_review_required=False,
    )

    db.add(job)

    try:
        db.commit()
        db.refresh(job)
        return job.id

    except IntegrityError as exc:
        db.rollback()
        raise DocumentDeletionConflictError(
            "A deletion job already exists for this document."
        ) from exc

    except Exception:
        db.rollback()
        raise


def _complete_job(
    db: Session,
    job: DocumentDeletionJob,
) -> None:
    """Mark a job complete after verifying database and filesystem state."""

    document = db.scalar(
        select(Document).where(Document.id == job.document_id)
    )

    if document is not None:
        raise DocumentDeletionError(
            "Cannot complete deletion while the document record exists."
        )

    job.status = "completed"
    job.completed_at = datetime.now(timezone.utc)
    job.last_error = None
    job.manual_review_required = False
    job.next_attempt_at = None
    job.updated_at = datetime.now(timezone.utc)

    db.commit()


def recover_deletion_job(
    db: Session,
    job_id: UUID,
) -> None:
    """
    Resume an incomplete deletion.

    The caller must hold the job's PostgreSQL advisory lock on the
    same pinned database connection for the entire operation.
    """

    job = db.scalar(
        select(DocumentDeletionJob)
        .where(DocumentDeletionJob.id == job_id)
        .with_for_update()
    )

    if job is None:
        raise DocumentDeletionError("Deletion job not found.")

    if job.status == "completed":
        return

    if job.manual_review_required:
        raise DocumentDeletionManualReviewError(
            "Deletion job is marked for manual review."
        )

    if not job.quarantine_key:
        raise DocumentDeletionManualReviewError(
            "Deletion job has no quarantine filename."
        )

    try:
        reference = get_quarantined_document(
            job.storage_key,
            job.quarantine_key,
        )

        source_exists = reference.original_path.is_file()
        quarantine_exists = reference.quarantine_path.is_file()

        if source_exists and not quarantine_exists:
            move_to_quarantine(
                storage_key=job.storage_key,
                quarantine_key=job.quarantine_key,
            )

        elif not source_exists and quarantine_exists:
            # A previous attempt already moved the file.
            pass

        elif source_exists and quarantine_exists:
            raise DocumentDeletionManualReviewError(
                "Both original and quarantined files exist."
            )

        else:
            # Both files are absent. This is only safe if the database
            # record has also already been deleted.
            document = db.scalar(
                select(Document).where(
                    Document.id == job.document_id
                )
            )

            if document is not None:
                raise DocumentDeletionManualReviewError(
                    "Both files are missing but the document record exists."
                )

            _complete_job(db, job)
            return

        # Persist the quarantine state before deleting the DB record.
        job.status = "quarantined"
        job.updated_at = datetime.now(timezone.utc)
        db.commit()

        document = db.scalar(
            select(Document)
            .where(Document.id == job.document_id)
            .with_for_update()
        )

        if document is not None:
            db.delete(document)

        db.commit()

        # Reconstruct and validate the quarantine reference.
        reference = get_quarantined_document(
            job.storage_key,
            job.quarantine_key,
        )

        if reference.original_path.exists():
            raise DocumentDeletionManualReviewError(
                "Original file unexpectedly exists after quarantine."
            )

        if reference.quarantine_path.is_file():
            permanently_delete_quarantined(reference)

        elif reference.quarantine_path.exists():
            raise DocumentDeletionManualReviewError(
                "Quarantine path exists but is not a regular file."
            )

        _complete_job(db, job)

    except DocumentDeletionManualReviewError:
        db.rollback()
        raise

    except DocumentStorageError:
        db.rollback()
        raise

    except Exception:
        db.rollback()
        raise
