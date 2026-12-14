
import logging
from datetime import datetime, timedelta, timezone
from uuid import UUID

from sqlalchemy import or_, select, text
from sqlalchemy.orm import Session

from app.models.document_deletion_job import DocumentDeletionJob
from app.services.document_deletion import (
    DocumentDeletionError,
    DocumentDeletionManualReviewError,
    recover_deletion_job,
)

logger = logging.getLogger(__name__)

MAX_ATTEMPTS = 5
LEASE_DURATION = timedelta(minutes=5)
MAX_RETRY_DELAY = timedelta(minutes=60)
MAX_CANDIDATES = 20


def _lock_key(job_id: UUID) -> int:
    """Convert a UUID into a positive PostgreSQL advisory-lock key."""
    return job_id.int & 0x7FFFFFFFFFFFFFFF


def _try_advisory_lock(
    db: Session,
    job_id: UUID,
) -> bool:
    """Acquire a session-level advisory lock without waiting."""
    result = db.execute(
        text("SELECT pg_try_advisory_lock(:lock_key)"),
        {"lock_key": _lock_key(job_id)},
    )
    return bool(result.scalar_one())


def _release_advisory_lock(
    db: Session,
    job_id: UUID,
) -> None:
    """Release the advisory lock on the same database connection."""
    result = db.execute(
        text("SELECT pg_advisory_unlock(:lock_key)"),
        {"lock_key": _lock_key(job_id)},
    )

    if not result.scalar_one():
        raise RuntimeError(
            f"Could not release advisory lock for job {job_id}"
        )


def _retry_time(attempts: int) -> datetime:
    """Calculate capped exponential retry delay."""
    delay_minutes = min(
        2 ** max(attempts - 1, 0),
        int(MAX_RETRY_DELAY.total_seconds() // 60),
    )
    return datetime.now(timezone.utc) + timedelta(
        minutes=delay_minutes
    )


def _eligible_jobs_statement(now: datetime):
    """Build the query for jobs eligible for processing."""
    retry_ready = or_(
        DocumentDeletionJob.next_attempt_at.is_(None),
        DocumentDeletionJob.next_attempt_at <= now,
    )

    retryable = (
        DocumentDeletionJob.status.in_(
            ["pending", "quarantined", "failed"]
        )
        & retry_ready
    )

    abandoned = (
        (DocumentDeletionJob.status == "processing")
        & (
            or_(
                DocumentDeletionJob.claimed_until.is_(None),
                DocumentDeletionJob.claimed_until <= now,
            )
        )
    )

    return (
        select(DocumentDeletionJob)
        .where(
            DocumentDeletionJob.manual_review_required.is_(False),
            or_(retryable, abandoned),
        )
        .order_by(
            DocumentDeletionJob.created_at.asc(),
            DocumentDeletionJob.id.asc(),
        )
        .limit(MAX_CANDIDATES)
        .with_for_update(skip_locked=True)
    )


def _record_failure(
    db: Session,
    job_id: UUID,
    worker_id: str,
    error: Exception,
) -> None:
    """Persist retry scheduling or route the job to manual review."""

    job = db.scalar(
        select(DocumentDeletionJob)
        .where(DocumentDeletionJob.id == job_id)
        .with_for_update()
    )

    if job is None:
        raise DocumentDeletionError("Deletion job not found.")

    # Never overwrite a job reclaimed by another worker.
    if job.claimed_by != worker_id or job.status != "processing":
        logger.warning(
            "Worker %s no longer owns job %s; failure state unchanged",
            worker_id,
            job_id,
        )
        return

    job.last_error = str(error)[:4000]
    job.claimed_by = None
    job.claimed_until = None
    job.updated_at = datetime.now(timezone.utc)

    if isinstance(error, DocumentDeletionManualReviewError):
        job.status = "failed"
        job.manual_review_required = True
        job.next_attempt_at = None

    elif job.attempts >= MAX_ATTEMPTS:
        job.status = "failed"
        job.manual_review_required = True
        job.next_attempt_at = None

    else:
        job.status = "failed"
        job.next_attempt_at = _retry_time(job.attempts)

    db.commit()


def process_next_deletion_job(
    db: Session,
    worker_id: str,
) -> dict[str, object]:
    """
    Claim and process one eligible deletion job.

    A dedicated pinned connection holds the advisory lock across
    all commits made by the deletion service.
    """

    if not worker_id or not worker_id.strip():
        raise ValueError("worker_id cannot be empty")

    connection = None
    worker_db = None
    locked_job_id = None

    try:
        # Pin one physical database connection for the entire operation.
        connection = db.get_bind().connect()
        worker_db = Session(bind=connection)

        now = datetime.now(timezone.utc)

        # Lock candidate rows and attempt a non-blocking advisory lock.
        candidates = list(
            worker_db.scalars(
                _eligible_jobs_statement(now)
            ).all()
        )

        selected_job = None

        for candidate in candidates:
            if _try_advisory_lock(worker_db, candidate.id):
                selected_job = candidate
                locked_job_id = candidate.id
                break

        if selected_job is None:
            worker_db.rollback()
            return {
                "status": "idle",
                "worker_id": worker_id,
                "job_id": None,
            }

        # Revalidate the row after obtaining the advisory lock.
        selected_job = worker_db.scalar(
            select(DocumentDeletionJob)
            .where(DocumentDeletionJob.id == locked_job_id)
            .with_for_update()
        )

        if selected_job is None:
            raise DocumentDeletionError(
                "Claimed deletion job disappeared."
            )

        if selected_job.manual_review_required:
            worker_db.rollback()
            return {
                "status": "manual_review",
                "worker_id": worker_id,
                "job_id": str(locked_job_id),
            }

        if selected_job.attempts >= MAX_ATTEMPTS:
            selected_job.status = "failed"
            selected_job.manual_review_required = True
            selected_job.claimed_by = None
            selected_job.claimed_until = None
            selected_job.next_attempt_at = None
            selected_job.last_error = (
                selected_job.last_error
                or "Maximum deletion attempts exhausted."
            )
            selected_job.updated_at = datetime.now(timezone.utc)
            worker_db.commit()

            return {
                "status": "manual_review",
                "worker_id": worker_id,
                "job_id": str(locked_job_id),
            }

        selected_job.status = "processing"
        selected_job.claimed_by = worker_id
        selected_job.claimed_until = (
            datetime.now(timezone.utc) + LEASE_DURATION
        )
        selected_job.attempts += 1
        selected_job.next_attempt_at = None
        selected_job.updated_at = datetime.now(timezone.utc)

        worker_db.commit()

        logger.info(
            "Worker %s claimed deletion job %s (attempt %d)",
            worker_id,
            locked_job_id,
            selected_job.attempts,
        )

        # The advisory lock remains held across service commits.
        recover_deletion_job(
            db=worker_db,
            job_id=locked_job_id,
        )

        completed_job = worker_db.scalar(
            select(DocumentDeletionJob)
            .where(DocumentDeletionJob.id == locked_job_id)
            .with_for_update()
        )

        if completed_job is None or completed_job.status != "completed":
            raise DocumentDeletionError(
                "Deletion service did not complete the job."
            )

        completed_job.claimed_by = None
        completed_job.claimed_until = None
        completed_job.updated_at = datetime.now(timezone.utc)

        worker_db.commit()

        logger.info(
            "Worker %s completed deletion job %s",
            worker_id,
            locked_job_id,
        )

        return {
            "status": "completed",
            "worker_id": worker_id,
            "job_id": str(locked_job_id),
        }

    except Exception as exc:
        if worker_db is not None:
            worker_db.rollback()

            if locked_job_id is not None:
                try:
                    _record_failure(
                        db=worker_db,
                        job_id=locked_job_id,
                        worker_id=worker_id,
                        error=exc,
                    )
                except Exception:
                    worker_db.rollback()
                    logger.exception(
                        "Could not persist failure for job %s",
                        locked_job_id,
                    )

        logger.exception(
            "Worker %s encountered a deletion error",
            worker_id,
        )

        return {
            "status": "failed",
            "worker_id": worker_id,
            "job_id": (
                str(locked_job_id)
                if locked_job_id is not None
                else None
            ),
            "error": str(exc),
        }

    finally:
        if worker_db is not None:
            worker_db.rollback()

            if locked_job_id is not None:
                try:
                    _release_advisory_lock(
                        worker_db,
                        locked_job_id,
                    )
                except Exception:
                    logger.exception(
                        "Could not release advisory lock for job %s",
                        locked_job_id,
                    )

            worker_db.close()

        if connection is not None:
            connection.close()


def process_deletion_batch(
    db: Session,
    worker_id: str,
    batch_size: int = 10,
) -> dict[str, int]:
    """Process up to batch_size jobs sequentially."""

    if not 1 <= batch_size <= 100:
        raise ValueError("batch_size must be between 1 and 100")

    succeeded = 0
    failed = 0
    manual_review = 0
    idle = 0

    for _ in range(batch_size):
        result = process_next_deletion_job(
            db=db,
            worker_id=worker_id,
        )

        status = result["status"]

        if status == "completed":
            succeeded += 1
        elif status == "failed":
            failed += 1
        elif status == "manual_review":
            manual_review += 1
        else:
            idle += 1
            break

    return {
        "succeeded": succeeded,
        "failed": failed,
        "manual_review": manual_review,
        "idle": idle,
    }
