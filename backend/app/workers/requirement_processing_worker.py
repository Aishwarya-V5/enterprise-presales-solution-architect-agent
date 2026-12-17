
import logging
import os
import random
import threading
from datetime import datetime, timedelta, timezone
from uuid import UUID, uuid4

from sqlalchemy import or_, select, update
from sqlalchemy.orm import Session

from app.ai.services.requirement_extractor import (
    TransientRequirementExtractionError,
)
from app.database.session import SessionLocal
from app.models.document import Document
from app.services.requirement_persistence_service import (
    RequirementClaimLostError,
)
from app.services.requirement_processing_service import (
    RequirementProcessingError,
    process_document_requirements,
)

logger = logging.getLogger(__name__)

MAX_ATTEMPTS = max(
    1,
    int(os.getenv("REQUIREMENT_PROCESSING_MAX_ATTEMPTS", "5")),
)
BASE_RETRY_DELAY_SECONDS = max(
    1,
    int(os.getenv("REQUIREMENT_PROCESSING_RETRY_BASE_SECONDS", "30")),
)
MAX_RETRY_DELAY_SECONDS = max(
    BASE_RETRY_DELAY_SECONDS,
    int(os.getenv("REQUIREMENT_PROCESSING_RETRY_MAX_SECONDS", "900")),
)
LEASE_DURATION_SECONDS = max(
    30,
    int(os.getenv("REQUIREMENT_PROCESSING_LEASE_SECONDS", "300")),
)
HEARTBEAT_INTERVAL_SECONDS = max(
    5,
    int(os.getenv("REQUIREMENT_PROCESSING_HEARTBEAT_SECONDS", "30")),
)

if HEARTBEAT_INTERVAL_SECONDS >= LEASE_DURATION_SECONDS:
    raise ValueError(
        "Requirement processing heartbeat interval must be shorter "
        "than the lease duration."
    )


def _clear_claim(document: Document) -> None:
    """Clear all processing lease fields."""
    document.requirement_processing_claim_token = None
    document.requirement_processing_started_at = None
    document.requirement_processing_lease_until = None


def _renew_lease(
    document_id: UUID,
    claim_token: UUID,
) -> bool:
    """Renew a lease only while the current claim is still valid."""
    now = datetime.now(timezone.utc)

    try:
        with SessionLocal() as heartbeat_db:
            result = heartbeat_db.execute(
                update(Document)
                .where(
                    Document.id == document_id,
                    Document.requirement_processing_status == "processing",
                    Document.requirement_processing_claim_token == claim_token,
                    Document.requirement_processing_lease_until > now,
                )
                .values(
                    requirement_processing_lease_until=(
                        now + timedelta(seconds=LEASE_DURATION_SECONDS)
                    )
                )
            )

            heartbeat_db.commit()
            return result.rowcount == 1

    except Exception:
        logger.exception(
            "Requirement processing heartbeat failed: document_id=%s",
            document_id,
        )
        return False


def _heartbeat_loop(
    document_id: UUID,
    claim_token: UUID,
    stop_event: threading.Event,
    lost_event: threading.Event,
) -> None:
    """Renew the lease periodically using an independent DB session."""
    while not stop_event.wait(HEARTBEAT_INTERVAL_SECONDS):
        if not _renew_lease(document_id, claim_token):
            lost_event.set()
            logger.warning(
                "Requirement processing lease lost: document_id=%s",
                document_id,
            )
            return


def _start_heartbeat(
    document_id: UUID,
    claim_token: UUID,
) -> tuple[threading.Event, threading.Event, threading.Thread]:
    """Start a daemon heartbeat thread."""
    stop_event = threading.Event()
    lost_event = threading.Event()

    thread = threading.Thread(
        target=_heartbeat_loop,
        args=(document_id, claim_token, stop_event, lost_event),
        name=f"requirement-heartbeat-{document_id}",
        daemon=True,
    )
    thread.start()

    return stop_event, lost_event, thread


def _claim_next_document(
    db: Session,
) -> tuple[UUID, UUID] | None:
    """Claim a pending or abandoned document using row-level locking."""
    now = datetime.now(timezone.utc)

    retry_ready = or_(
        Document.requirement_next_retry_at.is_(None),
        Document.requirement_next_retry_at <= now,
    )

    pending = (
        (Document.requirement_processing_status == "pending")
        & retry_ready
    )

    expired = (
        (Document.requirement_processing_status == "processing")
        & (
            Document.requirement_processing_lease_until.is_(None)
            | (Document.requirement_processing_lease_until <= now)
        )
    )

    document = db.scalar(
        select(Document)
        .where(
            Document.processing_status == "ready",
            or_(pending, expired),
        )
        .order_by(Document.created_at.asc(), Document.id.asc())
        .limit(1)
        .with_for_update(skip_locked=True)
    )

    if document is None:
        db.rollback()
        return None

    if document.requirement_processing_attempts >= MAX_ATTEMPTS:
        document.requirement_processing_status = "failed"
        document.requirement_processing_error = (
            "Maximum requirement processing attempts exhausted."
        )
        document.requirement_next_retry_at = None
        _clear_claim(document)
        db.commit()

        logger.error(
            "Requirement processing attempts exhausted: document_id=%s",
            document.id,
        )
        return None

    document_id = document.id
    claim_token = uuid4()

    document.requirement_processing_status = "processing"
    document.requirement_processing_attempts += 1
    document.requirement_processing_error = None
    document.requirement_next_retry_at = None
    document.requirement_processing_claim_token = claim_token
    document.requirement_processing_started_at = now
    document.requirement_processing_lease_until = (
        now + timedelta(seconds=LEASE_DURATION_SECONDS)
    )

    db.commit()

    logger.info(
        "Requirement document claimed: document_id=%s attempt=%s",
        document_id,
        document.requirement_processing_attempts,
    )

    return document_id, claim_token


def _complete_claim(
    db: Session,
    document_id: UUID,
    claim_token: UUID,
) -> bool:
    """Complete processing only if this worker still owns a valid lease."""
    now = datetime.now(timezone.utc)

    result = db.execute(
        update(Document)
        .where(
            Document.id == document_id,
            Document.requirement_processing_status == "processing",
            Document.requirement_processing_claim_token == claim_token,
            Document.requirement_processing_lease_until > now,
        )
        .values(
            requirement_processing_status="ready",
            requirement_processing_error=None,
            requirement_next_retry_at=None,
            requirement_processing_claim_token=None,
            requirement_processing_started_at=None,
            requirement_processing_lease_until=None,
        )
    )

    db.commit()
    return result.rowcount == 1


def _schedule_retry(
    db: Session,
    document_id: UUID,
    claim_token: UUID,
    status_code: int,
) -> str:
    """Schedule a transient failure only for the current claim."""
    now = datetime.now(timezone.utc)

    try:
        document = db.scalar(
            select(Document)
            .where(
                Document.id == document_id,
                Document.requirement_processing_status == "processing",
                Document.requirement_processing_claim_token == claim_token,
                Document.requirement_processing_lease_until > now,
            )
            .with_for_update()
        )

        if document is None:
            db.rollback()
            return "claim_lost"

        attempts = document.requirement_processing_attempts

        if attempts >= MAX_ATTEMPTS:
            document.requirement_processing_status = "failed"
            document.requirement_processing_error = (
                f"Gemini temporarily unavailable (HTTP {status_code}). "
                f"Maximum attempts ({MAX_ATTEMPTS}) exhausted."
            )
            document.requirement_next_retry_at = None
            _clear_claim(document)
            db.commit()
            return "failed"

        exponential_delay = BASE_RETRY_DELAY_SECONDS * (
            2 ** (attempts - 1)
        )
        delay_seconds = min(
            MAX_RETRY_DELAY_SECONDS,
            exponential_delay * random.uniform(0.5, 1.5),
        )

        next_retry_at = now + timedelta(seconds=delay_seconds)

        document.requirement_processing_status = "pending"
        document.requirement_next_retry_at = next_retry_at
        document.requirement_processing_error = (
            f"Temporary Gemini provider error (HTTP {status_code}). "
            f"Retry {attempts + 1} of {MAX_ATTEMPTS} scheduled."
        )
        _clear_claim(document)

        db.commit()

        logger.warning(
            "Requirement retry scheduled: document_id=%s retry_at=%s",
            document_id,
            next_retry_at.isoformat(),
        )
        return "retry_scheduled"

    except Exception:
        db.rollback()
        logger.exception(
            "Could not schedule requirement retry: document_id=%s",
            document_id,
        )
        return "failed"


def _mark_failed(
    db: Session,
    document_id: UUID,
    claim_token: UUID,
) -> str:
    """Mark failure only if this worker still owns a valid claim."""
    now = datetime.now(timezone.utc)

    try:
        result = db.execute(
            update(Document)
            .where(
                Document.id == document_id,
                Document.requirement_processing_status == "processing",
                Document.requirement_processing_claim_token == claim_token,
                Document.requirement_processing_lease_until > now,
            )
            .values(
                requirement_processing_status="failed",
                requirement_processing_error=(
                    "Requirement extraction failed. Check worker logs."
                ),
                requirement_next_retry_at=None,
                requirement_processing_claim_token=None,
                requirement_processing_started_at=None,
                requirement_processing_lease_until=None,
            )
        )

        db.commit()
        return "failed" if result.rowcount == 1 else "claim_lost"

    except Exception:
        db.rollback()
        logger.exception(
            "Could not persist requirement failure: document_id=%s",
            document_id,
        )
        return "failed"


def process_next_document(db: Session) -> dict[str, str] | None:
    """Claim and process one eligible document."""
    claim = _claim_next_document(db)

    if claim is None:
        return None

    document_id, claim_token = claim

    stop_event, lost_event, heartbeat_thread = _start_heartbeat(
        document_id,
        claim_token,
    )

    try:
        process_document_requirements(
            db=db,
            document_id=document_id,
            claim_token=claim_token,
        )

        if lost_event.is_set():
            return {
                "document_id": str(document_id),
                "status": "claim_lost",
            }

        if _complete_claim(db, document_id, claim_token):
            logger.info(
                "Requirement processing completed: document_id=%s",
                document_id,
            )
            return {
                "document_id": str(document_id),
                "status": "completed",
            }

        return {
            "document_id": str(document_id),
            "status": "claim_lost",
        }

    except RequirementClaimLostError:
        db.rollback()
        logger.warning(
            "Stale requirement worker rejected: document_id=%s",
            document_id,
        )
        return {
            "document_id": str(document_id),
            "status": "claim_lost",
        }

    except TransientRequirementExtractionError as exc:
        db.rollback()

        if lost_event.is_set():
            return {
                "document_id": str(document_id),
                "status": "claim_lost",
            }

        status = _schedule_retry(
            db=db,
            document_id=document_id,
            claim_token=claim_token,
            status_code=exc.status_code,
        )

        return {
            "document_id": str(document_id),
            "status": status,
        }

    except RequirementProcessingError:
        db.rollback()
        logger.exception(
            "Permanent requirement processing failure: document_id=%s",
            document_id,
        )

        status = _mark_failed(db, document_id, claim_token)
        return {
            "document_id": str(document_id),
            "status": status,
        }

    except Exception:
        db.rollback()
        logger.exception(
            "Unexpected requirement worker error: document_id=%s",
            document_id,
        )

        status = _mark_failed(db, document_id, claim_token)
        return {
            "document_id": str(document_id),
            "status": status,
        }

    finally:
        stop_event.set()
        heartbeat_thread.join(
            timeout=HEARTBEAT_INTERVAL_SECONDS + 5
        )


def process_document_batch(
    db: Session,
    batch_size: int = 5,
) -> dict[str, int]:
    """Process up to batch_size eligible documents."""
    if not 1 <= batch_size <= 100:
        raise ValueError("batch_size must be between 1 and 100.")

    completed = 0
    failed = 0
    retry_scheduled = 0
    claim_lost = 0

    for _ in range(batch_size):
        result = process_next_document(db)

        if result is None:
            break

        status = result["status"]

        if status == "completed":
            completed += 1
        elif status == "retry_scheduled":
            retry_scheduled += 1
        elif status == "claim_lost":
            claim_lost += 1
        else:
            failed += 1

    return {
        "completed": completed,
        "failed": failed,
        "retry_scheduled": retry_scheduled,
        "claim_lost": claim_lost,
    }
