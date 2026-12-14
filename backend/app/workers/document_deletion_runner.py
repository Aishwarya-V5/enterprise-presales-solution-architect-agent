
import logging
import os
import signal
import socket
import time
from threading import Event

from app.core.config import settings
from app.database.session import SessionLocal
from app.workers.document_deletion_worker import process_deletion_batch


logger = logging.getLogger(__name__)

DEFAULT_POLL_INTERVAL_SECONDS = 5
DEFAULT_BATCH_SIZE = 10
MAX_POLL_INTERVAL_SECONDS = 300

shutdown_event = Event()


def _positive_int_setting(name: str, default: int) -> int:
    raw_value = os.getenv(name, str(default))

    try:
        value = int(raw_value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer.") from exc

    if value <= 0:
        raise ValueError(f"{name} must be greater than zero.")

    return value


def _configure_logging() -> None:
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO").upper(),
        format=(
            "%(asctime)s %(levelname)s "
            "%(name)s %(message)s"
        ),
    )


def _request_shutdown(signum: int, frame: object) -> None:
    logger.info("Received shutdown signal %s", signum)
    shutdown_event.set()


def run_worker() -> None:
    """Continuously poll PostgreSQL and process deletion jobs."""

    _configure_logging()

    poll_interval = _positive_int_setting(
        "DOCUMENT_DELETION_POLL_INTERVAL_SECONDS",
        DEFAULT_POLL_INTERVAL_SECONDS,
    )
    batch_size = _positive_int_setting(
        "DOCUMENT_DELETION_BATCH_SIZE",
        DEFAULT_BATCH_SIZE,
    )

    if poll_interval > MAX_POLL_INTERVAL_SECONDS:
        raise ValueError(
            "DOCUMENT_DELETION_POLL_INTERVAL_SECONDS "
            f"cannot exceed {MAX_POLL_INTERVAL_SECONDS}."
        )

    if batch_size > 100:
        raise ValueError(
            "DOCUMENT_DELETION_BATCH_SIZE cannot exceed 100."
        )

    worker_id = (
        f"{socket.gethostname()}-{os.getpid()}"
    )

    signal.signal(signal.SIGTERM, _request_shutdown)
    signal.signal(signal.SIGINT, _request_shutdown)

    logger.info(
        "Document deletion worker started: worker_id=%s "
        "poll_interval=%s batch_size=%s environment=%s",
        worker_id,
        poll_interval,
        batch_size,
        settings.ENVIRONMENT,
    )

    try:
        while not shutdown_event.is_set():
            db = SessionLocal()

            try:
                result = process_deletion_batch(
                    db=db,
                    worker_id=worker_id,
                    batch_size=batch_size,
                )

                logger.info(
                    "Deletion batch finished: "
                    "worker_id=%s succeeded=%s failed=%s "
                    "manual_review=%s idle=%s",
                    worker_id,
                    result["succeeded"],
                    result["failed"],
                    result["manual_review"],
                    result["idle"],
                )

            except Exception:
                logger.exception(
                    "Unexpected deletion worker batch failure."
                )

            finally:
                db.close()

            shutdown_event.wait(poll_interval)

    finally:
        logger.info(
            "Document deletion worker stopped: worker_id=%s",
            worker_id,
        )


if __name__ == "__main__":
    run_worker()
