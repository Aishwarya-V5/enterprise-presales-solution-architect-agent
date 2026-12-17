
import logging
import os
import signal
import time

from app.database.session import SessionLocal
from app.workers.requirement_processing_worker import process_document_batch

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)

logger = logging.getLogger(__name__)

POLL_INTERVAL_SECONDS = max(
    1,
    int(os.getenv("REQUIREMENT_PROCESSING_POLL_SECONDS", "5")),
)
BATCH_SIZE = max(
    1,
    int(os.getenv("REQUIREMENT_PROCESSING_BATCH_SIZE", "5")),
)

_shutdown_requested = False


def _request_shutdown(signum: int, frame: object) -> None:
    global _shutdown_requested
    logger.info("Received signal %s; shutting down.", signum)
    _shutdown_requested = True


def main() -> None:
    signal.signal(signal.SIGTERM, _request_shutdown)
    signal.signal(signal.SIGINT, _request_shutdown)

    logger.info(
        "Requirement processing runner started. poll=%ss batch_size=%s",
        POLL_INTERVAL_SECONDS,
        BATCH_SIZE,
    )

    while not _shutdown_requested:
        try:
            with SessionLocal() as db:
                result = process_document_batch(
                    db=db,
                    batch_size=BATCH_SIZE,
                )

            if any(result.values()):
                logger.info(
                    "Requirement processing batch finished: "
                    "completed=%s failed=%s retry_scheduled=%s",
                    result["completed"],
                    result["failed"],
                    result["retry_scheduled"],
                )

        except Exception:
            logger.exception("Requirement processing batch failed.")

        if not _shutdown_requested:
            time.sleep(POLL_INTERVAL_SECONDS)

    logger.info("Requirement processing runner stopped.")


if __name__ == "__main__":
    main()
