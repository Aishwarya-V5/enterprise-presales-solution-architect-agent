import logging
import os
import signal
from threading import Event

from app.database.session import SessionLocal
from app.models.knowledge_embedding_job import KnowledgeEmbeddingJob
from app.workers.knowledge_embedding_worker import logger, process_next_batch


def log_progress(job: KnowledgeEmbeddingJob) -> None:
    progress = "%s | version=%s | %s/%s chunks | %.1f%%"
    label = {
        "queued": "Batch saved", "completed": "Bulk run completed",
        "retrying": "Retry scheduled", "failed": "Bulk run failed",
    }[job.status]
    args = (label, job.version_id, job.processed, job.chunk_limit,
            100 * job.processed / job.chunk_limit)
    if job.status == "retrying":
        logger.warning(progress + " | failures=%s | retry at %s", *args,
                       job.failures, job.next_attempt_at)
    elif job.status == "failed":
        logger.error(progress + " | reason=%s", *args, job.error_code)
    else:
        logger.info(progress, *args)


def main():
    logging.basicConfig(format="%(asctime)s [%(levelname)s] %(message)s")
    # Enable progress without enabling verbose HTTP or SDK logs.
    logger.setLevel(logging.INFO)
    stopping = Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stopping.set())
    interval = max(1, int(os.getenv("EMBEDDING_INTERVAL_SECONDS", "10")))
    logger.info("Embedding worker started | batch interval=%ss", interval)
    idle = False
    while not stopping.is_set():
        try:
            with SessionLocal.begin() as db:
                job = process_next_batch(db)
        except Exception as exc:
            # Never log SQL parameters, passage contents or provider payloads.
            logger.error("Bulk embedding transaction failed (%s)", type(exc).__name__)
            stopping.wait(60)
        else:
            # SessionLocal retains loaded fields after the transaction commits.
            if job is not None:
                log_progress(job)
            elif not idle:
                logger.info("Waiting for a queued bulk embedding batch.")
            idle = job is None
            stopping.wait(5 if idle else interval)
    logger.info("Embedding worker stopped.")


if __name__ == "__main__":
    main()
