import logging
from unittest.mock import MagicMock
from uuid import uuid4

import pytest

from app.models.knowledge_embedding_job import KnowledgeEmbeddingJob
from app.workers import knowledge_embedding_runner as runner


@pytest.mark.parametrize("status, expected", [
    ("queued", "Batch saved"),
    ("retrying", "Retry scheduled"),
    ("failed", "Bulk run failed"),
    ("completed", "Bulk run completed"),
])
def test_progress(status, expected, caplog):
    caplog.set_level(logging.INFO, logger=runner.logger.name)
    job = KnowledgeEmbeddingJob(
        version_id=uuid4(), status=status, processed=8, chunk_limit=100,
        failures=1, error_code="provider_unavailable",
    )
    runner.log_progress(job)
    assert expected in caplog.text
    assert "8/100 chunks | 8.0%" in caplog.text


def test_idle_and_failed_commit(monkeypatch, caplog):
    stop = MagicMock()
    stop.is_set.side_effect = [False, False, False, True]
    session = MagicMock()
    session.begin.return_value.__exit__.side_effect = [False, False, RuntimeError("private")]
    monkeypatch.setattr(runner, "SessionLocal", session)
    monkeypatch.setattr(runner, "Event", lambda: stop)
    monkeypatch.setattr(runner.signal, "signal", MagicMock())
    monkeypatch.setattr(runner, "process_next_batch", MagicMock(side_effect=[
        None, None, KnowledgeEmbeddingJob(status="completed", processed=1, chunk_limit=1)
    ]))
    runner.main()
    assert caplog.text.count("Waiting for a queued") == 1
    assert "transaction failed" in caplog.text
    assert "private" not in caplog.text and "Bulk run completed" not in caplog.text
