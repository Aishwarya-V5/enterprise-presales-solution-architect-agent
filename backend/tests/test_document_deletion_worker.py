
from datetime import datetime, timezone
from types import SimpleNamespace
from uuid import UUID

import pytest
from sqlalchemy.dialects import postgresql

from app.services.document_deletion import (
    DocumentDeletionManualReviewError,
)
from app.workers import document_deletion_worker as worker


def test_lock_key_is_positive_63_bit_integer():
    job_id = UUID("ffffffff-ffff-ffff-ffff-ffffffffffff")

    result = worker._lock_key(job_id)

    assert isinstance(result, int)
    assert 0 <= result <= 0x7FFFFFFFFFFFFFFF


def test_retry_time_uses_exponential_backoff():
    before = datetime.now(timezone.utc)

    first = worker._retry_time(1)
    second = worker._retry_time(2)
    third = worker._retry_time(3)

    after = datetime.now(timezone.utc)

    assert before < first < after.replace(
        minute=after.minute + 2
    ) if after.minute < 58 else first > before

    assert 0 < (second - first).total_seconds() < 180
    assert 0 < (third - second).total_seconds() < 300


def test_retry_time_caps_delay():
    before = datetime.now(timezone.utc)

    result = worker._retry_time(100)

    elapsed = (result - before).total_seconds()

    assert 59 * 60 <= elapsed <= 61 * 60


def test_eligible_jobs_query_uses_skip_locked():
    statement = worker._eligible_jobs_statement(
        datetime.now(timezone.utc)
    )

    sql = str(
        statement.compile(
            dialect=postgresql.dialect(),
            compile_kwargs={"literal_binds": True},
        )
    )

    assert "FOR UPDATE SKIP LOCKED" in sql
    assert "manual_review_required" in sql
    assert "next_attempt_at" in sql
    assert "claimed_until" in sql


def test_record_failure_schedules_retry(monkeypatch):
    job = SimpleNamespace(
        attempts=2,
        claimed_by="worker-1",
        status="processing",
        last_error=None,
        next_attempt_at=None,
        claimed_until=datetime.now(timezone.utc),
        manual_review_required=False,
        updated_at=None,
    )

    db = SimpleNamespace(
        scalar=lambda statement: job,
        commit=lambda: None,
    )

    before = datetime.now(timezone.utc)

    worker._record_failure(
        db=db,
        job_id=UUID("11111111-1111-1111-1111-111111111111"),
        worker_id="worker-1",
        error=RuntimeError("temporary storage failure"),
    )

    assert job.status == "failed"
    assert job.claimed_by is None
    assert job.claimed_until is None
    assert job.last_error == "temporary storage failure"
    assert job.manual_review_required is False
    assert job.next_attempt_at is not None
    assert job.next_attempt_at > before


def test_record_failure_routes_manual_review():
    job = SimpleNamespace(
        attempts=1,
        claimed_by="worker-1",
        status="processing",
        last_error=None,
        next_attempt_at=None,
        claimed_until=datetime.now(timezone.utc),
        manual_review_required=False,
        updated_at=None,
    )

    db = SimpleNamespace(
        scalar=lambda statement: job,
        commit=lambda: None,
    )

    worker._record_failure(
        db=db,
        job_id=UUID("11111111-1111-1111-1111-111111111111"),
        worker_id="worker-1",
        error=DocumentDeletionManualReviewError(
            "Filesystem state is ambiguous"
        ),
    )

    assert job.status == "failed"
    assert job.manual_review_required is True
    assert job.next_attempt_at is None
    assert job.claimed_by is None


def test_record_failure_routes_exhausted_job_to_manual_review():
    job = SimpleNamespace(
        attempts=worker.MAX_ATTEMPTS,
        claimed_by="worker-1",
        status="processing",
        last_error=None,
        next_attempt_at=None,
        claimed_until=datetime.now(timezone.utc),
        manual_review_required=False,
        updated_at=None,
    )

    db = SimpleNamespace(
        scalar=lambda statement: job,
        commit=lambda: None,
    )

    worker._record_failure(
        db=db,
        job_id=UUID("11111111-1111-1111-1111-111111111111"),
        worker_id="worker-1",
        error=RuntimeError("retries exhausted"),
    )

    assert job.status == "failed"
    assert job.manual_review_required is True
    assert job.next_attempt_at is None


def test_record_failure_does_not_modify_another_workers_job():
    job = SimpleNamespace(
        attempts=1,
        claimed_by="worker-2",
        status="processing",
        last_error=None,
        next_attempt_at=None,
        claimed_until=None,
        manual_review_required=False,
        updated_at=None,
    )

    committed = False

    def commit():
        nonlocal committed
        committed = True

    db = SimpleNamespace(
        scalar=lambda statement: job,
        commit=commit,
    )

    worker._record_failure(
        db=db,
        job_id=UUID("11111111-1111-1111-1111-111111111111"),
        worker_id="worker-1",
        error=RuntimeError("failure"),
    )

    assert job.claimed_by == "worker-2"
    assert job.status == "processing"
    assert committed is False


@pytest.mark.parametrize("batch_size", [0, -1, 101])
def test_batch_rejects_invalid_batch_size(batch_size):
    with pytest.raises(ValueError):
        worker.process_deletion_batch(
            db=None,
            worker_id="worker-1",
            batch_size=batch_size,
        )


def test_batch_counts_completed_and_failed_jobs(monkeypatch):
    results = iter([
        {"status": "completed"},
        {"status": "failed"},
        {"status": "completed"},
        {"status": "idle"},
    ])

    monkeypatch.setattr(
        worker,
        "process_next_deletion_job",
        lambda db, worker_id: next(results),
    )

    result = worker.process_deletion_batch(
        db=None,
        worker_id="worker-1",
        batch_size=10,
    )

    assert result == {
        "succeeded": 2,
        "failed": 1,
        "manual_review": 0,
        "idle": 1,
    }


def test_batch_counts_manual_review(monkeypatch):
    results = iter([
        {"status": "manual_review"},
        {"status": "idle"},
    ])

    monkeypatch.setattr(
        worker,
        "process_next_deletion_job",
        lambda db, worker_id: next(results),
    )

    result = worker.process_deletion_batch(
        db=None,
        worker_id="worker-1",
        batch_size=5,
    )

    assert result["manual_review"] == 1
    assert result["idle"] == 1
