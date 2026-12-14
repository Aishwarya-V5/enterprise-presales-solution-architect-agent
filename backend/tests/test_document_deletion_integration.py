
import os
import uuid
from pathlib import Path

import pytest
from sqlalchemy import delete

from app.core.storage import DOCUMENT_STORAGE_PATH, resolve_document_path
from app.database.session import SessionLocal
from app.models.document import Document
from app.models.document_deletion_job import DocumentDeletionJob
from app.models.project import Project
from app.models.user import User
from app.models.workspace import Workspace
from app.services.document_deletion import delete_document_safely
from app.workers.document_deletion_worker import process_next_deletion_job


pytestmark = pytest.mark.skipif(
    os.getenv("RUN_DELETION_INTEGRATION_TESTS") != "1",
    reason="Set RUN_DELETION_INTEGRATION_TESTS=1 to run PostgreSQL integration tests.",
)


def test_worker_deletes_document_and_file_idempotently():
    """Verify database deletion, filesystem cleanup, and repeat execution."""

    db = SessionLocal()

    user_id = uuid.uuid4()
    workspace_id = uuid.uuid4()
    project_id = uuid.uuid4()
    document_id = uuid.uuid4()

    storage_key = f"integration-{uuid.uuid4().hex}.docx"
    file_path: Path = resolve_document_path(storage_key)

    deletion_job_id = None
    quarantine_key = None

    try:
        user = User(
            id=user_id,
            email=f"integration-{uuid.uuid4().hex}@example.test",
            full_name="Deletion Integration Test",
            hashed_password="not-a-real-password-hash",
            is_active=True,
            is_verified=False,
        )
        db.add(user)
        db.flush()

        workspace = Workspace(
            id=workspace_id,
            name="Deletion Integration Workspace",
            workspace_type="personal",
            owner_user_id=user_id,
        )
        db.add(workspace)
        db.flush()

        project = Project(
            id=project_id,
            workspace_id=workspace_id,
            name="Deletion Integration Project",
            created_by=user_id,
        )
        db.add(project)
        db.flush()

        document = Document(
            id=document_id,
            project_id=project_id,
            uploaded_by=user_id,
            original_filename="integration-test.docx",
            storage_key=storage_key,
            content_type=(
                "application/vnd.openxmlformats-officedocument."
                "wordprocessingml.document"
            ),
            file_size_bytes=4,
            checksum_sha256="a" * 64,
            processing_status="uploaded",
        )
        db.add(document)
        db.commit()

        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_bytes(b"test")

        assert file_path.is_file()

        deletion_job_id = delete_document_safely(db, document)

        job = db.get(DocumentDeletionJob, deletion_job_id)
        assert job is not None
        assert job.status == "pending"

        quarantine_key = job.quarantine_key
        assert quarantine_key is not None

        result = process_next_deletion_job(
            db,
            worker_id=f"integration-{uuid.uuid4().hex}",
        )

        assert result["status"] == "completed"
        assert result["job_id"] == str(deletion_job_id)

        db.expire_all()

        assert db.get(Document, document_id) is None

        completed_job = db.get(
            DocumentDeletionJob,
            deletion_job_id,
        )

        assert completed_job is not None
        assert completed_job.status == "completed"
        assert completed_job.completed_at is not None
        assert completed_job.manual_review_required is False

        assert not file_path.exists()

        quarantine_path = (
            DOCUMENT_STORAGE_PATH / ".quarantine" / quarantine_key
        )
        assert not quarantine_path.exists()

        second_result = process_next_deletion_job(
            db,
            worker_id=f"integration-{uuid.uuid4().hex}",
        )

        assert second_result["status"] == "idle"

        db.expire_all()

        completed_job = db.get(
            DocumentDeletionJob,
            deletion_job_id,
        )
        assert completed_job is not None
        assert completed_job.status == "completed"

    finally:
        # Remove only records belonging to this test.
        db.rollback()

        db.execute(
            delete(DocumentDeletionJob).where(
                DocumentDeletionJob.document_id == document_id
            )
        )
        db.execute(
            delete(Document).where(Document.id == document_id)
        )
        db.execute(
            delete(Project).where(Project.id == project_id)
        )
        db.execute(
            delete(Workspace).where(Workspace.id == workspace_id)
        )
        db.execute(
            delete(User).where(User.id == user_id)
        )

        db.commit()
        db.close()

        # Clean up only this test's uniquely named files.
        if file_path.exists():
            file_path.unlink()

        if quarantine_key:
            quarantine_path = (
                DOCUMENT_STORAGE_PATH / ".quarantine" / quarantine_key
            )
            if quarantine_path.exists():
                quarantine_path.unlink()
