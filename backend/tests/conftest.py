
from uuid import uuid4

import pytest

from app.database.session import SessionLocal
from app.models.document import Document
from app.models.document_extracted_block import DocumentExtractedBlock
from app.models.project import Project
from app.models.user import User
from app.models.workspace import Workspace


@pytest.fixture
def processing_context():
    db = SessionLocal()
    user = None
    workspace = None

    try:
        user = User(
            email=f"processing-{uuid4().hex}@example.com",
            full_name="Processing Test User",
            hashed_password="test-hash",
        )
        db.add(user)
        db.flush()

        workspace = Workspace(
            name="Processing Test Workspace",
            workspace_type="personal",
            owner_user_id=user.id,
        )
        db.add(workspace)
        db.flush()

        project = Project(
            workspace_id=workspace.id,
            name="Processing Test Project",
            created_by=user.id,
        )
        db.add(project)
        db.flush()

        document = Document(
            project_id=project.id,
            uploaded_by=user.id,
            original_filename="processing-test.pdf",
            storage_key=f"{uuid4().hex}.pdf",
            content_type="application/pdf",
            file_size_bytes=100,
            checksum_sha256=uuid4().hex + uuid4().hex,
            processing_status="ready",
        )
        db.add(document)
        db.flush()

        block = DocumentExtractedBlock(
            document_id=document.id,
            block_type="text",
            content="The solution must support 100 virtual machines.",
            sequence=0,
            source_location={
                "filename": "processing-test.pdf",
                "file_type": "pdf",
                "page_number": 1,
            },
        )
        db.add(block)
        db.commit()

        yield {
            "db": db,
            "document_id": document.id,
            "block_id": block.id,
        }

    finally:
        db.rollback()

        if workspace is not None:
            db.query(Workspace).filter(
                Workspace.id == workspace.id
            ).delete(synchronize_session=False)

        if user is not None:
            db.query(User).filter(
                User.id == user.id
            ).delete(synchronize_session=False)

        db.commit()
        db.close()
