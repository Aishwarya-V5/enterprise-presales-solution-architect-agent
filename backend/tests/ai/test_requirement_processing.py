
from uuid import uuid4

import pytest
from sqlalchemy import select

from app.database.session import SessionLocal
from app.models.document import Document
from app.models.document_extracted_block import DocumentExtractedBlock
from app.models.project import Project
from app.models.requirement import Requirement
from app.models.user import User
from app.models.workspace import Workspace
from app.schemas.requirements import (
    ExtractedRequirement,
    RequirementEvidence,
    RequirementExtractionResult,
)
from app.services import requirement_processing_service as processing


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


def create_extraction_result(document_id, block_id):
    return RequirementExtractionResult(
        document_id=document_id,
        total_requirements=1,
        requirements=[
            ExtractedRequirement(
                requirement_id="REQ-001",
                description=(
                    "The solution must support 100 virtual machines."
                ),
                domain="compute",
                requirement_type="technical",
                priority="mandatory",
                confidence=0.95,
                evidence=[
                    RequirementEvidence(
                        document_id=document_id,
                        block_id=block_id,
                        block_sequence=0,
                        quoted_text="must support 100 virtual machines",
                    )
                ],
            )
        ],
    )


def test_successful_requirement_processing(
    processing_context,
    monkeypatch,
):
    db = processing_context["db"]
    document_id = processing_context["document_id"]
    block_id = processing_context["block_id"]

    expected_result = create_extraction_result(
        document_id,
        block_id,
    )

    def mock_extractor(*, document_id, blocks):
        assert document_id == processing_context["document_id"]
        assert len(blocks) == 1
        assert blocks[0].id == block_id
        return expected_result

    monkeypatch.setattr(
        processing,
        "extract_requirements",
        mock_extractor,
    )

    result = processing.process_document_requirements(
        db,
        document_id,
    )

    assert result.total_requirements == 1

    persisted = db.scalars(
        select(Requirement).where(
            Requirement.document_id == document_id
        )
    ).all()

    assert len(persisted) == 1
    assert persisted[0].requirement_id == "REQ-001"


def test_extraction_failure_does_not_persist(
    processing_context,
    monkeypatch,
):
    db = processing_context["db"]
    document_id = processing_context["document_id"]

    def mock_extractor(*, document_id, blocks):
        raise processing.RequirementExtractionError(
            "Simulated extraction failure"
        )

    monkeypatch.setattr(
        processing,
        "extract_requirements",
        mock_extractor,
    )

    with pytest.raises(processing.RequirementExtractionError):
        processing.process_document_requirements(
            db,
            document_id,
        )

    persisted = db.scalars(
        select(Requirement).where(
            Requirement.document_id == document_id
        )
    ).all()

    assert persisted == []


def test_document_must_be_ready(processing_context):
    db = processing_context["db"]
    document_id = processing_context["document_id"]

    document = db.get(Document, document_id)
    document.processing_status = "processing"
    db.commit()

    with pytest.raises(processing.RequirementProcessingError):
        processing.process_document_requirements(
            db,
            document_id,
        )


def test_missing_document_is_rejected(processing_context):
    db = processing_context["db"]

    with pytest.raises(processing.RequirementProcessingError):
        processing.process_document_requirements(
            db,
            uuid4(),
        )


def test_empty_extraction_result_is_persisted(
    processing_context,
    monkeypatch,
):
    db = processing_context["db"]
    document_id = processing_context["document_id"]

    empty_result = RequirementExtractionResult(
        document_id=document_id,
        requirements=[],
        total_requirements=0,
    )

    monkeypatch.setattr(
        processing,
        "extract_requirements",
        lambda **kwargs: empty_result,
    )

    result = processing.process_document_requirements(
        db,
        document_id,
    )

    assert result.total_requirements == 0

    persisted = db.scalars(
        select(Requirement).where(
            Requirement.document_id == document_id
        )
    ).all()

    assert persisted == []
