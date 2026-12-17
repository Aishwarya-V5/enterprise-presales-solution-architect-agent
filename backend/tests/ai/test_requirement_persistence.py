
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database.session import SessionLocal
from app.models.document import Document
from app.models.document_extracted_block import DocumentExtractedBlock
from app.models.project import Project
from app.models.requirement import Requirement, RequirementEvidence
from app.models.user import User
from app.models.workspace import Workspace
from app.schemas.requirements import (
    ExtractedRequirement,
    RequirementEvidence as RequirementEvidenceSchema,
    RequirementExtractionResult,
)
from app.services.requirement_persistence_service import (
    RequirementPersistenceError,
    persist_extraction_result,
)


@pytest.fixture
def persistence_context():
    """Create isolated PostgreSQL records for persistence tests."""

    db: Session = SessionLocal()

    user = None
    workspace = None

    try:
        user = User(
            email=f"persistence-{uuid4().hex}@example.com",
            full_name="Persistence Test User",
            hashed_password="test-hash",
        )
        db.add(user)
        db.flush()

        workspace = Workspace(
            name="Persistence Test Workspace",
            workspace_type="personal",
            owner_user_id=user.id,
        )
        db.add(workspace)
        db.flush()

        project = Project(
            workspace_id=workspace.id,
            name="Persistence Test Project",
            created_by=user.id,
        )
        db.add(project)
        db.flush()

        claim_token = uuid4()
        now = datetime.now(timezone.utc)

        document = Document(
            project_id=project.id,
            uploaded_by=user.id,
            original_filename="persistence-test.pdf",
            storage_key=f"{uuid4().hex}.pdf",
            content_type="application/pdf",
            file_size_bytes=100,
            checksum_sha256=uuid4().hex + uuid4().hex,
            requirement_processing_status="processing",
            requirement_processing_attempts=1,
            requirement_processing_claim_token=claim_token,
            requirement_processing_started_at=now,
            requirement_processing_lease_until=(
                now + timedelta(minutes=5)
            ),
        )
        db.add(document)
        db.flush()

        block = DocumentExtractedBlock(
            document_id=document.id,
            block_type="text",
            content="The solution must support 100 virtual machines.",
            sequence=0,
            source_location={
                "filename": "persistence-test.pdf",
                "file_type": "pdf",
                "page_number": 1,
            },
        )
        db.add(block)
        db.commit()

        yield {
            "document_id": document.id,
            "block_id": block.id,
            "claim_token": claim_token,
            "db": db,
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


def create_result(document_id, block_id, requirement_id="REQ-001"):
    """Build a valid extraction result referencing the test block."""

    return RequirementExtractionResult(
        document_id=document_id,
        total_requirements=1,
        requirements=[
            ExtractedRequirement(
                requirement_id=requirement_id,
                description=(
                    "The solution must support 100 virtual machines."
                ),
                domain="compute",
                requirement_type="technical",
                priority="mandatory",
                confidence=0.95,
                evidence=[
                    RequirementEvidenceSchema(
                        document_id=document_id,
                        block_id=block_id,
                        block_sequence=0,
                        quoted_text="must support 100 virtual machines",
                    )
                ],
            )
        ],
    )


def test_successful_requirement_persistence(persistence_context):
    db = persistence_context["db"]
    document_id = persistence_context["document_id"]
    block_id = persistence_context["block_id"]
    claim_token = persistence_context["claim_token"]

    result = create_result(document_id, block_id)

    count = persist_extraction_result(
        db,
        result,
        claim_token,
    )

    assert count == 1

    requirements = db.scalars(
        select(Requirement).where(
            Requirement.document_id == document_id
        )
    ).all()

    assert len(requirements) == 1
    assert requirements[0].description == (
        "The solution must support 100 virtual machines."
    )
    assert requirements[0].confidence == 0.95

    evidence = db.scalars(
        select(RequirementEvidence).where(
            RequirementEvidence.requirement_id == requirements[0].id
        )
    ).all()

    assert len(evidence) == 1
    assert evidence[0].block_id == block_id
    assert evidence[0].quoted_text == (
        "must support 100 virtual machines"
    )


def test_reextraction_replaces_existing_requirements(
    persistence_context,
):
    db = persistence_context["db"]
    document_id = persistence_context["document_id"]
    block_id = persistence_context["block_id"]
    claim_token = persistence_context["claim_token"]

    first_result = create_result(document_id, block_id)

    persist_extraction_result(
        db,
        first_result,
        claim_token,
    )

    second_result = create_result(
        document_id,
        block_id,
        requirement_id="REQ-001",
    )

    count = persist_extraction_result(
        db,
        second_result,
        claim_token,
    )

    requirements = db.scalars(
        select(Requirement).where(
            Requirement.document_id == document_id
        )
    ).all()

    assert count == 1
    assert len(requirements) == 1

    evidence = db.scalars(
        select(RequirementEvidence).where(
            RequirementEvidence.requirement_id == requirements[0].id
        )
    ).all()

    assert len(evidence) == 1


def test_invalid_evidence_is_rejected(persistence_context):
    db = persistence_context["db"]
    document_id = persistence_context["document_id"]
    claim_token = persistence_context["claim_token"]

    result = create_result(
        document_id,
        uuid4(),
    )

    with pytest.raises(RequirementPersistenceError):
        persist_extraction_result(
            db,
            result,
            claim_token,
        )

    requirements = db.scalars(
        select(Requirement).where(
            Requirement.document_id == document_id
        )
    ).all()

    assert requirements == []


def test_failed_commit_rolls_back_replacement(
    persistence_context,
    monkeypatch,
):
    db = persistence_context["db"]
    document_id = persistence_context["document_id"]
    block_id = persistence_context["block_id"]
    claim_token = persistence_context["claim_token"]

    original_result = create_result(document_id, block_id)

    persist_extraction_result(
        db,
        original_result,
        claim_token,
    )

    original_requirement = db.scalar(
        select(Requirement).where(
            Requirement.document_id == document_id
        )
    )

    original_id = original_requirement.id

    replacement_result = create_result(document_id, block_id)
    replacement_result.requirements[0].description = (
        "Replacement requirement for rollback testing."
    )

    def fail_commit():
        raise RuntimeError("Simulated database commit failure")

    monkeypatch.setattr(db, "commit", fail_commit)

    with pytest.raises(RequirementPersistenceError):
        persist_extraction_result(
            db,
            replacement_result,
            claim_token,
        )

    db.expire_all()

    persisted_requirement = db.scalar(
        select(Requirement).where(
            Requirement.document_id == document_id
        )
    )

    assert persisted_requirement is not None
    assert persisted_requirement.id == original_id
    assert persisted_requirement.description == (
        "The solution must support 100 virtual machines."
    )
