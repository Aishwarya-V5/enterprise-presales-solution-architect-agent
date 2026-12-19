
from unittest.mock import Mock
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.token_service import create_access_token
from app.database.session import SessionLocal
from app.main import app
from app.models.project_member import ProjectMember
from app.services.clarification_service import record_clarification_answer
from app.models.clarification_question import ClarificationQuestion
from app.models.clarification_question_evidence import (
    ClarificationQuestionEvidence,
)
from app.models.document import Document
from app.models.document_extracted_block import DocumentExtractedBlock
from app.models.project import Project
from app.models.requirement import Requirement, RequirementEvidence
from app.models.user import User
from app.models.workspace import Workspace
from app.services.clarification_generation_service import ClarificationDraft
from app.services.clarification_persistence_service import (
    ClarificationPersistenceError,
    persist_clarification_draft,
)


@pytest.fixture
def clarification_context():
    db: Session = SessionLocal()

    user = None
    workspace = None

    try:
        user = User(
            email=f"clarification-{uuid4().hex}@example.com",
            full_name="Clarification Test User",
            hashed_password="test-hash",
        )
        db.add(user)
        db.flush()

        workspace = Workspace(
            name="Clarification Test Workspace",
            workspace_type="personal",
            owner_user_id=user.id,
        )
        db.add(workspace)
        db.flush()

        project = Project(
            workspace_id=workspace.id,
            name="Clarification Test Project",
            created_by=user.id,
        )
        db.add(project)
        db.flush()

        document = Document(
            project_id=project.id,
            uploaded_by=user.id,
            original_filename="clarification-test.pdf",
            storage_key=f"{uuid4().hex}.pdf",
            content_type="application/pdf",
            file_size_bytes=100,
            checksum_sha256=uuid4().hex + uuid4().hex,
        )
        db.add(document)
        db.flush()

        block = DocumentExtractedBlock(
            document_id=document.id,
            block_type="text",
            content="The solution must support high availability.",
            sequence=0,
            source_location={
                "filename": "clarification-test.pdf",
                "file_type": "pdf",
                "page_number": 1,
            },
        )
        db.add(block)
        db.flush()

        requirement = Requirement(
            document_id=document.id,
            requirement_id="REQ-001",
            description="The solution must support high availability.",
            domain="compute",
            requirement_type="availability",
            priority="mandatory",
            confidence=0.95,
            clarification_required=True,
            clarification_reason="Availability target is not specified.",
        )
        db.add(requirement)
        db.flush()

        evidence = RequirementEvidence(
            requirement_id=requirement.id,
            block_id=block.id,
            block_sequence=0,
            quoted_text="The solution must support high availability.",
        )
        db.add(evidence)
        db.commit()

        yield {
            "db": db,
            "user_id": user.id,
            "document_id": document.id,
            "requirement_id": requirement.id,
            "evidence_id": evidence.id,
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


def make_draft(context, evidence_ids=None):
    return ClarificationDraft(
        requirement_id=context["requirement_id"],
        question=(
            "What availability percentage and measurement period "
            "must the solution achieve?"
        ),
        reason="The availability target is not specified.",
        evidence_ids=tuple(
            evidence_ids or [context["evidence_id"]]
        ),
    )


def test_successful_clarification_persistence(clarification_context):
    context = clarification_context
    db = context["db"]

    question = persist_clarification_draft(
        db,
        document_id=context["document_id"],
        draft=make_draft(context),
        created_by=context["user_id"],
    )

    assert question.status == "draft"
    assert question.requirement_id == context["requirement_id"]
    assert question.created_by == context["user_id"]

    links = db.scalars(
        select(ClarificationQuestionEvidence).where(
            ClarificationQuestionEvidence.question_id == question.id
        )
    ).all()

    assert len(links) == 1
    assert links[0].evidence_id == context["evidence_id"]


def test_repeated_generation_reuses_existing_draft(
    clarification_context,
):
    context = clarification_context
    db = context["db"]
    draft = make_draft(context)

    first = persist_clarification_draft(
        db,
        document_id=context["document_id"],
        draft=draft,
    )

    second = persist_clarification_draft(
        db,
        document_id=context["document_id"],
        draft=draft,
    )

    assert first.id == second.id

    questions = db.scalars(
        select(ClarificationQuestion).where(
            ClarificationQuestion.requirement_id
            == context["requirement_id"]
        )
    ).all()

    assert len(questions) == 1


def test_evidence_from_another_requirement_is_rejected(
    clarification_context,
):
    context = clarification_context
    db = context["db"]

    other_requirement = Requirement(
        document_id=context["document_id"],
        requirement_id="REQ-002",
        description="The system must support automated failover.",
        domain="compute",
        requirement_type="availability",
        priority="mandatory",
        confidence=0.95,
        clarification_required=True,
    )
    db.add(other_requirement)
    db.flush()

    other_evidence = RequirementEvidence(
        requirement_id=other_requirement.id,
        block_id=db.scalar(
            select(DocumentExtractedBlock.id).where(
                DocumentExtractedBlock.document_id
                == context["document_id"]
            )
        ),
        block_sequence=0,
        quoted_text="The system must support automated failover.",
    )
    db.add(other_evidence)
    db.commit()

    draft = make_draft(
        context,
        evidence_ids=[other_evidence.id],
    )

    with pytest.raises(ClarificationPersistenceError):
        persist_clarification_draft(
            db,
            document_id=context["document_id"],
            draft=draft,
        )

    questions = db.scalars(
        select(ClarificationQuestion).where(
            ClarificationQuestion.requirement_id
            == context["requirement_id"]
        )
    ).all()

    assert questions == []


def test_evidence_from_another_document_is_rejected(
    clarification_context,
):
    context = clarification_context
    db = context["db"]

    with pytest.raises(ClarificationPersistenceError):
        persist_clarification_draft(
            db,
            document_id=uuid4(),
            draft=make_draft(context),
        )

    questions = db.scalars(
        select(ClarificationQuestion).where(
            ClarificationQuestion.requirement_id
            == context["requirement_id"]
        )
    ).all()

    assert questions == []


@pytest.fixture
def answer_context(clarification_context):
    context = clarification_context
    db = context["db"]
    document = db.get(Document, context["document_id"])
    member = ProjectMember(
        project_id=document.project_id,
        user_id=context["user_id"],
        role="contributor",
    )
    db.add(member)
    db.commit()
    question = persist_clarification_draft(
        db,
        document_id=document.id,
        draft=make_draft(context),
        created_by=context["user_id"],
    )
    token = create_access_token(member.user_id)
    with TestClient(app, headers={"Authorization": f"Bearer {token}"}) as client:
        url = f"/api/v1/documents/{document.id}/clarifications"
        yield client, url, question, member, db


def test_answer_history(answer_context):
    client, url, question, member, db = answer_context
    path = "/api/v1/documents/{document_id}/clarifications/{clarification_id}/answers"
    operation = client.get("/openapi.json").json()["paths"][path]["post"]
    assert "201" in operation["responses"]

    history = []
    for source, answer in [("architect", "99.9% monthly"), ("customer", "99.99% monthly")]:
        response = client.post(
            f"{url}/{question.id}/answers",
            json={"source": source, "answer": answer},
        )
        assert response.status_code == 201, response.text
        record = response.json()
        assert record["question_id"] == str(question.id)
        assert record["source"] == source
        assert record["answer"] == answer
        assert record["recorded_by"] == str(member.user_id)
        assert record["recorded_at"]
        history.append(record)

    assert history[0]["id"] != history[1]["id"]
    listing = client.get(url)
    assert listing.status_code == 200
    assert listing.json()[0]["answers"] == history
    db.expire_all()
    assert [item.source for item in question.answers] == ["architect", "customer"]


@pytest.mark.parametrize("change", [
    {"answer": ""},
    {"answer": "   "},
    {"answer": "a" * 10001},
    {"source": "agent"},
    {"recorded_by": str(uuid4())},
    {"user_id": str(uuid4())},
])
def test_invalid_answer(answer_context, change):
    client, url, question, _, _ = answer_context
    payload = {"answer": "Monthly", "source": "customer", **change}
    assert client.post(f"{url}/{question.id}/answers", json=payload).status_code == 422
    assert not question.answers


def test_answer_resource_scope(answer_context):
    client, url, question, member, db = answer_context
    other = Document(
        project_id=member.project_id,
        uploaded_by=member.user_id,
        original_filename="other.pdf",
        storage_key=f"{uuid4().hex}.pdf",
        content_type="application/pdf",
        file_size_bytes=100,
        checksum_sha256=uuid4().hex + uuid4().hex,
    )
    db.add(other)
    db.commit()
    payload = {"answer": "Monthly", "source": "customer"}
    for path in [
        f"{url}/{uuid4()}/answers",
        f"/api/v1/documents/{other.id}/clarifications/{question.id}/answers",
        f"/api/v1/documents/{uuid4()}/clarifications/{question.id}/answers",
    ]:
        assert client.post(path, json=payload).status_code == 404
    assert not question.answers


def test_answer_requires_project_write_permission(answer_context):
    client, url, question, member, db = answer_context
    member.role = "viewer"
    db.commit()
    path = f"{url}/{question.id}/answers"
    payload = {"answer": "Monthly", "source": "architect"}
    assert client.post(path, json=payload).status_code == 403
    del client.headers["Authorization"]
    assert client.post(path, json=payload).status_code == 401
    assert not question.answers


def test_answer_commit_error_rolls_back():
    db = Mock(spec=Session)
    db.scalar.return_value = uuid4()
    db.commit.side_effect = SQLAlchemyError("commit failed")
    with pytest.raises(SQLAlchemyError, match="commit failed"):
        record_clarification_answer(
            db,
            document_id=uuid4(),
            clarification_id=db.scalar.return_value,
            answer="Monthly",
            source="customer",
            recorded_by=uuid4(),
        )
    db.rollback.assert_called_once_with()
    db.refresh.assert_not_called()
