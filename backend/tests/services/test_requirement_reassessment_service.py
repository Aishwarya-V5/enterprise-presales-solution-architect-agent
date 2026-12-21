from datetime import datetime, timedelta, timezone
from unittest.mock import patch
from uuid import uuid4

import pytest
from sqlalchemy import event

from app.ai.prompts.requirement_reassessment import build_requirement_reassessment_user_prompt
from app.ai.services.requirement_reassessor import (
    RequirementReassessmentError,
    TransientRequirementReassessmentError,
)
from app.models.clarification_answer import ClarificationAnswer
from app.models.clarification_question import ClarificationQuestion
from app.models.clarification_question_evidence import ClarificationQuestionEvidence
from app.models.document import Document
from app.models.requirement import Requirement, RequirementEvidence
from app.schemas.requirement_reassessment import RequirementReassessmentResult
from app.services import requirement_reassessment_service as service


@pytest.fixture(autouse=True)
def ai():
    with patch.object(service, "reassess_requirements", autospec=True) as mock:
        yield mock


@pytest.fixture
def ready(processing_context):
    db = processing_context["db"]
    document = db.get(Document, processing_context["document_id"])
    document.requirement_processing_status = "ready"
    db.flush()
    return db, document, processing_context["block_id"]


def add_requirement(ready, code="REQ-001"):
    db, document, block_id = ready
    req = Requirement(
        document_id=document.id, requirement_id=code,
        description="Support 100 virtual machines.", domain="compute",
        requirement_type="technical", confidence=0.91,
        clarification_required=True, clarification_reason="Sizing unknown.",
    )
    evidence = RequirementEvidence(
        block_id=block_id, block_sequence=0, quoted_text="100 virtual machines",
    )
    req.evidence.append(evidence)
    db.add(req)
    db.flush()
    return req, evidence


def add_question(db, req, source="agent"):
    question = ClarificationQuestion(
        document_id=req.document_id, requirement_id=req.id,
        question="What is the memory per VM?", reason="Sizing unknown.", source=source,
    )
    db.add(question)
    db.flush()
    return question


def test_missing_document(processing_context, ai):
    with pytest.raises(service.ReassessmentDocumentNotFoundError):
        service.reassess_document_requirements(processing_context["db"], document_id=uuid4())
    ai.assert_not_called()


def test_pending_document(processing_context, ai):
    with pytest.raises(service.ReassessmentNotReadyError):
        service.reassess_document_requirements(
            processing_context["db"], document_id=processing_context["document_id"]
        )
    ai.assert_not_called()


def test_empty_document(ready, ai):
    db, doc, _ = ready
    ai.return_value = RequirementReassessmentResult(
        document_id=doc.id, total_requirements_assessed=0,
        summary=dict(resolved=0, partially_resolved=0, unresolved=0, conflicting=0),
    )
    result = service.reassess_document_requirements(db, document_id=doc.id)
    ai.assert_called_once_with(document_id=doc.id, requirements=[])
    assert result is ai.return_value


def test_no_questions(ready, ai):
    db, doc, block = ready
    req, evidence = add_requirement(ready)
    service.reassess_document_requirements(db, document_id=doc.id)
    item, = ai.call_args.kwargs["requirements"]
    assert item["requirement_uuid"] == req.id
    assert item["questions"] == []
    assert item["evidence"] == [dict(
        evidence_id=evidence.id, block_id=block,
        block_sequence=0, quoted_text=evidence.quoted_text,
    )]


def test_complete_grouped_history(ready, ai):
    db, doc, _ = ready
    req, evidence = add_requirement(ready)
    other, _ = add_requirement(ready, "REQ-002")
    q = add_question(db, req)
    manual = add_question(db, req, "architect")
    db.add(ClarificationQuestionEvidence(question_id=q.id, evidence_id=evidence.id))
    now = datetime.now(timezone.utc)
    history = [
        ClarificationAnswer(
            question_id=q.id, recorded_by=doc.uploaded_by, source=source,
            answer=text, recorded_at=now + timedelta(seconds=i),
        )
        for i, (source, text) in enumerate([
            ("architect", "Estimate 8 GB"), ("customer", "16 GB"), ("customer", "Confirm later"),
        ])
    ]
    db.add_all(list(reversed(history)))
    db.flush()
    result = service.reassess_document_requirements(db, document_id=doc.id)
    assert result is ai.return_value
    ai.assert_called_once()
    context = ai.call_args.kwargs
    assert context["document_id"] == doc.id
    first, second = context["requirements"]
    assert second["requirement_uuid"] == other.id and second["questions"] == []
    assert first["description"] == req.description
    questions = {item["question_id"]: item for item in first["questions"]}
    assert questions[manual.id]["answers"] == []
    assert questions[manual.id]["source"] == "architect"
    assert questions[q.id]["evidence_ids"] == [evidence.id]
    assert questions[q.id]["answers"] == [
        dict(answer_id=a.id, answer=a.answer, source=a.source, recorded_at=a.recorded_at)
        for a in history
    ]
    prompt = build_requirement_reassessment_user_prompt(**context)
    for field in ("recorded_by", "uploaded_by", "created_by", "email", "full_name"):
        assert field not in str(context)
    assert str(doc.uploaded_by) not in prompt


@pytest.mark.parametrize("fault", ["missing", "sequence", "quote", "wrong_link", "blank"])
def test_invalid_context(ready, ai, fault):
    db, doc, _ = ready
    req, evidence = add_requirement(ready)
    if fault == "missing":
        db.delete(evidence)
    elif fault == "sequence":
        evidence.block_sequence = 1
    elif fault == "quote":
        evidence.quoted_text = "private invalid quote"
    elif fault == "blank":
        db.add(ClarificationAnswer(
            question_id=add_question(db, req).id, recorded_by=doc.uploaded_by,
            answer="   ", source="customer",
        ))
    else:
        _, unrelated = add_requirement(ready, "REQ-002")
        db.add(ClarificationQuestionEvidence(
            question_id=add_question(db, req).id, evidence_id=unrelated.id,
        ))
    db.flush()
    with pytest.raises(service.ReassessmentContextError) as caught:
        service.reassess_document_requirements(db, document_id=doc.id)
    assert "private" not in str(caught.value)
    ai.assert_not_called()


@pytest.mark.parametrize("failure", [
    RequirementReassessmentError("Invalid response."),
    TransientRequirementReassessmentError(429),
])
def test_ai_errors_propagate_without_transaction_changes(ready, ai, failure):
    db, doc, _ = ready
    add_requirement(ready)
    transaction = db.get_transaction()
    ai.side_effect = failure
    with pytest.raises(type(failure)) as caught:
        service.reassess_document_requirements(db, document_id=doc.id)
    assert caught.value is failure
    assert db.get_transaction() is transaction and transaction.is_active


@pytest.mark.parametrize("size", [1, 55])
def test_read_only_bounded_queries(ready, ai, size):
    db, doc, _ = ready
    req, _ = add_requirement(ready)
    for i in range(size):
        question = add_question(db, req)
        db.add(ClarificationAnswer(
            question_id=question.id, recorded_by=doc.uploaded_by,
            answer=f"Estimate {i}", source="architect",
        ))
    db.flush()
    db.autoflush = True
    doc.original_filename = "pending.pdf"
    transaction = db.get_transaction()
    statements = []

    def capture(conn, cursor, statement, parameters, context, many):
        statements.append(statement)

    connection = db.connection()
    event.listen(connection, "before_cursor_execute", capture)
    try:
        service.reassess_document_requirements(db, document_id=doc.id)
    finally:
        event.remove(connection, "before_cursor_execute", capture)
    assert len(statements) <= 6
    assert all(sql.startswith("SELECT") for sql in statements)
    assert db.get_transaction() is transaction and transaction.is_active
    assert set(db.dirty) == {doc} and not db.new and not db.deleted
    questions = ai.call_args.kwargs["requirements"][0]["questions"]
    assert len(questions) == size
    assert all(len(q["answers"]) == 1 for q in questions)
