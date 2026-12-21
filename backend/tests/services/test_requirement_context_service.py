import re
from datetime import UTC, datetime, timedelta, timezone
from unittest.mock import patch
from uuid import uuid4

import pytest
from sqlalchemy import event
from sqlalchemy.exc import SQLAlchemyError

from app.models.clarification_answer import ClarificationAnswer
from app.models.clarification_question import ClarificationQuestion
from app.models.clarification_question_evidence import ClarificationQuestionEvidence
from app.models.document import Document
from app.models.document_extracted_block import DocumentExtractedBlock
from app.models.requirement import Requirement, RequirementEvidence
from app.models.user import User
from app.services import requirement_context_service as service


@pytest.fixture
def ready(processing_context):
    db = processing_context["db"]
    doc = db.get(Document, processing_context["document_id"])
    doc.requirement_processing_status = "ready"
    db.flush()
    return db, doc, db.get(DocumentExtractedBlock, processing_context["block_id"])


@pytest.fixture
def populated(ready):
    db, doc, block = ready
    for code in ("REQ-001", "REQ-002"):
        req = Requirement(
            document_id=doc.id, requirement_id=code, domain="compute",
            description="Support 100 virtual machines.", requirement_type="technical",
            confidence=0.93, priority="mandatory",
        )
        db.add(req)
        for quote in ("100 virtual machines", "The solution"):
            req.evidence.append(RequirementEvidence(
                block_id=block.id, block_sequence=block.sequence, quoted_text=quote,
            ))
        db.flush()
        if code == "REQ-002":
            continue
        for source in ("agent", "architect"):
            question = ClarificationQuestion(
                document_id=doc.id, requirement_id=req.id, source=source,
                question="How much memory?", reason="Sizing unknown.",
            )
            db.add(question)
            db.flush()
            for evidence in req.evidence:
                db.add(ClarificationQuestionEvidence(
                    question_id=question.id, evidence_id=evidence.id,
                ))
            if source == "agent":
                for i, (origin, answer) in enumerate([
                    ("architect", "  8 GB – अनुमान  "), ("customer", "16 GB"),
                ]):
                    db.add(ClarificationAnswer(
                        question_id=question.id, recorded_by=doc.uploaded_by,
                        answer=answer, source=origin,
                        recorded_at=datetime(2026, 1, 1, i, tzinfo=UTC),
                    ))
    db.flush()
    return ready


def load(fixture):
    db, doc, _ = fixture
    return service.load_requirement_context(db, document_id=doc.id)


def test_complete_context(populated):
    _, doc, block = populated
    context = load(populated)
    assert context.document_id == doc.id
    first, second = context.requirements
    assert second.questions == []
    assert len(first.evidence) == len(second.evidence) == 2
    assert first.confidence == 0.93 and first.clarification_reason is None
    assert first.evidence[0].source_location.page_number == 1
    assert all(e.block_id == block.id for e in first.evidence)
    questions = {q.source: q for q in first.questions}
    assert questions["architect"].answers == []
    q = questions["agent"]
    assert set(q.evidence_ids) == {e.evidence_id for e in first.evidence}
    assert [(a.source, a.answer) for a in q.answers] == [
        ("architect", "  8 GB – अनुमान  "), ("customer", "16 GB"),
    ]
    serialized = context.model_dump_json()
    for excluded in ("recorded_by", "created_by", "uploaded_by", "email", str(doc.uploaded_by)):
        assert excluded not in serialized


def test_canonical_order_timezone_and_round_trip(populated):
    original = load(populated)
    digest = service.compute_context_hash(original)
    assert re.fullmatch("[0-9a-f]{64}", digest)
    assert digest == service.compute_context_hash(load(populated))
    swapped = original.model_dump()
    swapped["requirements"].reverse()
    for item in swapped["requirements"]:
        item["evidence"].reverse()
        item["questions"].reverse()
        for q in item["questions"]:
            q["evidence_ids"].reverse()
            q["answers"].reverse()
            for a in q["answers"]:
                a["recorded_at"] = a["recorded_at"].astimezone(timezone(timedelta(hours=5, minutes=30)))
    changed = service.RequirementContext.model_validate(dict(reversed(swapped.items())))
    previous = changed.model_dump()
    assert service.compute_context_hash(changed) == digest
    assert changed.model_dump() == previous
    restored = service.RequirementContext.model_validate_json(original.model_dump_json())
    assert service.is_baseline_current(digest, service.compute_context_hash(restored))


@pytest.mark.parametrize("field", [
    "description", "priority", "confidence", "quotation", "location", "question",
    "question_source", "answer", "answer_source", "recorded_at", "association",
    "filename", "clarification_reason", "new_answer",
])
def test_source_change_invalidates_hash(populated, field):
    db, doc, block = populated
    original = load(populated)
    digest = service.compute_context_hash(original)
    item = original.requirements[0]
    req = db.get(Requirement, item.requirement_uuid)
    question = db.get(ClarificationQuestion, next(q.question_id for q in item.questions if q.answers))
    answer = question.answers[0]
    if field == "description":
        req.description += " "
    elif field == "priority":
        req.priority = "preferred"
    elif field == "confidence":
        req.confidence = 0.5
    elif field == "quotation":
        req.evidence[0].quoted_text = "solution"
    elif field == "location":
        block.source_location = dict(block.source_location, page_number=2)
    elif field == "question":
        question.question = "Which workloads?"
    elif field == "question_source":
        question.source = "architect"
    elif field == "answer":
        answer.answer = "32 GB"
    elif field == "answer_source":
        answer.source = "customer"
    elif field == "recorded_at":
        answer.recorded_at += timedelta(seconds=1)
    elif field == "association":
        db.delete(question.evidence[0])
    elif field == "filename":
        doc.original_filename = "revised.pdf"
    elif field == "clarification_reason":
        req.clarification_reason = "Capacity unclear"
    else:
        question.answers.append(ClarificationAnswer(
            recorded_by=doc.uploaded_by, answer="Updated to 32 GB", source="customer",
        ))
    db.flush()
    assert not service.is_baseline_current(digest, service.compute_context_hash(load(populated)))


def test_recorder_change_does_not_affect_hash(populated):
    db, _, _ = populated
    initial = load(populated)
    other = User(email=f"{uuid4()}@example.com", full_name="Other", hashed_password="test")
    db.add(other)
    db.flush()
    q = next(q for q in initial.requirements[0].questions if q.answers)
    db.get(ClarificationAnswer, q.answers[0].answer_id).recorded_by = other.id
    db.flush()
    assert service.compute_context_hash(initial) == service.compute_context_hash(load(populated))


def test_document_errors(ready):
    db, doc, _ = ready
    with pytest.raises(service.ReassessmentDocumentNotFoundError):
        service.load_requirement_context(db, document_id=uuid4())
    with pytest.raises(service.EmptyRequirementContextError):
        load(ready)
    doc.requirement_processing_status = "pending"
    db.flush()
    with pytest.raises(service.ReassessmentNotReadyError):
        load(ready)


@pytest.mark.parametrize("fault", ["quote", "sequence", "missing", "link", "location"])
def test_inconsistent_context(populated, fault):
    db, _, block = populated
    first, second = load(populated).requirements
    req = db.get(Requirement, first.requirement_uuid)
    if fault == "missing":
        req.evidence.clear()
    elif fault == "quote":
        req.evidence[0].quoted_text = "unknown"
    elif fault == "sequence":
        req.evidence[0].block_sequence = 99
    elif fault == "location":
        block.source_location = {"file_type": "unknown"}
    else:
        db.add(ClarificationQuestionEvidence(
            question_id=first.questions[0].question_id, evidence_id=second.evidence[0].evidence_id,
        ))
    db.flush()
    with pytest.raises(service.ReassessmentContextError):
        load(populated)


def test_read_only_bounded_queries(populated):
    db, doc, _ = populated
    req = load(populated).requirements[0]
    for i in range(55):
        db.add(ClarificationQuestion(
            document_id=doc.id, requirement_id=req.requirement_uuid,
            question=f"Clarify item {i}", reason="Missing details",
        ))
    db.flush()
    db.autoflush = True
    original = doc.original_filename
    doc.original_filename = "pending.pdf"
    transaction = db.get_transaction()
    statements = []

    def capture(conn, cursor, statement, parameters, context, many):
        statements.append(statement)

    connection = db.connection()
    event.listen(connection, "before_cursor_execute", capture)
    try:
        context = load(populated)
        service.compute_context_hash(context)
    finally:
        event.remove(connection, "before_cursor_execute", capture)
    assert len(context.requirements[0].questions) == 57
    assert context.original_filename == original
    assert len(statements) == 6 and all(s.startswith("SELECT") for s in statements)
    assert db.get_transaction() is transaction and transaction.is_active
    assert set(db.dirty) == {doc} and not db.new and not db.deleted


def test_query_failure_does_not_end_caller_transaction(ready):
    db, _, _ = ready
    transaction = db.get_transaction()
    with patch.object(db, "execute", side_effect=SQLAlchemyError("private")):
        with pytest.raises(service.ContextQueryError) as error:
            load(ready)
    assert "private" not in str(error.value)
    assert db.get_transaction() is transaction


def test_incomplete_context_and_invalid_digest_rejected(populated):
    context = load(populated)
    context.requirements[0].evidence.clear()
    with pytest.raises(service.ReassessmentContextError):
        service.compute_context_hash(context)
    with pytest.raises(service.ReassessmentContextError):
        service.is_baseline_current("invalid", "invalid")
