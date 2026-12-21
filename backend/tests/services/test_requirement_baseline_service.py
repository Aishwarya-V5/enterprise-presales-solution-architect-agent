import json
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from threading import Barrier
from unittest.mock import patch
from uuid import uuid4

import pytest
from sqlalchemy import event, select
from sqlalchemy.exc import SQLAlchemyError

from app.ai.services import requirement_reassessor
from app.database.session import SessionLocal, engine
from app.models.clarification_answer import ClarificationAnswer
from app.models.clarification_question import ClarificationQuestion
from app.models.clarification_question_evidence import ClarificationQuestionEvidence
from app.models.document import Document
from app.models.document_extracted_block import DocumentExtractedBlock
from app.models.requirement import Requirement, RequirementEvidence
from app.models.requirement_baseline import RequirementBaseline
from app.schemas.requirement_baseline import RequirementBaselineSnapshot
from app.schemas.requirement_reassessment import RequirementReassessmentResult
from app.services import requirement_baseline_service as service
from app.services.requirement_context_service import EmptyRequirementContextError


@pytest.fixture(autouse=True)
def provider():
    with patch.object(requirement_reassessor, "get_gemini_client") as client:
        yield client.return_value.models.generate_content


def seed(db, doc, block_id):
    doc.requirement_processing_status = "ready"
    for index in range(3):
        req = Requirement(
            document_id=doc.id, requirement_id=f"REQ-{index}",
            description=f"  Support 100 virtual machines in group {index}.\n",
            domain="compute", requirement_type="technical", priority="mandatory",
            confidence=0.91,
        )
        evidence = RequirementEvidence(
            block_id=block_id, block_sequence=0, quoted_text="100 virtual machines",
        )
        req.evidence.append(evidence)
        db.add(req)
        db.flush()
        if index:
            continue
        q = ClarificationQuestion(
            document_id=doc.id, requirement_id=req.id, question="How much memory?",
            reason="Sizing unknown.",
        )
        db.add(q)
        db.flush()
        db.add(ClarificationQuestionEvidence(question_id=q.id, evidence_id=evidence.id))
        for i, (source, answer) in enumerate([("architect", "Estimate 8 GB"), ("customer", "16 GB")]):
            db.add(ClarificationAnswer(
                question_id=q.id, answer=answer, source=source, recorded_by=doc.uploaded_by,
                recorded_at=datetime(2026, 1, 1, i, tzinfo=UTC),
            ))
    db.commit()


@pytest.fixture
def document(processing_context):
    db = processing_context["db"]
    doc = db.get(Document, processing_context["document_id"])
    seed(db, doc, processing_context["block_id"])
    return doc


def load(doc):
    with SessionLocal() as db:
        return service.load_requirement_context(db, document_id=doc.id)


def stored(doc):
    with SessionLocal() as db:
        return db.scalars(select(RequirementBaseline).where(
            RequirementBaseline.document_id == doc.id
        ).order_by(RequirementBaseline.version)).all()


def result_for(context):
    assessments = []
    for i, item in enumerate(context.requirements):
        refs = []
        if item.questions:
            question = item.questions[0]
            answer = question.answers[-1]
            refs.append(dict(answer_id=answer.answer_id, question_id=question.question_id,
                             source=answer.source))
        assessments.append(dict(
            requirement_uuid=item.requirement_uuid, requirement_id=item.requirement_id,
            original_description=item.description,
            assessment_status="unresolved" if i == 2 else "resolved",
            remaining_gaps=["Specify sizing."] if i == 2 else [],
            updated_understanding=item.description,
            clarification_question_ids=[q.question_id for q in item.questions],
            supporting_answers=refs, evidence_ids=[e.evidence_id for e in item.evidence],
            assessment_confidence=0.95, reasoning="Based on supplied evidence.",
        ))
    return RequirementReassessmentResult(
        document_id=context.document_id, total_requirements_assessed=3,
        summary=dict(resolved=2, partially_resolved=0, unresolved=1, conflicting=0),
        assessments=assessments,
    )


def create(doc):
    return service.create_requirement_baseline(document_id=doc.id)


def test_full_pipeline_and_history(document, provider):
    original = load(document)
    expected = result_for(original)
    checked_out = engine.pool.checkedout()

    def generate(**kwargs):
        assert engine.pool.checkedout() == checked_out
        return type("Response", (), {"text": expected.model_dump_json()})()

    provider.side_effect = generate
    with patch.object(service, "get_gemini_model", return_value="test-model"):
        record = create(document)
    assert record.version == 1 and record.created_at.utcoffset() is not None
    assert record.model_name == provider.call_args.kwargs["model"] == "test-model"
    assert record.context_hash == service.compute_context_hash(original)
    assert load(document) == original
    row, = stored(document)
    assert row.id == record.id and row.snapshot == record.snapshot
    snapshot = RequirementBaselineSnapshot.model_validate(row.snapshot)
    assert snapshot.summary.model_dump() == dict(
        total_requirements=3, resolved=2, unresolved=1, conflicting=0,
        partially_resolved=0, requires_attention=1, design_eligible=2,
        design_eligibility_percentage=66.67,
    )
    assert [r.design_eligible for r in snapshot.requirements] == [True, True, False]
    for source, item in zip(original.requirements, snapshot.requirements, strict=True):
        assert item.original_description == source.description
        assert item.extraction_confidence == source.confidence
        assert item.domain == source.domain and item.priority == source.priority
        assert item.evidence[0].source_location.page_number == 1
        assert item.evidence[0].quoted_text == source.evidence[0].quoted_text
    first = snapshot.requirements[0]
    question, = first.questions
    assert question.evidence_ids == first.evidence_ids
    assert [(a.source, a.answer) for a in question.answers] == [
        ("architect", "Estimate 8 GB"), ("customer", "16 GB")
    ]
    assert len(first.supporting_answers) == 1
    for data in (json.dumps(row.snapshot), provider.call_args.kwargs["contents"]):
        assert "recorded_by" not in data and str(document.uploaded_by) not in data


@pytest.mark.parametrize("fault", [
    "document", "missing", "duplicate", "code", "uuid", "description", "evidence",
    "question", "answer", "source", "invalid_confidence",
])
def test_invalid_assessments_never_persist(document, fault):
    result = result_for(load(document))
    first, second, _ = result.assessments
    if fault == "document":
        result.document_id = uuid4()
    elif fault == "missing":
        result.assessments.pop()
    elif fault == "duplicate":
        result.assessments.append(first)
    elif fault == "code":
        first.requirement_id = "OTHER"
    elif fault == "uuid":
        first.requirement_uuid = uuid4()
    elif fault == "description":
        first.original_description = first.original_description.strip()
    elif fault == "evidence":
        first.evidence_ids = second.evidence_ids
    elif fault == "question":
        first.clarification_question_ids.clear()
    elif fault == "answer":
        first.supporting_answers[0].answer_id = uuid4()
    elif fault == "source":
        first.supporting_answers[0].source = "architect"
    else:
        first.assessment_confidence = 2
    with patch.object(service, "reassess_requirements", return_value=result):
        with pytest.raises(service.BaselineValidationError):
            create(document)
    assert not stored(document)


def test_summary_derived_locally(document):
    context = load(document)
    result = result_for(context)
    result.summary.resolved = 100
    result.assessments.reverse()
    snapshot = service._build_snapshot(context, result, "a" * 64, "test-model")
    assert snapshot.summary.resolved == 2
    assert snapshot.requirements[0].requirement_id == "REQ-0"


@pytest.mark.parametrize("error", [
    service.RequirementReassessmentError("private"),
    service.TransientRequirementReassessmentError(429),
])
def test_provider_failure(document, error):
    with patch.object(service, "reassess_requirements", side_effect=error):
        with pytest.raises(type(error)) as caught:
            create(document)
    assert "private" not in str(caught.value)
    assert not stored(document)


def test_invalid_source_before_ai(processing_context, provider):
    db = processing_context["db"]
    doc = db.get(Document, processing_context["document_id"])
    with pytest.raises(service.ReassessmentDocumentNotFoundError):
        service.create_requirement_baseline(document_id=uuid4())
    with pytest.raises(service.ReassessmentNotReadyError):
        create(doc)
    doc.requirement_processing_status = "ready"
    db.commit()
    with pytest.raises(EmptyRequirementContextError):
        create(doc)
    provider.assert_not_called()


def append_answer(doc, question_id):
    with SessionLocal.begin() as db:
        db.add(ClarificationAnswer(
            question_id=question_id, recorded_by=doc.uploaded_by,
            source="customer", answer="Updated to 32 GB",
        ))


def test_answer_arrives_during_gemini(document):
    initial = load(document)
    question_id = initial.requirements[0].questions[0].question_id

    def reassess(**kwargs):
        append_answer(document, question_id)
        return result_for(initial)

    with patch.object(service, "reassess_requirements", side_effect=reassess):
        with pytest.raises(service.StaleBaselineContextError):
            create(document)
    assert not stored(document)
    assert len(load(document).requirements[0].questions[0].answers) == 3


def test_new_versions_preserve_old_snapshots(document, provider):
    context = load(document)
    provider.return_value.text = result_for(context).model_dump_json()
    first = create(document)
    append_answer(document, context.requirements[0].questions[0].question_id)
    provider.return_value.text = result_for(load(document)).model_dump_json()
    second = create(document)
    old, new = stored(document)
    assert [old.version, new.version] == [1, 2]
    assert old.snapshot == first.snapshot and new.snapshot == second.snapshot
    assert old.context_hash != new.context_hash
    assert len(old.snapshot["requirements"][0]["questions"][0]["answers"]) == 2


def test_concurrent_creators(document):
    result = result_for(load(document))
    barrier = Barrier(3, timeout=15)

    def reassess(**kwargs):
        barrier.wait()
        return result

    with patch.object(service, "reassess_requirements", side_effect=reassess):
        with ThreadPoolExecutor(max_workers=3) as pool:
            records = list(pool.map(create, [document] * 3))
    assert sorted(r.version for r in records) == [1, 2, 3]
    assert len({r.id for r in stored(document)}) == 3


def test_independent_documents(document, processing_context, provider):
    db = processing_context["db"]
    other = Document(
        project_id=document.project_id, uploaded_by=document.uploaded_by,
        original_filename="second.pdf", storage_key=f"{uuid4()}.pdf",
        content_type="application/pdf", file_size_bytes=100, checksum_sha256="b" * 64,
    )
    db.add(other)
    db.flush()
    block = DocumentExtractedBlock(
        document_id=other.id, sequence=0, block_type="text", source_location={},
        content="The solution must support 100 virtual machines.",
    )
    db.add(block)
    db.flush()
    seed(db, other, block.id)
    for doc, version in [(document, 1), (document, 2), (other, 1)]:
        provider.return_value.text = result_for(load(doc)).model_dump_json()
        assert create(doc).version == version


def test_failure_after_flush_rolls_back(document, provider):
    provider.return_value.text = result_for(load(document)).model_dump_json()

    def fail(mapper, connection, target):
        raise SQLAlchemyError("private database message")

    event.listen(RequirementBaseline, "after_insert", fail)
    try:
        with pytest.raises(service.BaselinePersistenceError) as caught:
            create(document)
        assert "private" not in str(caught.value)
    finally:
        event.remove(RequirementBaseline, "after_insert", fail)
    assert not stored(document)
    assert create(document).version == 1


@pytest.mark.parametrize("collisions", [1, service.MAX_INSERT_ATTEMPTS])
def test_version_collision_retries_only_persistence(document, provider, collisions):
    provider.return_value.text = result_for(load(document)).model_dump_json()
    insert = service._insert_version
    attempts = 0

    def collide(db, snapshot):
        nonlocal attempts
        attempts += 1
        row = insert(db, snapshot)
        if attempts <= collisions:
            # Force the real PostgreSQL unique violation inside this transaction.
            db.add(RequirementBaseline(
                document_id=row.document_id, version=row.version, snapshot=row.snapshot,
                schema_version=row.schema_version, model_name=row.model_name,
                context_hash=row.context_hash,
            ))
            db.flush()
        return row

    with patch.object(service, "_insert_version", side_effect=collide):
        if collisions == 1:
            assert create(document).version == 1
            assert attempts == 2 and len(stored(document)) == 1
        else:
            with pytest.raises(service.BaselinePersistenceError):
                create(document)
            assert attempts == service.MAX_INSERT_ATTEMPTS
            assert not stored(document)
    provider.assert_called_once()
