import json
from unittest.mock import ANY, patch
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import event

from app.ai.services import requirement_reassessor
from app.api.v1 import documents
from app.core.token_service import create_access_token
from app.main import app
from app.models.clarification_answer import ClarificationAnswer
from app.models.clarification_question import ClarificationQuestion
from app.models.document import Document
from app.models.document_extracted_block import DocumentExtractedBlock
from app.models.project import Project
from app.models.project_member import ProjectMember
from app.models.requirement import Requirement, RequirementEvidence
from app.schemas.requirement_reassessment import RequirementReassessmentResult
from app.services import requirement_reassessment_service as service


PATH = "/api/v1/documents/{document_id}/requirements/reassess"


@pytest.fixture
def client(processing_context):
    db = processing_context["db"]
    doc = db.get(Document, processing_context["document_id"])
    member = ProjectMember(
        project_id=doc.project_id, user_id=doc.uploaded_by, role="contributor"
    )
    db.add(member)
    db.commit()
    token = create_access_token(member.user_id)
    with TestClient(app, headers={"Authorization": f"Bearer {token}"}) as api:
        yield api, doc, member, db


@pytest.fixture
def business():
    with patch.object(documents, "reassess_document_requirements", autospec=True) as mock:
        yield mock


def test_authenticated_response_and_openapi(client, business):
    api, doc, _, _ = client
    operation = api.get("/openapi.json").json()["paths"][PATH]["post"]
    assert "requestBody" not in operation
    assert operation["security"]
    schema = operation["responses"]["200"]["content"]["application/json"]["schema"]
    assert schema["$ref"].endswith("/RequirementReassessmentResult")
    business.return_value = RequirementReassessmentResult(
        document_id=doc.id, total_requirements_assessed=0,
        summary=dict(resolved=0, partially_resolved=0, unresolved=0, conflicting=0),
    )
    response = api.post(PATH.format(document_id=doc.id))
    assert response.status_code == 200
    assert response.json() == business.return_value.model_dump(mode="json")
    business.assert_called_once_with(db=ANY, document_id=doc.id)


@pytest.mark.parametrize("case,expected", [
    ("anonymous", 401), ("viewer", 403), ("reviewer", 403),
    ("other_project", 403), ("missing", 404), ("invalid_uuid", 422),
])
def test_denied_before_reassessment(client, business, case, expected):
    api, doc, member, db = client
    target = doc.id
    if case == "anonymous":
        del api.headers["Authorization"]
    elif case in ("viewer", "reviewer"):
        member.role = case
        db.commit()
    elif case == "other_project":
        project = Project(
            workspace_id=db.get(Project, doc.project_id).workspace_id,
            name="Other project", created_by=doc.uploaded_by,
        )
        db.add(project)
        db.flush()
        member.project_id = project.id
        db.commit()
    elif case == "missing":
        target = uuid4()
    else:
        target = "invalid"
    assert api.post(PATH.format(document_id=target)).status_code == expected
    business.assert_not_called()


@pytest.mark.parametrize("body", [b'{"answers":["override"]}', b"null", b"prompt"])
def test_reject_client_context(client, business, body):
    api, doc, _, _ = client
    response = api.post(PATH.format(document_id=doc.id), content=body)
    assert response.status_code == 422
    business.assert_not_called()


@pytest.mark.parametrize("error,expected", [
    (service.ReassessmentDocumentNotFoundError("private"), 404),
    (service.ReassessmentNotReadyError("private"), 409),
    (service.ReassessmentContextError("private"), 422),
    (documents.RequirementReassessmentError("private"), 502),
    (documents.TransientRequirementReassessmentError(429), 503),
])
def test_safe_errors(client, business, error, expected):
    api, doc, _, _ = client
    business.side_effect = error
    response = api.post(PATH.format(document_id=doc.id))
    assert response.status_code == expected
    assert response.json()["detail"]
    assert "private" not in response.text
    assert "429" not in response.text


def test_pending_extraction_skips_ai(client):
    api, doc, _, _ = client
    with patch.object(service, "reassess_requirements") as ai:
        assert api.post(PATH.format(document_id=doc.id)).status_code == 409
        ai.assert_not_called()


def test_database_context_and_read_only_response(client, processing_context):
    api, doc, _, db = client
    doc.requirement_processing_status = "ready"
    req = Requirement(
        document_id=doc.id, requirement_id="REQ-001", domain="compute",
        requirement_type="technical", description="Support 100 virtual machines.",
        confidence=0.9,
    )
    evidence = RequirementEvidence(
        block_id=processing_context["block_id"], block_sequence=0,
        quoted_text="100 virtual machines",
    )
    req.evidence.append(evidence)
    db.add(req)
    db.flush()
    question = ClarificationQuestion(
        document_id=doc.id, requirement_id=req.id,
        question="How much memory per VM?", reason="Sizing unknown.",
    )
    answer = ClarificationAnswer(
        answer="16 GB", source="customer", recorded_by=doc.uploaded_by,
    )
    question.answers.append(answer)
    db.add(question)
    db.commit()
    result = RequirementReassessmentResult(
        document_id=doc.id, total_requirements_assessed=1,
        summary=dict(resolved=1, partially_resolved=0, unresolved=0, conflicting=0),
        assessments=[dict(
            requirement_uuid=req.id, requirement_id=req.requirement_id,
            original_description=req.description, assessment_status="resolved",
            updated_understanding="Support 100 VMs with 16 GB each.",
            clarification_question_ids=[question.id], evidence_ids=[evidence.id],
            supporting_answers=[dict(
                answer_id=answer.id, question_id=question.id, source="customer",
            )],
            assessment_confidence=0.95, reasoning="Customer specified memory per VM.",
        )],
    )
    statements = []

    def capture(conn, cursor, statement, parameters, context, many):
        statements.append(statement)

    engine = db.get_bind()
    event.listen(engine, "before_cursor_execute", capture)
    try:
        with patch.object(service, "reassess_requirements", return_value=result) as ai:
            response = api.post(PATH.format(document_id=doc.id))
    finally:
        event.remove(engine, "before_cursor_execute", capture)

    assert response.status_code == 200
    assert response.json() == result.model_dump(mode="json")
    assert statements and all(sql.lstrip().startswith("SELECT") for sql in statements)
    item, = ai.call_args.kwargs["requirements"]
    assert item["requirement_uuid"] == req.id
    assert item["questions"][0]["answers"][0]["answer_id"] == answer.id
    db.expire_all()
    assert question.status == "draft"
    assert answer.answer == "16 GB"
    assert req.description == "Support 100 virtual machines."
    assert evidence.quoted_text == "100 virtual machines"


def test_customer_answer_changes_reassessment_through_api(client, processing_context):
    api, doc, _, db = client
    doc.requirement_processing_status = "ready"
    req = Requirement(
        document_id=doc.id, requirement_id="REQ-009", domain="backup_dr",
        requirement_type="technical", description="Support secondary site recovery.",
        confidence=0.9, clarification_required=True,
        clarification_reason="Distance, capacity and failover are unknown.",
    )
    block = processing_context["block_id"]


    db.get(DocumentExtractedBlock, block).content = req.description
    evidence = RequirementEvidence(
        block_id=block, block_sequence=0, quoted_text=req.description,
    )
    req.evidence.append(evidence)
    db.add(req)
    db.flush()
    question = ClarificationQuestion(
        document_id=doc.id, requirement_id=req.id,
        question="What distance, capacity and failover are required?",
        reason=req.clarification_reason,
    )
    db.add(question)
    db.commit()
    url = PATH.format(document_id=doc.id)
    answer = "150 km, 100% of critical workloads, automated active-passive failover."
    candidate = dict(
        requirement_uuid=req.id, requirement_id=req.requirement_id,
        original_description=req.description, assessment_status="unresolved",
        updated_understanding=req.description, remaining_gaps=[question.reason],
        clarification_question_ids=[question.id], evidence_ids=[evidence.id],
        assessment_confidence=0.95, reasoning=question.reason,
    )

    def output(resolved):
        return RequirementReassessmentResult(
            document_id=doc.id, total_requirements_assessed=1,
            summary=dict(resolved=resolved, partially_resolved=0,
                         unresolved=1 - resolved, conflicting=0),
            assessments=[candidate],
        ).model_dump_json()

    with patch.object(requirement_reassessor, "get_gemini_client") as provider:
        generate = provider.return_value.models.generate_content
        generate.return_value.text = output(0)
        before = api.post(url)
        assert before.status_code == 200
        assert before.json()["summary"]["unresolved"] == 1
        assert answer not in generate.call_args.kwargs["contents"]
        saved = api.post(
            f"/api/v1/documents/{doc.id}/clarifications/{question.id}/answers",
            json={"answer": answer, "source": "customer"},
        )
        assert saved.status_code == 201
        ref = dict(answer_id=saved.json()["id"], question_id=str(question.id), source="customer")
        candidate.update(
            assessment_status="resolved", remaining_gaps=[], supporting_answers=[ref],
            updated_understanding=answer, reasoning="The customer supplied all three details.",
        )
        generate.return_value.text = output(1)
        after = api.post(url)
        assert after.status_code == 200
        assert after.json()["assessments"][0]["supporting_answers"] == [ref]
        assert after.json()["summary"]["resolved"] == 1
        context = json.loads(generate.call_args.kwargs["contents"].split("REQUIREMENT CONTEXT:\n")[1])
        record, = context["requirements"][0]["questions"][0]["answers"]
        assert record["answer_id"] == ref["answer_id"]
        assert record["answer"] == answer and record["source"] == "customer"
        assert "recorded_by" not in record
        assert generate.call_count == 2

    db.expire_all()
    assert question.status == "draft" and len(question.answers) == 1
    assert req.clarification_required and req.description == evidence.quoted_text
