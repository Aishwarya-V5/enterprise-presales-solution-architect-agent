from unittest.mock import patch
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import event, select

from app.ai.services import requirement_reassessor
from app.api.v1 import requirement_baselines as routes
from app.core.token_service import create_access_token
from app.database.session import engine
from app.main import app
from app.models.clarification_question import ClarificationQuestion
from app.models.document import Document
from app.models.project_member import ProjectMember
from app.models.requirement import Requirement, RequirementEvidence
from app.models.requirement_baseline import RequirementBaseline
from app.schemas.requirement_baseline import RequirementBaselineDetail
from app.schemas.requirement_reassessment import RequirementReassessmentResult


PATH = "/api/v1/documents/{document_id}/requirement-baselines"


@pytest.fixture
def api(processing_context):
    db = processing_context["db"]
    doc = db.get(Document, processing_context["document_id"])
    doc.requirement_processing_status = "ready"
    member = ProjectMember(
        project_id=doc.project_id, user_id=doc.uploaded_by, role="contributor"
    )
    req = Requirement(
        document_id=doc.id, requirement_id="REQ-001", domain="compute",
        requirement_type="technical", description="Support 100 virtual machines.",
        confidence=0.95,
    )
    evidence = RequirementEvidence(
        block_id=processing_context["block_id"], block_sequence=0,
        quoted_text="100 virtual machines",
    )
    req.evidence.append(evidence)
    db.add_all([member, req])
    db.flush()
    question = ClarificationQuestion(
        document_id=doc.id, requirement_id=req.id, question="How much memory?",
        reason="Sizing unknown.",
    )
    db.add(question)
    db.commit()
    result = RequirementReassessmentResult(
        document_id=doc.id, total_requirements_assessed=1,
        summary=dict(resolved=0, partially_resolved=0, unresolved=1, conflicting=0),
        assessments=[dict(
            requirement_uuid=req.id, requirement_id=req.requirement_id,
            original_description=req.description, assessment_status="unresolved",
            updated_understanding=req.description, remaining_gaps=["Confirm sizing."],
            clarification_question_ids=[question.id], evidence_ids=[evidence.id],
            assessment_confidence=0.9, reasoning="Memory sizing is unspecified.",
        )],
    )
    headers = {"Authorization": f"Bearer {create_access_token(member.user_id)}"}
    with patch.object(requirement_reassessor, "get_gemini_client") as provider:
        provider.return_value.models.generate_content.return_value.text = result.model_dump_json()
        with TestClient(app, headers=headers) as client:
            yield client, PATH.format(document_id=doc.id), db, member, question, provider


def test_create_list_and_retrieve(api):
    client, url, db, member, question, provider = api
    assert client.get(url).json() == []
    created = client.post(url)
    assert created.status_code == 201, created.text
    detail = RequirementBaselineDetail.model_validate(created.json())
    assert detail.document_id == question.document_id
    assert detail.version == 1 and detail.is_current
    assert detail.snapshot.requirements[0].questions[0].question_id == question.id
    stored = db.get(RequirementBaseline, detail.baseline_id)
    assert stored.snapshot == created.json()["snapshot"]
    assert stored.context_hash == detail.context_hash
    provider.assert_called_once()
    provider.reset_mock()
    member.role = "viewer"
    db.commit()
    assert client.get(f"{url}/{detail.baseline_id}").json() == created.json()
    listing = client.get(url).json()
    assert listing == [detail.model_dump(mode="json", exclude={"snapshot"})]
    provider.assert_not_called()


def test_history_pagination_and_dynamic_freshness(api):
    client, url, db, _, question, provider = api
    first = client.post(url).json()
    second = client.post(url).json()
    assert [row["is_current"] for row in client.get(url).json()] == [True, True]
    answer_url = f"/api/v1/documents/{question.document_id}/clarifications/{question.id}/answers"
    assert client.post(answer_url, json={"answer": "16 GB", "source": "customer"}).status_code == 201
    third = client.post(url).json()
    assert third["snapshot"]["requirements"][0]["questions"][0]["answers"][0]["answer"] == "16 GB"
    provider.reset_mock()
    statements = []

    def capture(conn, cursor, statement, parameters, context, many):
        statements.append(statement)

    event.listen(engine, "before_cursor_execute", capture)
    try:
        with patch.object(routes, "compute_context_hash", wraps=routes.compute_context_hash) as digest:
            rows = client.get(url).json()
            digest.assert_called_once()
    finally:
        event.remove(engine, "before_cursor_execute", capture)
    assert len(statements) <= 11
    assert all("requirement_baselines.snapshot" not in sql for sql in statements)
    assert [(row["version"], row["is_current"]) for row in rows] == [
        (3, True), (2, False), (1, False)
    ]
    assert client.get(url, params={"offset": 1, "limit": 1}).json() == [rows[1]]
    assert rows[1]["baseline_id"] == second["baseline_id"]
    assert client.get(url, params={"offset": 3}).json() == []
    historical = client.get(f"{url}/{first['baseline_id']}").json()
    assert historical == {**first, "is_current": False}
    assert len(db.scalars(select(RequirementBaseline).where(
        RequirementBaseline.document_id == question.document_id
    )).all()) == 3
    provider.assert_not_called()


@pytest.mark.parametrize("params", [{"limit": 0}, {"limit": 101}, {"offset": -1}])
def test_pagination_bounds(api, params):
    client, url, *_ = api
    assert client.get(url, params=params).status_code == 422


@pytest.mark.parametrize("role", ["anonymous", "outsider", "reviewer", "viewer"])
def test_permission_checks(api, role):
    client, url, db, member, _, provider = api
    detail = client.post(url).json()
    provider.reset_mock()
    if role == "anonymous":
        del client.headers["Authorization"]
    elif role == "outsider":
        db.delete(member)
    else:
        member.role = role
    db.commit()
    denied = 401 if role == "anonymous" else 403
    with patch.object(routes, "create_requirement_baseline") as create:
        assert client.post(url).status_code == denied
        create.assert_not_called()
    for path in (url, f"{url}/{detail['baseline_id']}"):
        response = client.get(path)
        if role in ("anonymous", "outsider"):
            assert response.status_code == denied
            assert detail["context_hash"] not in response.text
        else:
            assert response.status_code == 200
    provider.assert_not_called()


def test_missing_and_mismatched_resources(api):
    client, url, db, member, _, provider = api
    missing = PATH.format(document_id=uuid4())
    assert client.post(missing).status_code == 404
    assert client.get(missing).status_code == 404
    assert client.get(f"{missing}/{uuid4()}").status_code == 404
    assert client.get(f"{url}/{uuid4()}").status_code == 404
    assert client.get(f"{url}/bad-id").status_code == 422
    assert client.post(PATH.format(document_id="bad-id")).status_code == 422
    provider.assert_not_called()
    other = Document(
        project_id=member.project_id, uploaded_by=member.user_id,
        original_filename="other.pdf", storage_key=f"{uuid4()}.pdf",
        content_type="application/pdf", file_size_bytes=100, checksum_sha256="b" * 64,
    )
    db.add(other)
    db.commit()
    baseline = client.post(url).json()
    other_url = PATH.format(document_id=other.id)
    assert client.get(f"{other_url}/{baseline['baseline_id']}").status_code == 404
    assert client.get(other_url).json() == []


def test_reject_client_inputs(api):
    client, url, _, _, _, provider = api
    for field in ("requirements", "evidence", "answers", "context_hash", "model_name", "design_eligible"):
        assert client.post(url, json={field: "override"}).status_code == 422
        assert client.post(url, params={field: "override"}).status_code == 422
    provider.assert_not_called()


@pytest.mark.parametrize("error,code", [
    (routes.ReassessmentDocumentNotFoundError("private"), 404),
    (routes.ReassessmentNotReadyError("private"), 409),
    (routes.ReassessmentContextError("private"), 422),
    (routes.StaleBaselineContextError("private"), 409),
    (routes.BaselineValidationError("private"), 502),
    (routes.BaselinePersistenceError("private"), 500),
    (routes.ContextQueryError("private"), 500),
    (routes.RequirementReassessmentError("private"), 502),
    (routes.TransientRequirementReassessmentError(429), 503),
])
def test_safe_failure_mapping(api, error, code):
    client, url, *_ = api
    with patch.object(routes, "create_requirement_baseline", side_effect=error):
        response = client.post(url)
    assert response.status_code == code
    assert "private" not in response.text and "429" not in response.text


@pytest.mark.parametrize("method", ["put", "patch", "delete"])
def test_history_cannot_be_modified(api, method):
    client, url, *_ = api
    detail = client.post(url).json()
    path = f"{url}/{detail['baseline_id']}"
    for target in (url, path):
        assert client.request(method, target).status_code == 405
    assert client.get(path).json() == detail


def test_swagger_contract():
    with TestClient(app) as client:
        assert client.get("/docs").status_code == 200
        paths = client.get("/openapi.json").json()["paths"]
    single = PATH + "/{baseline_id}"
    assert set(paths[PATH]) == {"get", "post"}
    assert set(paths[single]) == {"get"}
    for path, method, code in [(PATH, "post", "201"), (PATH, "get", "200"), (single, "get", "200")]:
        op = paths[path][method]
        assert op["description"] and op["security"] and "requestBody" not in op
        assert {"401", "403", "404", "409", "422", "500"} <= op["responses"].keys()
        schema = op["responses"][code]["content"]["application/json"]["schema"]
        if method == "post":
            assert {"502", "503"} <= op["responses"].keys()
        if path == PATH and method == "get":
            assert schema["items"]["$ref"].endswith("/RequirementBaselineListItem")
        else:
            assert schema["$ref"].endswith("/RequirementBaselineDetail")


def test_retry_after_reaches_caller_without_creating_baseline(api):
    client, url, db, _, question, provider = api
    error = requirement_reassessor.APIError(
        429, {"error": {"details": [{"retryDelay": "90s"}], "message": "private"}}
    )
    generate = provider.return_value.models.generate_content
    generate.side_effect = error
    response = client.post(url)
    assert response.status_code == 503
    assert response.headers["Retry-After"] == "90"
    assert "rate limit" in response.json()["detail"]
    assert "private" not in response.text
    generate.assert_called_once()
    assert db.scalar(select(RequirementBaseline.id).where(
        RequirementBaseline.document_id == question.document_id
    )) is None


def test_provider_recovery_creates_one_version(api):
    client, url, db, _, question, provider = api
    generate = provider.return_value.models.generate_content
    generate.side_effect = [
        requirement_reassessor.APIError(503, {"error": {"message": "busy"}}),
        generate.return_value,
    ]
    with patch.object(requirement_reassessor, "sleep") as wait:
        response = client.post(url)
    assert response.status_code == 201
    wait.assert_called_once()
    assert generate.call_count == 2
    assert db.scalars(select(RequirementBaseline.version).where(
        RequirementBaseline.document_id == question.document_id
    )).all() == [1]


@pytest.mark.parametrize("available", [True, False])
def test_fallback_model_and_atomic_creation(api, available, monkeypatch):
    client, url, db, _, question, provider = api
    generate = provider.return_value.models.generate_content
    busy = requirement_reassessor.APIError(503, {"error": {"message": "private"}})
    generate.side_effect = [busy] * 3 + ([generate.return_value] if available else [busy] * 3)
    monkeypatch.setattr(requirement_reassessor.get_settings(), "GEMINI_MODEL", "gemini-3.5-flash-lite")
    monkeypatch.setattr(
        requirement_reassessor.get_settings(), "GEMINI_REASSESSMENT_FALLBACK_MODEL",
        "gemini-3.8-flash",
    )
    with patch.object(requirement_reassessor, "sleep"):
        response = client.post(url)
    models = [call.kwargs["model"] for call in generate.call_args_list]
    assert models == ["gemini-3.5-flash-lite"] * 3 + ["gemini-3.8-flash"] * (1 if available else 3)
    rows = db.scalars(select(RequirementBaseline).where(
        RequirementBaseline.document_id == question.document_id
    )).all()
    if available:
        assert response.status_code == 201
        row, = rows
        assert row.model_name == row.snapshot["model_name"] == "gemini-3.8-flash"
        assert response.json()["model_name"] == row.model_name
    else:
        assert response.status_code == 503
        assert "private" not in response.text
        assert not rows
