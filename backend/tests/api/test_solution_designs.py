
from unittest.mock import patch
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from app.ai.services import requirement_reassessor
from app.ai.services.solution_design_generator import (
    SolutionDesignGenerationError,
    TransientSolutionDesignError,
)
from app.core.token_service import create_access_token
from app.main import app
from app.models.clarification_question import ClarificationQuestion
from app.models.document import Document
from app.models.project_member import ProjectMember
from app.models.requirement import Requirement, RequirementEvidence
from app.models.solution_design import SolutionDesign
from app.schemas.requirement_reassessment import RequirementReassessmentResult
from app.schemas.solution_design import SolutionDesignOutput
from app.services import solution_design_service
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

PATH = "/api/v1/documents/{document_id}/solution-designs"
BASELINE_PATH = "/api/v1/documents/{document_id}/requirement-baselines"


def build_design(baseline_id, baseline_version=1):
    return SolutionDesignOutput(
        status="draft",
        baseline_id=str(baseline_id),
        baseline_version=baseline_version,
        executive_summary="Proposed enterprise solution architecture.",
        design_scope=["Logical architecture"],
        architecture={
            "overview": "A modular enterprise architecture.",
            "components": [],
            "flows": [],
        },
    )


@pytest.fixture
def api(processing_context):
    db = processing_context["db"]

    document = db.get(
        Document,
        processing_context["document_id"],
    )
    document.requirement_processing_status = "ready"

    member = ProjectMember(
        project_id=document.project_id,
        user_id=document.uploaded_by,
        role="contributor",
    )

    requirement = Requirement(
        document_id=document.id,
        requirement_id="REQ-001",
        domain="compute",
        requirement_type="technical",
        description="Support 100 virtual machines.",
        confidence=0.95,
    )

    evidence = RequirementEvidence(
        block_id=processing_context["block_id"],
        block_sequence=0,
        quoted_text="100 virtual machines",
    )

    requirement.evidence.append(evidence)
    db.add_all([member, requirement])
    db.flush()

    question = ClarificationQuestion(
        document_id=document.id,
        requirement_id=requirement.id,
        question="How much memory is required?",
        reason="Memory sizing is unspecified.",
    )
    db.add(question)
    db.commit()

    result = RequirementReassessmentResult(
        document_id=document.id,
        total_requirements_assessed=1,
        summary=dict(
            resolved=0,
            partially_resolved=0,
            unresolved=1,
            conflicting=0,
        ),
        assessments=[
            dict(
                requirement_uuid=requirement.id,
                requirement_id=requirement.requirement_id,
                original_description=requirement.description,
                assessment_status="unresolved",
                updated_understanding=requirement.description,
                remaining_gaps=["Confirm memory requirements."],
                clarification_question_ids=[question.id],
                evidence_ids=[evidence.id],
                assessment_confidence=0.9,
                reasoning="Memory sizing is not specified.",
            )
        ],
    )

    headers = {
        "Authorization": f"Bearer {create_access_token(member.user_id)}"
    }

    baseline_url = BASELINE_PATH.format(document_id=document.id)
    design_url = PATH.format(document_id=document.id)

    with patch.object(
        requirement_reassessor,
        "get_gemini_client",
    ) as provider:
        provider.return_value.models.generate_content.return_value.text = (
            result.model_dump_json()
        )

        with TestClient(app, headers=headers) as client:
            baseline_response = client.post(baseline_url)

            assert baseline_response.status_code == 201, (
                baseline_response.text
            )

            baseline = baseline_response.json()

            yield (
                client,
                design_url,
                baseline,
                db,
                member,
                provider,
                document,
            )


def test_generate_and_persist_solution_design(api):
    client, url, baseline, db, _, _, _ = api

    design = build_design(baseline["baseline_id"])

    with patch.object(
        solution_design_service,
        "run_solution_design_graph",
        return_value=design,
    ) as graph:
        response = client.post(
            url,
            json={"baseline_id": baseline["baseline_id"]},
        )

    assert response.status_code == 201, response.text

    body = response.json()

    assert body["baseline_id"] == baseline["baseline_id"]
    assert body["version"] == 1
    assert body["status"] == "draft"
    assert body["design"]["baseline_version"] == baseline["version"]
    assert body["design"]["executive_summary"] == (
        "Proposed enterprise solution architecture."
    )
    assert body["created_at"] is not None

    graph.assert_called_once()

    stored = db.scalar(
        select(SolutionDesign).where(
            SolutionDesign.baseline_id == baseline["baseline_id"]
        )
    )

    assert stored is not None
    assert stored.version == 1
    assert stored.design == body["design"]


def test_repeated_generation_increments_version(api):
    client, url, baseline, db, _, _, _ = api

    design = build_design(
        baseline["baseline_id"],
        baseline["version"],
    )

    with patch.object(
        solution_design_service,
        "run_solution_design_graph",
        return_value=design,
    ) as graph:
        first = client.post(
            url,
            json={"baseline_id": baseline["baseline_id"]},
        )
        second = client.post(
            url,
            json={
                "baseline_id": baseline["baseline_id"],
                "design_objectives": ["High availability"],
                "additional_constraints": ["Vendor neutral"],
            },
        )

    assert first.status_code == 201, first.text
    assert second.status_code == 201, second.text

    assert first.json()["version"] == 1
    assert second.json()["version"] == 2

    records = db.scalars(
        select(SolutionDesign)
        .where(
            SolutionDesign.baseline_id == baseline["baseline_id"]
        )
        .order_by(SolutionDesign.version)
    ).all()

    assert [record.version for record in records] == [1, 2]
    assert graph.call_count == 2


@pytest.mark.parametrize(
    "role",
    ["reviewer", "viewer"],
)
def test_read_only_roles_cannot_generate_design(api, role):
    client, url, _, db, member, _, _ = api

    member.role = role
    db.commit()

    with patch.object(
        solution_design_service,
        "run_solution_design_graph",
    ) as graph:
        response = client.post(
            url,
            json={"baseline_id": str(uuid4())},
        )

    assert response.status_code == 403
    graph.assert_not_called()


def test_anonymous_user_cannot_generate_design(api):
    client, url, _, _, _, _, _ = api

    client.headers.pop("Authorization", None)

    with patch.object(
        solution_design_service,
        "run_solution_design_graph",
    ) as graph:
        response = client.post(
            url,
            json={"baseline_id": str(uuid4())},
        )

    assert response.status_code == 401
    graph.assert_not_called()


def test_missing_document_and_baseline(api):
    client, url, baseline, db, member, _, document = api

    missing_document_url = PATH.format(
        document_id=uuid4()
    )

    assert client.post(
        missing_document_url,
        json={"baseline_id": baseline["baseline_id"]},
    ).status_code == 404

    assert client.post(
        url,
        json={"baseline_id": str(uuid4())},
    ).status_code == 404

    other_document = Document(
        project_id=member.project_id,
        uploaded_by=member.user_id,
        original_filename="other.pdf",
        storage_key=f"{uuid4()}.pdf",
        content_type="application/pdf",
        file_size_bytes=100,
        checksum_sha256="c" * 64,
    )

    db.add(other_document)
    db.commit()

    other_url = PATH.format(
        document_id=other_document.id
    )

    # A baseline belonging to another document must not be accepted.
    response = client.post(
        other_url,
        json={"baseline_id": baseline["baseline_id"]},
    )

    assert response.status_code == 404


def test_invalid_request_payload(api):
    client, url, baseline, _, _, _, _ = api

    invalid_requests = [
        {},
        {"baseline_id": "not-a-uuid"},
        {
            "baseline_id": baseline["baseline_id"],
            "unexpected_field": "not allowed",
        },
        {
            "baseline_id": baseline["baseline_id"],
            "design_objectives": ["objective"] * 21,
        },
        {
            "baseline_id": baseline["baseline_id"],
            "additional_constraints": ["constraint"] * 51,
        },
    ]

    with patch.object(
        solution_design_service,
        "run_solution_design_graph",
    ) as graph:
        for payload in invalid_requests:
            response = client.post(url, json=payload)
            assert response.status_code == 422

    graph.assert_not_called()


@pytest.mark.parametrize(
    "error, expected_status",
    [
        (
            TransientSolutionDesignError(
                status_code=503,
                retry_after=None,
            ),
            503,
        ),
        (
            SolutionDesignGenerationError("private provider details"),
            502,
        ),
    ],
)
def test_safe_generation_failure_mapping(
    api,
    error,
    expected_status,
):
    client, url, baseline, _, _, _, _ = api

    with patch.object(
        solution_design_service,
        "run_solution_design_graph",
        side_effect=error,
    ):
        response = client.post(
            url,
            json={"baseline_id": baseline["baseline_id"]},
        )

    assert response.status_code == expected_status
    assert "private provider details" not in response.text


def test_swagger_contract():
    with TestClient(app) as client:
        assert client.get("/docs").status_code == 200

        paths = client.get("/openapi.json").json()["paths"]

    assert PATH in paths
    assert set(paths[PATH]) == {"post"}

    operation = paths[PATH]["post"]

    assert operation["security"]
    assert "requestBody" in operation

    request_schema = operation["requestBody"]["content"][
        "application/json"
    ]["schema"]

    assert request_schema["$ref"].endswith(
        "/SolutionDesignRequest"
    )

    responses = operation["responses"]

    assert {"201", "403", "404", "422", "502", "503", "500"} <= (
        responses.keys()
    )

    response_schema = responses["201"]["content"][
        "application/json"
    ]["schema"]

    assert response_schema["$ref"].endswith(
        "/SolutionDesignResponse"
    )

def test_concurrent_generation_allocates_unique_versions(api):
    _, _, baseline, db, _, _, _ = api

    baseline_id = baseline["baseline_id"]
    baseline_version = baseline["version"]

    generation_barrier = Barrier(2)

    def generate_design(**kwargs):
        generation_barrier.wait(timeout=15)

        return build_design(
            baseline_id=baseline_id,
            baseline_version=baseline_version,
        )

    def create_design():
        return solution_design_service.create_solution_design(
            baseline_id=UUID(baseline_id),
        )

    with patch.object(
        solution_design_service,
        "run_solution_design_graph",
        side_effect=generate_design,
    ):
        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = [
                executor.submit(create_design)
                for _ in range(2)
            ]

            records = [
                future.result(timeout=30)
                for future in futures
            ]

    versions = sorted(record.version for record in records)

    assert versions == [1, 2]

    db.expire_all()

    stored_versions = db.scalars(
        select(SolutionDesign.version)
        .where(SolutionDesign.baseline_id == baseline_id)
        .order_by(SolutionDesign.version)
    ).all()

    assert stored_versions == [1, 2]