import ast
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest
from google.genai.errors import APIError

from app.ai.services import requirement_reassessor as service
from app.schemas.requirement_reassessment import RequirementReassessmentResult


@pytest.fixture(autouse=True)
def gemini(monkeypatch):
    monkeypatch.setattr(service, 'sleep', Mock())
    client = Mock()
    monkeypatch.setattr(service, "get_gemini_client", Mock(return_value=client))
    monkeypatch.setattr(service, "get_gemini_model", lambda: "mock-model")
    return client.models.generate_content


def requirement(code="REQ-001"):
    return {
        "requirement_uuid": str(uuid4()),
        "requirement_id": code,
        "description": "Minimize migration disruption.",
        "evidence": [{"evidence_id": str(uuid4()), "quoted_text": "Minimize disruption."}],
        "questions": [{
            "question_id": str(uuid4()),
            "question": "What outage is permitted?",
            "source": "agent",
            "answers": [
                {"answer_id": str(uuid4()), "source": "architect", "answer": "60 minutes"},
                {"answer_id": str(uuid4()), "source": "customer", "answer": "30 minutes"},
            ],
        }],
    }


def assessment(item, status="conflicting"):
    questions = item["questions"]
    refs = [
        dict(answer_id=a["answer_id"], question_id=q["question_id"], source=a["source"])
        for q in questions for a in q["answers"]
    ]
    conflicts = []
    if status == "conflicting":
        conflicts.append({
            "description": "The estimate exceeds the outage limit.",
            "answer_ids": [a["answer_id"] for a in refs],
            "evidence_ids": [],
        })
    return {
        "requirement_uuid": item["requirement_uuid"],
        "requirement_id": item["requirement_id"],
        "original_description": item["description"],
        "assessment_status": status,
        "updated_understanding": "Customer permits 30 minutes.",
        "remaining_gaps": ["Which services?"] if status.endswith("unresolved")
        or status == "partially_resolved" else [],
        "conflicts": conflicts,
        "clarification_question_ids": [q["question_id"] for q in questions],
        "supporting_answers": refs,
        "evidence_ids": [e["evidence_id"] for e in item["evidence"]],
        "assessment_confidence": 0.9,
        "reasoning": "Customer confirmed the limit.",
    }


def response(document_id, *items):
    counts = dict(resolved=0, partially_resolved=0, unresolved=0, conflicting=0)
    for item in items:
        status = item.get("assessment_status")
        if status in counts:
            counts[status] += 1
    return SimpleNamespace(text=json.dumps({
        "document_id": str(document_id),
        "total_requirements_assessed": len(items),
        "summary": counts,
        "assessments": items,
    }))


@pytest.mark.parametrize("status", ["resolved", "partially_resolved", "unresolved", "conflicting"])
def test_structured_response_and_history(gemini, status):
    doc, item = uuid4(), requirement()
    gemini.return_value = response(doc, assessment(item, status))
    result = service.reassess_requirements(doc, [item])
    assert isinstance(result, RequirementReassessmentResult)
    assert result.assessments[0].assessment_status == status
    assert getattr(result.summary, status) == 1
    request = gemini.call_args.kwargs
    assert request["model"] == "mock-model"
    config = request["config"]
    assert config.response_mime_type == "application/json"
    assert config.response_json_schema == RequirementReassessmentResult.model_json_schema()
    assert config.system_instruction == service.REQUIREMENT_REASSESSMENT_SYSTEM_PROMPT
    data = json.loads(request["contents"].split("REQUIREMENT CONTEXT:\n")[1])
    assert data["requirements"][0]["questions"][0]["answers"] == item["questions"][0]["answers"]


def test_empty_document(gemini):
    result = service.reassess_requirements(uuid4(), [])
    assert result.total_requirements_assessed == 0
    service.get_gemini_client.assert_not_called()


@pytest.mark.parametrize("text", [None, "", "  ", "{bad", "{}", "[]"])
def test_invalid_response(gemini, text):
    gemini.return_value = SimpleNamespace(text=text)
    with pytest.raises(service.RequirementReassessmentError):
        service.reassess_requirements(uuid4(), [requirement()])


@pytest.mark.parametrize("change", [
    lambda a: a.pop("reasoning"),
    lambda a: a.update(assessment_confidence=1.2),
    lambda a: a.update(assessment_status="draft"),
    lambda a: a.update(requirement_uuid=str(uuid4())),
    lambda a: a.update(requirement_id="WRONG"),
    lambda a: a.update(original_description="Rewritten description"),
    lambda a: a.update(clarification_question_ids=[]),
    lambda a: a.update(evidence_ids=[str(uuid4())]),
    lambda a: a["supporting_answers"][0].update(source="customer"),
    lambda a: a["supporting_answers"][0].update(question_id=str(uuid4())),
    lambda a: a["supporting_answers"][0].update(answer_id=str(uuid4())),
    lambda a: a.update(conflicts=[]),
    lambda a: a["conflicts"][0].update(description=" "),
    lambda a: a["conflicts"][0].update(answer_ids=[]),
    lambda a: a["conflicts"][0].update(answer_ids=[str(uuid4())]),
    lambda a: a["conflicts"][0].update(evidence_ids=[str(uuid4())]),
])
def test_reject_invalid_or_ungrounded_assessment(gemini, change):
    doc, item = uuid4(), requirement()
    candidate = assessment(item)
    change(candidate)
    gemini.return_value = response(doc, candidate)
    with pytest.raises(service.RequirementReassessmentError):
        service.reassess_requirements(doc, [item])


@pytest.mark.parametrize("case", ["duplicate", "missing", "other_document", "swapped_evidence"])
def test_batch_integrity(gemini, case):
    doc = uuid4()
    items = [requirement("A"), requirement("B")]
    a, b = map(assessment, items)
    if case == "swapped_evidence":
        a["evidence_ids"] = b["evidence_ids"]
    rows = {"duplicate": [a, a], "missing": [a]}.get(case, [a, b])
    gemini.return_value = response(uuid4() if case == "other_document" else doc, *rows)
    with pytest.raises(service.RequirementReassessmentError):
        service.reassess_requirements(doc, items)


@pytest.mark.parametrize("code", [429, 500, 503, 400])
def test_provider_errors(gemini, code, caplog):
    gemini.side_effect = APIError(code, {"error": {"message": "private-key"}})
    with pytest.raises(service.RequirementReassessmentError) as error:
        service.reassess_requirements(uuid4(), [requirement()])
    if code == 400:
        assert type(error.value) is service.RequirementReassessmentError
    else:
        assert isinstance(error.value, service.TransientRequirementReassessmentError)
        assert error.value.status_code == code
    assert "private-key" not in str(error.value) + caplog.text
    assert gemini.call_count == (1 if code == 400 else 3)


@pytest.mark.parametrize("failure", [TimeoutError, RuntimeError])
def test_unexpected_failure_is_sanitized(gemini, failure, caplog):
    gemini.side_effect = failure("confidential document")
    with pytest.raises(service.RequirementReassessmentError) as caught:
        service.reassess_requirements(uuid4(), [requirement()])
    assert "confidential document" not in str(caught.value) + caplog.text
    assert caught.value.__suppress_context__
    assert isinstance(caught.value, service.TransientRequirementReassessmentError) == (
        failure is TimeoutError
    )


def test_combined_batches_restore_input_order(gemini, monkeypatch):
    monkeypatch.setattr(service, "MAX_BATCH_REQUIREMENTS", 2)
    doc = uuid4()
    items = [requirement(code) for code in ("A", "B", "C")]
    items[2]["questions"] = []
    gemini.side_effect = [
        response(doc, assessment(items[1]), assessment(items[0])),
        response(doc, assessment(items[2], "resolved")),
    ]
    result = service.reassess_requirements(doc, items)
    assert [a.requirement_id for a in result.assessments] == ["A", "B", "C"]
    assert result.summary.conflicting == 2
    assert result.summary.resolved == 1
    assert gemini.call_count == 2


def test_character_limit_keeps_history_together(gemini):
    doc = uuid4()
    items = [requirement("A"), requirement("B")]
    for item in items:
        item["evidence"][0]["quoted_text"] = "x" * (service.MAX_BATCH_CHARACTERS // 2)
    gemini.side_effect = [response(doc, assessment(item)) for item in items]
    service.reassess_requirements(doc, items)
    assert gemini.call_count == 2
    for call, item in zip(gemini.call_args_list, items):
        text = call.kwargs["contents"]
        assert len(text) + len(call.kwargs["config"].system_instruction) <= service.MAX_BATCH_CHARACTERS
        for answer in item["questions"][0]["answers"]:
            assert answer["answer_id"] in text


@pytest.mark.parametrize("case", ["oversize", "requirement_uuid", "requirement_id"])
def test_invalid_later_input_fails_before_calls(gemini, case):
    first, second = requirement("A"), requirement("B")
    if case == "oversize":
        second["questions"][0]["answers"][0]["answer"] = "x" * service.MAX_BATCH_CHARACTERS
    else:
        second[case] = first[case]
    with pytest.raises(service.RequirementReassessmentError):
        service.reassess_requirements(uuid4(), [first, second])
    gemini.assert_not_called()


def test_service_has_no_database_or_web_imports():
    tree = ast.parse(Path(service.__file__).read_text(encoding="utf-8-sig"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert not node.module.startswith(("sqlalchemy", "fastapi", "app.database", "app.models"))


@pytest.mark.parametrize("has_answer", [True, False])
def test_partial_resolution_requires_cited_progress(gemini, has_answer):
    doc, item = uuid4(), requirement()
    if not has_answer:
        item["questions"][0]["answers"] = []
    candidate = assessment(item, "partially_resolved")
    candidate["supporting_answers"] = []
    gemini.return_value = response(doc, candidate)
    with pytest.raises(service.RequirementReassessmentError, match="supporting clarification"):
        service.reassess_requirements(doc, [item])


@pytest.mark.parametrize("failure", [
    APIError(503, {"error": {"message": "private"}}),
    APIError(429, {"error": {"details": [{"retryDelay": "6.1s"}]}}),
    TimeoutError("private"),
    service.RemoteProtocolError("private"),
])
def test_only_failed_batch_retried(gemini, monkeypatch, failure, caplog):
    monkeypatch.setattr(service, "MAX_BATCH_REQUIREMENTS", 1)
    doc = uuid4()
    first, second = requirement("A"), requirement("B")
    gemini.side_effect = [
        response(doc, assessment(first)), failure, response(doc, assessment(second))
    ]
    result = service.reassess_requirements(doc, [first, second])
    assert result.total_requirements_assessed == 2
    a, b, retry = gemini.call_args_list
    assert a.kwargs["contents"] != b.kwargs["contents"] == retry.kwargs["contents"]
    options = retry.kwargs["config"].http_options
    assert options.retry_options.attempts == 1 and options.timeout == 45000
    service.sleep.assert_called_once()
    if getattr(failure, "code", None) == 429:
        service.sleep.assert_called_once_with(7)
    assert "batch=2" in caplog.text
    assert "private" not in caplog.text and first["description"] not in caplog.text


def test_long_provider_delay_returns_without_early_retry(gemini):
    error = APIError(429, {"error": {"message": "private"}})
    error.response = SimpleNamespace(headers={"Retry-After": "120"})
    gemini.side_effect = error
    with pytest.raises(service.TransientRequirementReassessmentError) as caught:
        service.reassess_requirements(uuid4(), [requirement()])
    assert caught.value.retry_after == 120
    gemini.assert_called_once()
    service.sleep.assert_not_called()


def test_bounded_exponential_backoff(gemini):
    gemini.side_effect = APIError(503, {"error": {"message": "busy"}})
    with pytest.raises(service.TransientRequirementReassessmentError):
        service.reassess_requirements(uuid4(), [requirement()])
    assert gemini.call_count == 3
    first, second = service.sleep.call_args_list
    assert 2 <= first.args[0] <= 3
    assert 4 <= second.args[0] <= 5


def test_long_fallback_timeout_is_not_replayed(gemini, monkeypatch):
    monkeypatch.setattr(service, "monotonic", Mock(side_effect=[0, 179]))
    gemini.side_effect = APIError(504, {"error": {"message": "deadline"}})
    with pytest.raises(service.TransientRequirementReassessmentError):
        service.reassess_requirements(uuid4(), [requirement()], model_name="gemini-3.8-flash")
    gemini.assert_called_once()
    options = gemini.call_args.kwargs["config"]
    assert options.http_options.timeout == 180000
    assert options.thinking_config.thinking_level.value == "LOW"
    service.sleep.assert_not_called()


@pytest.mark.parametrize("code,hint", [(429, None), (503, 120)])
def test_no_failover_on_rate_limit_or_explicit_wait(code, hint, monkeypatch):
    monkeypatch.setattr(service.get_settings(), "GEMINI_REASSESSMENT_FALLBACK_MODEL", "other")
    failure = service.TransientRequirementReassessmentError(code, hint)
    assert service.reassessment_fallback("primary", failure) is None
