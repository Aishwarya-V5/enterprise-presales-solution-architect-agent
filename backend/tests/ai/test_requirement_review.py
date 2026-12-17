
from types import SimpleNamespace
from uuid import uuid4

from app.services.requirement_review_service import review_requirements


def make_requirement(**overrides):
    values = {
        "requirement_id": "REQ-001",
        "description": (
            "The infrastructure must provide high availability."
        ),
        "domain": "other",
        "confidence": 0.95,
        "clarification_required": False,
        "clarification_reason": None,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_detects_vague_requirement():
    requirement = make_requirement()

    result = review_requirements(
        uuid4(),
        [requirement],
    )

    categories = {finding.category for finding in result.findings}

    assert "ambiguity" in categories


def test_detects_missing_measurable_value():
    requirement = make_requirement(
        description="The solution must achieve a minimum availability target.",
        domain="other",
    )

    result = review_requirements(uuid4(), [requirement])

    categories = {finding.category for finding in result.findings}

    assert "missing_measurable_value" in categories


def test_detects_potential_domain_mismatch():
    requirement = make_requirement(
        description=(
            "The monitoring platform must provide configurable alerts."
        ),
        domain="other",
    )

    result = review_requirements(uuid4(), [requirement])

    finding = next(
        finding
        for finding in result.findings
        if finding.category == "domain_mismatch"
    )

    assert finding.suggested_domain is None
    assert finding.suggested_category == "monitoring"


def test_detects_low_confidence():
    requirement = make_requirement(confidence=0.55)

    result = review_requirements(uuid4(), [requirement])

    categories = {finding.category for finding in result.findings}

    assert "low_confidence" in categories


def test_detects_existing_clarification_flag():
    requirement = make_requirement(
        clarification_required=True,
        clarification_reason="Availability target is unspecified.",
    )

    result = review_requirements(uuid4(), [requirement])

    categories = {finding.category for finding in result.findings}

    assert "clarification_required" in categories


def test_clean_requirement_has_no_findings():
    requirement = make_requirement(
        description=(
            "The platform must support at least 500 production "
            "virtual machines."
        ),
        domain="compute",
        confidence=0.98,
    )

    result = review_requirements(uuid4(), [requirement])

    assert result.total_findings == 0


def test_empty_requirement_list():
    result = review_requirements(uuid4(), [])

    assert result.total_requirements_reviewed == 0
    assert result.total_findings == 0
