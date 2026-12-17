
from uuid import uuid4

from app.services.requirement_review_service import review_requirements


def make_requirement(
    requirement_id: str,
    description: str,
    domain: str,
    confidence: float = 1.0,
):
    from types import SimpleNamespace

    return SimpleNamespace(
        requirement_id=requirement_id,
        description=description,
        domain=domain,
        confidence=confidence,
        clarification_required=False,
        clarification_reason=None,
    )


def test_sample_rfp_has_only_three_cross_cutting_findings():
    requirements = [
        make_requirement(
            "REQ-002",
            "The compute solution must provide a minimum of 20% "
            "available CPU capacity after the planned production "
            "workload is deployed.",
            "compute",
        ),
        make_requirement(
            "REQ-003",
            "The virtualization platform must support live migration "
            "of running virtual machines between cluster hosts "
            "without planned application downtime.",
            "virtualization",
        ),
        make_requirement(
            "REQ-012",
            "Data transferred between the primary site and disaster "
            "recovery site must be encrypted in transit using "
            "industry-standard encryption.",
            "security",
        ),
        make_requirement(
            "REQ-013",
            "The solution must provide centralized monitoring for "
            "compute, storage, network, and backup components.",
            "other",
        ),
        make_requirement(
            "REQ-014",
            "The production infrastructure service must achieve a "
            "monthly availability target of at least 99.9%, "
            "excluding approved maintenance windows.",
            "other",
        ),
        make_requirement(
            "REQ-020",
            "The monitoring platform should provide configurable "
            "alerts and exportable operational reports.",
            "other",
        ),
    ]

    result = review_requirements(uuid4(), requirements)

    assert result.total_requirements_reviewed == 6
    assert result.total_findings == 3

    findings = {
        finding.requirement_id: finding
        for finding in result.findings
    }

    assert set(findings) == {"REQ-013", "REQ-014", "REQ-020"}

    assert findings["REQ-013"].suggested_category == "monitoring"
    assert findings["REQ-014"].suggested_category == "availability"
    assert findings["REQ-020"].suggested_category == "monitoring"

    assert findings["REQ-013"].suggested_domain is None
    assert findings["REQ-014"].suggested_domain is None
    assert findings["REQ-020"].suggested_domain is None


def test_sample_rfp_percentage_requirements_are_not_flagged():
    requirements = [
        make_requirement(
            "REQ-002",
            "The compute solution must provide a minimum of 20% "
            "available CPU capacity.",
            "compute",
        ),
        make_requirement(
            "REQ-014",
            "The production infrastructure must achieve a monthly "
            "availability target of at least 99.9%.",
            "other",
        ),
    ]

    result = review_requirements(uuid4(), requirements)

    measurement_findings = [
        finding
        for finding in result.findings
        if finding.category == "missing_measurable_value"
    ]

    assert measurement_findings == []
