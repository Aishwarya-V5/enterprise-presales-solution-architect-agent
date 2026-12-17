
import re
from collections.abc import Sequence
from uuid import UUID

from app.models.requirement import Requirement
from app.schemas.requirement_review import (
    RequirementReviewFinding,
    RequirementReviewResult,
)

VAGUE_PHRASES = (
    "high availability",
    "sufficient capacity",
    "adequate performance",
    "as required",
    "industry standard",
    "appropriate security",
    "fast response",
    "seamless integration",
    "robust solution",
    "high performance",
)

# Recognize numeric values with units, percentages, or domain-specific
# quantities such as virtual machines.
MEASURABLE_INDICATORS = re.compile(
    r"""
    \b\d+(?:\.\d+)?\s*
    (?:
        % |
        (?:production\s+)?virtual\s+machines? |
        vms? |
        tbps | gbps | mbps | kbps |
        tb | gb | mb | kb |
        seconds? | minutes? | hours? | days? |
        months? | years? |
        users? | iops |
        cores? | cpus? | nodes? | sites?
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Only suggest domains that exist in RequirementDomain.
# Monitoring and availability are not separate domains in the
# current taxonomy, so they are deliberately excluded.
DOMAIN_HINTS: dict[str, tuple[str, ...]] = {
    "virtualization": (
        "virtualization platform",
        "live migration",
        "hypervisor",
        "virtual machine migration",
    ),
    "network": (
        "network connectivity",
        "core switching",
        "switching",
        "bandwidth",
        "latency",
        "network segmentation",
        "physical link",
    ),
    "storage": (
        "storage capacity",
        "usable capacity",
        "deduplication",
        "multipath",
        "storage controllers",
    ),
    "backup_dr": (
        "backup copies",
        "backup solution",
        "backup retention",
        "recovery point objective",
        "recovery time objective",
        "disaster recovery solution",
        "immutable backup",
    ),
    "security": (
        "encryption",
        "encrypted in transit",
        "multi-factor authentication",
        "authentication",
        "access control",
        "ransomware protection",
    ),
    "compute": (
        "cpu capacity",
        "compute platform",
        "production virtual machines",
        "automated workload placement",
    ),
}
CROSS_CUTTING_HINTS = {
    "monitoring": (
        "monitoring",
        "alerts",
        "alerting",
        "operational reports",
        "telemetry",
    ),
    "availability": (
        "availability target",
        "service availability",
        "uptime",
    ),
}

def _contains_measurement(description: str) -> bool:
    return bool(MEASURABLE_INDICATORS.search(description))


def _suggest_domain(description: str) -> str | None:
    normalized = description.lower()

    matches = [
        domain
        for domain, keywords in DOMAIN_HINTS.items()
        if any(keyword in normalized for keyword in keywords)
    ]

    # Ambiguous descriptions should not trigger an automatic
    # domain mismatch finding.
    if len(matches) != 1:
        return None

    return matches[0]


def review_requirements(
    document_id: UUID,
    requirements: Sequence[Requirement],
) -> RequirementReviewResult:
    """Run deterministic, non-mutating quality checks."""

    findings: list[RequirementReviewFinding] = []

    for requirement in requirements:
        description = requirement.description.strip()
        normalized = description.lower()

        def add_finding(
            category: str,
            severity: str,
            message: str,
            recommendation: str,
            suggested_domain: str | None = None,
            suggested_category: str | None = None,
        ) -> None:
            findings.append(
                RequirementReviewFinding(
                    requirement_id=requirement.requirement_id,
                    category=category,
                    severity=severity,
                    message=message,
                    recommendation=recommendation,
                    suggested_domain=suggested_domain,
                    suggested_category=suggested_category,
                )
            )

        # 1. Ambiguous or vague wording.
        matched_phrases = [
            phrase
            for phrase in VAGUE_PHRASES
            if phrase in normalized
        ]

        if matched_phrases:
            add_finding(
                category="ambiguity",
                severity="medium",
                message=(
                    "Requirement contains vague wording: "
                    + ", ".join(matched_phrases)
                ),
                recommendation=(
                    "Ask the customer to define measurable acceptance "
                    "criteria and expected outcomes."
                ),
            )

        # 2. Missing measurable values.
        measurement_expected = any(
            phrase in normalized
            for phrase in (
                "minimum",
                "maximum",
                "at least",
                "no more than",
                "within",
                "target",
                "threshold",
                "capacity",
                "performance",
                "availability",
                "recovery point objective",
                "recovery time objective",
            )
        )

        if (
            measurement_expected
            and not _contains_measurement(description)
        ):
            add_finding(
                category="missing_measurable_value",
                severity="high",
                message=(
                    "Requirement appears to need a measurable value, "
                    "but no numeric value or unit was detected."
                ),
                recommendation=(
                    "Request a specific target, threshold, unit, "
                    "and measurement period."
                ),
            )

        # 3. Conservative domain mismatch detection.
        suggested_domain = _suggest_domain(description)

        if (
            suggested_domain is not None
            and requirement.domain != suggested_domain
        ):
            add_finding(
                category="domain_mismatch",
                severity="medium",
                message=(
                    f"Description suggests domain '{suggested_domain}', "
                    f"but extracted domain is '{requirement.domain}'."
                ),
                recommendation=(
                    "Ask an architect to verify the domain classification. "
                    "This is a suggestion, not an automatic correction."
                ),
                suggested_domain=suggested_domain,
            )

        # 4. Detect cross-cutting categories.
        # These are not valid RequirementDomain values.
        if requirement.domain == "other":
            for cross_category, keywords in CROSS_CUTTING_HINTS.items():
                if any(keyword in normalized for keyword in keywords):
                    add_finding(
                        category="domain_mismatch",
                        severity="medium",
                        message=(
                            f"Requirement appears related to the "
                            f"cross-cutting category '{cross_category}', "
                            "but is currently classified as 'other'."
                        ),
                        recommendation=(
                            "Ask an architect whether this requirement should "
                            "be represented as a dedicated category or mapped "
                            "to an existing domain."
                        ),
                        suggested_category=cross_category,
                    )
                    break

        # 4. Low extraction confidence.
        if requirement.confidence < 0.70:
            add_finding(
                category="low_confidence",
                severity="high",
                message=(
                    f"Extraction confidence is "
                    f"{requirement.confidence:.2f}, below 0.70."
                ),
                recommendation=(
                    "Review the original source wording and confirm "
                    "the extracted interpretation."
                ),
            )

        # 5. Existing clarification flag.
        if requirement.clarification_required:
            add_finding(
                category="clarification_required",
                severity="high",
                message=(
                    requirement.clarification_reason
                    or "This requirement is marked for clarification."
                ),
                recommendation=(
                    "Prepare a customer clarification question "
                    "and obtain architect approval."
                ),
            )

    return RequirementReviewResult(
        document_id=document_id,
        total_requirements_reviewed=len(requirements),
        total_findings=len(findings),
        findings=findings,
    )
