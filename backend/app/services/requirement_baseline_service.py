from collections import Counter
from uuid import UUID

from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.exc import DBAPIError, SQLAlchemyError
from sqlalchemy.orm import Session

from app.ai.gemini_client import get_gemini_model
from app.ai.services.requirement_reassessor import (
    RequirementReassessmentError,
    TransientRequirementReassessmentError,
    reassess_requirements,
    reassessment_fallback,
)
from app.database.session import SessionLocal
from app.models.clarification_answer import ClarificationAnswer
from app.models.clarification_question import ClarificationQuestion
from app.models.clarification_question_evidence import ClarificationQuestionEvidence
from app.models.document import Document
from app.models.document_extracted_block import DocumentExtractedBlock
from app.models.requirement import Requirement, RequirementEvidence
from app.models.requirement_baseline import RequirementBaseline
from app.schemas.requirement_baseline import (
    BaselineEvidence,
    BaselineQuestion,
    BaselineRequirement,
    RequirementBaselineSnapshot,
)
from app.schemas.requirement_reassessment import AssessmentSummary, RequirementReassessmentResult
from app.services.requirement_context_service import (
    ReassessmentContextError,
    ReassessmentDocumentNotFoundError,
    ReassessmentNotReadyError,
    RequirementContext,
    compute_context_hash,
    is_baseline_current,
    load_requirement_context,
)


SCHEMA_VERSION = "1.0.0"
MAX_INSERT_ATTEMPTS = 3


class BaselineValidationError(Exception):
    """The assessment does not match the trusted source context."""


class StaleBaselineContextError(Exception):
    """The document changed while its requirements were being assessed."""


class BaselinePersistenceError(Exception):
    """A new baseline version could not be committed."""


def _build_snapshot(
    context: RequirementContext,
    result: RequirementReassessmentResult,
    context_hash: str,
    model_name: str,
) -> RequirementBaselineSnapshot:
    assessments = {a.requirement_uuid: a for a in result.assessments}
    originals = {r.requirement_uuid: r.description for r in context.requirements}
    if (
        result.document_id != context.document_id
        or len(assessments) != len(result.assessments)
        or assessments.keys() != originals.keys()
    ):
        raise BaselineValidationError("Assessment coverage differs from the document.")

    requirements = []
    for source in context.requirements:
        assessment = assessments[source.requirement_uuid]
        if assessment.requirement_id != source.requirement_id or not assessment.evidence_ids:
            raise BaselineValidationError("Invalid requirement identifier or missing evidence.")

        # Only assessment fields come from Gemini. Attach the entire original history,
        # including unanswered questions and answers not cited in the assessment.
        requirements.append(BaselineRequirement(
            **assessment.model_dump(),
            domain=source.domain,
            requirement_type=source.requirement_type,
            priority=source.priority,
            extraction_confidence=source.confidence,
            evidence=[e.model_dump(include=set(BaselineEvidence.model_fields)) for e in source.evidence],
            questions=[q.model_dump(include=set(BaselineQuestion.model_fields)) for q in source.questions],
            design_eligible=(
                assessment.assessment_status == "resolved"
                and not assessment.remaining_gaps
                and not assessment.conflicts
                and bool(assessment.evidence_ids)
            ),
        ))

    total = len(requirements)
    eligible = sum(r.design_eligible for r in requirements)
    counts = Counter(r.assessment_status for r in requirements)
    return RequirementBaselineSnapshot.model_validate(
        {
            "schema_version": SCHEMA_VERSION,
            "document_id": context.document_id,
            "model_name": model_name,
            "context_hash": context_hash,
            "requirements": requirements,
            "summary": {
                **{name: counts[name] for name in AssessmentSummary.model_fields},
                "total_requirements": total,
                "design_eligible": eligible,
                "requires_attention": total - eligible,
                "design_eligibility_percentage": round(100 * eligible / total, 2),
            },
        },
        context={"original_descriptions": originals},
    )


def _lock_sources(db: Session, document_id: UUID) -> None:
    # Serialize creators on the document before reading the latest version.
    # Lock parent rows before children so FK checks also block new child inserts.
    locked = db.scalar(select(Document.id).where(Document.id == document_id).with_for_update())
    if locked is None:
        raise ReassessmentDocumentNotFoundError("Document not found.")

    requirements = select(Requirement.id).where(Requirement.document_id == document_id)
    questions = select(ClarificationQuestion.id).where(
        ClarificationQuestion.document_id == document_id
    )
    for statement in (
        requirements,
        questions,
        select(RequirementEvidence.id).where(RequirementEvidence.requirement_id.in_(requirements)),
        select(ClarificationQuestionEvidence.id).where(
            ClarificationQuestionEvidence.question_id.in_(questions)
        ),
        select(ClarificationAnswer.id).where(ClarificationAnswer.question_id.in_(questions)),
        select(DocumentExtractedBlock.id).where(
            DocumentExtractedBlock.id.in_(
                select(RequirementEvidence.block_id).where(
                    RequirementEvidence.requirement_id.in_(requirements)
                )
            )
        ),
    ):
        db.execute(statement.order_by(statement.selected_columns.id).with_for_update()).all()


def _insert_version(db: Session, snapshot: RequirementBaselineSnapshot) -> RequirementBaseline:
    document_id = snapshot.document_id
    _lock_sources(db, document_id)
    latest = db.scalar(
        select(RequirementBaseline.version)
        .where(RequirementBaseline.document_id == document_id)
        .order_by(RequirementBaseline.version.desc())
        .limit(1)
    )
    try:
        current = load_requirement_context(db, document_id=document_id)
        current_hash = compute_context_hash(current)
    except (ReassessmentNotReadyError, ReassessmentContextError):
        raise StaleBaselineContextError("Source context is no longer available.") from None
    if not is_baseline_current(snapshot.context_hash, current_hash):
        raise StaleBaselineContextError("Source context changed during reassessment.")

    record = RequirementBaseline(
        document_id=document_id,
        version=(latest or 0) + 1,
        schema_version=snapshot.schema_version,
        model_name=snapshot.model_name,
        context_hash=snapshot.context_hash,
        snapshot=snapshot.model_dump(mode="json"),
    )
    db.add(record)
    db.flush()
    return record


def _retryable(error: DBAPIError) -> bool:
    code = getattr(error.orig, "sqlstate", None)
    constraint = getattr(getattr(error.orig, "diag", None), "constraint_name", None)
    return code in {"40001", "40P01"} or (
        code == "23505" and constraint == "uq_requirement_baselines_document_version"
    )


def create_requirement_baseline(*, document_id: UUID) -> RequirementBaseline:
    """Create one version from committed sources using two short, owned sessions."""
    with SessionLocal() as db:
        context = load_requirement_context(db, document_id=document_id)
    digest = compute_context_hash(context)
    model_name = get_gemini_model()
    inputs = [r.model_dump() for r in context.requirements]
    try:
        try:
            result = reassess_requirements(
                document_id=document_id, requirements=inputs, model_name=model_name
            )
        except TransientRequirementReassessmentError as exc:
            fallback = reassessment_fallback(model_name, exc)
            if fallback is None:
                raise
            # A snapshot records one model. Restart the assessment, never the insert.
            model_name = fallback
            result = reassess_requirements(
                document_id=document_id, requirements=inputs, model_name=model_name
            )
    except TransientRequirementReassessmentError as exc:
        raise TransientRequirementReassessmentError(exc.status_code, exc.retry_after) from None
    except RequirementReassessmentError:
        raise RequirementReassessmentError("Baseline reassessment failed.") from None

    try:
        snapshot = _build_snapshot(context, result, digest, model_name)
    except ValidationError:
        raise BaselineValidationError("Invalid baseline snapshot.") from None

    for attempt in range(MAX_INSERT_ATTEMPTS):
        try:
            # sessionmaker.begin rolls back on failure. The project session factory
            # keeps server-generated fields accessible after a successful commit.
            with SessionLocal.begin() as db:
                record = _insert_version(db, snapshot)
            return record
        except DBAPIError as exc:
            if not _retryable(exc) or attempt + 1 == MAX_INSERT_ATTEMPTS:
                break
        except SQLAlchemyError:
            break
    raise BaselinePersistenceError("Could not persist a new baseline version.")
