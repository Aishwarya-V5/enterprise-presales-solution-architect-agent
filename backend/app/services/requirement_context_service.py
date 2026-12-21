import hashlib
import json
from datetime import UTC, datetime
from typing import Self
from uuid import UUID

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    ValidationError,
    model_validator,
)
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.ingestion.schemas import BlockType
from app.models.clarification_answer import ClarificationAnswer
from app.models.clarification_question import ClarificationQuestion
from app.models.clarification_question_evidence import ClarificationQuestionEvidence
from app.models.document import Document
from app.models.document_extracted_block import DocumentExtractedBlock
from app.models.requirement import Requirement, RequirementEvidence
from app.schemas.clarifications import ClarificationStatus
from app.schemas.requirement_baseline import BaselineEvidence, BaselineQuestion, ContextHash
from app.schemas.requirement_reassessment import NonBlankText
from app.schemas.requirements import RequirementDomain, RequirementPriority, RequirementType


class ReassessmentDocumentNotFoundError(Exception):
    """The requested document does not exist."""


class ReassessmentNotReadyError(Exception):
    """Requirement extraction is incomplete."""


class ReassessmentContextError(Exception):
    """Stored records cannot form a trustworthy assessment context."""


def _load_requirements(
    db: Session, document_id: UUID, *, metadata: bool
) -> dict[UUID, dict]:
    rows = db.execute(
        select(
            Requirement.id.label("requirement_uuid"),
            Requirement.requirement_id,
            Requirement.description,
            Requirement.domain,
            Requirement.requirement_type,
            Requirement.priority,
            Requirement.confidence,
            Requirement.clarification_required,
            Requirement.clarification_reason,
            Requirement.created_at,
        )
        .where(Requirement.document_id == document_id)
        .order_by(Requirement.requirement_id)
    )
    items = {}
    for row in rows.mappings():
        if not row["description"].strip() or not row["requirement_id"].strip():
            raise ReassessmentContextError("Incomplete requirement.")
        item = dict(row, evidence=[], questions=[])
        if not metadata:
            item.pop("created_at")
        items[row["requirement_uuid"]] = item
    if not items:
        return items

    evidence = db.execute(
        select(
            RequirementEvidence.requirement_id,
            RequirementEvidence.id,
            RequirementEvidence.block_id,
            RequirementEvidence.block_sequence,
            RequirementEvidence.quoted_text,
            DocumentExtractedBlock.document_id,
            DocumentExtractedBlock.sequence,
            DocumentExtractedBlock.content,
            DocumentExtractedBlock.source_location,
            DocumentExtractedBlock.block_type,
            RequirementEvidence.created_at,
        )
        .join(Requirement, Requirement.id == RequirementEvidence.requirement_id)
        .outerjoin(DocumentExtractedBlock, DocumentExtractedBlock.id == RequirementEvidence.block_id)
        .where(Requirement.document_id == document_id)
        .order_by(RequirementEvidence.block_sequence, RequirementEvidence.id)
    )
    for row in evidence:
        if (
            row.requirement_id not in items
            or row.document_id != document_id
            or row.sequence != row.block_sequence
            or not row.quoted_text.strip()
            or row.quoted_text not in row.content
        ):
            raise ReassessmentContextError("Invalid requirement evidence.")
        entry = {
            "evidence_id": row.id,
            "block_id": row.block_id,
            "block_sequence": row.block_sequence,
            "quoted_text": row.quoted_text,
        }
        if metadata:
            entry.update(
                source_location=None if row.source_location == {} else row.source_location,
                block_type=row.block_type,
                created_at=row.created_at,
            )
        items[row.requirement_id]["evidence"].append(entry)
    if any(not item["evidence"] for item in items.values()):
        raise ReassessmentContextError("Missing requirement evidence.")
    return items


def _load_clarifications(
    db: Session, document_id: UUID, items: dict[UUID, dict], *, metadata: bool
) -> None:
    rows = db.execute(
        select(
            ClarificationQuestion.id,
            ClarificationQuestion.requirement_id,
            ClarificationQuestion.question,
            ClarificationQuestion.source,
            ClarificationQuestion.reason,
            ClarificationQuestion.status,
            ClarificationQuestion.created_at,
        )
        .where(ClarificationQuestion.document_id == document_id)
        .order_by(ClarificationQuestion.created_at, ClarificationQuestion.id)
    )
    questions = {}
    for row in rows:
        if row.requirement_id not in items or not row.question.strip():
            raise ReassessmentContextError("Invalid clarification question.")
        question = {
            "question_id": row.id,
            "question": row.question,
            "source": row.source,
            "reason": row.reason,
            "status": row.status,
            "evidence_ids": [],
            "answers": [],
        }
        if metadata:
            question['created_at'] = row.created_at
        questions[row.id] = question
        items[row.requirement_id]["questions"].append(question)
    if not questions:
        return

    owners = {
        evidence["evidence_id"]: uid
        for uid, item in items.items()
        for evidence in item["evidence"]
    }
    links = db.execute(
        select(
            ClarificationQuestionEvidence.question_id,
            ClarificationQuestionEvidence.evidence_id,
            ClarificationQuestion.requirement_id,
        )
        .join(ClarificationQuestion, ClarificationQuestion.id == ClarificationQuestionEvidence.question_id)
        .where(ClarificationQuestion.document_id == document_id)
        .order_by(ClarificationQuestionEvidence.evidence_id)
    )
    for link in links:
        if link.question_id not in questions or owners.get(link.evidence_id) != link.requirement_id:
            raise ReassessmentContextError("Invalid clarification evidence link.")
        questions[link.question_id]["evidence_ids"].append(link.evidence_id)

    answers = db.execute(
        select(
            ClarificationAnswer.question_id,
            ClarificationAnswer.id,
            ClarificationAnswer.answer,
            ClarificationAnswer.source,
            ClarificationAnswer.recorded_at,
        )
        .join(ClarificationQuestion, ClarificationQuestion.id == ClarificationAnswer.question_id)
        .where(ClarificationQuestion.document_id == document_id)
        .order_by(ClarificationAnswer.recorded_at, ClarificationAnswer.id)
    )
    for row in answers:
        if row.question_id not in questions or not row.answer.strip():
            raise ReassessmentContextError("Invalid clarification answer.")
        answer = {
            "answer_id": row.id,
            "answer": row.answer,
            "source": row.source,
            "recorded_at": row.recorded_at,
        }
        if metadata:
            answer["question_id"] = row.question_id
        questions[row.question_id]["answers"].append(answer)



class EmptyRequirementContextError(ReassessmentContextError):
    """A baseline needs at least one extracted requirement."""


class ContextQueryError(Exception):
    """The database could not supply the requested context."""


class ContextEvidence(BaselineEvidence):
    block_type: BlockType
    created_at: AwareDatetime


class ContextQuestion(BaselineQuestion):
    reason: NonBlankText
    status: ClarificationStatus
    created_at: AwareDatetime


class ContextRequirement(BaseModel):
    model_config = ConfigDict(extra="forbid")

    requirement_uuid: UUID
    requirement_id: NonBlankText = Field(max_length=50)
    description: NonBlankText
    domain: RequirementDomain
    requirement_type: RequirementType
    priority: RequirementPriority
    confidence: float = Field(strict=True, ge=0, le=1)
    clarification_required: bool
    clarification_reason: str | None
    created_at: AwareDatetime
    evidence: list[ContextEvidence] = Field(min_length=1)
    questions: list[ContextQuestion]


class RequirementContext(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_id: UUID
    project_id: UUID
    original_filename: NonBlankText
    content_type: NonBlankText
    file_size_bytes: int = Field(gt=0)
    checksum_sha256: ContextHash
    created_at: AwareDatetime
    requirements: list[ContextRequirement] = Field(min_length=1)


    @model_validator(mode="after")
    def validate_references(self) -> Self:
        codes, requirements, evidence, questions, answers = set(), set(), set(), set(), set()
        for item in self.requirements:
            if item.requirement_id in codes or item.requirement_uuid in requirements:
                raise ValueError("Duplicate requirement.")
            codes.add(item.requirement_id)
            requirements.add(item.requirement_uuid)
            local = {e.evidence_id for e in item.evidence}
            if len(local) != len(item.evidence) or local & evidence:
                raise ValueError("Duplicate evidence.")
            evidence.update(local)
            for question in item.questions:
                if question.question_id in questions or not set(question.evidence_ids) <= local:
                    raise ValueError("Invalid question association.")
                questions.add(question.question_id)
                for answer in question.answers:
                    if answer.answer_id in answers:
                        raise ValueError("Duplicate answer.")
                    answers.add(answer.answer_id)
        return self


def _read_context(db: Session, document_id: UUID, *, metadata: bool) -> dict:
    with db.no_autoflush:
        document = db.execute(
            select(
                Document.id.label("document_id"),
                Document.project_id,
                Document.original_filename,
                Document.content_type,
                Document.file_size_bytes,
                Document.checksum_sha256,
                Document.created_at,
                Document.requirement_processing_status,
            ).where(Document.id == document_id)
        ).mappings().one_or_none()
        if document is None:
            raise ReassessmentDocumentNotFoundError("Document not found.")
        if document["requirement_processing_status"] != "ready":
            raise ReassessmentNotReadyError("Requirement extraction is not complete.")

        items = _load_requirements(db, document_id, metadata=metadata)
        if items:
            _load_clarifications(db, document_id, items, metadata=metadata)
        result = dict(document, requirements=list(items.values()))
        del result["requirement_processing_status"]
        return result


def load_reassessment_requirements(db: Session, document_id: UUID) -> list[dict]:
    """Preserve the existing prompt input and empty-document behavior."""
    return _read_context(db, document_id, metadata=False)["requirements"]


def load_requirement_context(db: Session, *, document_id: UUID) -> RequirementContext:
    """Load complete persisted source data without flushing or ending a transaction."""
    try:
        data = _read_context(db, document_id, metadata=True)
        if not data["requirements"]:
            raise EmptyRequirementContextError("Document contains no requirements.")
        return RequirementContext.model_validate(data)
    except SQLAlchemyError:
        raise ContextQueryError("Unable to load requirement context.") from None
    except ValidationError:
        raise ReassessmentContextError("Invalid source context.") from None


def _json_value(value: UUID | datetime) -> str:
    if isinstance(value, UUID):
        return str(value)
    if isinstance(value, datetime) and value.utcoffset() is not None:
        return value.astimezone(UTC).isoformat(timespec="microseconds")
    raise TypeError("Unsupported context value.")


def compute_context_hash(context: RequirementContext) -> str:
    """Hash a sorted copy, preserving exact source Unicode, whitespace and nulls."""
    try:
        data = RequirementContext.model_validate(context.model_dump()).model_dump()
        data["requirements"].sort(key=lambda r: r["requirement_uuid"])
        for requirement in data["requirements"]:
            requirement["evidence"].sort(key=lambda e: (e["block_sequence"], e["evidence_id"]))
            requirement["questions"].sort(key=lambda q: (q["created_at"], q["question_id"]))
            for question in requirement["questions"]:
                question["evidence_ids"].sort()
                question["answers"].sort(key=lambda a: (a["recorded_at"], a["answer_id"]))
        canonical = json.dumps(
            data, default=_json_value, sort_keys=True, ensure_ascii=False,
            separators=(",", ":"), allow_nan=False,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    except (TypeError, ValueError, OverflowError):
        raise ReassessmentContextError("Invalid fingerprint context.") from None


_hash_adapter = TypeAdapter(ContextHash)


def is_baseline_current(stored_hash: str, current_hash: str) -> bool:
    """Compare two valid context fingerprints without changing either record."""
    try:
        return _hash_adapter.validate_python(stored_hash, strict=True) == (
            _hash_adapter.validate_python(current_hash, strict=True)
        )
    except ValidationError:
        raise ReassessmentContextError("Invalid context fingerprint.") from None
