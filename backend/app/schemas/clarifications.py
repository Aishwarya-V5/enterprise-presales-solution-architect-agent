
from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


ClarificationStatus = Literal[
    "draft",
    "approved",
    "sent",
    "answered",
    "resolved",
    "rejected",
]

ClarificationSource = Literal["agent", "architect"]
ClarificationAnswerSource = Literal["architect", "customer"]


class ClarificationQuestionCreate(BaseModel):
    document_id: UUID
    requirement_id: UUID
    question: str = Field(min_length=10, max_length=5000)
    reason: str = Field(min_length=5, max_length=5000)


class ClarificationManualCreate(BaseModel):
    """Request body for an architect-created clarification question."""

    requirement_id: UUID
    question: str = Field(min_length=10, max_length=5000)
    reason: str = Field(min_length=5, max_length=5000)

    model_config = ConfigDict(extra="forbid")


class ClarificationQuestionUpdate(BaseModel):
    """Request body for editing a draft clarification question."""

    question: str = Field(min_length=10, max_length=5000)

    model_config = ConfigDict(extra="forbid")


class ClarificationQuestionResponse(BaseModel):
    id: UUID
    document_id: UUID
    requirement_id: UUID
    question: str
    reason: str
    source: ClarificationSource
    status: ClarificationStatus
    created_by: UUID | None
    approved_by: UUID | None
    approved_at: datetime | None
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)


class ClarificationAnswerCreate(BaseModel):
    answer: str = Field(min_length=1, max_length=10000, pattern=r"\S")
    source: ClarificationAnswerSource

    model_config = ConfigDict(extra="forbid")


class ClarificationAnswerResponse(BaseModel):
    id: UUID
    question_id: UUID
    answer: str
    source: ClarificationAnswerSource
    recorded_by: UUID
    recorded_at: datetime

    model_config = ConfigDict(from_attributes=True)


class ClarificationEvidenceResponse(BaseModel):
    evidence_id: UUID
    block_id: UUID
    block_sequence: int
    quoted_text: str

    model_config = ConfigDict(from_attributes=True)


class ClarificationListItemResponse(BaseModel):
    id: UUID
    document_id: UUID
    requirement_id: UUID
    question: str
    reason: str
    source: ClarificationSource
    status: ClarificationStatus
    created_by: UUID | None
    approved_by: UUID | None
    approved_at: datetime | None
    created_at: datetime
    updated_at: datetime

    evidence: list[ClarificationEvidenceResponse] = Field(
        default_factory=list
    )
    answers: list[ClarificationAnswerResponse] = Field(
        default_factory=list
    )

    model_config = ConfigDict(from_attributes=True)


class ClarificationGenerationResponse(BaseModel):
    document_id: UUID
    total_generated: int
    questions: list[ClarificationQuestionResponse]

    model_config = ConfigDict(from_attributes=True)
