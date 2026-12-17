
from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field


ClarificationStatus = Literal[
    "draft",
    "approved",
    "sent",
    "answered",
    "resolved",
    "rejected",
]


class ClarificationQuestionCreate(BaseModel):
    document_id: UUID
    requirement_id: UUID
    question: str = Field(min_length=10, max_length=5000)
    reason: str = Field(min_length=5, max_length=5000)


class ClarificationQuestionResponse(BaseModel):
    id: UUID
    document_id: UUID
    requirement_id: UUID
    question: str
    reason: str
    status: ClarificationStatus
    created_by: UUID | None
    approved_by: UUID | None
    approved_at: datetime | None
    created_at: datetime
    updated_at: datetime

    model_config = {"from_attributes": True}


class ClarificationAnswerCreate(BaseModel):
    answer: str = Field(min_length=1, max_length=10000)


class ClarificationAnswerResponse(BaseModel):
    id: UUID
    question_id: UUID
    answer: str
    recorded_by: UUID
    recorded_at: datetime

    model_config = {"from_attributes": True}

class ClarificationGenerationResponse(BaseModel):
    document_id: UUID
    total_generated: int = Field(ge=0)
    questions: list[ClarificationQuestionResponse] = Field(
        default_factory=list
    )