"""Persistent, project-scoped presales conversations."""

from datetime import datetime, timezone
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.ai.services.knowledge_answer import AnswerError
from app.ai.services.knowledge_embedder import EmbeddingError
from app.database.session import get_db
from app.dependencies.authentication import get_current_user
from app.models.chat_message import ChatMessage
from app.models.chat_session import ChatSession
from app.models.project import Project
from app.models.user import User
from app.services.knowledge_qa import ask
from app.services.permission_service import (
    ProjectAccessDeniedError,
    ProjectNotFoundError,
    require_project_permission,
)

router = APIRouter(prefix="/projects/{project_id}/chats", tags=["Chats"])


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    question: str = Field(min_length=1, max_length=2000)
    session_id: UUID | None = None
    top_k: int = Field(default=5, ge=1, le=10)


class ChatTurnResponse(BaseModel):
    session_id: UUID
    user_message_id: UUID
    assistant_message_id: UUID
    answer: str
    answer_data: dict
    sources: dict[int, dict]


class ChatMessageResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    role: str
    content: str
    message_metadata: dict | None
    created_at: datetime


class ChatSessionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    project_id: UUID
    title: str
    created_at: datetime
    updated_at: datetime


def _project(db: Session, project_id: UUID, user: User) -> Project:
    try:
        return require_project_permission(
            db=db, project_id=project_id, user_id=user.id, permission="view"
        )
    except ProjectNotFoundError:
        raise HTTPException(404, "Project not found.") from None
    except ProjectAccessDeniedError:
        raise HTTPException(403, "Project access denied.") from None


@router.post("/messages", response_model=ChatTurnResponse)
def send_message(
    project_id: UUID,
    body: ChatRequest,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
) -> ChatTurnResponse:
    """Persist a user turn and a grounded answer in a reusable chat session."""
    project = _project(db, project_id, user)
    session = None
    if body.session_id:
        session = db.scalar(
            select(ChatSession).where(
                ChatSession.id == body.session_id,
                ChatSession.project_id == project_id,
                ChatSession.user_id == user.id,
            )
        )
        if session is None:
            raise HTTPException(404, "Chat session not found.")
    else:
        session = ChatSession(project_id=project_id, user_id=user.id)
        db.add(session)
        db.flush()

    history_rows = db.scalars(
        select(ChatMessage)
        .where(ChatMessage.session_id == session.id)
        .order_by(ChatMessage.created_at.desc(), ChatMessage.id.desc())
        .limit(12)
    ).all()
    history = [
        {"role": row.role, "content": row.content[:3000]}
        for row in reversed(history_rows)
        if row.role in {"user", "assistant"}
    ]
    try:
        result = ask(
            db,
            body.question,
            workspace_id=project.workspace_id,
            limit=body.top_k,
            history=history,
        )
    except EmbeddingError:
        db.rollback()
        raise HTTPException(503, "Knowledge search unavailable.") from None
    except AnswerError:
        db.rollback()
        raise HTTPException(502, "Unable to verify a knowledge answer.") from None

    answer = result["answer"]
    sources = {
        claim.passage: result["rows"][claim.passage - 1].source
        for claim in answer.claims
    }
    text = "\n".join(
        f"{claim.sentence} [Source {claim.passage}]"
        for claim in answer.claims
    ) or "I could not find supporting information in the available project knowledge."
    if answer.missing_topics:
        text += "\n\nInformation to confirm: " + "; ".join(answer.missing_topics)

    user_message = ChatMessage(
        session_id=session.id, role="user", content=body.question
    )
    assistant_message = ChatMessage(
        session_id=session.id,
        role="assistant",
        content=text,
        message_metadata={
            "answer": answer.model_dump(mode="json"),
            "sources": {str(key): value for key, value in sources.items()},
        },
    )
    db.add_all([user_message, assistant_message])
    if session.title == "New conversation":
        session.title = body.question[:197].strip() or "Presales conversation"
    session.updated_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(user_message)
    db.refresh(assistant_message)
    return ChatTurnResponse(
        session_id=session.id,
        user_message_id=user_message.id,
        assistant_message_id=assistant_message.id,
        answer=text,
        answer_data=answer.model_dump(mode="json"),
        sources=sources,
    )


@router.get("", response_model=list[ChatSessionResponse])
def list_chats(
    project_id: UUID,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    _project(db, project_id, user)
    return db.scalars(
        select(ChatSession)
        .where(ChatSession.project_id == project_id, ChatSession.user_id == user.id)
        .order_by(ChatSession.updated_at.desc(), ChatSession.id.desc())
    ).all()


@router.get("/{session_id}/messages", response_model=list[ChatMessageResponse])
def get_messages(
    project_id: UUID,
    session_id: UUID,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    _project(db, project_id, user)
    session = db.scalar(
        select(ChatSession).where(
            ChatSession.id == session_id,
            ChatSession.project_id == project_id,
            ChatSession.user_id == user.id,
        )
    )
    if session is None:
        raise HTTPException(404, "Chat session not found.")
    return db.scalars(
        select(ChatMessage)
        .where(ChatMessage.session_id == session_id)
        .order_by(ChatMessage.created_at, ChatMessage.id)
    ).all()
