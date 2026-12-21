from collections.abc import Iterator
from contextlib import contextmanager
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.ai.services.requirement_reassessor import (
    RequirementReassessmentError,
    TransientRequirementReassessmentError,
)
from app.database.session import get_db
from app.dependencies.authentication import get_current_user
from app.models.document import Document
from app.models.requirement_baseline import RequirementBaseline
from app.models.user import User
from app.schemas.requirement_baseline import (
    RequirementBaselineDetail,
    RequirementBaselineListItem,
)
from app.services.permission_service import (
    ProjectAccessDeniedError,
    ProjectNotFoundError,
    require_project_permission,
)
from app.services.requirement_baseline_service import (
    BaselinePersistenceError,
    BaselineValidationError,
    StaleBaselineContextError,
    create_requirement_baseline,
)
from app.services.requirement_context_service import (
    ContextQueryError,
    ReassessmentContextError,
    ReassessmentDocumentNotFoundError,
    ReassessmentNotReadyError,
    compute_context_hash,
    is_baseline_current,
    load_requirement_context,
)


router = APIRouter(
    prefix="/{document_id}/requirement-baselines",
    responses={
        401: {"description": "Missing or invalid authentication."},
        403: {"description": "Insufficient project permission."},
        404: {"description": "Document or requested baseline not found."},
        409: {"description": "Extraction incomplete or source changed during creation."},
        422: {"description": "Invalid request or incomplete source context."},
        500: {"description": "Baseline storage or retrieval failed."},
    },
)


@contextmanager
def _baseline_errors() -> Iterator[None]:
    try:
        yield
    except (ProjectNotFoundError, ReassessmentDocumentNotFoundError):
        raise HTTPException(404, "Document not found.") from None
    except ProjectAccessDeniedError:
        raise HTTPException(403, "Insufficient project permission.") from None
    except ReassessmentNotReadyError:
        raise HTTPException(409, "Requirement extraction is not complete.") from None
    except StaleBaselineContextError:
        raise HTTPException(409, "Source changed during reassessment. Please retry.") from None
    except ReassessmentContextError:
        raise HTTPException(422, "Invalid requirement context.") from None
    except TransientRequirementReassessmentError as exc:
        if exc.status_code == 429:
            detail = "Gemini rate limit reached. Check project limits before retrying."
        elif exc.status_code in (None, 408, 504):
            detail = "Gemini connection failed or timed out. Please retry later."
        else:
            detail = "Gemini service temporarily unavailable. Please retry later."
        headers = {"Retry-After": str(exc.retry_after)} if exc.retry_after else None
        raise HTTPException(503, detail, headers=headers) from None
    except (RequirementReassessmentError, BaselineValidationError):
        raise HTTPException(502, "Unable to obtain a valid reassessment.") from None
    except (BaselinePersistenceError, ContextQueryError, SQLAlchemyError, ValidationError):
        raise HTTPException(500, "Unable to store or retrieve the baseline.") from None


def _authorize(db: Session, document_id: UUID, user: User, permission: str) -> None:
    document = db.get(Document, document_id)
    if document is None:
        raise HTTPException(404, "Document not found.")
    require_project_permission(
        db=db, project_id=document.project_id, user_id=user.id, permission=permission
    )


async def _reject_input(request: Request) -> None:
    if request.query_params:
        raise HTTPException(422, "Baseline creation accepts no query parameters.")
    async for chunk in request.stream():
        if chunk:
            raise HTTPException(422, "Baseline creation accepts no request body.")


def _current_hash(db: Session, document_id: UUID) -> str:
    return compute_context_hash(load_requirement_context(db, document_id=document_id))


def _detail(record: RequirementBaseline, current_hash: str) -> RequirementBaselineDetail:
    return RequirementBaselineDetail(
        baseline_id=record.id,
        document_id=record.document_id,
        version=record.version,
        schema_version=record.schema_version,
        model_name=record.model_name,
        context_hash=record.context_hash,
        created_at=record.created_at,
        is_current=is_baseline_current(record.context_hash, current_hash),
        snapshot=record.snapshot,
    )


@router.post(
    "",
    status_code=status.HTTP_201_CREATED,
    response_model=RequirementBaselineDetail,
    responses={
        502: {"description": "Reassessment failed or returned invalid data."},
        503: {"description": "Reassessment temporarily unavailable."},
    },
)
def create_document_requirement_baseline(
    document_id: UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
    _empty: None = Depends(_reject_input),
) -> RequirementBaselineDetail:
    """Reassess stored document sources and append a version. Requires create_document."""
    with _baseline_errors():
        _authorize(db, document_id, current_user, "create_document")
        # Release the request's read connection before the service calls Gemini.
        db.close()
        record = create_requirement_baseline(document_id=document_id)
        return _detail(record, _current_hash(db, document_id))


@router.get("", response_model=list[RequirementBaselineListItem])
def list_document_requirement_baselines(
    document_id: UUID,
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=20, ge=1, le=100),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> list[RequirementBaselineListItem]:
    """List version metadata newest first, including stale versions. Requires view."""
    with _baseline_errors():
        _authorize(db, document_id, current_user, "view")
        rows = db.execute(
            select(
                RequirementBaseline.id.label("baseline_id"),
                RequirementBaseline.document_id,
                RequirementBaseline.version,
                RequirementBaseline.schema_version,
                RequirementBaseline.model_name,
                RequirementBaseline.context_hash,
                RequirementBaseline.created_at,
            )
            .where(RequirementBaseline.document_id == document_id)
            .order_by(RequirementBaseline.version.desc())
            .offset(offset)
            .limit(limit)
        ).mappings().all()
        if not rows:
            return []
        current = _current_hash(db, document_id)
        return [
            RequirementBaselineListItem(
                **row, is_current=is_baseline_current(row["context_hash"], current)
            )
            for row in rows
        ]


@router.get("/{baseline_id}", response_model=RequirementBaselineDetail)
def get_document_requirement_baseline(
    document_id: UUID,
    baseline_id: UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> RequirementBaselineDetail:
    """Read a stored snapshot and compare it with current document sources. Requires view."""
    with _baseline_errors():
        _authorize(db, document_id, current_user, "view")
        record = db.scalar(
            select(RequirementBaseline).where(
                RequirementBaseline.document_id == document_id,
                RequirementBaseline.id == baseline_id,
            )
        )
        if record is None:
            raise HTTPException(404, "Requirement baseline not found.")
        return _detail(record, _current_hash(db, document_id))
