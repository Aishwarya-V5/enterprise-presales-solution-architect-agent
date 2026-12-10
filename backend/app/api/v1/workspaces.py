
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.database.session import get_db
from app.dependencies.authentication import get_current_user
from app.models.user import User
from app.schemas.workspace import WorkspaceCreate, WorkspaceResponse
from app.services.workspace_service import (
    WorkspaceAlreadyExistsError,
    create_user_workspace,
    list_user_workspaces,
)


router = APIRouter(
    prefix="/workspaces",
    tags=["Workspaces"],
)


@router.post(
    "/personal",
    response_model=WorkspaceResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_personal_workspace(
    payload: WorkspaceCreate,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
) -> WorkspaceResponse:
    """Create a personal workspace for the authenticated user."""

    try:
        return create_user_workspace(
            db=db,
            user_id=current_user.id,
            payload=payload,
        )

    except WorkspaceAlreadyExistsError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc


@router.get(
    "/",
    response_model=list[WorkspaceResponse],
)
def get_my_workspaces(
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
) -> list[WorkspaceResponse]:
    """Retrieve workspaces belonging to the authenticated user."""

    return list_user_workspaces(
        db=db,
        user_id=current_user.id,
    )
