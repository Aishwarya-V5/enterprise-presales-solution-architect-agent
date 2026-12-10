
from uuid import UUID

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.models.workspace import Workspace
from app.repositories.workspace_repository import (
    create_personal_workspace,
    get_personal_workspace,
    get_user_workspaces,
)
from app.schemas.workspace import WorkspaceCreate


class WorkspaceAlreadyExistsError(Exception):
    """Raised when a user already has a personal workspace."""


def ensure_personal_workspace(
    db: Session,
    user_id: UUID,
    name: str = "Personal Workspace",
) -> Workspace:
    """Create a personal workspace if the user does not have one."""

    existing_workspace = get_personal_workspace(db, user_id)

    if existing_workspace is not None:
        return existing_workspace

    workspace = create_personal_workspace(
        db=db,
        user_id=user_id,
        name=name,
    )

    return workspace


def create_user_workspace(
    db: Session,
    user_id: UUID,
    payload: WorkspaceCreate,
) -> Workspace:
    """Create a personal workspace for an authenticated user."""

    existing_workspace = get_personal_workspace(db, user_id)

    if existing_workspace is not None:
        raise WorkspaceAlreadyExistsError(
            "A personal workspace already exists."
        )

    try:
        workspace = create_personal_workspace(
            db=db,
            user_id=user_id,
            name=payload.name.strip(),
        )

        db.commit()
        db.refresh(workspace)

        return workspace

    except IntegrityError:
        db.rollback()
        raise WorkspaceAlreadyExistsError(
            "A personal workspace already exists."
        )


def list_user_workspaces(
    db: Session,
    user_id: UUID,
) -> list[Workspace]:
    """List workspaces owned by the authenticated user."""

    return get_user_workspaces(db, user_id)
