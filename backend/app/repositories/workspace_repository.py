
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.workspace import Workspace


def create_personal_workspace(
    db: Session,
    user_id: UUID,
    name: str,
) -> Workspace:
    """Create a personal workspace for a user."""

    workspace = Workspace(
        name=name,
        workspace_type="personal",
        owner_user_id=user_id,
        organization_id=None,
    )

    db.add(workspace)
    db.flush()

    return workspace


def get_personal_workspace(
    db: Session,
    user_id: UUID,
) -> Workspace | None:
    """Retrieve a user's personal workspace."""

    statement = select(Workspace).where(
        Workspace.owner_user_id == user_id,
        Workspace.workspace_type == "personal",
    )

    return db.scalar(statement)


def get_user_workspaces(
    db: Session,
    user_id: UUID,
) -> list[Workspace]:
    """Retrieve personal workspaces owned by a user."""

    statement = (
        select(Workspace)
        .where(Workspace.owner_user_id == user_id)
        .order_by(Workspace.created_at.desc())
    )

    return list(db.scalars(statement).all())
