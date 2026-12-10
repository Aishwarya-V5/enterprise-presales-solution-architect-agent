
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.models.organization_member import OrganizationMember
from app.models.project import Project
from app.models.project_member import ProjectMember
from app.models.workspace import Workspace
from app.repositories.project_repository import (
    create_project,
    get_projects_by_workspace,
)
from app.schemas.project import ProjectCreate


class WorkspaceNotFoundError(Exception):
    """Raised when a workspace does not exist."""


class WorkspaceAccessDeniedError(Exception):
    """Raised when a user cannot access a workspace."""


def verify_workspace_access(
    db: Session,
    workspace: Workspace,
    user_id: UUID,
) -> bool:
    """Check whether a user can create projects in a workspace."""

    if workspace.workspace_type == "personal":
        return workspace.owner_user_id == user_id

    if workspace.workspace_type == "organization":
        membership = db.scalar(
            select(OrganizationMember).where(
                OrganizationMember.organization_id
                == workspace.organization_id,
                OrganizationMember.user_id == user_id,
            )
        )

        return membership is not None and membership.role in {
            "admin",
            "member",
        }

    return False


def create_user_project(
    db: Session,
    user_id: UUID,
    payload: ProjectCreate,
) -> Project:
    """Create a project after validating workspace access."""

    try:
        workspace = db.get(Workspace, payload.workspace_id)

        if workspace is None:
            raise WorkspaceNotFoundError(
                "Workspace not found."
            )

        if not verify_workspace_access(
            db=db,
            workspace=workspace,
            user_id=user_id,
        ):
            raise WorkspaceAccessDeniedError(
                "You do not have permission to create projects in this workspace."
            )

        project = create_project(
            db=db,
            workspace_id=workspace.id,
            user_id=user_id,
            name=payload.name.strip(),
            description=payload.description,
        )

        # The creator becomes the initial project owner.
        db.add(
            ProjectMember(
                project_id=project.id,
                user_id=user_id,
                role="owner",
            )
        )

        db.commit()
        db.refresh(project)

        return project

    except IntegrityError:
        db.rollback()
        raise

    except Exception:
        db.rollback()
        raise


def list_workspace_projects(
    db: Session,
    user_id: UUID,
    workspace_id: UUID,
) -> list[Project]:
    """List projects accessible to the authenticated user."""

    workspace = db.get(Workspace, workspace_id)

    if workspace is None:
        raise WorkspaceNotFoundError(
            "Workspace not found."
        )

    if not verify_workspace_access(
        db=db,
        workspace=workspace,
        user_id=user_id,
    ):
        raise WorkspaceAccessDeniedError(
            "You do not have permission to access this workspace."
        )

    statement = (
        select(Project)
        .join(
            ProjectMember,
            ProjectMember.project_id == Project.id,
        )
        .where(
            Project.workspace_id == workspace_id,
            ProjectMember.user_id == user_id,
        )
        .order_by(Project.created_at.desc())
    )

    return list(db.scalars(statement).all())
