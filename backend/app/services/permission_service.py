
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.project import Project
from app.models.project_member import ProjectMember


class ProjectNotFoundError(Exception):
    """Raised when a project does not exist."""


class ProjectAccessDeniedError(Exception):
    """Raised when a user lacks the required project permission."""


# Permissions granted to each project role.
ROLE_PERMISSIONS: dict[str, set[str]] = {
    "owner": {
        "view",
        "create_document",
        "manage_members",
        "manage_project",
    },
    "admin": {
        "view",
        "create_document",
        "manage_members",
        "manage_project",
    },
    "contributor": {
        "view",
        "create_document",
    },
    "reviewer": {
        "view",
    },
    "viewer": {
        "view",
    },
}


def get_project_membership(
    db: Session,
    project_id: UUID,
    user_id: UUID,
) -> ProjectMember | None:
    """Return the user's membership in a project, if one exists."""

    statement = select(ProjectMember).where(
        ProjectMember.project_id == project_id,
        ProjectMember.user_id == user_id,
    )

    return db.scalar(statement)


def require_project_permission(
    db: Session,
    project_id: UUID,
    user_id: UUID,
    permission: str,
) -> Project:
    """
    Verify project existence and user permission.

    Returns the project when access is allowed.
    Raises an exception otherwise.
    """

    project = db.get(Project, project_id)

    if project is None:
        raise ProjectNotFoundError

    membership = get_project_membership(
        db=db,
        project_id=project_id,
        user_id=user_id,
    )

    if membership is None:
        raise ProjectAccessDeniedError

    allowed_permissions = ROLE_PERMISSIONS.get(
        membership.role,
        set(),
    )

    if permission not in allowed_permissions:
        raise ProjectAccessDeniedError

    return project


def has_project_permission(
    db: Session,
    project_id: UUID,
    user_id: UUID,
    permission: str,
) -> bool:
    """Check permission without raising an authorization exception."""

    try:
        require_project_permission(
            db=db,
            project_id=project_id,
            user_id=user_id,
            permission=permission,
        )
        return True
    except (ProjectNotFoundError, ProjectAccessDeniedError):
        return False
