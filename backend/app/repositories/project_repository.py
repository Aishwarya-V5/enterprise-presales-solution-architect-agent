
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.project import Project


def create_project(
    db: Session,
    workspace_id: UUID,
    user_id: UUID,
    name: str,
    description: str | None = None,
) -> Project:
    """Create a project inside a workspace."""

    project = Project(
        workspace_id=workspace_id,
        created_by=user_id,
        name=name,
        description=description,
        status="active",
    )

    db.add(project)
    db.flush()

    return project


def get_project_by_id(
    db: Session,
    project_id: UUID,
) -> Project | None:
    """Retrieve a project by its identifier."""

    statement = select(Project).where(
        Project.id == project_id
    )

    return db.scalar(statement)


def get_projects_by_workspace(
    db: Session,
    workspace_id: UUID,
) -> list[Project]:
    """Retrieve projects belonging to a workspace."""

    statement = (
        select(Project)
        .where(Project.workspace_id == workspace_id)
        .order_by(Project.created_at.desc())
    )

    return list(db.scalars(statement).all())
