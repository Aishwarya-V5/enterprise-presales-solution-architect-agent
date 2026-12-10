
import uuid
from datetime import datetime

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    String,
    Uuid,
    func,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.database.base import Base


class Workspace(Base):
    """Represents a personal or organization workspace."""

    __tablename__ = "workspaces"

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )

    name: Mapped[str] = mapped_column(
        String(200),
        nullable=False,
    )

    workspace_type: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
    )

    owner_user_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=True,
    )

    organization_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("organizations.id", ondelete="CASCADE"),
        nullable=True,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

    __table_args__ = (
    CheckConstraint(
        """
        (
            workspace_type = 'personal'
            AND owner_user_id IS NOT NULL
            AND organization_id IS NULL
        )
        OR
        (
            workspace_type = 'organization'
            AND organization_id IS NOT NULL
            AND owner_user_id IS NULL
        )
        """,
        name="ck_workspace_owner",
    ),
    Index("ix_workspaces_owner_user_id", "owner_user_id"),
    Index("ix_workspaces_organization_id", "organization_id"),
    Index(
        "uq_workspaces_personal_owner",
        "owner_user_id",
        unique=True,
        postgresql_where=text("workspace_type = 'personal'"),
    ),
)