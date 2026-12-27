"""Database model for generated solution designs."""

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    Integer,
    String,
    UniqueConstraint,
    Uuid,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, validates

from app.database.base import Base
from app.schemas.solution_design import SolutionDesignOutput


class SolutionDesign(Base):
    """Persisted solution design linked to an immutable requirement baseline."""

    __tablename__ = "solution_designs"

    __table_args__ = (
        UniqueConstraint(
            "baseline_id",
            "version",
            name="uq_solution_design_baseline_version",
        ),
        CheckConstraint(
            "version > 0",
            name="ck_solution_design_version_positive",
        ),
        CheckConstraint(
            "jsonb_typeof(design) = 'object'",
            name="ck_solution_design_json_object",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )

    baseline_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey(
            "requirement_baselines.id",
            ondelete="CASCADE",
        ),
        nullable=False,
        index=True,
    )

    version: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    status: Mapped[str] = mapped_column(
        String(40),
        nullable=False,
    )

    design: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        nullable=False,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    @validates("design")
    def validate_design(
        self,
        key: str,
        value: dict[str, Any],
    ) -> dict[str, Any]:
        """Validate the complete design before persistence."""

        validated = SolutionDesignOutput.model_validate(value)

        return validated.model_dump(mode="json")