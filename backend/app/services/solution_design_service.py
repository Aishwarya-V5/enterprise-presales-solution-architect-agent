
"""Application service for generating and persisting solution designs."""

from copy import deepcopy
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.ai.graphs.solution_design_graph import run_solution_design_graph
from app.database.session import SessionLocal
from app.models.requirement_baseline import RequirementBaseline
from app.models.solution_design import SolutionDesign
from app.schemas.solution_design import SolutionDesignOutput


class SolutionDesignBaselineNotFoundError(Exception):
    """Raised when the requested requirement baseline does not exist."""


class SolutionDesignPersistenceError(Exception):
    """Raised when a validated solution design cannot be persisted."""


def _load_baseline_snapshot(
    baseline_id: UUID,
) -> tuple[UUID, int, dict]:
    """Load an immutable baseline snapshot and release the database session."""

    try:
        with SessionLocal() as db:
            baseline = db.get(RequirementBaseline, baseline_id)

            if baseline is None:
                raise SolutionDesignBaselineNotFoundError(
                    "Requirement baseline not found."
                )

            return (
                baseline.id,
                baseline.version,
                deepcopy(baseline.snapshot),
            )

    except SolutionDesignBaselineNotFoundError:
        raise
    except SQLAlchemyError as exc:
        raise SolutionDesignPersistenceError(
            "Unable to retrieve the requirement baseline."
        ) from exc


def _persist_solution_design(
    *,
    baseline_id: UUID,
    design: SolutionDesignOutput,
) -> SolutionDesign:
    """Persist a validated design using serialized version allocation."""

    try:
        with SessionLocal() as db:
            with db.begin():
                # Serialize design creation for this baseline.
                baseline = db.scalar(
                    select(RequirementBaseline)
                    .where(RequirementBaseline.id == baseline_id)
                    .with_for_update()
                )

                if baseline is None:
                    raise SolutionDesignBaselineNotFoundError(
                        "Requirement baseline no longer exists."
                    )

                latest_version = db.scalar(
                    select(func.max(SolutionDesign.version)).where(
                        SolutionDesign.baseline_id == baseline_id
                    )
                )

                next_version = (latest_version or 0) + 1

                design_data = design.model_dump(mode="json")

                record = SolutionDesign(
                    baseline_id=baseline_id,
                    version=next_version,
                    status=design.status,
                    design=design_data,
                )

                db.add(record)
                db.flush()
                db.refresh(record)

                # Preserve loaded values after the session closes.
                db.expunge(record)

            return record

    except SolutionDesignBaselineNotFoundError:
        raise
    except SQLAlchemyError as exc:
        raise SolutionDesignPersistenceError(
            "Unable to persist the validated solution design."
        ) from exc


def create_solution_design(
    *,
    baseline_id: UUID,
    design_objectives: list[str] | None = None,
    additional_constraints: list[str] | None = None,
) -> SolutionDesign:
    """
    Generate a validated solution design from an immutable baseline.

    Database sessions are not held open during LLM execution.
    Only validated designs are persisted.
    """

    resolved_baseline_id, baseline_version, baseline_snapshot = (
        _load_baseline_snapshot(baseline_id)
    )

    # Run the LangGraph workflow without holding a database transaction.
    design = run_solution_design_graph(
        baseline_id=resolved_baseline_id,
        baseline_version=baseline_version,
        baseline_snapshot=baseline_snapshot,
        design_objectives=design_objectives,
        additional_constraints=additional_constraints,
    )

    if not isinstance(design, SolutionDesignOutput):
        raise SolutionDesignPersistenceError(
            "Solution design workflow returned an invalid result."
        )

    if (
        design.baseline_id != str(resolved_baseline_id)
        or design.baseline_version != baseline_version
    ):
        raise SolutionDesignPersistenceError(
            "Generated design does not match the requested baseline."
        )

    return _persist_solution_design(
        baseline_id=resolved_baseline_id,
        design=design,
    )
