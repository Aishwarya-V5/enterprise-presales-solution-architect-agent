
"""API endpoints for solution design generation."""

from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.ai.services.solution_design_generator import (
    SolutionDesignGenerationError,
    TransientSolutionDesignError,
)
from app.ai.services.solution_design_validator import (
    SolutionDesignValidationError,
)
from app.database.session import get_db
from app.dependencies.authentication import get_current_user
from app.models.document import Document
from app.models.requirement_baseline import RequirementBaseline
from app.models.user import User
from app.schemas.solution_design import (
    SolutionDesignRequest,
    SolutionDesignResponse,
)
from app.services.permission_service import (
    ProjectAccessDeniedError,
    ProjectNotFoundError,
    require_project_permission,
)
from app.services.solution_design_service import (
    SolutionDesignBaselineNotFoundError,
    SolutionDesignPersistenceError,
    create_solution_design,
)


router = APIRouter(
    prefix="/{document_id}/solution-designs",
    tags=["Solution Designs"],
)


@router.post(
    "",
    response_model=SolutionDesignResponse,
    status_code=status.HTTP_201_CREATED,
    responses={
        403: {"description": "Insufficient project permission."},
        404: {"description": "Document or baseline not found."},
        422: {"description": "Invalid solution design request."},
        502: {"description": "Solution design generation or validation failed."},
        503: {"description": "AI generation service temporarily unavailable."},
        500: {"description": "Solution design persistence failed."},
    },
)
def generate_document_solution_design(
    document_id: UUID,
    payload: SolutionDesignRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> SolutionDesignResponse:
    """Generate and persist a solution design from an authorized baseline."""

    document = db.get(Document, document_id)

    if document is None:
        raise HTTPException(
            status_code=404,
            detail="Document not found.",
        )

    try:
        require_project_permission(
            db=db,
            project_id=document.project_id,
            user_id=current_user.id,
            permission="create_document",
        )

    except (ProjectNotFoundError,):
        raise HTTPException(
            status_code=404,
            detail="Document not found.",
        ) from None

    except ProjectAccessDeniedError:
        raise HTTPException(
            status_code=403,
            detail="You do not have permission to generate solution designs.",
        ) from None

    baseline = db.scalar(
        select(RequirementBaseline).where(
            RequirementBaseline.id == payload.baseline_id,
            RequirementBaseline.document_id == document_id,
        )
    )

    if baseline is None:
        raise HTTPException(
            status_code=404,
            detail="Requirement baseline not found.",
        )

    # Release the request session before the service invokes the AI workflow.
    db.close()

    try:
        record = create_solution_design(
            baseline_id=payload.baseline_id,
            design_objectives=payload.design_objectives,
            additional_constraints=payload.additional_constraints,
        )

        return SolutionDesignResponse.model_validate(record)

    except SolutionDesignBaselineNotFoundError:
        raise HTTPException(
            status_code=404,
            detail="Requirement baseline not found.",
        ) from None

    except TransientSolutionDesignError:
        raise HTTPException(
            status_code=503,
            detail="Solution design generation is temporarily unavailable.",
        ) from None

    except (
        SolutionDesignGenerationError,
        SolutionDesignValidationError,
    ):
        raise HTTPException(
            status_code=502,
            detail="Unable to generate a valid solution design.",
        ) from None

    except (
        SolutionDesignPersistenceError,
        SQLAlchemyError,
    ):
        raise HTTPException(
            status_code=500,
            detail="Unable to persist the solution design.",
        ) from None
