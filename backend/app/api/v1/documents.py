
from pathlib import Path
from uuid import UUID
from zipfile import BadZipFile, ZipFile

from fastapi import (
    APIRouter,
    Depends,
    File,
    HTTPException,
    Query,
    Request,
    UploadFile,
    status,
)
from fastapi.responses import FileResponse
from app.core.storage import resolve_document_path
from sqlalchemy.orm import Session

from app.api.v1 import requirement_baselines
from app.database.session import get_db
from app.dependencies.authentication import get_current_user
from app.models.document import Document
from app.models.user import User

from sqlalchemy.orm import Session, selectinload

from app.schemas.clarifications import ClarificationGenerationResponse
from app.services.clarification_generation_service import (
    ClarificationEvidence,
    generate_clarification_draft,
)
from app.services.clarification_persistence_service import (
    ClarificationPersistenceError,
    persist_clarification_draft,
)

from app.services.document_storage import (
    DocumentStorageError,
    EmptyUploadError,
    UploadTooLargeError,
    UnsupportedFileExtensionError,
    save_upload,
)

from app.services.document_deletion import (
    DocumentDeletionError,
    delete_document_safely,
)

from app.services.permission_service import (
    ProjectAccessDeniedError,
    ProjectNotFoundError,
    require_project_permission,
)
from app.schemas.documents import DocumentResponse
from app.models.requirement import Requirement

from app.ai.services.requirement_reassessor import (
    RequirementReassessmentError,
    TransientRequirementReassessmentError,
)
from app.schemas.requirement_reassessment import RequirementReassessmentResult
from app.services.requirement_reassessment_service import (
    ReassessmentContextError,
    ReassessmentDocumentNotFoundError,
    ReassessmentNotReadyError,
    reassess_document_requirements,
)
from app.schemas.requirement_review import RequirementReviewResult
from app.schemas.clarifications import ClarificationEvidenceResponse
from app.services.requirement_review_service import review_requirements
from app.schemas.clarifications import ClarificationListItemResponse
from app.services.clarification_service import (
    list_document_clarifications,
)
from app.schemas.clarifications import (
    ClarificationAnswerCreate,
    ClarificationAnswerResponse,
    ClarificationManualCreate,
    ClarificationQuestionResponse,
)
from app.services.clarification_service import (
    create_manual_clarification,
    record_clarification_answer,
)

import logging

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/documents", tags=["Documents"])
router.include_router(requirement_baselines.router)


def validate_document_content(upload: UploadFile) -> str:
    """
    Identify supported document formats using file contents.

    Client-provided MIME types are not trusted.
    """

    filename = (upload.filename or "").replace("\\", "/")
    extension = Path(filename).suffix.lower()

    if extension not in {".pdf", ".docx", ".xlsx"}:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Only PDF, DOCX, and XLSX files are supported.",
        )

    try:
        upload.file.seek(0)
        signature = upload.file.read(8)
        upload.file.seek(0)

        if extension == ".pdf":
            if not signature.startswith(b"%PDF-"):
                raise ValueError("Invalid PDF signature.")

            return "application/pdf"

        if not signature.startswith(b"PK"):
            raise ValueError("Invalid Office document signature.")

        with ZipFile(upload.file) as archive:
            members = set(archive.namelist())

            if "[Content_Types].xml" not in members:
                raise ValueError("Invalid Office document structure.")

            if extension == ".docx":
                if "word/document.xml" not in members:
                    raise ValueError("Invalid DOCX document structure.")

                return (
                    "application/vnd.openxmlformats-officedocument."
                    "wordprocessingml.document"
                )

            if "xl/workbook.xml" not in members:
                raise ValueError("Invalid XLSX document structure.")

            return (
                "application/vnd.openxmlformats-officedocument."
                "spreadsheetml.sheet"
            )

    except (BadZipFile, OSError, ValueError):
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="The uploaded file is not a valid supported document.",
        ) from None

    finally:
        upload.file.seek(0)


@router.post(
    "/projects/{project_id}/upload",
    response_model=DocumentResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_project_document(
    project_id: UUID,
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> DocumentResponse:
    """Upload a document to a project the user can contribute to."""

    try:
        require_project_permission(
            db=db,
            project_id=project_id,
            user_id=current_user.id,
            permission="create_document",
        )

    except ProjectNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Project not found.",
        ) from None

    except ProjectAccessDeniedError:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have permission to upload documents to this project.",
        ) from None

    original_filename = (file.filename or "").replace("\\", "/")
    original_filename = Path(original_filename).name

    if not original_filename or len(original_filename) > 255:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid filename. Maximum length is 255 characters.",
        )

    content_type = validate_document_content(file)

    stored_document = None

    try:
        stored_document = await save_upload(file)

        document = Document(
            project_id=project_id,
            uploaded_by=current_user.id,
            original_filename=original_filename,
            storage_key=stored_document.storage_key,
            content_type=content_type,
            file_size_bytes=stored_document.size_bytes,
            checksum_sha256=stored_document.checksum_sha256,
            processing_status="uploaded",
        )

        db.add(document)
        db.commit()
        db.refresh(document)

        return document

    except UploadTooLargeError:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="File exceeds the maximum allowed size of 25 MB.",
        ) from None

    except (EmptyUploadError, UnsupportedFileExtensionError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from None

    except DocumentStorageError:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unable to store the uploaded document.",
        ) from None

    except Exception:
        db.rollback()

        if stored_document is not None:
            stored_document.storage_path.unlink(missing_ok=True)

        raise



@router.get(
    "/projects/{project_id}",
    response_model=list[DocumentResponse],
    status_code=status.HTTP_200_OK,
)
def list_project_documents(
    project_id: UUID,
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=20, ge=1, le=100),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> list[DocumentResponse]:
    """
    List documents belonging to a project.

    Only users with project viewing permission can access this endpoint.
    """

    try:
        require_project_permission(
            db=db,
            project_id=project_id,
            user_id=current_user.id,
            permission="view",
        )

    except ProjectNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Project not found.",
        ) from None

    except ProjectAccessDeniedError:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have permission to view this project.",
        ) from None

    documents = (
        db.query(Document)
        .filter(Document.project_id == project_id)
        .order_by(Document.created_at.desc(), Document.id.desc())
        .offset(offset)
        .limit(limit)
        .all()
    )

    return documents


@router.get(
    "/{document_id}",
    response_model=DocumentResponse,
    status_code=status.HTTP_200_OK,
)
def get_document(
    document_id: UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> DocumentResponse:
    """Retrieve document metadata if the user can view its project."""

    document = (
        db.query(Document)
        .filter(Document.id == document_id)
        .first()
    )

    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        )

    try:
        require_project_permission(
            db=db,
            project_id=document.project_id,
            user_id=current_user.id,
            permission="view",
        )

    except ProjectNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        ) from None

    except ProjectAccessDeniedError:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have permission to view this document.",
        ) from None

    return document


@router.get(
    "/{document_id}/download",
    response_class=FileResponse,
    status_code=status.HTTP_200_OK,
)
def download_document(
    document_id: UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> FileResponse:
    """Download a document if the user can view its parent project."""

    document = (
        db.query(Document)
        .filter(Document.id == document_id)
        .first()
    )

    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        )

    try:
        require_project_permission(
            db=db,
            project_id=document.project_id,
            user_id=current_user.id,
            permission="view",
        )

    except (ProjectNotFoundError, ProjectAccessDeniedError):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        ) from None

    try:
        document_path = resolve_document_path(document.storage_key)

    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Invalid document storage reference.",
        ) from None

    if not document_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document file not found.",
        )

    return FileResponse(
        path=document_path,
        media_type=document.content_type,
        filename=document.original_filename,
        content_disposition_type="attachment",
    )



@router.delete(
    "/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
def delete_document(
    document_id: UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> None:
    """Delete a document using the persistent deletion workflow."""

    document = (
        db.query(Document)
        .filter(Document.id == document_id)
        .with_for_update()
        .first()
    )

    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        )

    try:
        require_project_permission(
            db=db,
            project_id=document.project_id,
            user_id=current_user.id,
            permission="create_document",
        )

    except (ProjectNotFoundError, ProjectAccessDeniedError):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        ) from None

    try:
        delete_document_safely(
            db=db,
            document=document,
        )

    except DocumentDeletionError:
        logger.exception(
            "Document deletion failed for document_id=%s",
            document_id,
        )

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unable to complete document deletion.",
        ) from None

async def _reject_reassessment_body(request: Request) -> None:
    async for chunk in request.stream():
        if chunk:
            raise HTTPException(
                status.HTTP_422_UNPROCESSABLE_CONTENT,
                "Reassessment does not accept a request body.",
            )


@router.post(
    "/{document_id}/requirements/reassess",
    response_model=RequirementReassessmentResult,
    status_code=status.HTTP_200_OK,
)
def reassess_requirements_for_document(
    document_id: UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
    _empty_body: None = Depends(_reject_reassessment_body),
) -> RequirementReassessmentResult:
    """Reassess stored requirements using evidence and clarification history."""
    document = db.get(Document, document_id)
    if document is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Document not found.")

    try:
        require_project_permission(
            db=db,
            project_id=document.project_id,
            user_id=current_user.id,
            permission="create_document",
        )
        return reassess_document_requirements(db=db, document_id=document_id)
    except (ProjectNotFoundError, ReassessmentDocumentNotFoundError):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Document not found.") from None
    except ProjectAccessDeniedError:
        raise HTTPException(
            status.HTTP_403_FORBIDDEN,
            "You do not have permission to reassess requirements.",
        ) from None
    except ReassessmentNotReadyError:
        raise HTTPException(
            status.HTTP_409_CONFLICT, "Requirement extraction is not complete."
        ) from None
    except ReassessmentContextError:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT, "Invalid reassessment context."
        ) from None
    except TransientRequirementReassessmentError:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "Requirement reassessment is temporarily unavailable.",
        ) from None
    except RequirementReassessmentError:
        raise HTTPException(
            status.HTTP_502_BAD_GATEWAY, "Requirement reassessment failed."
        ) from None


@router.get(
    "/{document_id}/requirement-review",
    response_model=RequirementReviewResult,
    status_code=status.HTTP_200_OK,
)
def get_document_requirement_review(
    document_id: UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> RequirementReviewResult:
    """
    Review extracted requirements for ambiguity, missing measurements,
    potential domain mismatches, and other quality issues.

    This endpoint is read-only. It does not modify extracted requirements
    or their evidence.
    """

    document = (
        db.query(Document)
        .filter(Document.id == document_id)
        .first()
    )

    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        )

    try:
        require_project_permission(
            db=db,
            project_id=document.project_id,
            user_id=current_user.id,
            permission="view",
        )

    except ProjectNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        ) from None

    except ProjectAccessDeniedError:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have permission to view this document.",
        ) from None

    if document.requirement_processing_status != "ready":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Requirement extraction is not complete.",
        )

    requirements = (
        db.query(Requirement)
        .filter(Requirement.document_id == document_id)
        .order_by(Requirement.requirement_id.asc())
        .all()
    )

    return review_requirements(
        document_id=document_id,
        requirements=requirements,
    )

@router.post(
    "/{document_id}/clarifications/generate",
    response_model=ClarificationGenerationResponse,
    status_code=status.HTTP_200_OK,
)
def generate_document_clarifications(
    document_id: UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> ClarificationGenerationResponse:
    """
    Generate and persist draft clarification questions.

    Only requirements explicitly flagged for clarification are considered.
    Every generated question retains links to its original evidence.
    """

    document = (
        db.query(Document)
        .filter(Document.id == document_id)
        .first()
    )

    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        )

    try:
        require_project_permission(
            db=db,
            project_id=document.project_id,
            user_id=current_user.id,
            permission="create_document",
        )

    except ProjectNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        ) from None

    except ProjectAccessDeniedError:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have permission to generate clarifications.",
        ) from None

    if document.requirement_processing_status != "ready":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Requirement extraction is not complete.",
        )

    requirements = (
        db.query(Requirement)
        .options(selectinload(Requirement.evidence))
        .filter(Requirement.document_id == document_id)
        .order_by(Requirement.requirement_id.asc())
        .all()
    )

    generated_questions = []

    for requirement in requirements:
        evidence = [
            ClarificationEvidence(
                evidence_id=item.id,
                block_id=item.block_id,
                block_sequence=item.block_sequence,
                quoted_text=item.quoted_text,
            )
            for item in requirement.evidence
        ]

        draft = generate_clarification_draft(
            requirement=requirement,
            evidence=evidence,
        )

        if draft is None:
            continue

        try:
            question = persist_clarification_draft(
                db=db,
                document_id=document_id,
                draft=draft,
                created_by=current_user.id,
            )

        except ClarificationPersistenceError:
            logger.exception(
                "Unable to persist clarification for document_id=%s "
                "requirement_id=%s",
                document_id,
                requirement.id,
            )
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Unable to persist generated clarification questions.",
            ) from None

        generated_questions.append(question)

    return ClarificationGenerationResponse(
        document_id=document_id,
        total_generated=len(generated_questions),
        questions=generated_questions,
    )


@router.get(
    "/{document_id}/clarifications",
    response_model=list[ClarificationListItemResponse],
    status_code=status.HTTP_200_OK,
)
def get_document_clarifications(
    document_id: UUID,
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=20, ge=1, le=100),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> list[ClarificationListItemResponse]:
    """List clarification questions with evidence and answer history."""

    document = (
        db.query(Document)
        .filter(Document.id == document_id)
        .first()
    )

    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        )

    try:
        require_project_permission(
            db=db,
            project_id=document.project_id,
            user_id=current_user.id,
            permission="view",
        )

    except (ProjectNotFoundError, ProjectAccessDeniedError):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        ) from None

    questions = list_document_clarifications(
        db=db,
        document_id=document_id,
        offset=offset,
        limit=limit,
    )

    return [
        ClarificationListItemResponse(
            id=question.id,
            document_id=question.document_id,
            requirement_id=question.requirement_id,
            question=question.question,
            reason=question.reason,
            source=question.source,
            status=question.status,
            created_by=question.created_by,
            approved_by=question.approved_by,
            approved_at=question.approved_at,
            created_at=question.created_at,
            updated_at=question.updated_at,
            evidence=[
                ClarificationEvidenceResponse(
                    evidence_id=link.evidence.id,
                    block_id=link.evidence.block_id,
                    block_sequence=link.evidence.block_sequence,
                    quoted_text=link.evidence.quoted_text,
                )
                for link in question.evidence
            ],
            answers=question.answers,
        )
        for question in questions
    ]


@router.post(
    "/{document_id}/clarifications/{clarification_id}/answers",
    response_model=ClarificationAnswerResponse,
    status_code=status.HTTP_201_CREATED,
)
def record_document_clarification_answer(
    document_id: UUID,
    clarification_id: UUID,
    payload: ClarificationAnswerCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> ClarificationAnswerResponse:
    document = db.get(Document, document_id)
    if document is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Document not found.")

    try:
        require_project_permission(
            db, document.project_id, current_user.id, "create_document"
        )
    except ProjectNotFoundError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Document not found.") from None
    except ProjectAccessDeniedError:
        raise HTTPException(
            status.HTTP_403_FORBIDDEN,
            "You do not have permission to record clarification answers.",
        ) from None

    record = record_clarification_answer(
        db,
        document_id=document_id,
        clarification_id=clarification_id,
        answer=payload.answer,
        source=payload.source,
        recorded_by=current_user.id,
    )
    if record is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Clarification not found.")

    return ClarificationAnswerResponse.model_validate(record)


@router.post(
    "/{document_id}/clarifications",
    response_model=ClarificationQuestionResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_manual_document_clarification(
    document_id: UUID,
    payload: ClarificationManualCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    document = db.get(Document, document_id)

    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        )

    try:
        require_project_permission(
            db,
            document.project_id,
            current_user.id,
            "create_document",
        )
    except PermissionError:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have permission to create clarifications.",
        )

    try:
        return create_manual_clarification(
            db,
            document_id=document_id,
            requirement_id=payload.requirement_id,
            question=payload.question,
            reason=payload.reason,
            created_by=current_user.id,
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        )
