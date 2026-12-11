
from pathlib import Path
from uuid import UUID
from zipfile import BadZipFile, ZipFile

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.database.session import get_db
from app.dependencies.authentication import get_current_user
from app.models.document import Document
from app.models.user import User
from app.services.document_storage import (
    DocumentStorageError,
    EmptyUploadError,
    UploadTooLargeError,
    UnsupportedFileExtensionError,
    save_upload,
)
from app.services.permission_service import (
    ProjectAccessDeniedError,
    ProjectNotFoundError,
    require_project_permission,
)
from app.schemas.documents import DocumentResponse


router = APIRouter(prefix="/documents", tags=["Documents"])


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

