from pathlib import Path
from zipfile import BadZipFile, ZipFile

from fastapi import HTTPException, UploadFile, status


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
