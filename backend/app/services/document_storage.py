
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

from fastapi import UploadFile

from app.core.storage import (
    DOCUMENT_STORAGE_PATH,
    MAX_UPLOAD_SIZE_BYTES,
)


CHUNK_SIZE_BYTES = 1024 * 1024  # 1 MB

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".xlsx"}


class DocumentStorageError(Exception):
    """Base exception for document storage failures."""


class UploadTooLargeError(DocumentStorageError):
    """Raised when an upload exceeds the configured size limit."""


class EmptyUploadError(DocumentStorageError):
    """Raised when an uploaded file is empty."""


class UnsupportedFileExtensionError(DocumentStorageError):
    """Raised when the uploaded filename has an unsupported extension."""


@dataclass(frozen=True)
class StoredDocument:
    """Metadata returned after a document is safely stored."""

    storage_key: str
    storage_path: Path
    size_bytes: int
    checksum_sha256: str


async def save_upload(upload: UploadFile) -> StoredDocument:
    """
    Stream an uploaded document to private storage.

    The original filename is never used as the storage path.
    """

    original_filename = upload.filename or ""
    extension = Path(original_filename).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise UnsupportedFileExtensionError(
            f"Unsupported file extension: {extension or 'missing'}"
        )

    DOCUMENT_STORAGE_PATH.mkdir(parents=True, exist_ok=True)

    storage_root = DOCUMENT_STORAGE_PATH.resolve()

    storage_key = f"{uuid4().hex}{extension}"
    final_path = (storage_root / storage_key).resolve()

    if final_path.parent != storage_root:
        raise DocumentStorageError("Invalid storage path.")

    temporary_path = storage_root / f".{uuid4().hex}.part"

    file_hash = sha256()
    total_size = 0

    try:
        with temporary_path.open("xb") as destination:
            while chunk := await upload.read(CHUNK_SIZE_BYTES):
                total_size += len(chunk)

                if total_size > MAX_UPLOAD_SIZE_BYTES:
                    raise UploadTooLargeError(
                        "File exceeds the maximum allowed size of 25 MB."
                    )

                file_hash.update(chunk)
                destination.write(chunk)

        if total_size == 0:
            raise EmptyUploadError("Uploaded file is empty.")

        temporary_path.replace(final_path)

        return StoredDocument(
            storage_key=storage_key,
            storage_path=final_path,
            size_bytes=total_size,
            checksum_sha256=file_hash.hexdigest(),
        )

    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise

    finally:
        await upload.close()
