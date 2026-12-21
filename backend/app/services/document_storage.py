
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

from fastapi import UploadFile

from app.core.storage import (
    DOCUMENT_STORAGE_PATH,
    DOCUMENT_QUARANTINE_PATH,
    MAX_UPLOAD_SIZE_BYTES,
    resolve_document_path,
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


@dataclass(frozen=True)
class QuarantinedDocument:
    """Reference to a temporarily quarantined document."""

    original_path: Path
    quarantine_path: Path


async def save_upload(upload: UploadFile, *, knowledge: bool = False) -> StoredDocument:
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

    # The shared Docker volume is persistent. Customer keys resolve only at its root.
    root = DOCUMENT_STORAGE_PATH / "knowledge" if knowledge else DOCUMENT_STORAGE_PATH
    root.mkdir(parents=True, exist_ok=True)
    storage_root = root.resolve()
    if knowledge and storage_root.parent != DOCUMENT_STORAGE_PATH.resolve():
        raise DocumentStorageError("Invalid knowledge storage directory.")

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


def _validate_quarantine_path(path: Path) -> Path:
    """
    Ensure a quarantine path belongs directly to the quarantine directory.
    """

    quarantine_root = DOCUMENT_QUARANTINE_PATH.resolve()
    resolved_path = path.resolve()

    if resolved_path.parent != quarantine_root:
        raise DocumentStorageError("Invalid quarantine path.")

    return resolved_path

def move_to_quarantine(
    storage_key: str,
    quarantine_key: str,
) -> QuarantinedDocument:
    """Move a document to its pre-assigned quarantine filename."""

    try:
        source_path = resolve_document_path(storage_key)

        if not source_path.is_file():
            raise DocumentStorageError(
                "Stored document does not exist."
            )

        if (
            not quarantine_key
            or Path(quarantine_key).name != quarantine_key
            or not quarantine_key.endswith(".quarantine")
        ):
            raise DocumentStorageError(
                "Invalid quarantine filename."
            )

        DOCUMENT_QUARANTINE_PATH.mkdir(
            parents=True,
            exist_ok=True,
        )

        quarantine_root = DOCUMENT_QUARANTINE_PATH.resolve()
        quarantine_path = quarantine_root / quarantine_key

        if quarantine_path.exists():
            raise DocumentStorageError(
                "Quarantine destination already exists."
            )

        source_path.rename(quarantine_path)

        return QuarantinedDocument(
            original_path=source_path,
            quarantine_path=quarantine_path,
        )

    except ValueError as exc:
        raise DocumentStorageError(
            "Invalid document storage reference."
        ) from exc

    except OSError as exc:
        raise DocumentStorageError(
            "Unable to quarantine the stored document."
        ) from exc


def get_quarantined_document(
    storage_key: str,
    quarantine_key: str,
) -> QuarantinedDocument:
    """Reconstruct and validate a quarantined document reference."""

    try:
        original_path = resolve_document_path(storage_key)

        if (
            not quarantine_key
            or Path(quarantine_key).name != quarantine_key
            or not quarantine_key.endswith(".quarantine")
        ):
            raise DocumentStorageError("Invalid quarantine filename.")

        quarantine_root = DOCUMENT_QUARANTINE_PATH.resolve()
        quarantine_path = (quarantine_root / quarantine_key).resolve()

        if quarantine_path.parent != quarantine_root:
            raise DocumentStorageError("Invalid quarantine path.")

        return QuarantinedDocument(
            original_path=original_path,
            quarantine_path=quarantine_path,
        )

    except ValueError as exc:
        raise DocumentStorageError(
            "Invalid document storage reference."
        ) from exc

def restore_from_quarantine(
    quarantined_document: QuarantinedDocument,
) -> None:
    """
    Restore a quarantined document to its original location.
    """

    try:
        quarantine_path = _validate_quarantine_path(
            quarantined_document.quarantine_path
        )

        if not quarantine_path.is_file():
            raise DocumentStorageError(
                "Quarantined document does not exist."
            )

        original_path = resolve_document_path(
            quarantined_document.original_path.name
        )

        if original_path != quarantined_document.original_path:
            raise DocumentStorageError(
                "Invalid original document path."
            )

        if original_path.exists():
            raise DocumentStorageError(
                "Original document path already exists."
            )

        DOCUMENT_STORAGE_PATH.mkdir(
            parents=True,
            exist_ok=True,
        )

        quarantine_path.replace(original_path)

    except ValueError as exc:
        raise DocumentStorageError(
            "Invalid document restoration path."
        ) from exc

    except OSError as exc:
        raise DocumentStorageError(
            "Unable to restore the quarantined document."
        ) from exc


def permanently_delete_quarantined(
    quarantined_document: QuarantinedDocument,
) -> None:
    """
    Permanently remove a quarantined document.
    """

    try:
        quarantine_path = _validate_quarantine_path(
            quarantined_document.quarantine_path
        )

        if not quarantine_path.is_file():
            raise DocumentStorageError(
                "Quarantined document does not exist."
            )

        quarantine_path.unlink()

    except OSError as exc:
        raise DocumentStorageError(
            "Unable to permanently delete the quarantined document."
        ) from exc
