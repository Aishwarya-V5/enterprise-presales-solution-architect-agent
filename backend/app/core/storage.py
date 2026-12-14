
from pathlib import Path

DOCUMENT_STORAGE_PATH = Path("/app/storage/documents")

MAX_UPLOAD_SIZE_BYTES = 25 * 1024 * 1024  # 25 MB

ALLOWED_CONTENT_TYPES = {
    "application/pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
}


def resolve_document_path(storage_key: str) -> Path:
    """
    Resolve a stored document path safely within the storage directory.

    Reject absolute paths and path traversal attempts.
    """

    if not storage_key or Path(storage_key).name != storage_key:
        raise ValueError("Invalid document storage key.")

    storage_root = DOCUMENT_STORAGE_PATH.resolve()
    document_path = (storage_root / storage_key).resolve()

    if document_path.parent != storage_root:
        raise ValueError("Document path is outside the storage directory.")

    return document_path

DOCUMENT_QUARANTINE_PATH = (
    DOCUMENT_STORAGE_PATH / ".quarantine"
)