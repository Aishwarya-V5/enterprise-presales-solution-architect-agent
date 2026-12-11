from pathlib import Path

DOCUMENT_STORAGE_PATH = Path("/app/storage/documents")

MAX_UPLOAD_SIZE_BYTES = 25 * 1024 * 1024  # 25 MB

ALLOWED_CONTENT_TYPES = {
    "application/pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
}