from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models.knowledge_document import KnowledgeDocument, KnowledgeDocumentVersion
from app.models.organization import Organization
from app.models.organization_member import OrganizationMember
from app.models.workspace import Workspace
from app.schemas.knowledge_document import VersionMetadata
from app.services.document_storage import StoredDocument


def can_access_knowledge(
    db: Session, workspace: Workspace, user_id: UUID, *, upload: bool
) -> bool:
    if workspace.workspace_type == "personal":
        return workspace.owner_user_id == user_id
    if workspace.workspace_type != "organization":
        return False
    role = db.scalar(
        select(OrganizationMember.role)
        .join(Organization, Organization.id == OrganizationMember.organization_id)
        .where(
            Organization.id == workspace.organization_id,
            Organization.is_active.is_(True),
            OrganizationMember.user_id == user_id,
        )
    )
    return role in {"admin", "member"} or (role == "viewer" and not upload)


def find_document(
    db: Session, workspace_id: UUID, document_id: UUID, *, lock: bool = False
) -> KnowledgeDocument | None:
    statement = select(KnowledgeDocument).where(
        KnowledgeDocument.workspace_id == workspace_id,
        KnowledgeDocument.id == document_id,
    )
    return db.scalar(statement.with_for_update() if lock else statement)


def append_version(
    db: Session, *, document: KnowledgeDocument, user_id: UUID,
    stored: StoredDocument, filename: str, content_type: str, metadata: VersionMetadata,
) -> KnowledgeDocumentVersion:
    """Caller owns the transaction and must insert or lock the parent first."""
    latest = db.scalar(
        select(func.max(KnowledgeDocumentVersion.version)).where(
            KnowledgeDocumentVersion.knowledge_document_id == document.id
        )
    )
    entry = KnowledgeDocumentVersion(
        knowledge_document_id=document.id,
        version=(latest or 0) + 1,
        uploaded_by=user_id,
        storage_key=stored.storage_key,
        original_filename=filename,
        content_type=content_type,
        checksum_sha256=stored.checksum_sha256,
        file_size_bytes=stored.size_bytes,
        source_url=str(metadata.source_url) if metadata.source_url else None,
        source_revision=metadata.source_revision,
        published_on=metadata.published_on,
        attributes=metadata.attributes.model_dump(exclude_unset=True),
    )
    db.add(entry)
    db.flush()
    return entry
