from uuid import uuid4

import pytest
from sqlalchemy.exc import IntegrityError

from app.models.document import Document
from app.models.knowledge_document import KnowledgeDocument, KnowledgeDocumentVersion
from app.models.project import Project


@pytest.fixture
def repository(processing_context):
    db = processing_context["db"]
    customer = db.get(Document, processing_context["document_id"])
    workspace_id = db.get(Project, customer.project_id).workspace_id
    guide = KnowledgeDocument(
        workspace_id=workspace_id, title="Integration guide", document_type="guide"
    )
    db.add(guide)
    db.flush()
    return db, guide, customer


def version(guide, customer, **changes):
    fields = dict(
        knowledge_document_id=guide.id,
        uploaded_by=customer.uploaded_by,
        version=1,
        storage_key=f"{uuid4().hex}.pdf",
        original_filename="guide.pdf",
        content_type="application/pdf",
        file_size_bytes=123,
        checksum_sha256="a" * 64,
    )
    return KnowledgeDocumentVersion(**(fields | changes))


def test_independent_versions_and_source_metadata(repository):
    db, guide, customer = repository
    other = KnowledgeDocument(
        workspace_id=guide.workspace_id, title="Internal standard", document_type="standard"
    )
    db.add(other)
    db.flush()
    labels = {"vendors": ["A", "B"], "domains": ["storage", "networking"]}
    first = version(guide, customer, attributes=labels, source_revision="Rev A")
    second = version(guide, customer, version=2, checksum_sha256="b" * 64)
    internal = version(other, customer)
    db.add_all([first, second, internal])
    db.flush()
    db.expire_all()
    assert first.attributes == labels
    assert first.source_revision == "Rev A"
    assert first.created_at.tzinfo is not None
    assert second.attributes == {}
    assert internal.version == first.version == 1
    assert second.version == 2


@pytest.mark.parametrize(
    "changes, code",
    [
        ({}, "23505"),
        ({"version": 0}, "23514"),
        ({"version": 2, "file_size_bytes": 0}, "23514"),
        ({"version": 2, "checksum_sha256": "G" * 64}, "23514"),
        ({"version": 2, "attributes": []}, "23514"),
        ({"version": 2, "storage_key": " "}, "23514"),
        ({"version": 2, "uploaded_by": uuid4()}, "23503"),
    ],
)
def test_database_constraints(repository, changes, code):
    db, guide, customer = repository
    db.add(version(guide, customer))
    db.flush()
    db.add(version(guide, customer, **changes))
    with pytest.raises(IntegrityError) as exc:
        db.flush()
    assert exc.value.orig.sqlstate == code


def test_customer_document_cannot_own_knowledge_versions(repository):
    db, guide, customer = repository
    db.add(version(guide, customer, knowledge_document_id=customer.id))
    with pytest.raises(IntegrityError) as exc:
        db.flush()
    assert exc.value.orig.sqlstate == "23503"


def test_deleting_guide_removes_only_its_versions(repository):
    db, guide, customer = repository
    item = version(guide, customer)
    db.add(item)
    db.flush()
    item_id, customer_id = item.id, customer.id
    db.delete(guide)
    db.flush()
    db.expunge_all()
    assert db.get(KnowledgeDocumentVersion, item_id) is None
    assert db.get(Document, customer_id) is not None
