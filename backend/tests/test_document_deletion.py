
from types import SimpleNamespace
from uuid import UUID

import pytest
from sqlalchemy.exc import IntegrityError

from app.services.document_deletion import (
    DocumentDeletionConflictError,
    delete_document_safely,
)


def test_delete_document_creates_pending_job():
    document = SimpleNamespace(
        id=UUID("11111111-1111-1111-1111-111111111111"),
        storage_key="document.pdf",
    )

    class FakeSession:
        def __init__(self):
            self.added = None
            self.committed = False
            self.refreshed = False

        def add(self, instance):
            self.added = instance

        def commit(self):
            self.committed = True

        def refresh(self, instance):
            self.refreshed = True
            instance.id = UUID(
                "22222222-2222-2222-2222-222222222222"
            )

    db = FakeSession()

    result = delete_document_safely(db, document)

    assert result == UUID("22222222-2222-2222-2222-222222222222")
    assert db.committed is True
    assert db.refreshed is True
    assert db.added.document_id == document.id
    assert db.added.storage_key == document.storage_key
    assert db.added.status == "pending"
    assert db.added.attempts == 0
    assert db.added.manual_review_required is False
    assert db.added.quarantine_key.endswith(".quarantine")


def test_delete_document_rolls_back_on_duplicate_job():
    document = SimpleNamespace(
        id=UUID("11111111-1111-1111-1111-111111111111"),
        storage_key="document.pdf",
    )

    class FakeSession:
        rolled_back = False

        def add(self, instance):
            pass

        def commit(self):
            raise IntegrityError(
                "INSERT",
                {},
                Exception("duplicate key"),
            )

        def rollback(self):
            self.rolled_back = True

    db = FakeSession()

    with pytest.raises(DocumentDeletionConflictError):
        delete_document_safely(db, document)

    assert db.rolled_back is True


def test_delete_document_rolls_back_on_unexpected_error():
    document = SimpleNamespace(
        id=UUID("11111111-1111-1111-1111-111111111111"),
        storage_key="document.pdf",
    )

    class FakeSession:
        rolled_back = False

        def add(self, instance):
            pass

        def commit(self):
            raise RuntimeError("database unavailable")

        def rollback(self):
            self.rolled_back = True

    db = FakeSession()

    with pytest.raises(RuntimeError, match="database unavailable"):
        delete_document_safely(db, document)

    assert db.rolled_back is True
