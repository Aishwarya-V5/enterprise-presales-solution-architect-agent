
"""API tests for the global OEM product catalogue."""

from datetime import datetime, timezone
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.exc import IntegrityError

from app.main import app
from app.database.session import get_db
from app.dependencies.authentication import get_current_user
from app.models.oem_product import OEMProduct
from app.models.user import User


class FakeScalarResult:
    def __init__(self, products: list[OEMProduct]) -> None:
        self.products = products

    def all(self) -> list[OEMProduct]:
        return self.products


class FakeDB:
    """Small database substitute for isolated API-boundary tests."""

    def __init__(self) -> None:
        self.products: dict[UUID, OEMProduct] = {}
        self.last_statement = None
        self.commit_error: Exception | None = None

    
    def add(self, product: OEMProduct) -> None:
        """Simulate ORM/database defaults when adding a product."""

        if product.id is None:
            product.id = uuid4()

        if product.capabilities is None:
            product.capabilities = []

        if product.use_cases is None:
            product.use_cases = []

        if product.specifications is None:
            product.specifications = {}

        if product.limitations is None:
            product.limitations = []

        if product.compatibility is None:
            product.compatibility = {}

        if product.source_references is None:
            product.source_references = []

        if product.is_active is None:
            product.is_active = True

        now = datetime.now(timezone.utc)

        if product.created_at is None:
            product.created_at = now

        if product.updated_at is None:
            product.updated_at = now

        self.products[product.id] = product

       

    def get(self, model, product_id: UUID):
        return self.products.get(product_id)

    def scalars(self, statement):
        self.last_statement = statement
        return FakeScalarResult(list(self.products.values()))

    def commit(self) -> None:
        if self.commit_error is not None:
            raise self.commit_error

    def refresh(self, instance) -> None:
        return None

    def rollback(self) -> None:
        return None


@pytest.fixture
def api():
    db = FakeDB()

    app.dependency_overrides[get_db] = lambda: db

    def authenticate(user: User) -> None:
        app.dependency_overrides[get_current_user] = lambda: user

    with TestClient(app) as client:
        yield client, db, authenticate

    app.dependency_overrides.clear()


@pytest.fixture
def admin_user() -> User:
    return User(
        id=uuid4(),
        email="catalog-admin@example.com",
        is_active=True,
    )


@pytest.fixture
def regular_user() -> User:
    return User(
        id=uuid4(),
        email="regular-user@example.com",
        is_active=True,
    )


@pytest.fixture
def sample_product() -> OEMProduct:
    return OEMProduct(
        id=uuid4(),
        oem_name="Example OEM",
        product_name="Example Backup Platform",
        category="Backup",
        description="Example product for API testing.",
        capabilities=["backup", "recovery"],
        use_cases=["server backup"],
        specifications={"deployment": "on-premises"},
        limitations=[],
        compatibility={},
        source_references=[],
        is_active=True,
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )


@pytest.fixture
def configure_admin(monkeypatch, admin_user):
    monkeypatch.setattr(
        "app.services.oem_catalog_permission_service.get_settings",
        lambda: SimpleNamespace(
            oem_catalog_admin_emails={"catalog-admin@example.com"}
        ),
    )
    return admin_user


def test_list_requires_authentication(api):
    client, _, _ = api

    response = client.get("/api/v1/oem-products")

    assert response.status_code == 401


def test_list_products_returns_authenticated_results(
    api,
    regular_user,
    sample_product,
):
    client, db, authenticate = api
    authenticate(regular_user)
    db.add(sample_product)

    response = client.get("/api/v1/oem-products")

    assert response.status_code == 200
    assert len(response.json()) == 1
    assert response.json()[0]["product_name"] == "Example Backup Platform"


def test_list_products_applies_pagination_and_category_filter(
    api,
    regular_user,
):
    client, db, authenticate = api
    authenticate(regular_user)

    response = client.get(
        "/api/v1/oem-products",
        params={
            "offset": 5,
            "limit": 10,
            "category": "Backup",
        },
    )

    assert response.status_code == 200

    statement = str(db.last_statement).lower()
    assert "limit" in statement
    assert "offset" in statement
    assert "category" in statement


def test_get_product_returns_product(
    api,
    regular_user,
    sample_product,
):
    client, db, authenticate = api
    authenticate(regular_user)
    db.add(sample_product)

    response = client.get(
        f"/api/v1/oem-products/{sample_product.id}"
    )

    assert response.status_code == 200
    assert response.json()["id"] == str(sample_product.id)


def test_get_missing_product_returns_404(api, regular_user):
    client, _, authenticate = api
    authenticate(regular_user)

    response = client.get(
        f"/api/v1/oem-products/{uuid4()}"
    )

    assert response.status_code == 404


def test_create_product_as_admin(
    api,
    configure_admin,
    monkeypatch,
):
    client, _, authenticate = api
    authenticate(configure_admin)

    payload = {
        "oem_name": "Example OEM",
        "product_name": "Example Storage Platform",
        "category": "Storage",
        "description": "Example storage product.",
        "capabilities": ["block storage"],
        "use_cases": ["enterprise storage"],
        "specifications": {"protocol": "iSCSI"},
        "limitations": [],
        "compatibility": {},
        "source_references": [],
    }

    response = client.post(
        "/api/v1/oem-products",
        json=payload,
    )

    assert response.status_code == 201
    assert response.json()["product_name"] == "Example Storage Platform"
    assert response.json()["is_active"] is True


def test_regular_user_cannot_create_product(
    api,
    regular_user,
    monkeypatch,
):
    monkeypatch.setattr(
        "app.services.oem_catalog_permission_service.get_settings",
        lambda: SimpleNamespace(
            oem_catalog_admin_emails={"catalog-admin@example.com"}
        ),
    )

    client, _, authenticate = api
    authenticate(regular_user)

    response = client.post(
        "/api/v1/oem-products",
        json={
            "oem_name": "Example OEM",
            "product_name": "Restricted Product",
            "category": "Storage",
            "description": "Test product.",
        },
    )

    assert response.status_code == 403


def test_create_duplicate_product_returns_409(
    api,
    configure_admin,
):
    client, db, authenticate = api
    authenticate(configure_admin)

    db.commit_error = IntegrityError(
        "INSERT",
        {},
        Exception("duplicate"),
    )

    response = client.post(
        "/api/v1/oem-products",
        json={
            "oem_name": "Example OEM",
            "product_name": "Duplicate Product",
            "category": "Storage",
            "description": "Test product.",
        },
    )

    assert response.status_code == 409


def test_update_product_as_admin(
    api,
    configure_admin,
    sample_product,
):
    client, db, authenticate = api
    authenticate(configure_admin)
    db.add(sample_product)

    response = client.patch(
        f"/api/v1/oem-products/{sample_product.id}",
        json={"description": "Updated description."},
    )

    assert response.status_code == 200
    assert response.json()["description"] == "Updated description."


def test_update_product_rejects_empty_payload(
    api,
    configure_admin,
    sample_product,
):
    client, db, authenticate = api
    authenticate(configure_admin)
    db.add(sample_product)

    response = client.patch(
        f"/api/v1/oem-products/{sample_product.id}",
        json={},
    )

    assert response.status_code == 422


def test_update_missing_product_returns_404(
    api,
    configure_admin,
):
    client, _, authenticate = api
    authenticate(configure_admin)

    response = client.patch(
        f"/api/v1/oem-products/{uuid4()}",
        json={"description": "Updated description."},
    )

    assert response.status_code == 404


def test_update_rejects_null_values(
    api,
    configure_admin,
    sample_product,
):
    client, db, authenticate = api
    authenticate(configure_admin)
    db.add(sample_product)

    response = client.patch(
        f"/api/v1/oem-products/{sample_product.id}",
        json={"description": None},
    )

    assert response.status_code == 422


def test_deactivate_product_as_admin(
    api,
    configure_admin,
    sample_product,
):
    client, db, authenticate = api
    authenticate(configure_admin)
    db.add(sample_product)

    response = client.patch(
        f"/api/v1/oem-products/{sample_product.id}/deactivate"
    )

    assert response.status_code == 200
    assert response.json()["is_active"] is False


def test_deactivate_product_is_idempotent(
    api,
    configure_admin,
    sample_product,
):
    client, db, authenticate = api
    authenticate(configure_admin)

    sample_product.is_active = False
    db.add(sample_product)

    response = client.patch(
        f"/api/v1/oem-products/{sample_product.id}/deactivate"
    )

    assert response.status_code == 200
    assert response.json()["is_active"] is False


def test_regular_user_cannot_deactivate_product(
    api,
    regular_user,
    sample_product,
    monkeypatch,
):
    monkeypatch.setattr(
        "app.services.oem_catalog_permission_service.get_settings",
        lambda: SimpleNamespace(
            oem_catalog_admin_emails={"catalog-admin@example.com"}
        ),
    )

    client, db, authenticate = api
    authenticate(regular_user)
    db.add(sample_product)

    response = client.patch(
        f"/api/v1/oem-products/{sample_product.id}/deactivate"
    )

    assert response.status_code == 403
