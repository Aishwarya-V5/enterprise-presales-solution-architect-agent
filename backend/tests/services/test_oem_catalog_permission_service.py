import pytest

from app.models.user import User
from app.services.oem_catalog_permission_service import (
    OEMCatalogAccessDeniedError,
    require_oem_catalog_admin,
)


def create_user(email: str, is_active: bool = True) -> User:
    return User(
        email=email,
        full_name="Test User",
        hashed_password="test-password-hash",
        is_active=is_active,
    )


def test_configured_admin_can_manage_oem_catalog(monkeypatch):
    user = create_user("admin@example.com")

    monkeypatch.setattr(
        "app.services.oem_catalog_permission_service.get_settings",
        lambda: type(
            "Settings",
            (),
            {"oem_catalog_admin_emails": {"admin@example.com"}},
        )(),
    )

    require_oem_catalog_admin(user)


def test_admin_email_comparison_is_case_insensitive(monkeypatch):
    user = create_user("ADMIN@EXAMPLE.COM")

    monkeypatch.setattr(
        "app.services.oem_catalog_permission_service.get_settings",
        lambda: type(
            "Settings",
            (),
            {"oem_catalog_admin_emails": {"admin@example.com"}},
        )(),
    )

    require_oem_catalog_admin(user)


def test_unconfigured_user_is_denied(monkeypatch):
    user = create_user("user@example.com")

    monkeypatch.setattr(
        "app.services.oem_catalog_permission_service.get_settings",
        lambda: type(
            "Settings",
            (),
            {"oem_catalog_admin_emails": {"admin@example.com"}},
        )(),
    )

    with pytest.raises(OEMCatalogAccessDeniedError):
        require_oem_catalog_admin(user)


def test_empty_allowlist_denies_everyone(monkeypatch):
    user = create_user("admin@example.com")

    monkeypatch.setattr(
        "app.services.oem_catalog_permission_service.get_settings",
        lambda: type(
            "Settings",
            (),
            {"oem_catalog_admin_emails": set()},
        )(),
    )

    with pytest.raises(OEMCatalogAccessDeniedError):
        require_oem_catalog_admin(user)


def test_inactive_user_is_denied(monkeypatch):
    user = create_user("admin@example.com", is_active=False)

    monkeypatch.setattr(
        "app.services.oem_catalog_permission_service.get_settings",
        lambda: type(
            "Settings",
            (),
            {"oem_catalog_admin_emails": {"admin@example.com"}},
        )(),
    )

    with pytest.raises(OEMCatalogAccessDeniedError):
        require_oem_catalog_admin(user)