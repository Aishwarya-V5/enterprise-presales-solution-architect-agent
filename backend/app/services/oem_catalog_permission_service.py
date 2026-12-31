"""Authorization rules for the global OEM product catalogue."""

from app.core.config import get_settings
from app.models.user import User


class OEMCatalogAccessDeniedError(PermissionError):
    """Raised when a user cannot manage the OEM catalogue."""


def require_oem_catalog_admin(user: User) -> None:
    """Require the user to be an active, configured OEM catalogue administrator."""

    if not user.is_active:
        raise OEMCatalogAccessDeniedError(
            "You are not authorized to manage the OEM catalogue."
        )

    settings = get_settings()

    configured_admin_emails = settings.oem_catalog_admin_emails
    user_email = user.email.strip().lower()

    if user_email not in configured_admin_emails:
        raise OEMCatalogAccessDeniedError(
            "You are not authorized to manage the OEM catalogue."
        )