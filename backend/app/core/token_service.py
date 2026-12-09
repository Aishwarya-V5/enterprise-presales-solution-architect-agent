
from datetime import datetime, timedelta, timezone
from uuid import UUID

import jwt
from jwt.exceptions import InvalidTokenError

from app.core.config import settings


class TokenVerificationError(Exception):
    """Raised when a JWT cannot be verified."""


def create_access_token(user_id: UUID) -> str:
    """Create a signed, short-lived access token for a user."""

    now = datetime.now(timezone.utc)

    payload = {
        "sub": str(user_id),
        "iat": now,
        "exp": now + timedelta(
            minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES
        ),
        "type": "access",
    }

    return jwt.encode(
        payload,
        settings.JWT_SECRET_KEY,
        algorithm=settings.JWT_ALGORITHM,
    )


def decode_access_token(token: str) -> dict:
    """Verify and decode an access token."""

    try:
        payload = jwt.decode(
            token,
            settings.JWT_SECRET_KEY,
            algorithms=[settings.JWT_ALGORITHM],
            options={"require": ["sub", "iat", "exp", "type"]},
        )

        if payload.get("type") != "access":
            raise TokenVerificationError("Invalid token type.")

        UUID(payload["sub"])

        return payload

    except (InvalidTokenError, ValueError, TypeError, KeyError) as exc:
        raise TokenVerificationError(
            "Invalid or expired access token."
        ) from exc
