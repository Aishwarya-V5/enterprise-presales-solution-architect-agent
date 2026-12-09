
import hashlib
import secrets
import uuid
from datetime import datetime, timedelta, timezone

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from app.models.refresh_token import RefreshToken


REFRESH_TOKEN_EXPIRE_DAYS = 7


class InvalidRefreshTokenError(Exception):
    """Raised when a refresh token is invalid or expired."""


class RefreshTokenReuseError(InvalidRefreshTokenError):
    """Raised when a previously rotated token is reused."""


def generate_refresh_token() -> str:
    """Generate a cryptographically secure random refresh token."""

    return secrets.token_urlsafe(48)


def hash_refresh_token(token: str) -> str:
    """Return the SHA-256 hash of a refresh token."""

    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def create_refresh_token(
    db: Session,
    user_id: uuid.UUID,
    family_id: uuid.UUID | None = None,
) -> str:
    """Create and persist a hashed refresh-token record."""

    raw_token = generate_refresh_token()

    refresh_token = RefreshToken(
        user_id=user_id,
        family_id=family_id or uuid.uuid4(),
        token_hash=hash_refresh_token(raw_token),
        expires_at=(
            datetime.now(timezone.utc)
            + timedelta(days=REFRESH_TOKEN_EXPIRE_DAYS)
        ),
    )

    db.add(refresh_token)
    db.flush()

    return raw_token


def get_valid_refresh_token(
    db: Session,
    raw_token: str,
) -> RefreshToken:
    """Retrieve a valid refresh token while locking its database row."""

    token_hash = hash_refresh_token(raw_token)

    refresh_token = db.scalar(
        select(RefreshToken)
        .where(RefreshToken.token_hash == token_hash)
        .with_for_update()
    )

    if refresh_token is None:
        raise InvalidRefreshTokenError

    now = datetime.now(timezone.utc)

    if refresh_token.revoked_at is not None:
        raise InvalidRefreshTokenError

    if refresh_token.expires_at <= now:
        raise InvalidRefreshTokenError

    return refresh_token


def revoke_refresh_token(
    db: Session,
    raw_token: str,
) -> None:
    """Revoke an active refresh token."""

    refresh_token = get_valid_refresh_token(db, raw_token)

    refresh_token.revoked_at = datetime.now(timezone.utc)

    db.flush()


def rotate_refresh_token(
    db: Session,
    raw_token: str,
) -> str:
    """
    Rotate a refresh token within the caller's database transaction.

    The caller must commit successful rotation or roll back failures.
    Reuse detection revokes the token family and commits that revocation.
    """

    token_hash = hash_refresh_token(raw_token)

    current_token = db.scalar(
        select(RefreshToken)
        .where(RefreshToken.token_hash == token_hash)
        .with_for_update()
    )

    if current_token is None:
        raise InvalidRefreshTokenError

    now = datetime.now(timezone.utc)

    # A previously rotated token is being reused.
    if current_token.revoked_at is not None:
        if current_token.replaced_by_id is not None:
            db.execute(
                update(RefreshToken)
                .where(
                    RefreshToken.family_id == current_token.family_id,
                    RefreshToken.revoked_at.is_(None),
                )
                .values(revoked_at=now)
            )
            db.commit()

            raise RefreshTokenReuseError(
                "Refresh-token reuse detected. Session family revoked."
            )

        raise InvalidRefreshTokenError

    if current_token.expires_at <= now:
        raise InvalidRefreshTokenError

    # Lock the token family before creating its replacement.
    db.execute(
        select(RefreshToken.id)
        .where(RefreshToken.family_id == current_token.family_id)
        .with_for_update()
    ).all()

    # Recheck state after acquiring family locks.
    db.refresh(current_token)

    if current_token.revoked_at is not None:
        raise InvalidRefreshTokenError

    if current_token.expires_at <= now:
        raise InvalidRefreshTokenError

    # Create replacement within the same session family.
    new_raw_token = create_refresh_token(
        db=db,
        user_id=current_token.user_id,
        family_id=current_token.family_id,
    )

    replacement = db.scalar(
        select(RefreshToken)
        .where(
            RefreshToken.token_hash == hash_refresh_token(new_raw_token)
        )
    )

    if replacement is None:
        raise RuntimeError("Failed to create replacement refresh token.")

    current_token.revoked_at = now
    current_token.replaced_by_id = replacement.id

    db.flush()

    return new_raw_token


def revoke_token_family(
    db: Session,
    family_id: uuid.UUID,
) -> None:
    """Revoke every active token belonging to a session family."""

    now = datetime.now(timezone.utc)

    db.execute(
        update(RefreshToken)
        .where(
            RefreshToken.family_id == family_id,
            RefreshToken.revoked_at.is_(None),
        )
        .values(revoked_at=now)
    )

    db.flush()
