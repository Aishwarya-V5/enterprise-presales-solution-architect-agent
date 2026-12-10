
import hashlib
import secrets
import uuid
from datetime import datetime, timedelta, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.refresh_token import RefreshToken


REFRESH_TOKEN_EXPIRE_DAYS = 7


class InvalidRefreshTokenError(Exception):
    """Raised when a refresh token is invalid, expired or revoked."""


class RefreshTokenReuseDetected(Exception):
    """Raised when an already-rotated refresh token is reused."""


def generate_refresh_token() -> str:
    """Generate a cryptographically secure opaque refresh token."""
    return secrets.token_urlsafe(48)


def hash_refresh_token(token: str) -> str:
    """Hash a refresh token before storing it in the database."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def create_refresh_token(
    db: Session,
    user_id: uuid.UUID,
    family_id: uuid.UUID | None = None,
) -> str:
    """Create and persist a refresh token.

    A new family is created for each login session.
    Rotated tokens reuse the existing family ID.
    """
    raw_token = generate_refresh_token()

    refresh_token = RefreshToken(
        user_id=user_id,
        family_id=family_id or uuid.uuid4(),
        token_hash=hash_refresh_token(raw_token),
        expires_at=datetime.now(timezone.utc)
        + timedelta(days=REFRESH_TOKEN_EXPIRE_DAYS),
    )

    db.add(refresh_token)
    db.flush()

    return raw_token


def get_valid_refresh_token(
    db: Session,
    raw_token: str,
) -> RefreshToken:
    """Retrieve and lock a valid refresh token."""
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


def rotate_refresh_token(
    db: Session,
    raw_token: str,
) -> str:
    """Rotate a refresh token while protecting against concurrent reuse.

    The caller owns the transaction and must commit or roll it back.
    On RefreshTokenReuseDetected, the caller MUST commit the family
    revocation before returning an authentication error.
    """
    token_hash = hash_refresh_token(raw_token)

    # First identify the token family without acquiring a row lock.
    family_id = db.scalar(
        select(RefreshToken.family_id).where(
            RefreshToken.token_hash == token_hash
        )
    )

    if family_id is None:
        raise InvalidRefreshTokenError

    # Lock every token in this family in deterministic order.
    # This prevents competing rotations from locking family rows
    # in inconsistent orders.
    family_tokens = db.scalars(
        select(RefreshToken)
        .where(RefreshToken.family_id == family_id)
        .order_by(RefreshToken.id)
        .with_for_update()
    ).all()

    current_token = next(
        (
            token
            for token in family_tokens
            if token.token_hash == token_hash
        ),
        None,
    )

    if current_token is None:
        raise InvalidRefreshTokenError

    now = datetime.now(timezone.utc)

    # A previously rotated token is being reused.
    if current_token.revoked_at is not None:
        if current_token.replaced_by_id is not None:
            for token in family_tokens:
                if token.revoked_at is None:
                    token.revoked_at = now

            db.flush()
            raise RefreshTokenReuseDetected

        raise InvalidRefreshTokenError

    if current_token.expires_at <= now:
        raise InvalidRefreshTokenError

    # Generate the replacement in the same session family.
    replacement_raw_token = create_refresh_token(
        db=db,
        user_id=current_token.user_id,
        family_id=current_token.family_id,
    )

    replacement = db.scalar(
        select(RefreshToken).where(
            RefreshToken.token_hash
            == hash_refresh_token(replacement_raw_token)
        )
    )

    if replacement is None:
        raise RuntimeError("Replacement refresh token was not persisted.")

    # Invalidate the old token and link it to its replacement.
    current_token.revoked_at = now
    current_token.replaced_by_id = replacement.id

    db.flush()

    return replacement_raw_token


def revoke_refresh_token(
    db: Session,
    raw_token: str,
) -> None:
    """Revoke one active refresh token."""
    refresh_token = get_valid_refresh_token(db, raw_token)
    refresh_token.revoked_at = datetime.now(timezone.utc)
    db.flush()
