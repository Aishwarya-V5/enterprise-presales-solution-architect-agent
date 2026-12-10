
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.security import hash_password
from app.models.user import User
from app.schemas.auth import UserRegister

from app.repositories.workspace_repository import create_personal_workspace
from app.core.security import verify_password
from app.core.token_service import create_access_token
from app.services.token_service import create_refresh_token

from app.models.refresh_token import RefreshToken
from app.services.token_service import (
    InvalidRefreshTokenError,
    RefreshTokenReuseDetected,
    create_refresh_token,
    hash_refresh_token,
    rotate_refresh_token,
)

class EmailAlreadyRegisteredError(Exception):
    """Raised when an email address is already registered."""



def register_user(db: Session, payload: UserRegister) -> User:
    """Register a user and create their personal workspace atomically."""

    email = str(payload.email).strip().lower()

    existing_user = db.scalar(
        select(User).where(User.email == email)
    )

    if existing_user:
        raise EmailAlreadyRegisteredError

    user = User(
        full_name=payload.full_name.strip(),
        email=email,
        hashed_password=hash_password(payload.password),
    )

    try:
        db.add(user)

        # Persist the user within the current transaction
        # so its generated UUID is available.
        db.flush()

        # Automatically create the user's personal workspace.
        create_personal_workspace(
            db=db,
            user_id=user.id,
            name="Personal Workspace",
        )

        # Commit both records together.
        db.commit()
        db.refresh(user)

        return user

    except IntegrityError as exc:
        db.rollback()
        raise EmailAlreadyRegisteredError from exc

    except Exception:
        db.rollback()
        raise

class InvalidCredentialsError(Exception):
    """Raised when login credentials are invalid."""


def login_user(
    db: Session,
    email: str,
    password: str,
) -> tuple[str, str]:
    """Authenticate a user and issue access and refresh tokens."""

    normalized_email = email.strip().lower()

    user = db.scalar(
        select(User).where(User.email == normalized_email)
    )

    if user is None:
        raise InvalidCredentialsError

    if not verify_password(password, user.hashed_password):
        raise InvalidCredentialsError

    if not user.is_active:
        raise InvalidCredentialsError

    try:
        access_token = create_access_token(user.id)

        refresh_token = create_refresh_token(
            db=db,
            user_id=user.id,
        )

        db.commit()

        return access_token, refresh_token

    except Exception:
        db.rollback()
        raise


def refresh_session(
    db: Session,
    raw_refresh_token: str,
) -> tuple[str, str]:
    """Rotate a refresh token and issue a new access token."""

    try:
        # Identify the user associated with the supplied token.
        token_hash = hash_refresh_token(raw_refresh_token)

        user_id = db.scalar(
            select(RefreshToken.user_id).where(
                RefreshToken.token_hash == token_hash
            )
        )

        if user_id is None:
            raise InvalidRefreshTokenError

        user = db.get(User, user_id)

        if user is None or not user.is_active:
            raise InvalidRefreshTokenError

        # Rotate the refresh token.
        new_refresh_token = rotate_refresh_token(
            db=db,
            raw_token=raw_refresh_token,
        )

        # Issue a new short-lived access token.
        new_access_token = create_access_token(user.id)

        # Persist the rotation.
        db.commit()

        return new_access_token, new_refresh_token

    except RefreshTokenReuseDetected as exc:
        # IMPORTANT: Persist family revocation before returning an error.
        db.commit()
        raise InvalidRefreshTokenError from exc

    except Exception:
        db.rollback()
        raise
