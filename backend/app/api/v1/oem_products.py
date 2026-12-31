
"""Global OEM product catalogue API."""

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from app.database.session import get_db
from app.dependencies.authentication import get_current_user
from app.models.oem_product import OEMProduct
from app.models.user import User
from app.schemas.oem_product import (
    OEMProductCreate,
    OEMProductResponse,
    OEMProductUpdate,
)
from app.services.oem_catalog_permission_service import (
    OEMCatalogAccessDeniedError,
    require_oem_catalog_admin,
)


router = APIRouter(
    prefix="/oem-products",
    tags=["OEM Product Catalogue"],
    responses={
        401: {"description": "Authentication required"},
        403: {"description": "OEM catalogue administration denied"},
        404: {"description": "OEM product not found"},
    },
)

DB = Annotated[Session, Depends(get_db)]
CurrentUser = Annotated[User, Depends(get_current_user)]


def _require_admin(user: User) -> None:
    """Enforce global OEM catalogue administration permission."""

    try:
        require_oem_catalog_admin(user)
    except OEMCatalogAccessDeniedError:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You are not authorized to manage the OEM catalogue.",
        ) from None


@router.get("", response_model=list[OEMProductResponse])
def list_oem_products(
    db: DB,
    user: CurrentUser,
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    category: Annotated[str | None, Query(min_length=1, max_length=100)] = None,
    is_active: bool = True,
) -> list[OEMProduct]:
    """List OEM products with pagination and optional category filtering."""

    statement = select(OEMProduct).where(
        OEMProduct.is_active == is_active
    )

    if category is not None:
        statement = statement.where(
            OEMProduct.category.ilike(category.strip())
        )

    statement = (
        statement
        .order_by(OEMProduct.oem_name, OEMProduct.product_name)
        .offset(offset)
        .limit(limit)
    )

    return list(db.scalars(statement).all())


@router.get("/{product_id}", response_model=OEMProductResponse)
def get_oem_product(
    product_id: UUID,
    db: DB,
    user: CurrentUser,
) -> OEMProduct:
    """Retrieve an OEM product by its identifier."""

    product = db.get(OEMProduct, product_id)

    if product is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="OEM product not found.",
        )

    return product


@router.post(
    "",
    response_model=OEMProductResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_oem_product(
    payload: OEMProductCreate,
    db: DB,
    user: CurrentUser,
) -> OEMProduct:
    """Create a curated OEM product. Restricted to catalogue administrators."""

    _require_admin(user)

    product = OEMProduct(**payload.model_dump())
    db.add(product)

    try:
        db.commit()
        db.refresh(product)
        return product

    except IntegrityError:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An OEM product with this OEM and product name already exists.",
        ) from None

    except SQLAlchemyError:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unable to create OEM product.",
        ) from None


@router.patch("/{product_id}", response_model=OEMProductResponse)
def update_oem_product(
    product_id: UUID,
    payload: OEMProductUpdate,
    db: DB,
    user: CurrentUser,
) -> OEMProduct:
    """Update an existing OEM product. Restricted to catalogue administrators."""

    _require_admin(user)

    product = db.get(OEMProduct, product_id)

    if product is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="OEM product not found.",
        )

    updates = payload.model_dump(exclude_unset=True)

    if not updates:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="At least one field must be provided.",
        )

    if any(value is None for value in updates.values()):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Updated fields cannot be null.",
        )

    for field, value in updates.items():
        setattr(product, field, value)

    try:
        db.commit()
        db.refresh(product)
        return product

    except IntegrityError:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="The update conflicts with an existing OEM product.",
        ) from None

    except SQLAlchemyError:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unable to update OEM product.",
        ) from None


@router.patch(
    "/{product_id}/deactivate",
    response_model=OEMProductResponse,
)
def deactivate_oem_product(
    product_id: UUID,
    db: DB,
    user: CurrentUser,
) -> OEMProduct:
    """Deactivate an OEM product without deleting its historical record."""

    _require_admin(user)

    product = db.get(OEMProduct, product_id)

    if product is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="OEM product not found.",
        )

    if not product.is_active:
        return product

    product.is_active = False

    try:
        db.commit()
        db.refresh(product)
        return product

    except SQLAlchemyError:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unable to deactivate OEM product.",
        ) from None
