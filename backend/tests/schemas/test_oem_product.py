from datetime import datetime, timezone
from uuid import uuid4

import pytest
from pydantic import ValidationError

from app.schemas.oem_product import (
    OEMProductCreate,
    OEMProductResponse,
    OEMProductUpdate,
)


def test_create_oem_product_with_valid_data():
    product = OEMProductCreate(
        oem_name="Veeam",
        product_name="Veeam Data Platform",
        category="Backup",
        description="Enterprise data protection platform.",
        capabilities=["Backup", "Recovery"],
        use_cases=["Enterprise data protection"],
    )

    assert product.oem_name == "Veeam"
    assert product.product_name == "Veeam Data Platform"
    assert len(product.capabilities) == 2


def test_create_oem_product_trims_text_fields():
    product = OEMProductCreate(
        oem_name=" Veeam ",
        product_name=" Veeam Data Platform ",
        category=" Backup ",
        description=" Enterprise data protection. ",
    )

    assert product.oem_name == "Veeam"
    assert product.product_name == "Veeam Data Platform"
    assert product.category == "Backup"
    assert product.description == "Enterprise data protection."


def test_create_oem_product_rejects_blank_required_fields():
    with pytest.raises(ValidationError):
        OEMProductCreate(
            oem_name=" ",
            product_name="Veeam Data Platform",
            category="Backup",
            description="Enterprise data protection.",
        )


def test_create_oem_product_rejects_unexpected_fields():
    with pytest.raises(ValidationError):
        OEMProductCreate(
            oem_name="Veeam",
            product_name="Veeam Data Platform",
            category="Backup",
            description="Enterprise data protection.",
            unknown_field="unexpected",
        )


def test_create_oem_product_uses_independent_default_collections():
    first = OEMProductCreate(
        oem_name="OEM A",
        product_name="Product A",
        category="Backup",
        description="Product description.",
    )
    second = OEMProductCreate(
        oem_name="OEM B",
        product_name="Product B",
        category="Storage",
        description="Another product.",
    )

    first.capabilities.append("Backup")

    assert second.capabilities == []


def test_update_oem_product_accepts_partial_updates():
    update = OEMProductUpdate(
        description="Updated product description."
    )

    assert update.description == "Updated product description."
    assert update.oem_name is None


def test_update_oem_product_rejects_blank_text():
    with pytest.raises(ValidationError):
        OEMProductUpdate(description="   ")


def test_update_oem_product_rejects_unexpected_fields():
    with pytest.raises(ValidationError):
        OEMProductUpdate(
            is_active=False,
        )


def test_oem_product_response_validates_output():
    product = OEMProductResponse(
        id=uuid4(),
        oem_name="Veeam",
        product_name="Veeam Data Platform",
        category="Backup",
        description="Enterprise data protection platform.",
        capabilities=["Backup"],
        use_cases=["Enterprise backup"],
        specifications={},
        limitations=[],
        compatibility={},
        source_references=[],
        is_active=True,
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )

    assert product.is_active is True
    assert product.oem_name == "Veeam"