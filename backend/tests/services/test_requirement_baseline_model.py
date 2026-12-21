import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from pydantic import ValidationError
from sqlalchemy import inspect, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.schema import CreateSchema, DropSchema

from app.database.session import engine
from app.models.document import Document
from app.models.document_extracted_block import DocumentExtractedBlock
from app.models.requirement_baseline import RequirementBaseline
from app.schemas.requirement_baseline import RequirementBaselineSnapshot


def make_baseline(document_id, block_id, version=1):
    question_id, evidence_id, answer_id = uuid4(), uuid4(), uuid4()
    ref = dict(answer_id=answer_id, question_id=question_id, source="customer")
    snapshot = RequirementBaselineSnapshot(
        document_id=document_id, schema_version="1.0.0", model_name="test-model",
        context_hash="a" * 64,
        summary=dict(
            total_requirements=1, resolved=1, partially_resolved=0,
            unresolved=0, conflicting=0, design_eligible=1,
            requires_attention=0, design_eligibility_percentage=100,
        ),
        requirements=[dict(
            requirement_uuid=uuid4(), requirement_id="REQ-001",
            original_description="The solution must support 100 virtual machines.",
            domain="compute", requirement_type="technical", priority="mandatory",
            extraction_confidence=0.9, assessment_status="resolved",
            updated_understanding="Support 100 VMs with 16 GB each.",
            assessment_confidence=0.95, reasoning="Customer specified memory.",
            design_eligible=True, clarification_question_ids=[question_id],
            supporting_answers=[ref], evidence_ids=[evidence_id],
            evidence=[dict(
                evidence_id=evidence_id, block_id=block_id, block_sequence=0,
                quoted_text="100 virtual machines",
                source_location=dict(filename="processing-test.pdf", file_type="pdf", page_number=1),
            )],
            questions=[dict(
                question_id=question_id, source="agent", evidence_ids=[evidence_id],
                question="How much memory per VM?",
                answers=[
                    dict(answer_id=uuid4(), question_id=question_id, source="architect",
                         answer="Estimate 8 GB", recorded_at=datetime(2026, 1, 1, tzinfo=timezone.utc)),
                    dict(**ref, answer="16 GB", recorded_at=datetime(2026, 1, 2, tzinfo=timezone.utc)),
                ],
            )],
        )],
    )
    return RequirementBaseline(
        document_id=document_id, version=version, schema_version=snapshot.schema_version,
        model_name=snapshot.model_name, context_hash=snapshot.context_hash,
        snapshot=snapshot.model_dump(mode="json"),
    )


@pytest.fixture
def baseline(processing_context):
    return make_baseline(processing_context["document_id"], processing_context["block_id"])


def test_historical_jsonb_round_trip(processing_context, baseline):
    db = processing_context["db"]
    expected = RequirementBaselineSnapshot.model_validate(baseline.snapshot)
    db.add(baseline)
    db.commit()
    uid = baseline.id
    assert isinstance(uid, UUID)
    db.delete(db.get(DocumentExtractedBlock, processing_context["block_id"]))
    db.commit()
    db.expunge(baseline)
    stored = db.get(RequirementBaseline, uid)
    assert stored.created_at.utcoffset() is not None
    assert RequirementBaselineSnapshot.model_validate(stored.snapshot) == expected
    assert "is_current" not in inspect(RequirementBaseline).columns
    assert db.scalar(text(
        "SELECT jsonb_typeof(snapshot) FROM requirement_baselines WHERE id = :id"
    ), {"id": uid}) == "object"


def test_incomplete_snapshot_rejected(baseline):
    with pytest.raises(ValidationError):
        baseline.snapshot = {"document_id": str(baseline.document_id)}


def test_versions_and_document_deletion(processing_context, baseline):
    db = processing_context["db"]
    doc = db.get(Document, baseline.document_id)
    other = Document(
        project_id=doc.project_id, uploaded_by=doc.uploaded_by,
        original_filename="other.pdf", storage_key=f"{uuid4()}.pdf",
        content_type="application/pdf", file_size_bytes=100, checksum_sha256="b" * 64,
    )
    db.add(other)
    db.flush()
    second = make_baseline(doc.id, processing_context["block_id"], 2)
    independent = make_baseline(other.id, uuid4(), 1)
    db.add_all([baseline, second, independent])
    db.flush()
    versions = select(RequirementBaseline.version).where(
        RequirementBaseline.document_id == doc.id
    ).order_by(RequirementBaseline.version.desc())
    assert db.scalars(versions).all() == [2, 1]
    db.delete(doc)
    db.flush()
    assert db.scalars(versions).all() == []
    assert db.scalar(select(RequirementBaseline.version).where(
        RequirementBaseline.document_id == other.id
    )) == 1


def test_duplicate_version(processing_context, baseline):
    db = processing_context["db"]
    db.add(baseline)
    db.flush()
    db.add(make_baseline(baseline.document_id, processing_context["block_id"]))
    with pytest.raises(IntegrityError) as exc:
        db.flush()
    assert exc.value.orig.diag.constraint_name == "uq_requirement_baselines_document_version"


@pytest.mark.parametrize("version", [0, -1])
def test_nonpositive_version(processing_context, baseline, version):
    db = processing_context["db"]
    baseline.version = version
    db.add(baseline)
    with pytest.raises(IntegrityError) as exc:
        db.flush()
    assert exc.value.orig.diag.constraint_name == "ck_requirement_baselines_version"


@pytest.mark.parametrize("value", ["a" * 63, "g" * 64, "A" * 64])
def test_invalid_hash(processing_context, baseline, value):
    db = processing_context["db"]
    baseline.context_hash = value
    baseline.snapshot["context_hash"] = value
    db.add(baseline)
    with pytest.raises(IntegrityError) as exc:
        db.flush()
    assert exc.value.orig.diag.constraint_name == "ck_requirement_baselines_context_hash"


def test_metadata_mismatch(processing_context, baseline):
    db = processing_context["db"]
    baseline.model_name = "different-model"
    db.add(baseline)
    with pytest.raises(IntegrityError) as exc:
        db.flush()
    assert exc.value.orig.diag.constraint_name == "ck_requirement_baselines_snapshot_metadata"


def test_missing_document(processing_context):
    db = processing_context["db"]
    db.add(make_baseline(uuid4(), uuid4()))
    with pytest.raises(IntegrityError) as exc:
        db.flush()
    assert exc.value.orig.sqlstate == "23503"


def test_migration_round_trip():
    # Give Alembic a private search path, including its own version table.
    schema = f"baseline_test_{uuid4().hex}"
    table = "requirement_baselines"
    revision = "18c404334f24"
    parent = "b231e83c5a91"

    def migrate(direction, target):
        subprocess.run(
            [sys.executable, "-m", "alembic", direction, target],
            cwd=Path(__file__).resolve().parents[2],
            env={**os.environ, "PGOPTIONS": f"-c search_path={schema}"},
            check=True, timeout=60,
        )

    with engine.begin() as conn:
        conn.execute(CreateSchema(schema))
    try:
        migrate("upgrade", parent)
        original = set(inspect(engine).get_table_names(schema=schema))
        assert table not in original and "users" in original
        uid = uuid4()
        with engine.begin() as conn:
            conn.execute(text(
                f"INSERT INTO {schema}.users "
                "(id, email, full_name, hashed_password, is_active, is_verified) "
                "VALUES (:id, 'test@example.com', 'Test', 'hash', true, false)"
            ), {"id": uid})

        for direction, target in [("upgrade", revision), ("downgrade", parent), ("upgrade", revision)]:
            migrate(direction, target)
            inspector = inspect(engine)
            expected = original | {table} if target == revision else original
            assert set(inspector.get_table_names(schema=schema)) == expected
            with engine.connect() as conn:
                assert conn.scalar(text(f"SELECT version_num FROM {schema}.alembic_version")) == target
                assert conn.scalar(text(f"SELECT id FROM {schema}.users")) == uid
            if target == revision:
                indexes = inspector.get_indexes(table, schema=schema)
                assert any(i["unique"] and i["column_names"] == ["document_id", "version"]
                           for i in indexes)
                checks = inspector.get_check_constraints(table, schema=schema)
                assert {c["name"] for c in checks} == {
                    "ck_requirement_baselines_version",
                    "ck_requirement_baselines_context_hash",
                    "ck_requirement_baselines_snapshot_metadata",
                }
                fk, = inspector.get_foreign_keys(table, schema=schema)
                assert fk["referred_table"] == "documents"
                assert fk["options"]["ondelete"] == "CASCADE"
    finally:
        with engine.begin() as conn:
            conn.execute(DropSchema(schema, cascade=True))
