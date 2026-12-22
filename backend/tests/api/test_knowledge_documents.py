import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import patch
from uuid import UUID, uuid4

import pymupdf
import pytest
from docx import Document as WordDocument
from fastapi.testclient import TestClient
from google.genai.errors import APIError
from openpyxl import Workbook
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError

from app.core.token_service import create_access_token
from app.database.session import SessionLocal
from app.models.knowledge_embedding_job import KnowledgeEmbeddingJob
from app.workers.knowledge_embedding_worker import process_next_batch
from app.main import app
from app.models.document import Document
from app.models.knowledge_document import KnowledgeDocumentVersion
from app.models.knowledge_embedding import KnowledgeEmbedding
from app.models.knowledge_ingestion import KnowledgeChunk, KnowledgeExtractedBlock
from app.knowledge_search import search
from app.models.organization import Organization
from app.models.organization_member import OrganizationMember
from app.models.project import Project
from app.models.workspace import Workspace
from app.services import document_storage


PDF = b"%PDF-1.7\nexample"
FORM = {"title": " Integration guide ", "document_type": "guide"}
PATH = "/api/v1/workspaces/{}/knowledge-documents"


@pytest.fixture
def api(processing_context, tmp_path, monkeypatch):
    monkeypatch.setattr(document_storage, "DOCUMENT_STORAGE_PATH", tmp_path)
    db = processing_context["db"]
    customer = db.get(Document, processing_context["document_id"])
    workspace_id = db.get(Project, customer.project_id).workspace_id
    token = create_access_token(customer.uploaded_by)
    with TestClient(app, headers={"Authorization": f"Bearer {token}"}) as client:
        yield client, PATH.format(workspace_id), db, customer, tmp_path


@pytest.fixture
def organization(api):
    _, _, db, customer, _ = api
    org = Organization(name="Test", slug=uuid4().hex)
    db.add(org)
    db.flush()
    workspace = Workspace(name="Team", workspace_type="organization", organization_id=org.id)
    member = OrganizationMember(
        organization_id=org.id, user_id=customer.uploaded_by, role="member"
    )
    db.add_all([workspace, member])
    db.commit()
    try:
        yield PATH.format(workspace.id), org, member
    finally:
        db.rollback()
        db.delete(org)
        db.commit()


def upload(client, path, content=PDF, **fields):
    data = {} if path.endswith("/versions") else FORM
    return client.post(
        path, data=data | fields, files={"file": ("guide.pdf", content, "text/plain")}
    )


def test_upload_and_history(api):
    client, path, _, _, root = api
    metadata = '{"attributes":{"vendors":["A","B"]},"source_revision":"A"}'
    created = upload(client, path, metadata=metadata)
    assert created.status_code == 201, created.text
    first = created.json()
    assert first["version"] == 1
    assert first["attributes"] == {"vendors": ["A", "B"]}
    assert first["checksum_sha256"] == sha256(PDF).hexdigest()
    assert first["content_type"] == "application/pdf"
    assert "storage_key" not in first and "uploaded_by" not in first
    guide, = client.get(path).json()
    assert guide["title"] == "Integration guide"
    assert guide["id"] == first["knowledge_document_id"]
    versions = f"{path}/{guide['id']}/versions"
    second = upload(client, versions, PDF + b"2")
    assert second.status_code == 201, second.text
    assert second.json()["version"] == 2
    assert client.get(versions).json() == [second.json(), first]
    assert client.get(versions + "?offset=1&limit=1").json() == [first]
    assert {p.read_bytes() for p in (root / "knowledge").iterdir()} == {PDF, PDF + b"2"}
    assert client.delete(versions).status_code == 405
    assert client.put(versions).status_code == 405


def test_concurrent_appends(api):
    client, path, *_ = api
    guide = upload(client, path).json()["knowledge_document_id"]
    versions = f"{path}/{guide}/versions"
    with ThreadPoolExecutor(max_workers=2) as pool:
        responses = list(pool.map(lambda data: upload(client, versions, data), [PDF+b"A", PDF+b"B"]))
    assert sorted(r.json()["version"] for r in responses) == [2, 3]
    assert [v["version"] for v in client.get(versions).json()] == [3, 2, 1]


def test_missing_auth(api):
    client, path, _, _, root = api
    client.headers.clear()
    for endpoint in [path, f"{path}/{uuid4()}/versions"]:
        assert client.get(endpoint).status_code == 401
        assert upload(client, endpoint).status_code == 401
    assert not list(root.iterdir())


def test_workspace_isolation(api, organization):
    client, path, db, customer, root = api
    team, org, member = organization
    guide = upload(client, path).json()["knowledge_document_id"]
    assert client.get(team).json() == []
    for document_id in (guide, customer.id, uuid4()):
        endpoint = f"{team}/{document_id}/versions"
        assert client.get(endpoint).status_code == 404
        assert upload(client, endpoint).status_code == 404
    assert len(list((root / "knowledge").iterdir())) == 1
    db.delete(member)
    db.commit()
    assert client.get(team).status_code == 403
    assert upload(client, team).status_code == 403
    assert client.get(PATH.format(uuid4())).status_code == 404


def test_organization_roles(api, organization):
    client, _, db, _, root = api
    team, org, member = organization
    guide = upload(client, team).json()["knowledge_document_id"]
    versions = f"{team}/{guide}/versions"
    member.role = "admin"
    db.commit()
    assert upload(client, versions).status_code == 201
    member.role = "viewer"
    db.commit()
    for endpoint in (team, versions):
        assert client.get(endpoint).status_code == 200
        assert upload(client, endpoint).status_code == 403
    assert len(list((root / "knowledge").iterdir())) == 2
    org.is_active = False
    db.commit()
    assert client.get(team).status_code == 403


@pytest.mark.parametrize("fields", [
    {"title": "   "}, {"document_type": " "}, {"metadata": "invalid"},
    {"metadata": '{"version":8}'}, {"metadata": '{"source_url":"https://u:p@example.com"}'},
    {"metadata": '{"attributes":{"domains":[" "]}}'},
])
def test_invalid_metadata(api, fields):
    client, path, _, _, root = api
    assert upload(client, path, **fields).status_code == 422
    assert not list(root.iterdir())


def test_invalid_files(api, monkeypatch):
    client, path, _, _, root = api
    assert upload(client, path, b"bad signature").status_code == 415
    monkeypatch.setattr(document_storage, "MAX_UPLOAD_SIZE_BYTES", 5)
    assert upload(client, path).status_code == 413
    assert not list((root / "knowledge").iterdir())


def test_failed_commit_removes_file_and_record(api):
    client, path, _, _, root = api
    with patch("sqlalchemy.orm.Session.commit", side_effect=SQLAlchemyError("secret")):
        result = upload(client, path)
    assert result.status_code == 500 and "secret" not in result.text
    assert not list((root / "knowledge").iterdir())
    assert client.get(path).json() == []


def test_swagger_multipart(api):
    client, *_ = api
    schema = client.get("/openapi.json").json()
    base = PATH.format("{workspace_id}")
    for endpoint in (base, base + "/{document_id}/versions"):
        routes = schema["paths"][endpoint]
        assert set(routes) == {"get", "post"}
        assert routes["post"]["security"]
        body = routes["post"]["requestBody"]["content"]["multipart/form-data"]
        fields = schema["components"]["schemas"][body["schema"]["$ref"].split("/")[-1]]
        assert {"file", "metadata"} <= fields["properties"].keys()


def ingestion_url(path, version):
    return f"{path}/{version['knowledge_document_id']}/versions/{version['id']}/ingestion"


def sample_file(extension):
    if extension == "pdf":
        with pymupdf.open() as pdf:
            pdf.new_page().insert_text((30, 50), "Storage")
            pdf.new_page().insert_text((30, 50), "Networking")
            return pdf.tobytes()
    stream = BytesIO()
    if extension == "xlsx":
        file = Workbook()
        file.active.append(["Vendor", "Product"])
    else:
        file = WordDocument()
        file.add_paragraph("Long paragraph " * 400)
    file.save(stream)
    return stream.getvalue()


@pytest.mark.parametrize("extension, location", [
    ("pdf", "page_number"), ("xlsx", "sheet_name"), ("docx", "paragraph_index"),
])
def test_ingestion_citations_and_repeat(api, extension, location):
    client, path, db, _, _ = api
    name = f"manual.{extension}"
    data = client.post(path, data=FORM, files={"file": (name, sample_file(extension))}).json()
    endpoint = ingestion_url(path, data)
    assert client.get(endpoint).json()["status"] == "pending"
    result = client.post(endpoint)
    assert result.status_code == 200, result.text
    assert result.json()["status"] == "ingested"
    assert result.json()["block_count"] == (2 if extension == "pdf" else 1)
    assert result.json()["chunk_count"] >= (3 if extension == "docx" else 1)
    with patch("app.services.knowledge_ingestion_service.parse_document") as parser:
        assert client.post(endpoint).json() == client.get(endpoint).json() == result.json()
        parser.assert_not_called()
    blocks = db.scalars(select(KnowledgeExtractedBlock).where(
        KnowledgeExtractedBlock.version_id == data["id"]
    )).all()
    assert len(blocks) == result.json()["block_count"]
    for block in blocks:
        assert block.source_location["filename"] == name
        assert location in block.source_location
        assert block.parser_version
        assert block.extraction_metadata["parser_version"] == block.parser_version
        chunks = db.scalars(select(KnowledgeChunk).where(
            KnowledgeChunk.block_id == block.id
        ).order_by(KnowledgeChunk.start_offset)).all()
        assert chunks[0].start_offset == 0 and chunks[-1].end_offset == len(block.content)
        for previous, current in zip(chunks, chunks[1:]):
            assert current.start_offset == previous.end_offset - 200
            assert previous.content[-200:] == current.content[:200]
        assert all(c.content == block.content[c.start_offset:c.end_offset] for c in chunks)


def test_ingestion_permissions_and_ownership(api, organization):
    client, path, db, customer, _ = api
    team, _, member = organization
    data = upload(client, team).json()
    endpoint = ingestion_url(team, data)
    member.role = "viewer"
    db.commit()
    with patch("app.services.knowledge_ingestion_service.parse_document") as parser:
        assert client.get(endpoint).status_code == 200
        assert client.post(endpoint).status_code == 403
        for url in (ingestion_url(path, data), ingestion_url(path, {
            **data, "knowledge_document_id": customer.id,
        })):
            assert client.get(url).status_code == client.post(url).status_code == 404
        client.headers.clear()
        assert client.get(endpoint).status_code == client.post(endpoint).status_code == 401
        parser.assert_not_called()


def test_ingestion_version_isolation_and_lock(api):
    client, path, db, _, _ = api
    data = upload(client, path, sample_file("pdf")).json()
    endpoint = ingestion_url(path, data)
    db.scalar(select(KnowledgeDocumentVersion).where(
        KnowledgeDocumentVersion.id == data["id"]
    ).with_for_update())
    assert client.post(endpoint).status_code == 409
    db.rollback()
    assert client.post(endpoint).status_code == 200
    newer = upload(client, f"{path}/{data['knowledge_document_id']}/versions").json()
    new_url = ingestion_url(path, newer)
    assert client.post(new_url).status_code == 422
    assert client.get(new_url).json()["status"] == "pending"
    assert client.get(endpoint).json()["status"] == "ingested"


def test_ingestion_detects_corrupt_or_missing_source(api):
    client, path, _, _, root = api
    endpoint = ingestion_url(path, upload(client, path).json())
    source, = (root / "knowledge").iterdir()
    source.write_bytes(b"X" * len(PDF))
    assert client.post(endpoint).status_code == 409
    source.unlink()
    assert client.post(endpoint).status_code == 409
    assert client.get(endpoint).json()["block_count"] == 0


def test_ingestion_failure_rollback_and_retry(api):
    client, path, *_ = api
    endpoint = ingestion_url(path, upload(client, path, sample_file("pdf")).json())
    with patch("sqlalchemy.orm.Session.commit", side_effect=SQLAlchemyError("private")):
        result = client.post(endpoint)
    assert result.status_code == 500 and "private" not in result.text
    assert client.get(endpoint).json()["block_count"] == 0
    assert client.post(endpoint).json()["block_count"] == 2


@pytest.fixture
def embedder():
    with patch("app.ai.services.knowledge_embedder.get_gemini_client") as client:
        method = client.return_value.models.embed_content
        method.side_effect = lambda **kw: SimpleNamespace(embeddings=[
            SimpleNamespace(values=[3.0, 4.0] + [0.0] * 766) for _ in kw["contents"]
        ])
        yield method


def embedding_url(client, path):
    data = upload(client, path, sample_file("pdf")).json()
    url = ingestion_url(path, data)
    assert client.post(url).status_code == 200
    return url.removesuffix("ingestion") + "embeddings"


def test_embedding_batches_resume_and_stop(api, embedder):
    client, path, db, *_ = api
    url = embedding_url(client, path)
    assert client.get(url).json()["status"] == "pending"
    for size in (0, 33):
        assert client.post(url, params={"batch_size": size}).status_code == 422
    embedder.assert_not_called()
    first = client.post(url, params={"batch_size": 1}).json()
    assert first["status"] == "partial"
    assert first["embedded_chunks"] == first["remaining_chunks"] == 1
    assert first["model_name"] == "gemini-embedding-2"
    assert first["dimensions"] == 768
    assert "embedding" not in first
    args = embedder.call_args.kwargs
    assert args["config"].output_dimensionality == 768
    assert args["contents"][0].parts[0].text.endswith("Storage")
    assert client.post(url).json()["status"] == "complete"
    assert embedder.call_args.kwargs["contents"][0].parts[0].text.endswith("Networking")
    assert client.post(url).json()["processed_this_request"] == 0
    assert embedder.call_count == 2
    vectors = db.scalars(
        select(KnowledgeEmbedding.embedding)
        .join(KnowledgeChunk).join(KnowledgeExtractedBlock)
        .where(KnowledgeExtractedBlock.version_id == first["version_id"])
    ).all()
    assert len(vectors) == 2
    assert list(vectors[0][:2]) == pytest.approx([0.6, 0.8])


def test_rechunk_reuses_unchanged_vectors_and_replaces_only_changed(api, embedder, monkeypatch):
    from app.services import knowledge_ingestion_service as service
    client, path, db, *_ = api
    data = client.post(path, data=FORM, files={"file": ("long.docx", sample_file("docx"))}).json()
    endpoint = ingestion_url(path, data)
    with monkeypatch.context() as patcher:
        patcher.setattr(service, "CHUNK_OVERLAP", 0)
        assert client.post(endpoint).status_code == 200
    assert client.post(endpoint.removesuffix("ingestion") + "embeddings").status_code == 200
    version = db.get(KnowledgeDocumentVersion, data["id"], with_for_update=True)
    plan = service.rechunk_version(db, version)
    assert plan["reused"] == 1 and plan["obsolete"] > 0
    assert service.rechunk_version(db, version, apply=True) == plan
    assert service.rechunk_version(db, version)["new"] == 0
    vectors = db.scalars(select(KnowledgeEmbedding).join(KnowledgeChunk)
                         .join(KnowledgeExtractedBlock)
                         .where(KnowledgeExtractedBlock.version_id == version.id)).all()
    assert len(vectors) == 1


CONTENTS = "NAS . . . . . . \u00a0 21 SAN ........ 22 Security . . . . . 24"


def set_test_passages(db, url, contents):
    version_id = UUID(url.split("/")[-2])
    blocks = db.scalars(select(KnowledgeExtractedBlock).where(
        KnowledgeExtractedBlock.version_id == version_id
    ).order_by(KnowledgeExtractedBlock.sequence)).all()
    for block, content in zip(blocks, contents, strict=True):
        block.content = content
        chunk = db.scalar(select(KnowledgeChunk).where(KnowledgeChunk.block_id == block.id))
        chunk.content = content
        chunk.end_offset = len(content)
    db.commit()
    return version_id


def test_contents_skipped_before_bulk_embedding(api, embedder):
    client, path, db, *_ = api
    url = embedding_url(client, path)
    technical = "ACL 0... .... .... = Read .0.. .... .... = Write"
    set_test_passages(db, url, [CONTENTS, technical])
    status = client.get(url).json()
    assert status["excluded_chunks"] == status["remaining_chunks"] == 1
    bulk = url + "/bulk"
    assert client.post(bulk + "?chunk_limit=2").json()["chunk_limit"] == 1
    assert run_batch(bulk)
    item, = embedder.call_args.kwargs["contents"]
    assert item.parts[0].text.endswith(technical)
    assert client.get(url).json()["status"] == "complete"


def test_contents_only_never_calls_gemini(api, embedder):
    client, path, db, *_ = api
    url = embedding_url(client, path)
    set_test_passages(db, url, [CONTENTS, CONTENTS])
    status = client.post(url).json()
    assert status["status"] == "no_eligible_chunks"
    assert status["remaining_chunks"] == status["searchable_chunks"] == 0
    assert client.post(url + "/bulk?chunk_limit=1").status_code == 409
    embedder.assert_not_called()


def test_hybrid_workspace_latest_metadata_and_isolation(api, organization, embedder):
    client, path, db, *_ = api
    team, _, _ = organization
    workspace = UUID(path.split("/")[4])
    def manual(base, vendor, name):
        data = upload(client, base, sample_file("pdf"), metadata=json.dumps({
            "attributes": {"vendors": [vendor], "domains": ["Storage"],
                           "product_families": ["Arrays"], "product_models": [name]}
        }))
        version = data.json()
        ingestion = ingestion_url(path if base.startswith(path) else team, version)
        assert client.post(ingestion).status_code == 200
        url = ingestion.removesuffix("ingestion") + "embeddings"
        set_test_passages(db, url, [name + " storage", name + " capacity"])
        return version, url

    old, _ = manual(path, "A", "Old")
    manual(f"{path}/{old['knowledge_document_id']}/versions", "A", "Alpha")
    _, url = manual(path, "B", "Beta")
    manual(team, "A", "Private")
    def lookup(**filters):
        return search(db, None, "storage", workspace_id=workspace, **filters)

    assert {row.content for row in lookup()} == {"Alpha storage", "Beta storage"}
    assert lookup(products=["Old"]) == []
    assert lookup(vendors=["A"], products=["Beta"]) == []
    assert lookup(vendors=["a"], domains=["storage"], products=["arrays"])[0].source["version"] == 2
    assert lookup(products=["alpha"])[0].content == "Alpha storage"
    embedder.assert_not_called()
    assert client.post(url).status_code == 200
    assert lookup()[0].content == "Beta storage"
    assert lookup(limit=1)[0].distance is not None
    embedder.side_effect = TimeoutError()
    assert {r.content for r in lookup()} == {"Alpha storage", "Beta storage"}


def test_adjacent_passages_are_scoped_and_cited(api, organization, embedder):
    client, path, db, *_ = api
    team, _, _ = organization
    workspace = UUID(path.split("/")[4])
    version = upload(client, path, sample_file("pdf")).json()
    assert client.post(ingestion_url(path, version)).status_code == 200
    url = ingestion_url(path, version).removesuffix("ingestion") + "embeddings"
    set_test_passages(db, url, ["Specific unique prerequisite", "Following setup details"])
    other = upload(client, team, sample_file("pdf")).json()
    assert client.post(ingestion_url(team, other)).status_code == 200
    rows = search(db, None, "unique prerequisite", workspace_id=workspace, limit=1, adjacent=True)
    assert [r.content for r in rows] == ["Specific unique prerequisite", "Following setup details"]
    assert [r.source["page_number"] for r in rows] == [1, 2]
    assert rows[1].source["adjacent"] is True
    assert all(r.source["version_id"] == version["id"] for r in rows)


def test_adjacent_does_not_cross_version(api, embedder):
    client, path, db, *_ = api
    first = upload(client, path, sample_file("pdf")).json()
    assert client.post(ingestion_url(path, first)).status_code == 200
    url = ingestion_url(path, first).removesuffix("ingestion") + "embeddings"
    set_test_passages(db, url, ["Initial content", "Unique match final page"])
    second = upload(client, path + "/" + first["knowledge_document_id"] + "/versions",
                    sample_file("pdf")).json()
    assert client.post(ingestion_url(path, second)).status_code == 200
    rows = search(db, UUID(first["id"]), "unique match", limit=1, adjacent=True)
    assert len(rows) == 2
    assert all(row.source["version_id"] == first["id"] for row in rows)


def test_existing_vectors_preserved_but_contents_not_retrieved(api, embedder):
    client, path, db, *_ = api
    url = embedding_url(client, path)
    assert client.post(url).json()["embedded_chunks"] == 2
    technical = "See section ........ 12 for NAS support. SAN provides block access."
    version_id = set_test_passages(db, url, [CONTENTS, technical])
    status = client.get(url).json()
    assert status["embedded_chunks"] == status["total_chunks"] == 2
    assert status["searchable_chunks"] == status["excluded_chunks"] == 1
    assert status["remaining_chunks"] == 0
    result, = search(db, version_id, "NAS and SAN")
    assert result.content == technical


def test_embedding_authorization_and_ingestion(api, organization, embedder):
    client, path, db, *_ = api
    team, _, member = organization
    data = upload(client, team, sample_file("pdf")).json()
    base = ingestion_url(team, data).removesuffix("ingestion")
    url = base + "embeddings"
    assert client.get(url).json()["status"] == "requires_ingestion"
    assert client.post(url).status_code == 409
    assert client.post(base + "ingestion").status_code == 200
    assert client.post(url.replace(team, path)).status_code == 404
    member.role = "viewer"
    db.commit()
    assert client.get(url).status_code == 200
    assert client.post(url).status_code == 403
    client.headers.clear()
    assert client.post(url).status_code == 401
    assert client.get(url).status_code == 401
    embedder.assert_not_called()


@pytest.mark.parametrize("bad", [None, [1.0], [0.0]*768, [float("nan")]*768, [float("inf")]*768],
                         ids=["missing", "dimension", "zero", "nan", "infinity"])
def test_invalid_embedding_batch_is_atomic(api, embedder, bad):
    client, path, *_ = api
    url = embedding_url(client, path)
    embedder.side_effect = None
    items = [SimpleNamespace(values=[1.0]*768)]
    if bad is not None:
        items.append(SimpleNamespace(values=bad))
    embedder.return_value = SimpleNamespace(embeddings=items)
    assert client.post(url).status_code == 502
    assert client.get(url).json()["embedded_chunks"] == 0


def test_embedding_outage_preserves_progress(api, embedder):
    client, path, *_ = api
    url = embedding_url(client, path)
    assert client.post(url + "?batch_size=1").status_code == 200
    embedder.side_effect = TimeoutError("private")
    result = client.post(url)
    assert result.status_code == 503 and "private" not in result.text
    assert client.get(url).json()["remaining_chunks"] == 1


def test_embedding_lock_and_commit_failure(api, embedder):
    client, path, db, *_ = api
    url = embedding_url(client, path)
    version_id = client.get(url).json()["version_id"]
    db.scalar(select(KnowledgeDocumentVersion).where(
        KnowledgeDocumentVersion.id == version_id
    ).with_for_update())
    assert client.post(url).status_code == 409
    embedder.assert_not_called()
    db.rollback()
    with patch("sqlalchemy.orm.Session.commit", side_effect=SQLAlchemyError("private")):
        assert client.post(url).status_code == 500
    assert client.get(url).json()["embedded_chunks"] == 0


def run_batch(bulk):
    with SessionLocal.begin() as session:
        return process_next_batch(session, version_id=UUID(bulk.split("/")[-3]))


def test_bulk_limits_resume_and_duplicate_requests(api, embedder):
    client, path, *_ = api
    url = embedding_url(client, path)
    bulk = url + "/bulk"
    assert client.get(bulk).status_code == 404
    assert client.post(bulk).status_code == 422
    assert client.post(bulk + "?chunk_limit=0").status_code == 422
    assert client.post(bulk + "?chunk_limit=1").status_code == 202
    assert client.post(bulk + "?chunk_limit=2").status_code == 409
    assert client.post(url).status_code == 409
    embedder.assert_not_called()
    assert run_batch(bulk)
    assert not run_batch(bulk)
    assert client.get(bulk).json()["status"] == "completed"
    assert client.get(url).json()["remaining_chunks"] == 1
    assert client.post(bulk + "?chunk_limit=20").json()["chunk_limit"] == 1
    assert run_batch(bulk)
    assert client.get(url).json()["status"] == "complete"
    assert client.post(bulk + "?chunk_limit=1").status_code == 409
    assert embedder.call_count == 2


def test_bulk_pause_and_lock(api, embedder):
    client, path, db, *_ = api
    bulk = embedding_url(client, path) + "/bulk"
    job = client.post(bulk + "?chunk_limit=2&batch_size=1").json()
    db.get(KnowledgeDocumentVersion, job["version_id"], with_for_update=True)
    assert not run_batch(bulk)
    db.rollback()
    assert run_batch(bulk)
    assert client.get(bulk).json()["processed"] == 1
    assert client.post(bulk + "/pause").json()["status"] == "paused"
    assert not run_batch(bulk)
    assert embedder.call_count == 1


def test_bulk_retry_then_complete(api, embedder):
    client, path, *_ = api
    bulk = embedding_url(client, path) + "/bulk"
    job = client.post(bulk + "?chunk_limit=2&batch_size=1").json()
    assert run_batch(bulk)
    good = embedder.side_effect
    embedder.side_effect = APIError(429, {"error": {"details": [{"retryDelay": "120s"}]}})
    before = datetime.now(timezone.utc)
    assert run_batch(bulk)
    retry = client.get(bulk).json()
    assert retry["status"] == "retrying" and retry["processed"] == 1
    assert datetime.fromisoformat(retry["next_attempt_at"]) >= before + timedelta(seconds=120)
    assert not run_batch(bulk)
    with SessionLocal.begin() as db:
        db.get(KnowledgeEmbeddingJob, job["version_id"]).next_attempt_at = before
    embedder.side_effect = good
    assert run_batch(bulk)
    final = client.get(bulk).json()
    assert final["status"] == "completed" and final["processed"] == 2
    assert final["failures"] == 0


def test_bulk_permissions_rechecked(api, organization, embedder):
    client, path, db, *_ = api
    team, _, member = organization
    bulk = embedding_url(client, team) + "/bulk"
    assert client.post(bulk.replace(team, path) + "?chunk_limit=2").status_code == 404
    assert client.post(bulk + "?chunk_limit=2").status_code == 202
    member.role = "viewer"
    db.commit()
    assert client.post(bulk + "/pause").status_code == 403
    assert client.post(bulk + "?chunk_limit=1").status_code == 403
    assert run_batch(bulk)
    assert client.get(bulk).json()["error_code"] == "access_revoked"
    client.headers.clear()
    assert client.get(bulk).status_code == 401
    embedder.assert_not_called()


def test_bulk_permanent_failure(api, embedder):
    client, path, *_ = api
    bulk = embedding_url(client, path) + "/bulk"
    client.post(bulk + "?chunk_limit=2")
    embedder.side_effect = RuntimeError("secret")
    assert run_batch(bulk)
    assert not run_batch(bulk)
    result = client.get(bulk)
    assert result.json()["status"] == "failed" and "secret" not in result.text


def test_bulk_retry_limit(api, embedder):
    client, path, *_ = api
    bulk = embedding_url(client, path) + "/bulk"
    job = client.post(bulk + "?chunk_limit=2").json()
    embedder.side_effect = TimeoutError()
    for _ in range(5):
        with SessionLocal.begin() as db:
            db.get(KnowledgeEmbeddingJob, job["version_id"]).next_attempt_at = (
                datetime.now(timezone.utc) - timedelta(seconds=1)
            )
        assert run_batch(bulk)
    assert not run_batch(bulk)
    assert client.get(bulk).json()["status"] == "failed"
    assert embedder.call_count == 5


def test_knowledge_qa_access_and_sources(api, organization):
    client, path, db, *_ = api
    team, _, member = organization
    db.delete(member)
    db.commit()
    body = {"question": "What is a switch?"}
    with patch("app.api.v1.knowledge_documents.ask") as ask:
        assert client.post(path + "/ask", json=body, headers={"Authorization": ""}).status_code == 401
        assert client.post(team + "/ask", json=body).status_code == 403
        assert client.post(path + "/ask", json=body | {"passages": ["fake"]}).status_code == 422
        ask.assert_not_called()
    from app.ai.services.knowledge_answer import Answer, Claim
    from app.services.knowledge_retrieval import Hit
    answer = Answer(claims=[Claim(sentence="A device.", quote="device", passage=1)])
    with patch("app.api.v1.knowledge_documents.ask", return_value={
        "answer": answer, "rows": [Hit("A device.", {"page_number": 3}, None)]
    }) as ask:
        result = client.post(path + "/ask", json=body)
        assert result.status_code == 200
        assert result.json()["sources"] == {"1": {"page_number": 3}}
        assert ask.call_args.kwargs["workspace_id"] == UUID(path.split("/")[4])


def test_focused_search_merges_worksheet_and_keeps_scope(api, organization):
    client, path, db, *_ = api
    team, _, _ = organization
    for base, label in [(path, "NFS"), (team, "Private NFS")]:
        version = upload(client, base, sample_file("pdf")).json()
        url = ingestion_url(base, version)
        assert client.post(url).status_code == 200
        set_test_passages(db, url.removesuffix("ingestion") + "embeddings",
                          [label + " configuration worksheet",
                           label + " Parameters for access -name -address -port"])
    trace = {}
    rows = search(db, None, "What are the prerequisites for configuring NFS?",
                  workspace_id=UUID(path.split("/")[4]), trace=trace)
    assert len(rows) == len({row.source["chunk_id"] for row in rows}) == 2
    assert "Parameters" in rows[0].content
    assert all("Private" not in row.content for row in rows)
    assert "focused" in trace["candidates"][0]["ranks"]
    assert "NFS" not in json.dumps(trace)


def test_definition_beats_repeated_mentions(api):
    client, path, db, *_ = api
    version = upload(client, path, sample_file("pdf")).json()
    url = ingestion_url(path, version)
    assert client.post(url).status_code == 200
    definition = "Backup steps. A storage area network (SAN) consists of connected hosts and storage."
    set_test_passages(db, url.removesuffix("ingestion") + "embeddings",
                      ["SAN updates. SAN configuration. SAN releases. SAN backup.", definition])
    trace = {}
    rows = search(db, None, "what is san", workspace_id=UUID(path.split("/")[4]), trace=trace)
    assert rows[0].content == definition
    assert trace["candidates"][0]["ranks"]["definition"] == 1
