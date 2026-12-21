"""Hybrid ranking of eligible passages in an authorized knowledge scope."""

import re
from typing import NamedTuple

from sqlalchemy import and_, func, or_, select

from app.ai.services.knowledge_embedder import MODEL, EmbeddingError, embed_query
from app.models.knowledge_document import KnowledgeDocument as Document
from app.models.knowledge_document import KnowledgeDocumentVersion as Version
from app.models.knowledge_embedding import KnowledgeEmbedding as Embedding
from app.models.knowledge_ingestion import KnowledgeChunk as Chunk
from app.models.knowledge_ingestion import KnowledgeExtractedBlock as Block
from app.services.knowledge_filter import eligible_chunk


class Hit(NamedTuple):
    content: str
    source: dict
    distance: float | None


def _matches(field, values):
    label = func.jsonb_array_elements_text(Version.attributes[field]).column_valued("label")
    return select(label).where(func.lower(label).in_(
        [v.strip().lower() for v in values]
    )).correlate(Version).exists()


def _scope(version_id, workspace_id, vendors, domains, products):
    if (version_id is None) == (workspace_id is None):
        raise ValueError("Select one version or workspace.")
    if version_id is not None:
        predicates = [Version.id == version_id]
    else:
        # Select latest before filtering so a replaced manual cannot reappear.
        latest = (
            select(Version.knowledge_document_id, func.max(Version.version).label("revision"))
            .join(Document).where(Document.workspace_id == workspace_id)
            .group_by(Version.knowledge_document_id).subquery()
        )
        predicates = [Document.workspace_id == workspace_id,
                      Version.knowledge_document_id == latest.c.knowledge_document_id,
                      Version.version == latest.c.revision]
    if vendors:
        predicates.append(_matches("vendors", vendors))
    if domains:
        predicates.append(_matches("domains", domains))
    if products:
        predicates.append(or_(_matches("product_models", products),
                              _matches("product_families", products)))
    return predicates


def _keywords(question):
    stop = set("a an and are as compare capabilities contrast do does explain for how in is "
               "of on or table the to what which with".split())
    words = re.findall(r"[^\W_]+", question.lower())
    return list(dict.fromkeys(w for w in words if w not in stop and len(w) <= 80))[:24]


def retrieve(db, question, *, version_id=None, workspace_id=None, vendors=(),
             domains=(), products=(), limit=3, comparison=None):
    """Fuse independent keyword and cosine ranks. Caller checks workspace access."""
    if not 1 <= limit <= 10:
        raise ValueError("Expected 1 to 10 results.")
    scope = _scope(version_id, workspace_id, vendors, domains, products)
    base = (
        select(Chunk.id, Chunk.content, Block.source_location, Version.version,
               Version.id.label("version_id"), Document.id.label("document_id"))
        .select_from(Chunk).join(Block).join(Version).join(Document)
        .where(*scope, eligible_chunk())
    )
    priority = [Chunk.content.regexp_match(comparison, flags="i").desc()] if comparison else []
    candidates, scores = {}, {}

    def add(rows):
        for rank, row in enumerate(rows, 1):
            candidates[row.id] = row
            scores[row.id] = scores.get(row.id, 0) + 1 / (60 + rank)

    words = _keywords(question)
    if words:
        tokens = func.to_tsvector("simple", Chunk.content)
        query = func.to_tsquery("simple", " | ".join(words))
        add(db.execute(base.where(tokens.bool_op("@@")(query)).order_by(
            *priority, func.ts_rank_cd(tokens, query, 32).desc(), Chunk.id
        ).limit(40)))

    vectors = base.join(Embedding, and_(Embedding.chunk_id == Chunk.id,
                                        Embedding.model_name == MODEL))
    if db.scalar(vectors.with_only_columns(Chunk.id).limit(1)) is not None:
        try:
            distance = Embedding.embedding.cosine_distance(embed_query(question))
        except EmbeddingError:
            if not candidates:
                raise
        else:
            add(db.execute(vectors.add_columns(distance.label("distance")).order_by(
                *priority, distance, Chunk.id
            ).limit(40)))

    hits, seen = [], set()
    for key in sorted(scores, key=lambda k: (-scores[k], k)):
        row = candidates[key]
        identity = (row.version_id, " ".join(row.content.split()))
        if identity in seen:
            continue
        seen.add(identity)
        source = dict(row.source_location, version=row.version, version_id=str(row.version_id),
                      document_id=str(row.document_id), chunk_id=str(row.id))
        hits.append(Hit(row.content, source, getattr(row, "distance", None)))
        if len(hits) == limit:
            break
    return hits
