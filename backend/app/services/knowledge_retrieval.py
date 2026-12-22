"""Hybrid ranking of eligible passages in an authorized knowledge scope."""

import re
from typing import NamedTuple

from sqlalchemy import Integer, and_, func, or_, select

from app.ai.services.knowledge_embedder import MODEL, EmbeddingError, embed_query
from app.models.knowledge_document import KnowledgeDocument as Document
from app.models.knowledge_document import KnowledgeDocumentVersion as Version
from app.models.knowledge_embedding import KnowledgeEmbedding as Embedding
from app.models.knowledge_ingestion import KnowledgeChunk as Chunk
from app.models.knowledge_ingestion import KnowledgeExtractedBlock as Block
from app.services.knowledge_intent import (
    CUES, DETAIL_SUFFIX, comparison_options, comparison_query, evidence_bonus, intent, subjects,
)
from app.services import knowledge_rerank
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


def _definition_patterns(words):
    """Match explicit definitions and parenthesized acronyms, including in long chunks."""
    terms = [w for w in words if w not in {"define", "means", "meaning", "please"}]
    if not 1 <= len(terms) <= 5:
        return None
    subject = r"[\s-]+".join(terms)
    direct = (rf"(\m{subject}\M|\({subject}\))\s+"
              r"(is (a|an|the)|are (a|an|the)|means|refers to|stands for|consists of|provides)\M")
    return direct, rf"\({subject}\)"


_COMPARISON_WORDS = frozenset(
    "compare comparison contrast differ differs difference differences key main major "
    "technical point points detail detailed explain mention list show me in and between "
    "vs versus".split()
)
_ACCESS_FACETS = "protocols hosts clients access data"


def broad_comparison(question):
    """Return both options when no aspect, such as "node limits", narrows the comparison."""
    question = question.removesuffix(DETAIL_SUFFIX)
    options = comparison_options(question)
    if len(options) != 2:
        return ()
    names = {word for option in options for word in re.findall(r"[^\W_]+", option.lower())}
    words = subjects(_keywords(comparison_query(question)))
    extra = [w for w in words if w not in names | _COMPARISON_WORDS and not w.isdigit()]
    return () if extra else options


def _balanced(db, question, options, *, limit, comparison, trace, scope_args):
    """
    Give each side its own evidence before passages that mention both.

    Ranking only paired mentions favours niche feature notes over the sections
    that define each side.
    """
    def search(query, **kwargs):
        return _rank(db, query, limit=limit, **scope_args, **kwargs)

    definitions = [search(f"what is {option}") for option in options]
    access = [search(f"{option} {_ACCESS_FACETS}", vector=False) for option in options]
    paired = search(question, comparison=comparison, trace=trace)

    hits, seen = [], set()

    def take(hit):
        identity = (hit.source["version_id"], " ".join(hit.content.split()))
        if identity not in seen and len(hits) < limit:
            seen.add(identity)
            hits.append(hit)

    # Keep about a fifth of the slots for direct contrasts.
    per_side = max(1, (limit - max(1, limit // 5)) // 2)
    queues = [iter([*definitions[i][:2], *access[i], *definitions[i][2:]]) for i in (0, 1)]
    for _ in range(per_side):
        for queue in queues:
            for hit in queue:
                before = len(hits)
                take(hit)
                if len(hits) > before:
                    break
    for hit in [*paired, *definitions[0], *definitions[1]]:
        take(hit)
    return hits


def retrieve(db, question, *, version_id=None, workspace_id=None, vendors=(),
             domains=(), products=(), limit=3, comparison=None, adjacent=False, trace=None):
    """Retrieve passages, balancing both sides of a broad comparison. Caller checks access."""
    if not 1 <= limit <= 10:
        raise ValueError("Expected 1 to 10 results.")
    scope_args = dict(version_id=version_id, workspace_id=workspace_id, vendors=vendors,
                      domains=domains, products=products)
    options = broad_comparison(question) if comparison else ()
    if options:
        hits = _balanced(db, question, options, limit=limit, comparison=comparison,
                         trace=trace, scope_args=scope_args)
    elif knowledge_rerank.enabled():
        pool = _rank(db, question, limit=knowledge_rerank.POOL_SIZE, comparison=comparison,
                     trace=trace, **scope_args)
        ordered = knowledge_rerank.rerank(question, pool)
        _reorder_trace(trace, ordered)
        hits = ordered[:limit]
    else:
        hits = _rank(db, question, limit=limit, comparison=comparison, trace=trace,
                     **scope_args)
    if not adjacent or not hits:
        return hits
    return expand_neighbors(db, hits, _scope(version_id, workspace_id, vendors, domains, products))


def _reorder_trace(trace, ordered):
    """Make evaluation ranking metrics reflect the reranked order."""
    if trace and "candidates" in trace:
        position = {hit.source["chunk_id"]: i for i, hit in enumerate(ordered)}
        trace["candidates"].sort(key=lambda c: position.get(c["id"], len(position)))


def _rank(db, question, *, version_id=None, workspace_id=None, vendors=(),
          domains=(), products=(), limit=3, comparison=None, trace=None, vector=True):
    """Fuse independent keyword and cosine ranks. Caller checks workspace access."""
    if not 1 <= limit <= knowledge_rerank.POOL_SIZE:
        raise ValueError("Expected 1 to 10 results.")
    scope = _scope(version_id, workspace_id, vendors, domains, products)
    base = (
        select(Chunk.id, Chunk.content, Block.source_location,
               Block.extraction_metadata, Block.parser_version, Version.version,
               Version.id.label("version_id"), Document.id.label("document_id"))
        .select_from(Chunk).join(Block).join(Version).join(Document)
        .where(*scope, eligible_chunk())
    )
    priority = [Chunk.content.regexp_match(comparison, flags="i").desc()] if comparison else []
    candidates, scores = {}, {}

    kind = intent(question)
    ranks = {}

    def add(rows, channel):
        for rank, row in enumerate(rows, 1):
            ranks.setdefault(row.id, {})[channel] = rank
            candidates[row.id] = row
            scores[row.id] = scores.get(row.id, 0) + 1 / (60 + rank)

    question = question.removesuffix(DETAIL_SUFFIX)
    if comparison:
        question = comparison_query(question)
    words = _keywords(question)
    terms = subjects(words)
    definitions = set()
    if words:
        tokens = func.to_tsvector("simple", Chunk.content)
        query = func.to_tsquery("simple", " | ".join(words))
        add(db.execute(base.where(tokens.bool_op("@@")(query)).order_by(
            *priority, func.ts_rank_cd(tokens, query, 32).desc(), Chunk.id
        ).limit(40)), "keyword")
        patterns = _definition_patterns(words) if kind == "definition" else None
        if patterns:
            direct, acronym = (Chunk.content.regexp_match(pattern, flags="i")
                               for pattern in patterns)
            matches = db.execute(base.add_columns(direct.label("direct")).where(
                tokens.bool_op("@@")(query), or_(direct, acronym)
            ).order_by(direct.desc(), acronym.desc(), Chunk.id).limit(20)).all()
            definitions.update(row.id for row in matches if row.direct)
            add(matches, "definition")
        if comparison and len(terms) == 2:
            both = func.to_tsquery("simple", " & ".join(terms))
            add(db.execute(base.where(tokens.bool_op("@@")(both)).order_by(
                func.length(Chunk.content), Chunk.id
            ).limit(160)), "paired")
        if terms and kind in CUES:
            cues = " | ".join(CUES[kind].split())
            focused = func.to_tsquery("simple", f"({' | '.join(terms)}) & ({cues})")
            signals = []
            if kind == "prerequisites":
                signals.append(Chunk.content.regexp_match(
                    r"parameters for|prerequisites|before you begin", flags="i").desc())
            if kind == "procedure":
                signals.append(Chunk.content.regexp_match(
                    rf"\m({'|'.join(terms)}) (create|configure|initialize|install)\M",
                    flags="i").desc())
                signals.append(Chunk.content.regexp_match(
                    r"(create|configure|initialize|install) -[a-z]+|[0-9]+[.] (create|configure|initialize|install)", flags="i").desc())
            coverage = sum(tokens.bool_op("@@")(func.to_tsquery("simple", term)).cast(Integer)
                           for term in terms)
            add(db.execute(base.where(tokens.bool_op("@@")(focused)).order_by(
                *signals, coverage.desc(),
                func.ts_rank_cd(tokens, focused, 32).desc(), Chunk.id
            ).limit(120)), "focused")

    vectors = base.join(Embedding, and_(Embedding.chunk_id == Chunk.id,
                                        Embedding.model_name == MODEL))
    if vector and db.scalar(vectors.with_only_columns(Chunk.id).limit(1)) is not None:
        try:
            distance = Embedding.embedding.cosine_distance(embed_query(question))
        except EmbeddingError:
            if not candidates:
                raise
        else:
            add(db.execute(vectors.add_columns(distance.label("distance")).order_by(
                *priority, distance, Chunk.id
            ).limit(40)), "vector")

    hits, seen = [], set()
    ranked = {key: score + (0.035 if key in definitions else 0) + evidence_bonus(kind, terms, candidates[key].content)
              for key, score in scores.items()}
    order = sorted(ranked, key=lambda k: (-ranked[k], k))
    if trace is not None:
        trace.update(intent=kind, expansion=CUES.get(kind, "") if terms else "",
                     candidates=[dict(id=str(k), ranks=ranks[k], rrf=scores[k],
                                      score=ranked[k], page=candidates[k].source_location.get("page_number"))
                                 for k in order])
    for key in order:
        row = candidates[key]
        identity = (row.version_id, " ".join(row.content.split()))
        if identity in seen:
            continue
        seen.add(identity)
        source_metadata = dict(row.extraction_metadata or {})
        source = dict(row.source_location, **source_metadata,
                      version=row.version, version_id=str(row.version_id),
                      document_id=str(row.document_id), chunk_id=str(row.id))
        hits.append(Hit(row.content, source, getattr(row, "distance", None)))
        if len(hits) == limit:
            break
    return hits


def expand_neighbors(db, hits, scope):
    hits = list(hits)
    # Follow document order within each selected version. Fetch one chunk on
    # either side of each anchor, including across extracted-block boundaries.
    version_ids = {hit.source["version_id"] for hit in hits}
    ordered = (
        select(Chunk.id.label("chunk_id"), Block.version_id,
               func.row_number().over(
                   partition_by=Block.version_id,
                   order_by=(Block.sequence, Chunk.start_offset, Chunk.id),
               ).label("position"))
        .select_from(Chunk).join(Block)
        .where(Block.version_id.in_(version_ids), eligible_chunk())
        .subquery()
    )
    anchor_ids = [hit.source["chunk_id"] for hit in hits]
    anchors = select(ordered.c.version_id, ordered.c.position).where(
        ordered.c.chunk_id.in_(anchor_ids)
    ).subquery()
    neighbors = db.execute(
        select(Chunk.id, Chunk.content, Block.source_location,
               Block.extraction_metadata, Block.parser_version, Version.version,
               Version.id.label("version_id"), Document.id.label("document_id"))
        .select_from(ordered)
        .join(anchors, and_(ordered.c.version_id == anchors.c.version_id,
                            ordered.c.position.between(anchors.c.position - 1,
                                                       anchors.c.position + 1),
                            ordered.c.position != anchors.c.position))
        .join(Chunk, Chunk.id == ordered.c.chunk_id).join(Block).join(Version).join(Document)
        .where(*scope, eligible_chunk())
        .order_by(ordered.c.version_id, ordered.c.position)
    ).all()
    included = {hit.source["chunk_id"] for hit in hits}
    for row in neighbors:
        if str(row.id) in included:
            continue
        included.add(str(row.id))
        source_metadata = dict(row.extraction_metadata or {})
        hits.append(Hit(row.content, dict(
            row.source_location, **source_metadata,
            version=row.version, version_id=str(row.version_id),
            document_id=str(row.document_id), chunk_id=str(row.id), adjacent=True,
        ), None))
    return hits
