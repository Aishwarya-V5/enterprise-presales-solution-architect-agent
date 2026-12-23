
"""Hybrid ranking of eligible passages in an authorized knowledge scope."""

import re
from typing import Any, NamedTuple

from sqlalchemy import Integer, and_, func, or_, select

from app.ai.services.knowledge_embedder import (
    MODEL,
    EmbeddingError,
    embed_query,
)
from app.models.knowledge_document import (
    KnowledgeDocument as Document,
)
from app.models.knowledge_document import (
    KnowledgeDocumentVersion as Version,
)
from app.models.knowledge_embedding import (
    KnowledgeEmbedding as Embedding,
)
from app.models.knowledge_ingestion import (
    KnowledgeChunk as Chunk,
)
from app.models.knowledge_ingestion import (
    KnowledgeExtractedBlock as Block,
)
from app.services import knowledge_rerank
from app.services.knowledge_filter import eligible_chunk
from app.services.knowledge_intent import (
    CUES,
    DETAIL_SUFFIX,
    comparison_options,
    comparison_query,
    evidence_bonus,
    intent,
    subjects,
)


class Hit(NamedTuple):
    """A retrieved passage and its original source metadata."""

    content: str
    source: dict
    distance: float | None


def _build_source(row: Any, *, adjacent: bool = False) -> dict:
    """Build a consistent source object for retrieved and adjacent passages."""
    source_location = dict(row.source_location or {})
    extraction_metadata = dict(row.extraction_metadata or {})

    source = {
        **source_location,
        **extraction_metadata,
        "block_type": row.block_type,
        "extraction_metadata": extraction_metadata,
        "parser_version": row.parser_version,
        "version": row.version,
        "version_id": str(row.version_id),
        "document_id": str(row.document_id),
        "chunk_id": str(row.id),
    }

    if adjacent:
        source["adjacent"] = True

    return source


def _matches(field, values):
    label = func.jsonb_array_elements_text(
        Version.attributes[field]
    ).column_valued("label")

    return (
        select(label)
        .where(
            func.lower(label).in_(
                [value.strip().lower() for value in values]
            )
        )
        .correlate(Version)
        .exists()
    )


def _scope(version_id, workspace_id, vendors, domains, products):
    if (version_id is None) == (workspace_id is None):
        raise ValueError("Select one version or workspace.")

    if version_id is not None:
        predicates = [Version.id == version_id]
    else:
        latest = (
            select(
                Version.knowledge_document_id,
                func.max(Version.version).label("revision"),
            )
            .join(Document)
            .where(Document.workspace_id == workspace_id)
            .group_by(Version.knowledge_document_id)
            .subquery()
        )

        predicates = [
            Document.workspace_id == workspace_id,
            Version.knowledge_document_id
            == latest.c.knowledge_document_id,
            Version.version == latest.c.revision,
        ]

    if vendors:
        predicates.append(_matches("vendors", vendors))

    if domains:
        predicates.append(_matches("domains", domains))

    if products:
        predicates.append(
            or_(
                _matches("product_models", products),
                _matches("product_families", products),
            )
        )

    return predicates


def _keywords(question):
    stop = set(
        "a an and are as compare capabilities contrast do does explain "
        "for how in is of on or table the to what which with".split()
    )

    words = re.findall(r"[^\W_]+", question.lower())

    return list(
        dict.fromkeys(
            word
            for word in words
            if word not in stop and len(word) <= 80
        )
    )[:24]


def _definition_patterns(words):
    """Match explicit definitions and parenthesized acronyms."""
    terms = [
        word
        for word in words
        if word not in {"define", "means", "meaning", "please"}
    ]

    if not 1 <= len(terms) <= 5:
        return None

    subject = r"[\s-]+".join(terms)

    direct = (
        rf"(\m{subject}\M|\({subject}\))\s+"
        r"(is (a|an|the)|are (a|an|the)|means|refers to|"
        r"stands for|consists of|provides)\M"
    )

    return direct, rf"\({subject}\)"


def _qualified_definition(words):
    """
    Match definitions of qualified subjects such as 'NFS Kerberos'.

    Manuals may define one term without repeating its qualifier.
    The passage must still mention all terms.
    """
    terms = [
        word
        for word in words
        if word not in {"define", "means", "meaning", "please"}
    ]

    if not 2 <= len(terms) <= 3:
        return None

    pattern = (
        rf"\m({'|'.join(terms)})\M\s+"
        r"(is (a|an|the)|are (a|an|the)|means|refers to|"
        r"stands for|consists of|provides)\M"
    )

    return pattern, " & ".join(terms)


_COMPARISON_WORDS = frozenset(
    "compare comparison contrast differ differs difference differences "
    "key main major technical point points detail detailed explain "
    "mention list show me in and between vs versus".split()
)

_ACCESS_FACETS = "protocols hosts clients access data"


def broad_comparison(question):
    """Return both options when no specific comparison aspect is requested."""
    question = question.removesuffix(DETAIL_SUFFIX)
    options = comparison_options(question)

    if len(options) != 2:
        return ()

    names = {
        word
        for option in options
        for word in re.findall(r"[^\W_]+", option.lower())
    }

    words = subjects(_keywords(comparison_query(question)))

    extra = [
        word
        for word in words
        if word not in names | _COMPARISON_WORDS and not word.isdigit()
    ]

    return () if extra else options


def _hit_identity(hit):
    """Return a stable identity for a passage within its document version."""
    return (
        hit.source["version_id"],
        " ".join(hit.content.split()),
    )


def _balanced(
    db,
    question,
    options,
    *,
    limit,
    comparison,
    trace,
    scope_args,
):
    """
    Retrieve, rerank, and select evidence for both comparison subjects.

    Selection priority:
    1. Meet the minimum evidence quota for each subject.
    2. Prefer explicitly paired comparison evidence.
    3. Use additional subject-specific evidence if necessary.
    """

    def search(query, **kwargs):
        return _rank(
            db,
            query,
            limit=knowledge_rerank.POOL_SIZE,
            **scope_args,
            **kwargs,
        )

    definitions = [
        search(f"what is {option}")
        for option in options
    ]

    access = [
        search(
            f"{option} {_ACCESS_FACETS}",
            vector=False,
        )
        for option in options
    ]

    paired = search(
        question,
        comparison=comparison,
        trace=trace,
    )

    # Preserve candidate origin. This is essential because reranking
    # changes ordering but must not erase the original retrieval channels.
    side_candidates = []
    side_ids = []

    for index in (0, 1):
        candidates = []
        seen = set()

        for hit in [
            *definitions[index][:1],
            *access[index][:1],
            *definitions[index][1:5],
            *access[index][1:],
            *definitions[index][5:],
        ]:
            key = _hit_identity(hit)

            if key not in seen:
                seen.add(key)
                candidates.append(hit)

        side_candidates.append(candidates)
        side_ids.append(
            {_hit_identity(hit) for hit in candidates}
        )

    # Track paired origin independently of side membership.
    # A passage can be both paired and subject-specific.
    paired_ids = {
        _hit_identity(hit)
        for hit in paired
    }

    pool = []
    pool_ids = set()

    def add(hit):
        key = _hit_identity(hit)

        if key in pool_ids:
            return False

        if len(pool) >= knowledge_rerank.POOL_SIZE:
            return False

        pool_ids.add(key)
        pool.append(hit)
        return True

    # Reserve candidate capacity for both comparison subjects.
    side_iterators = [
        iter(candidates)
        for candidates in side_candidates
    ]

    side_budget = max(
        1,
        knowledge_rerank.POOL_SIZE // 3,
    )

    for _ in range(side_budget):
        for iterator in side_iterators:
            for hit in iterator:
                if add(hit):
                    break

    # Add explicitly paired results after reserving subject-specific slots.
    for hit in paired:
        add(hit)

    # Use unused capacity for additional subject-specific candidates.
    for candidates in side_candidates:
        for hit in candidates:
            if len(pool) >= knowledge_rerank.POOL_SIZE:
                break
            add(hit)

    if not pool:
        return []

    # Rerank the combined candidate pool.
    ordered = (
        knowledge_rerank.rerank(question, pool)
        if knowledge_rerank.enabled()
        else pool
    )

    _reorder_trace(trace, ordered)

    selected = []
    selected_ids = set()
    coverage = [0, 0]

    # Reserve approximately 20% of the result slots for paired or
    # additional evidence. Split the remaining quota between both sides.
    reserved_slots = max(1, limit // 5)

    per_side = max(
        1,
        (limit - reserved_slots) // 2,
    )

    # Stage 1: satisfy each subject's evidence quota.
    for hit in ordered:
        key = _hit_identity(hit)

        if key in selected_ids:
            continue

        belongs = (
            key in side_ids[0],
            key in side_ids[1],
        )

        needed = (
            belongs[0] and coverage[0] < per_side,
            belongs[1] and coverage[1] < per_side,
        )

        if not any(needed):
            continue

        selected.append(hit)
        selected_ids.add(key)

        # Only increment coverage for a side whose quota this passage
        # actually contributes toward.
        for index in (0, 1):
            if needed[index]:
                coverage[index] += 1

        if len(selected) >= limit:
            return selected[:limit]

    # Stage 2: prefer explicitly paired evidence for remaining slots.
    # Paired origin is tracked separately from subject membership.
    for hit in ordered:
        key = _hit_identity(hit)

        if key not in paired_ids or key in selected_ids:
            continue

        selected.append(hit)
        selected_ids.add(key)

        if len(selected) >= limit:
            return selected[:limit]

    # Stage 3: if paired evidence is insufficient, fill remaining slots
    # with additional subject-specific evidence.
    for hit in ordered:
        key = _hit_identity(hit)

        if key in selected_ids:
            continue

        if key not in side_ids[0] and key not in side_ids[1]:
            continue

        selected.append(hit)
        selected_ids.add(key)

        if len(selected) >= limit:
            return selected[:limit]

    # Stage 4: use any remaining candidate only when earlier stages
    # cannot fill the requested result count.
    for hit in ordered:
        key = _hit_identity(hit)

        if key in selected_ids:
            continue

        selected.append(hit)
        selected_ids.add(key)

        if len(selected) >= limit:
            break

    return selected[:limit]


def retrieve(
    db,
    question,
    *,
    version_id=None,
    workspace_id=None,
    vendors=(),
    domains=(),
    products=(),
    limit=3,
    comparison=None,
    adjacent=False,
    trace=None,
):
    """Retrieve and rank evidence within the caller-authorized scope."""
    if not 1 <= limit <= 10:
        raise ValueError("Expected 1 to 10 results.")

    scope_args = {
        "version_id": version_id,
        "workspace_id": workspace_id,
        "vendors": vendors,
        "domains": domains,
        "products": products,
    }

    options = broad_comparison(question) if comparison else ()

    if options:
        hits = _balanced(
            db,
            question,
            options,
            limit=limit,
            comparison=comparison,
            trace=trace,
            scope_args=scope_args,
        )

    elif knowledge_rerank.enabled():
        pool = _rank(
            db,
            question,
            limit=knowledge_rerank.POOL_SIZE,
            comparison=comparison,
            trace=trace,
            **scope_args,
        )

        ordered = knowledge_rerank.rerank(question, pool)

        _reorder_trace(trace, ordered)
        hits = ordered[:limit]

    else:
        hits = _rank(
            db,
            question,
            limit=limit,
            comparison=comparison,
            trace=trace,
            **scope_args,
        )

    if not adjacent or not hits:
        return hits

    return expand_neighbors(
        db,
        hits,
        _scope(
            version_id,
            workspace_id,
            vendors,
            domains,
            products,
        ),
    )


def _reorder_trace(trace, ordered):
    """Keep evaluation ranking metrics consistent with reranked results."""
    if trace and "candidates" in trace:
        position = {
            hit.source["chunk_id"]: index
            for index, hit in enumerate(ordered)
        }

        trace["candidates"].sort(
            key=lambda candidate: position.get(
                candidate["id"],
                len(position),
            )
        )


def _rank(
    db,
    question,
    *,
    version_id=None,
    workspace_id=None,
    vendors=(),
    domains=(),
    products=(),
    limit=3,
    comparison=None,
    trace=None,
    vector=True,
):
    """Fuse independent keyword and cosine ranks."""
    if not 1 <= limit <= knowledge_rerank.POOL_SIZE:
        raise ValueError(
            f"Expected 1 to {knowledge_rerank.POOL_SIZE} results."
        )

    scope = _scope(
        version_id,
        workspace_id,
        vendors,
        domains,
        products,
    )

    base = (
        select(
            Chunk.id,
            Chunk.content,
            Block.block_type,
            Block.source_location,
            Block.extraction_metadata,
            Block.parser_version,
            Version.version,
            Version.id.label("version_id"),
            Document.id.label("document_id"),
        )
        .select_from(Chunk)
        .join(Block)
        .join(Version)
        .join(Document)
        .where(*scope, eligible_chunk())
    )

    priority = (
        [Chunk.content.regexp_match(comparison, flags="i").desc()]
        if comparison
        else []
    )

    candidates = {}
    scores = {}

    kind = intent(question)
    ranks = {}

    def add(rows, channel):
        for rank, row in enumerate(rows, 1):
            ranks.setdefault(row.id, {})[channel] = rank
            candidates[row.id] = row
            scores[row.id] = (
                scores.get(row.id, 0)
                + 1 / (60 + rank)
            )

    question = question.removesuffix(DETAIL_SUFFIX)

    if comparison:
        question = comparison_query(question)

    words = _keywords(question)
    terms = subjects(words)
    definitions = set()

    if words:
        tokens = func.to_tsvector("simple", Chunk.content)
        query = func.to_tsquery(
            "simple",
            " | ".join(words),
        )

        add(
            db.execute(
                base.where(
                    tokens.bool_op("@@")(query)
                )
                .order_by(
                    *priority,
                    func.ts_rank_cd(tokens, query, 32).desc(),
                    Chunk.id,
                )
                .limit(40)
            ),
            "keyword",
        )

        patterns = (
            _definition_patterns(words)
            if kind == "definition"
            else None
        )

        if patterns:
            direct, acronym = (
                Chunk.content.regexp_match(pattern, flags="i")
                for pattern in patterns
            )

            matches = db.execute(
                base.add_columns(
                    direct.label("direct")
                )
                .where(
                    tokens.bool_op("@@")(query),
                    or_(direct, acronym),
                )
                .order_by(
                    direct.desc(),
                    acronym.desc(),
                    Block.sequence,
                    Chunk.start_offset,
                )
                .limit(20)
            ).all()

            definitions.update(
                row.id
                for row in matches
                if row.direct
            )

            add(matches, "definition")

        qualified = (
            _qualified_definition(words)
            if kind == "definition"
            else None
        )

        if qualified:
            pattern, every_term = qualified

            matches = db.execute(
                base.where(
                    tokens.bool_op("@@")(
                        func.to_tsquery("simple", every_term)
                    ),
                    Chunk.content.regexp_match(pattern, flags="i"),
                )
                .order_by(
                    func.length(Chunk.content),
                    Chunk.id,
                )
                .limit(5)
            ).all()

            if not definitions:
                definitions.update(
                    row.id
                    for row in matches
                )

            add(matches, "qualified_definition")

        if comparison and len(terms) == 2:
            both = func.to_tsquery(
                "simple",
                " & ".join(terms),
            )

            add(
                db.execute(
                    base.where(
                        tokens.bool_op("@@")(both)
                    )
                    .order_by(
                        func.length(Chunk.content),
                        Chunk.id,
                    )
                    .limit(160)
                ),
                "paired",
            )

        if terms and kind in CUES:
            cues = " | ".join(CUES[kind].split())

            focused = func.to_tsquery(
                "simple",
                f"({' | '.join(terms)}) & ({cues})",
            )

            signals = []

            if kind == "prerequisites":
                signals.append(
                    Chunk.content.regexp_match(
                        r"parameters for|prerequisites|before you begin",
                        flags="i",
                    ).desc()
                )

            if kind == "procedure":
                signals.append(
                    Chunk.content.regexp_match(
                        rf"\m({'|'.join(terms)}) "
                        r"(create|configure|initialize|install)\M",
                        flags="i",
                    ).desc()
                )

                signals.append(
                    Chunk.content.regexp_match(
                        r"(create|configure|initialize|install) "
                        r"-[a-z]+|[0-9]+[.] "
                        r"(create|configure|initialize|install)",
                        flags="i",
                    ).desc()
                )

            coverage = sum(
                tokens.bool_op("@@")(
                    func.to_tsquery("simple", term)
                ).cast(Integer)
                for term in terms
            )

            add(
                db.execute(
                    base.where(
                        tokens.bool_op("@@")(focused)
                    )
                    .order_by(
                        *signals,
                        coverage.desc(),
                        func.ts_rank_cd(
                            tokens,
                            focused,
                            32,
                        ).desc(),
                        Chunk.id,
                    )
                    .limit(120)
                ),
                "focused",
            )

    vectors = base.join(
        Embedding,
        and_(
            Embedding.chunk_id == Chunk.id,
            Embedding.model_name == MODEL,
        ),
    )

    if (
        vector
        and db.scalar(
            vectors.with_only_columns(Chunk.id).limit(1)
        )
        is not None
    ):
        try:
            distance = Embedding.embedding.cosine_distance(
                embed_query(question)
            )

        except EmbeddingError:
            if not candidates:
                raise

        else:
            add(
                db.execute(
                    vectors.add_columns(
                        distance.label("distance")
                    )
                    .order_by(
                        *priority,
                        distance,
                        Chunk.id,
                    )
                    .limit(40)
                ),
                "vector",
            )

    ranked = {
        key: (
            score
            + (0.035 if key in definitions else 0)
            + evidence_bonus(
                kind,
                terms,
                candidates[key].content,
            )
        )
        for key, score in scores.items()
    }

    order = sorted(
        ranked,
        key=lambda key: (-ranked[key], key),
    )

    if trace is not None:
        trace.update(
            intent=kind,
            expansion=CUES.get(kind, "") if terms else "",
            candidates=[
                dict(
                    id=str(key),
                    ranks=ranks[key],
                    rrf=scores[key],
                    score=ranked[key],
                    page=dict(
                        candidates[key].source_location or {}
                    ).get("page_number"),
                )
                for key in order
            ],
        )

    hits = []
    seen = set()

    for key in order:
        row = candidates[key]

        identity = (
            row.version_id,
            " ".join(row.content.split()),
        )

        if identity in seen:
            continue

        seen.add(identity)

        source = _build_source(row)

        hits.append(
            Hit(
                row.content,
                source,
                getattr(row, "distance", None),
            )
        )

        if len(hits) == limit:
            break

    return hits


def expand_neighbors(db, hits, scope):
    """Expand retrieved passages with immediately adjacent eligible chunks."""
    hits = list(hits)

    version_ids = {
        hit.source["version_id"]
        for hit in hits
    }

    ordered = (
        select(
            Chunk.id.label("chunk_id"),
            Block.version_id,
            func.row_number()
            .over(
                partition_by=Block.version_id,
                order_by=(
                    Block.sequence,
                    Chunk.start_offset,
                    Chunk.id,
                ),
            )
            .label("position"),
        )
        .select_from(Chunk)
        .join(Block)
        .where(
            Block.version_id.in_(version_ids),
            eligible_chunk(),
        )
        .subquery()
    )

    anchor_ids = [
        hit.source["chunk_id"]
        for hit in hits
    ]

    anchors = (
        select(
            ordered.c.version_id,
            ordered.c.position,
        )
        .where(
            ordered.c.chunk_id.in_(anchor_ids)
        )
        .subquery()
    )

    neighbors = db.execute(
        select(
            Chunk.id,
            Chunk.content,
            Block.block_type,
            Block.source_location,
            Block.extraction_metadata,
            Block.parser_version,
            Version.version,
            Version.id.label("version_id"),
            Document.id.label("document_id"),
        )
        .select_from(ordered)
        .join(
            anchors,
            and_(
                ordered.c.version_id == anchors.c.version_id,
                ordered.c.position.between(
                    anchors.c.position - 1,
                    anchors.c.position + 1,
                ),
                ordered.c.position != anchors.c.position,
            ),
        )
        .join(
            Chunk,
            Chunk.id == ordered.c.chunk_id,
        )
        .join(Block)
        .join(Version)
        .join(Document)
        .where(
            *scope,
            eligible_chunk(),
        )
        .order_by(
            ordered.c.version_id,
            ordered.c.position,
        )
    ).all()

    included = {
        hit.source["chunk_id"]
        for hit in hits
    }

    for row in neighbors:
        chunk_id = str(row.id)

        if chunk_id in included:
            continue

        included.add(chunk_id)

        source = _build_source(
            row,
            adjacent=True,
        )

        hits.append(
            Hit(
                row.content,
                source,
                None,
            )
        )

    return hits
