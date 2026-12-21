"""Shared PostgreSQL eligibility rule for indexing and retrieval."""

from sqlalchemy import and_, case, func, or_

from app.models.knowledge_ingestion import KnowledgeChunk, KnowledgeExtractedBlock


# PDF extraction often leaves nonbreaking spaces before the page number.
# Require a complete number so dotted bit masks and IP addresses don't match.
_SPACE = "[[:space:]\u00a0\u202f]"
_REFERENCE = rf"([.]{_SPACE}*){{5,}}[0-9]{{1,6}}({_SPACE}|$)"


def _dense_references(content):
    # Average at most 240 characters per entry, with at least two entries.
    return func.regexp_count(content, _REFERENCE) >= func.greatest(
        2, func.ceil(func.length(content) / 240.0)
    )


def eligible_chunk():
    """Skip dense contents listings, including fragments split at chunk boundaries."""
    block = KnowledgeExtractedBlock
    chunk = KnowledgeChunk.content
    # Keep real tables and avoid running regexes on ordinary prose.
    possible = and_(
        block.block_type == "text",
        or_(block.content.contains("....."), block.content.contains(". . .")),
    )
    listing = or_(
        _dense_references(chunk),
        and_(func.length(chunk) < 500, _dense_references(block.content)),
    )
    return ~case((possible, listing), else_=False)
