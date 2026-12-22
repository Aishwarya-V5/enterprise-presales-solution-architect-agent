"""Clean up a typed question before retrieval, without any model call."""

import re
from difflib import get_close_matches
from uuid import UUID

from sqlalchemy import text

from app.services.knowledge_intent import DETAIL_SUFFIX

_DETAIL_REQUEST = re.compile(
    r"\b(?:in\s+(?:more\s+|full\s+)?(?:detail|detial|deatil|detal)s?|detailed|detialed|elaborate)\b",
    re.I,
)
_HUNDREDS = {"one hundred": "100", "a hundred": "100", "hundred": "100",
             "two hundred": "200", "three hundred": "300"}
_LENGTH = re.compile(
    r"\b(?:(?:in|within|around|about|under|using)\s+)?(?:(?:about|around|exactly)\s+)?"
    r"([1-9]\d{0,2})[\s-]*(?:words?|wrods?|wods?)\b",
    re.I,
)
# Words people type to ask a question. Manuals may not contain them.
_REQUEST_WORDS = ("what", "explain", "describe", "difference", "between", "compare",
                  "detail", "words", "configure", "create")


def normalize_request(question: str) -> str:
    """Put length and detail requests into the one form the answer path reads."""
    for words, number in sorted(_HUNDREDS.items(), key=lambda item: -len(item[0])):
        question = re.sub(rf"\b{words}(?=\s+words?\b)", number, question, flags=re.I)
    question = _LENGTH.sub(r"in \1 words", question)
    if _DETAIL_REQUEST.search(question) and not question.endswith(DETAIL_SUFFIX):
        question = question.rstrip(" .?!") + "?" + DETAIL_SUFFIX
    return question


def correct_typos(question: str, vocabulary: dict[str, int]) -> str:
    """Replace only words the manuals never use with a close word that they do use."""
    known = set(vocabulary) | set(_REQUEST_WORDS)
    by_frequency = sorted(known, key=lambda w: -vocabulary.get(w, 0))

    def fix(match):
        word = match[0]
        lower = word.lower()
        if lower in known or lower.rstrip("s") in known:
            return word
        close = get_close_matches(lower, by_frequency, n=1, cutoff=0.84)
        return close[0] if close else word

    # Skips short words, and anything containing digits such as model numbers.
    return re.sub(r"\b[A-Za-z]{4,}\b", fix, question)


def vocabulary(db, *, version_id=None, workspace_id=None) -> dict[str, int]:
    """Words used in at least two passages of the authorized scope."""
    column_name = "v.id" if version_id is not None else "d.workspace_id"
    # ts_stat takes SQL as text. Parsing as UUID makes interpolation safe.
    scope_id = UUID(str(version_id if version_id is not None else workspace_id))
    passages = (
        "SELECT to_tsvector('simple', c.content) FROM knowledge_chunks c "
        "JOIN knowledge_extracted_blocks b ON b.id = c.block_id "
        "JOIN knowledge_document_versions v ON v.id = b.version_id "
        "JOIN knowledge_documents d ON d.id = v.knowledge_document_id "
        f"WHERE {column_name} = '{scope_id}'"
    )
    rows = db.execute(
        text("SELECT word, ndoc FROM ts_stat(:passages) WHERE ndoc >= 2"),
        {"passages": passages},
    )
    return {word: count for word, count in rows if word.isalpha() and len(word) >= 4}


def prepare_question(db, question: str, **scope) -> str:
    if db is not None:
        question = correct_typos(question, vocabulary(db, **scope))
    return normalize_request(question)
