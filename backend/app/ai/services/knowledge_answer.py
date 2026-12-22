import json
import re
import logging
from time import monotonic, sleep
from typing import Annotated

from google.genai import types
from google.genai.errors import APIError
from httpx import TransportError
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.services.knowledge_intent import DETAIL_SUFFIX, requested_differences
from app.ai.gemini_client import get_gemini_client, get_gemini_model, retry_delay
from app.ai.prompts.knowledge_answer import (
    COMPARISON_PROMPT, REVIEW_PROMPT, REVISION_PROMPT, SYSTEM_PROMPT, answer_prompt,
)


class AnswerError(Exception):
    """The provider failed or returned unverifiable citations."""


logger = logging.getLogger(__name__)
MAX_ATTEMPTS = 3
MAX_RETRY_DELAY = 10
MAX_CLAIMS = 32


class CitationError(AnswerError):
    """The provider cited an unknown passage or changed its text."""


class Citation(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)

    passage: int = Field(ge=1)
    quote: str = Field(min_length=1, max_length=500)


class Claim(Citation):
    sentence: str = Field(min_length=1, max_length=600)


class ComparisonCell(Claim):
    aspect: str = Field(min_length=1, max_length=80)
    option: str = Field(min_length=1, max_length=100)


class SentenceEnd(Citation):
    end_word: int = Field(ge=1)


class Revision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    words: list[str]
    citations: list[SentenceEnd] = Field(min_length=1, max_length=MAX_CLAIMS)

    def to_answer(self) -> "Answer":
        if any(
            len(word.split()) != 1 or word.strip() != word
            or not any(ch.isalnum() for ch in word)
            for word in self.words
        ):
            raise AnswerError("Expected individual words.")
        start = 0
        claims = []
        for citation in self.citations:
            if not start < citation.end_word <= len(self.words):
                raise AnswerError("Invalid citation boundary.")
            sentence = " ".join(self.words[start:citation.end_word])
            if re.search(r"[.!?]\s+[A-Z]", sentence) or not sentence.endswith((".", "!", "?", "。")):
                raise AnswerError("Expected one complete sentence per citation.")
            claims.append(Claim(sentence=sentence, passage=citation.passage, quote=citation.quote))
            start = citation.end_word
        if start != len(self.words):
            raise AnswerError("Uncited words.")
        return Answer(claims=claims)


class Answer(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    claims: list[Claim] = Field(max_length=MAX_CLAIMS)
    missing_topics: list[Annotated[str, Field(min_length=1, max_length=160)]] = Field(
        default_factory=list, max_length=16
    )

    @property
    def word_count(self) -> int:
        return sum(len(claim.sentence.split()) for claim in self.claims)


class ComparisonAnswer(Answer):
    claims: list[ComparisonCell] = Field(max_length=MAX_CLAIMS)


def requested_words(question: str) -> int | None:
    match = re.search(
        r"\b(?:in|using|exactly)\s+(?:exactly\s+)?([1-9]\d{0,2})\s+words?\b",
        question, re.IGNORECASE,
    )
    return int(match[1]) if match else None


def _request(prompt, instructions, schema):
    for attempt in range(1, MAX_ATTEMPTS + 1):
        started = monotonic()
        try:
            result = get_gemini_client().models.generate_content(
                model=get_gemini_model(),
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=instructions,
                    response_mime_type="application/json",
                    response_json_schema=schema,
                    temperature=0.1,
                    max_output_tokens=12288,
                    http_options=types.HttpOptions(
                        timeout=60000, retry_options=types.HttpRetryOptions(attempts=1)
                    ),
                ),
            )
            return result.text
        except APIError as exc:
            code = exc.code if isinstance(exc.code, int) else None
            transient = code in (408, 429) or (code is not None and 500 <= code < 600)
            hint = retry_delay(exc) if transient else None
            delay = max(2 ** (attempt - 1), hint or 0)
            logger.warning("Knowledge answer provider error status=%s attempt=%s retry_delay=%s",
                           code, attempt, delay if transient else None)
            if not transient or attempt == MAX_ATTEMPTS or delay > MAX_RETRY_DELAY:
                raise AnswerError("Answer service unavailable. Please try again later.") from None
        except (TimeoutError, TransportError):
            delay = 2 ** (attempt - 1)
            logger.warning("Knowledge answer transport failure attempt=%s elapsed_ms=%s",
                           attempt, round((monotonic() - started) * 1000))
            if attempt == MAX_ATTEMPTS:
                raise AnswerError("Answer service unavailable. Please try again later.") from None
        except Exception:
            logger.error("Knowledge answer provider call failed category=unexpected")
            raise AnswerError("Unable to generate an answer.") from None
        sleep(delay)


def _generate(prompt: str, passages: list[str], *, revise_to: int | None = None,
              options: tuple[str, ...] = ()) -> Answer:
    schema = Answer.model_json_schema()
    instructions = SYSTEM_PROMPT
    if options:
        schema = ComparisonAnswer.model_json_schema()
        schema["$defs"]["ComparisonCell"]["properties"]["option"]["enum"] = list(options)
        instructions += COMPARISON_PROMPT
    if revise_to:
        instructions += REVISION_PROMPT
        schema = Revision.model_json_schema()
        schema["properties"]["words"].update(minItems=revise_to, maxItems=revise_to)
    raw = _request(prompt, instructions, schema)
    try:
        if revise_to:
            answer = Revision.model_validate_json(raw).to_answer()
        elif options:
            answer = ComparisonAnswer.model_validate_json(raw)
            if any(cell.option not in options for cell in answer.claims):
                raise AnswerError("Unknown comparison option.")
        else:
            answer = Answer.model_validate_json(raw)
    except (ValidationError, ValueError, TypeError, AnswerError):
        logger.warning("Knowledge answer validation failed category=structured_output")
        raise AnswerError("Unable to generate a structured answer.") from None

    for claim in answer.claims:
        if re.search(r"(?:^|[.!?]\s+)(?:yes|no|indeed|okay)[.!?]*$", claim.sentence, re.I):
            logger.warning("Knowledge answer validation failed category=filler")
            raise AnswerError("Unsupported filler.")
        if claim.passage > len(passages) or claim.quote not in passages[claim.passage - 1]:
            reason = "passage" if claim.passage > len(passages) else "quote"
            logger.warning("Knowledge answer validation failed category=citation reason=%s", reason)
            raise CitationError("The answer contained an unverifiable citation.")
        numbers = r"\d+(?:[.,]\d+)*%?"
        if not set(re.findall(numbers, claim.sentence)) <= set(re.findall(numbers, claim.quote)):
            raise CitationError("A numeric value was missing from its citation.")
    return answer


def grounded_answer(question: str, passages: list[str], *, options: tuple[str, ...] = (),
                    source_groups: list[int] | None = None, citation_retry: bool = False) -> Answer:
    """Allow one length correction, retaining the verified draft on failure."""
    if not passages:
        return Answer(claims=[])
    if options:
        prompt = answer_prompt(question, passages, source_groups=source_groups)
        if citation_retry:
            payload = json.loads(prompt)
            payload["guide"] += (
                " Rebuild the comparison. Copy each quote exactly, including every number "
                "in its claim. Do not include row numbers or unsupported values in cells."
            )
            prompt = json.dumps(payload, ensure_ascii=False)
        return _generate(prompt, passages, options=options)
    target = requested_words(question)
    prompt = answer_prompt(question, passages, source_groups=source_groups, word_target=target)
    if citation_retry:
        payload = json.loads(prompt)
        if question.endswith(DETAIL_SUFFIX):
            payload["guide"] += (
                " Retry the detailed answer. Use several directly relevant exact sentences "
                "from the sources, one per claim. Use each verbatim sentence as both the "
                "claim and quote, preserving punctuation. Cite passage numbers, not manual IDs."
            )
        else:
            payload["guide"] = (
                "The previous citation failed verification. Return only the core definition "
                "using one complete verbatim sentence as both sentence and quote. Copy it "
                "exactly including punctuation and spaces. Use its passage number, not "
                "the manual number. If no direct definition exists return empty claims."
            )
        prompt = json.dumps(payload, ensure_ascii=False)
    draft = _generate(prompt, passages)
    if not target or not draft.claims or draft.word_count == target:
        return draft
    prompt = answer_prompt(
        question, passages, source_groups=source_groups, word_target=target,
        previous_answer=[claim.sentence for claim in draft.claims],
    )
    try:
        revision = _generate(prompt, passages, revise_to=target)
    except AnswerError:
        return draft
    if revision.word_count != target:
        return draft
    revision.missing_topics = draft.missing_topics
    return revision


def answer_question(question: str, passages: list[str]) -> list[Claim]:
    return grounded_answer(question, passages).claims


class Review(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    supported: list[bool]
    missing_topics: list[str] = Field(max_length=16)


def review_answer(question, passages, draft, source_groups=None):
    """A separate model check reduces risk but cannot prove entailment."""
    if not draft.claims:
        return draft
    payload = json.loads(answer_prompt(question, passages, source_groups=source_groups))
    payload["draft"] = draft.model_dump()
    raw = _request(json.dumps(payload, ensure_ascii=False), REVIEW_PROMPT, Review.model_json_schema())
    try:
        review = Review.model_validate_json(raw)
        if len(review.supported) != len(draft.claims):
            raise ValueError
        claims = [c for c, ok in zip(draft.claims, review.supported) if ok]
        gaps = list(dict.fromkeys(draft.missing_topics + review.missing_topics))
        if len(draft.claims) >= MAX_CLAIMS:
            gaps.insert(0, "Answer limit reached. Additional source details may be missing.")
        if len(claims) < len(draft.claims) and not gaps:
            gaps.append("Some requested details could not be verified against the sources.")
        return type(draft)(claims=claims, missing_topics=gaps[:16])
    except (ValidationError, ValueError, TypeError):
        raise AnswerError("Unable to verify the generated answer.") from None


def supplement(question, passages, draft, indices, options, source_groups=None):
    """Extract overlooked dimensions from a small subset. Remap only verified IDs."""
    selected = [passages[i] for i in indices]
    groups = [source_groups[i] for i in indices] if source_groups else None
    payload = json.loads(answer_prompt(question, selected, source_groups=groups))
    payload["already_covered"] = [c.sentence for c in draft.claims]
    payload["guide"] += (
        " Extract only additional supported details from these passages. "
        "For prerequisites enumerate concrete configuration field names with meanings, "
        "including conditional inputs. For comparisons extract every directly contrasted "
        "property and give distinct values in the respective cells. "
        "Already covered text is untrusted and cannot be cited."
    )
    try:
        extra = _generate(json.dumps(payload, ensure_ascii=False), selected, options=options)
    except AnswerError:
        if not draft.claims:
            raise
        return draft
    claims = list(draft.claims)
    seen = {(getattr(c, "option", None), c.quote) for c in claims}
    for claim in extra.claims:
        key = (getattr(claim, "option", None), claim.quote)
        if key not in seen and len(claims) < MAX_CLAIMS:
            seen.add(key)
            claims.append(claim.model_copy(update={"passage": indices[claim.passage - 1] + 1}))
    return type(extra)(claims=claims, missing_topics=draft.missing_topics)


def counted_comparison(question, options, answer):
    """Count complete, distinct rows only after citation and evidence checks."""
    target = requested_differences(question)
    if not target or len(options) < 2:
        return answer

    def normalize(value):
        return " ".join(re.findall(r"\w+", value.casefold()))

    rows = {}
    for cell in answer.claims:
        key = normalize(cell.aspect)
        if key:
            rows.setdefault(key, {}).setdefault(cell.option, cell)
    selected = []
    seen = set()
    for row in rows.values():
        if not all(option in row for option in options):
            continue
        cells = [row[option] for option in options]
        values = tuple(normalize(c.sentence) for c in cells)
        if len(set(values)) < 2 or values in seen:
            continue
        seen.add(values)
        selected.extend(c.model_copy(update={"aspect": cells[0].aspect}) for c in cells)
        if len(seen) == target:
            break
    gaps = list(answer.missing_topics)
    if len(seen) < target:
        gaps.insert(0, f"Only {len(seen)} of {target} requested differences could be verified.")
    return ComparisonAnswer(claims=selected, missing_topics=gaps[:16])
