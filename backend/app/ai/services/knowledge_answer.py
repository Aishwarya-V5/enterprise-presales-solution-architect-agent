import re
from typing import Annotated

from google.genai import types
from pydantic import BaseModel, ConfigDict, Field

from app.ai.gemini_client import get_gemini_client, get_gemini_model
from app.ai.prompts.knowledge_answer import (
    COMPARISON_PROMPT, REVISION_PROMPT, SYSTEM_PROMPT, answer_prompt,
)


class AnswerError(Exception):
    """The provider failed or returned unverifiable citations."""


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
    citations: list[SentenceEnd] = Field(min_length=1, max_length=5)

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

    claims: list[Claim] = Field(max_length=5)
    missing_topics: list[Annotated[str, Field(min_length=1, max_length=160)]] = Field(
        default_factory=list, max_length=5
    )

    @property
    def word_count(self) -> int:
        return sum(len(claim.sentence.split()) for claim in self.claims)


class ComparisonAnswer(Answer):
    claims: list[ComparisonCell] = Field(max_length=10)


def requested_words(question: str) -> int | None:
    match = re.search(
        r"\b(?:in|using|exactly)\s+(?:exactly\s+)?([1-9]\d{0,2})\s+words?\b",
        question, re.IGNORECASE,
    )
    return int(match[1]) if match else None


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
    try:
        result = get_gemini_client().models.generate_content(
            model=get_gemini_model(),
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=instructions,
                response_mime_type="application/json",
                response_json_schema=schema,
                temperature=0.1,
                max_output_tokens=4096,
                http_options=types.HttpOptions(
                    timeout=60000, retry_options=types.HttpRetryOptions(attempts=1)
                ),
            ),
        )
        if revise_to:
            answer = Revision.model_validate_json(result.text).to_answer()
        elif options:
            answer = ComparisonAnswer.model_validate_json(result.text)
            if any(cell.option not in options for cell in answer.claims):
                raise AnswerError("Unknown comparison option.")
        else:
            answer = Answer.model_validate_json(result.text)
    except Exception:
        raise AnswerError("Unable to generate a structured answer.") from None

    for claim in answer.claims:
        if re.search(r"(?:^|[.!?]\s+)(?:yes|no|indeed|okay)[.!?]*$", claim.sentence, re.I):
            raise AnswerError("Unsupported filler.")
        if claim.passage > len(passages) or claim.quote not in passages[claim.passage - 1]:
            raise AnswerError("The answer contained an unverifiable citation.")
    return answer


def grounded_answer(question: str, passages: list[str], *, options: tuple[str, ...] = ()) -> Answer:
    """Allow one length correction, retaining the verified draft on failure."""
    if not passages:
        return Answer(claims=[])
    if options:
        return _generate(answer_prompt(question, passages), passages, options=options)
    target = requested_words(question)
    draft = _generate(answer_prompt(question, passages, word_target=target), passages)
    if not target or not draft.claims or draft.word_count == target:
        return draft
    prompt = answer_prompt(
        question, passages, word_target=target,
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
