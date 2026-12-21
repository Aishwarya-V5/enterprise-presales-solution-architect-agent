from google.genai import types
from pydantic import BaseModel, ConfigDict, Field

from app.ai.gemini_client import get_gemini_client, get_gemini_model
from app.ai.prompts.knowledge_answer import SYSTEM_PROMPT, answer_prompt


class AnswerError(Exception):
    """The provider failed or returned unverifiable citations."""


class Claim(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)

    sentence: str = Field(min_length=1, max_length=600)
    passage: int = Field(ge=1)
    quote: str = Field(min_length=1, max_length=500)


class Answer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claims: list[Claim] = Field(max_length=5)


def answer_question(question: str, passages: list[str]) -> list[Claim]:
    """Return cited claims only after checking every reference against its passage."""
    if not passages:
        return []
    try:
        result = get_gemini_client().models.generate_content(
            model=get_gemini_model(),
            contents=answer_prompt(question, passages),
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                response_mime_type="application/json",
                response_json_schema=Answer.model_json_schema(),
                temperature=0.1,
                max_output_tokens=4096,
                http_options=types.HttpOptions(
                    timeout=60000, retry_options=types.HttpRetryOptions(attempts=1)
                ),
            ),
        )
        answer = Answer.model_validate_json(result.text)
    except Exception:
        raise AnswerError("Unable to generate a structured answer.") from None

    for claim in answer.claims:
        if claim.passage > len(passages) or claim.quote not in passages[claim.passage - 1]:
            raise AnswerError("The answer contained an unverifiable citation.")
    return answer.claims
