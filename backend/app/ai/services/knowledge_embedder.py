from math import hypot, isfinite

from google.genai import types
from google.genai.errors import APIError
from httpx import TransportError

from app.ai.gemini_client import get_gemini_client, retry_delay
from app.models.knowledge_embedding import EMBEDDING_DIMENSIONS


MODEL = "gemini-embedding-2"
MAX_BATCH_SIZE = 32


class EmbeddingError(Exception):
    """Provider failure or invalid output."""


class TransientEmbeddingError(EmbeddingError):
    """A request may be retried without changing the input."""

    def __init__(self, retry_after: int | None = None):
        super().__init__("Embedding service temporarily unavailable.")
        self.retry_after = retry_after


def embed_passages(passages: list[str]) -> list[list[float]]:
    return _embed([f"title: none | text: {text}" for text in passages])


def embed_query(question: str) -> list[float]:
    return _embed([f"task: search result | query: {question}"])[0]


def _embed(passages: list[str]) -> list[list[float]]:
    if not 1 <= len(passages) <= MAX_BATCH_SIZE:
        raise ValueError("Invalid embedding batch size.")
    # Separate Content objects prevent the multimodal model pooling the batch.
    contents = [
        types.Content(parts=[types.Part.from_text(text=text)])
        for text in passages
    ]
    try:
        result = get_gemini_client().models.embed_content(
            model=MODEL,
            contents=contents,
            config=types.EmbedContentConfig(
                output_dimensionality=EMBEDDING_DIMENSIONS,
                http_options=types.HttpOptions(
                    timeout=45000, retry_options=types.HttpRetryOptions(attempts=1)
                ),
            ),
        )
    except APIError as exc:
        if exc.code in (408, 429, 500, 502, 503, 504):
            raise TransientEmbeddingError(retry_delay(exc)) from None
        raise EmbeddingError from None
    except (TransportError, TimeoutError):
        raise TransientEmbeddingError from None
    except Exception:
        raise EmbeddingError from None

    embeddings = getattr(result, "embeddings", None)
    if not embeddings or len(embeddings) != len(passages):
        raise EmbeddingError
    vectors = []
    for item in embeddings:
        values = getattr(item, "values", None)
        if not isinstance(values, list) or len(values) != EMBEDDING_DIMENSIONS:
            raise EmbeddingError
        if any(type(x) not in (int, float) or not isfinite(x) for x in values):
            raise EmbeddingError
        norm = hypot(*values)
        if not norm or not isfinite(norm):
            raise EmbeddingError
        vectors.append([x / norm for x in values])
    return vectors
