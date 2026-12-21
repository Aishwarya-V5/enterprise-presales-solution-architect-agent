"""Interactive read-only search of one knowledge document version."""

import argparse
from getpass import getpass
from uuid import UUID

from fastapi import HTTPException
from fastapi.security import HTTPAuthorizationCredentials
from sqlalchemy import select, text
from sqlalchemy.exc import SQLAlchemyError

from app.ai.services.knowledge_embedder import MODEL, EmbeddingError, embed_query
from app.ai.services.knowledge_answer import AnswerError, answer_question
from app.database.session import SessionLocal
from app.dependencies.authentication import get_current_user
from app.models.knowledge_document import KnowledgeDocument, KnowledgeDocumentVersion
from app.models.knowledge_embedding import KnowledgeEmbedding
from app.models.knowledge_ingestion import KnowledgeChunk, KnowledgeExtractedBlock
from app.models.workspace import Workspace
from app.services.knowledge_document_service import can_access_knowledge
from app.services.knowledge_embedding_service import embedding_progress


def authorize(db, version_id, token):
    db.execute(text("SET TRANSACTION READ ONLY"))
    user = get_current_user(
        HTTPAuthorizationCredentials(scheme="Bearer", credentials=token), db
    )
    row = db.execute(
        select(KnowledgeDocumentVersion, Workspace)
        .select_from(KnowledgeDocumentVersion).join(KnowledgeDocument).join(Workspace)
        .where(KnowledgeDocumentVersion.id == version_id)
    ).first()
    if not row or not can_access_knowledge(db, row[1], user.id, upload=False):
        raise SystemExit("Version unavailable or access denied.")
    return row[0]


def search(db, version_id, question):
    distance = KnowledgeEmbedding.embedding.cosine_distance(embed_query(question))
    return db.execute(
        select(KnowledgeChunk.content, KnowledgeExtractedBlock.source_location, distance)
        .select_from(KnowledgeEmbedding).join(KnowledgeChunk).join(KnowledgeExtractedBlock)
        .where(
            KnowledgeExtractedBlock.version_id == version_id,
            KnowledgeEmbedding.model_name == MODEL,
        )
        .order_by(distance, KnowledgeChunk.id).limit(3)
    ).all()


def printable(value):
    return "".join(ch if ch.isprintable() else " " for ch in value)


def show_answer(question, rows):
    try:
        claims = answer_question(question, [content for content, _, _ in rows])
    except AnswerError as exc:
        print(f"{exc} Showing retrieved excerpts instead.")
        return False
    if not claims:
        print("The retrieved passages don't contain enough evidence to answer that.")
        return True
    print()
    for claim in claims:
        print(f"{printable(claim.sentence)} [{claim.passage}]")
    print("\nSupporting passages")
    for number in sorted({claim.passage for claim in claims}):
        _, source, _ = rows[number - 1]
        location = ", ".join(f"{k}={v}" for k, v in source.items() if k != "filename")
        print(f"[{number}] {printable(source['filename'])} | {printable(location)}")
        for quote in dict.fromkeys(c.quote for c in claims if c.passage == number):
            print(f'    "{printable(quote)}"')
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version_id", type=UUID)
    parser.add_argument(
        "--ask", action="store_true",
        help="Send the top three passages to Gemini for an answer with citations.",
    )
    args = parser.parse_args()
    version_id = args.version_id
    token = getpass("Access token (hidden, without Bearer): ").strip()
    with SessionLocal() as db:
        version = authorize(db, version_id, token)
        progress = embedding_progress(db, version)
        print(f"{printable(version.original_filename)} | "
              f"{progress.embedded_chunks}/{progress.total_chunks} chunks searchable")
        if not progress.embedded_chunks:
            return
    print("Questions go to Gemini for embedding. Type exit to quit.")
    if args.ask:
        print("Answer mode also sends the top three passages to Gemini per question.")
    while True:
        question = input("Question> ").strip()
        if question.lower() in {"exit", "quit"}:
            return
        if not 1 <= len(question) <= 2000:
            print("Enter 1 to 2000 characters.")
            continue
        try:
            with SessionLocal() as db:
                authorize(db, version_id, token)
                rows = search(db, version_id, question)
        except EmbeddingError:
            print("Could not embed this question. Try again later.")
            continue
        if args.ask and show_answer(question, rows):
            continue
        for rank, (content, source, distance) in enumerate(rows, 1):
            location = ", ".join(f"{k}={v}" for k, v in source.items() if k != "filename")
            print(f"\n{rank}. {printable(location)} | similarity {1-distance:.4f}")
            print(printable(content[:600]), "…" if len(content) > 600 else "")


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print()
    except HTTPException:
        raise SystemExit("Invalid or expired access token. Log in again.") from None
    except SQLAlchemyError:
        raise SystemExit("Database search failed.") from None
