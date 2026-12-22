"""Read-only hybrid search of a version or the latest documents in one workspace."""

import argparse
import json

from app.services.knowledge_qa import ask
import re
from getpass import getpass
from uuid import UUID

from fastapi import HTTPException
from fastapi.security import HTTPAuthorizationCredentials
from sqlalchemy import select, text
from sqlalchemy.exc import SQLAlchemyError

from app.ai.services.knowledge_embedder import EmbeddingError
from app.ai.services.knowledge_answer import AnswerError, counted_comparison, grounded_answer, requested_words
from app.database.session import SessionLocal
from app.dependencies.authentication import get_current_user
from app.models.knowledge_document import KnowledgeDocument, KnowledgeDocumentVersion
from app.models.workspace import Workspace
from app.services.knowledge_document_service import can_access_knowledge
from app.services.knowledge_embedding_service import embedding_progress
from app.services.knowledge_retrieval import retrieve
from app.services.knowledge_intent import comparison_options, comparison_pattern, intent, resolve_question


def authorize(db, version_id, token, workspace_id=None):
    db.execute(text("SET TRANSACTION READ ONLY"))
    user = get_current_user(
        HTTPAuthorizationCredentials(scheme="Bearer", credentials=token), db
    )
    if workspace_id:
        workspace = db.get(Workspace, workspace_id)
        if not workspace or not can_access_knowledge(db, workspace, user.id, upload=False):
            raise SystemExit("Workspace unavailable or access denied.")
        return workspace
    row = db.execute(
        select(KnowledgeDocumentVersion, Workspace)
        .select_from(KnowledgeDocumentVersion).join(KnowledgeDocument).join(Workspace)
        .where(KnowledgeDocumentVersion.id == version_id)
    ).first()
    if not row or not can_access_knowledge(db, row[1], user.id, upload=False):
        raise SystemExit("Version unavailable or access denied.")
    return row[0]


def search(db, version_id, question, **filters):
    return retrieve(db, question, version_id=version_id, comparison=comparison_pattern(question),
                    **filters)


def printable(value):
    return "".join(ch if ch.isprintable() else " " for ch in value)


def location_text(source):
    parts = [f"{k}={v}" for k, v in source.items()
             if k != "filename" and not k.endswith("_id")]
    if "version_id" in source:
        parts.append(f"version_id={source['version_id']}")
    return printable(", ".join(parts))


def show_comparison_excerpts(question, rows):
    pattern = comparison_pattern(question, postgres=False)
    if not pattern:
        return False
    excerpts = {}
    for content, source, _ in rows:
        for sentence in re.split(r"(?<=[.!?])\s+|[•\n]", content):
            sentence = sentence.strip()
            if 0 < len(sentence) <= 500 and re.search(pattern, sentence, re.I):
                excerpts.setdefault(sentence, source)
    if not excerpts:
        return False
    print("Related source excerpts only. These may support a partial comparison.")
    print("Excerpt | Source")
    print("--- | ---")
    for sentence, source in list(excerpts.items())[:5]:
        location = ", ".join(f"{k}={v}" for k, v in source.items())
        print(f"{printable(sentence)} | {printable(location)}")
    return True


def show_answer(question, rows, answer=None):
    options = comparison_options(question)
    try:
        if answer is None:
            draft = grounded_answer(question, [content for content, _, _ in rows], options=options)
            answer = counted_comparison(question, options, draft)
    except AnswerError as exc:
        print(f"{exc} Showing retrieved excerpts instead.")
        return show_comparison_excerpts(question, rows)
    claims = answer.claims
    if not claims:
        if not answer.missing_topics and show_comparison_excerpts(question, rows):
            return True
        if intent(question) == "procedure":
            print("Configuration steps could not be verified in the retrieved passages.")
        for topic in answer.missing_topics:
            print(f"- {printable(topic)}")
        print("The retrieved passages don't contain enough evidence to answer that.")
        return True
    print()
    if options:
        table = {}
        for cell in claims:
            aspect = printable(cell.aspect).replace("|", "/")
            value = printable(cell.sentence).replace("|", "/")
            table.setdefault(aspect, {}).setdefault(cell.option, []).append(
                f"{value} [{cell.passage}]"
            )
        print("Capability", *options, sep=" | ")
        print(" | ".join(["---"] * (len(options) + 1)))
        for aspect, values in table.items():
            print(aspect, *(" ".join(values.get(option, ["Unknown"])) for option in options),
                  sep=" | ")
    elif intent(question) in {"prerequisites", "procedure"}:
        for i, claim in enumerate(claims, 1):
            print(f"{i}. {printable(claim.sentence)} [{claim.passage}]")
    elif intent(question) == "specification" or "in a table" in question.lower() or "as a table" in question.lower():
        print("Finding | Source")
        print("--- | ---")
        for claim in claims:
            print(f"{printable(claim.sentence).replace('|', '/')} | [{claim.passage}]")
    else:
        for claim in claims:
            print(f"{printable(claim.sentence)} [{claim.passage}]")
    if answer.missing_topics:
        print("\nThe retrieved passages leave these questions open:")
        for topic in answer.missing_topics:
            print(f"- {printable(topic)}")
    target = requested_words(question)
    if target and answer.word_count != target:
        print(f"Requested {target} words. The cited answer has {answer.word_count}.")
    print("\nSupporting passages")
    for number in sorted({claim.passage for claim in claims}):
        _, source, _ = rows[number - 1]
        location = location_text(source)
        print(f"[{number}] {printable(source['filename'])} | {printable(location)}")
        for quote in dict.fromkeys(c.quote for c in claims if c.passage == number):
            print(f'    "{printable(quote)}"')
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    scope = parser.add_mutually_exclusive_group(required=True)
    scope.add_argument("version_id", nargs="?", type=UUID)
    scope.add_argument("--workspace", type=UUID, help="Search latest versions in this workspace")
    parser.add_argument("--vendor", action="append", default=[])
    parser.add_argument("--domain", action="append", default=[])
    parser.add_argument("--product", action="append", default=[], help="Product family or model")
    parser.add_argument("--top-k", type=int, choices=range(1, 11), default=None)
    parser.add_argument("--adjacent", action="store_true",
                        help="Include passages immediately before and after each match.")
    parser.add_argument(
        "--ask", action="store_true",
        help="Send the retrieved passages to Gemini for an answer with citations.",
    )
    parser.add_argument("--debug-retrieval", action="store_true",
                        help="Show candidate ranks and context IDs without source text.")
    args = parser.parse_args()
    args.top_k = args.top_k or (5 if args.ask else 3)
    version_id = args.version_id
    token = getpass("Access token (hidden, without Bearer): ").strip()
    with SessionLocal() as db:
        selected = authorize(db, version_id, token, args.workspace)
        if args.workspace:
            print(f"{printable(selected.name)} | Latest versions only")
        else:
            progress = embedding_progress(db, selected)
            print(f"{printable(selected.original_filename)} | {progress.searchable_chunks} vectors | "
                  f"{progress.total_chunks - progress.excluded_chunks} keyword-searchable passages")
    print("Questions may go to Gemini for embedding. Type exit to quit.")
    if args.ask:
        max_passages = args.top_k * 3
        print(f"Answer mode sends up to {max_passages} passages per request. Detailed answers may use review and one follow-up round.")
    previous = None
    while True:
        question = input("Question> ").strip()
        if question.lower() in {"exit", "quit"}:
            return
        if not 1 <= len(question) <= 2000:
            print("Enter 1 to 2000 characters.")
            continue
        if args.ask:
            if question.lower() == "/clear":
                previous = None
                print("Previous question cleared.")
                continue
            resolved = resolve_question(question, previous)
            if resolved is None:
                print("Which topic would you like me to explain?")
                continue
            if resolved != question:
                print(f"Using question: {printable(resolved)}")
            question = resolved
            previous = None
        try:
            with SessionLocal() as db:
                authorize(db, version_id, token, args.workspace)
                trace = {} if args.debug_retrieval else None
                filters = dict(workspace_id=args.workspace, vendors=args.vendor,
                               domains=args.domain, products=args.product, limit=args.top_k,
                               adjacent=args.adjacent, trace=trace)
                if args.ask:
                    result = ask(db, question, version_id=version_id, **filters)
                    rows = result["rows"]
                else:
                    rows = search(db, version_id, question, **filters)
                if trace is not None:
                    trace["selected"] = [r.source["chunk_id"] for r in rows]
                    print(json.dumps(trace))
        except AnswerError as exc:
            print(exc)
            rows = getattr(exc, "rows", [])
            if not rows or show_comparison_excerpts(question, rows):
                continue
            print("Showing retrieved excerpts instead.")
            result = None
        except EmbeddingError:
            print("Could not embed this question. Try again later.")
            continue
        if not rows:
            print("No matching passages in this scope.")
            continue
        if args.ask and result:
            if result["answer"].claims:
                previous = question
            if show_answer(question, rows, result["answer"]):
                continue
        for rank, (content, source, distance) in enumerate(rows, 1):
            score = "keyword match" if distance is None else f"similarity {1-distance:.4f}"
            print(f"\n{rank}. {printable(source['filename'])} | {location_text(source)} | {score}")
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
