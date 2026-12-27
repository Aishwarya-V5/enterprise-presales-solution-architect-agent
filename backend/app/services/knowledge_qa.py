
"""Bounded question answering within a caller-authorized knowledge scope."""

import re
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from app.ai.services.knowledge_answer import (
    Answer,
    AnswerError,
    CitationError,
    counted_comparison,
    grounded_answer,
    requested_words,
    review_answer,
    supplement,
)
from app.services.knowledge_intent import (
    DETAIL_SUFFIX,
    comparison_options,
    comparison_pattern,
    intent,
    requested_differences,
)
from app.services.knowledge_query import prepare_question, resolve_follow_up
from app.services.knowledge_retrieval import (
    Hit,
    _scope,
    expand_neighbors,
    retrieve,
)


class State(TypedDict, total=False):
    """State passed between question-answering graph nodes."""

    rows: list[Hit]
    answer: Answer
    expanded: bool
    added: bool


def _build_evidence(row: Hit) -> dict[str, Any]:
    """
    Construct LLM-safe evidence from a retrieved passage.

    Internal identifiers, filenames and database metadata must never
    enter the prompt. Original passage text is retained unchanged so
    citation validation can verify exact source quotations.
    """
    source = dict(row.source)

    extraction_metadata = source.get("extraction_metadata")

    if not isinstance(extraction_metadata, dict):
        extraction_metadata = {
            key: source[key]
            for key in (
                "document_title",
                "document_type",
                "heading_path",
                "heading_level",
                "section_id",
                "table",
            )
            if key in source
        }

    heading_path = extraction_metadata.get("heading_path", [])

    if not isinstance(heading_path, list):
        heading_path = []

    # Only expose approved source-location fields.
    # Never forward the complete retrieval source dictionary.
    safe_source = {
        key: source[key]
        for key in (
            "page_number",
            "paragraph_index",
            "table_index",
            "section",
            "workbook_name",
            "sheet_name",
            "cell_range",
            "cell_coordinates",
        )
        if source.get(key) is not None
    }

    return {
        # Preserve exact original content for citation validation.
        "content": row.content,
        "text": row.content,

        # Structural context helps the model interpret the passage.
        "block_type": source.get("block_type"),
        "document_title": (
            extraction_metadata.get("document_title")
            or source.get("filename")
        ),
        "document_type": extraction_metadata.get("document_type"),
        "heading_path": heading_path,
        "heading_level": extraction_metadata.get("heading_level"),
        "section_id": extraction_metadata.get("section_id"),
        "table_context": extraction_metadata.get("table"),

        # Only approved, non-identifying source information.
        "source": safe_source,
    }


def _manual_groups(rows: list[Hit]) -> list[int]:
    """
    Assign stable, request-local numeric groups to source versions.

    Actual version identifiers remain inside the application and
    are never passed to the answer-generation prompt.
    """
    manuals: dict[str | None, int] = {}
    groups: list[int] = []

    for row in rows:
        version_id = row.source.get("version_id")

        if version_id not in manuals:
            manuals[version_id] = len(manuals) + 1

        groups.append(manuals[version_id])

    return groups


def ask(
    db,
    question,
    *,
    workspace_id=None,
    version_id=None,
    vendors=(),
    domains=(),
    products=(),
    limit=5,
    adjacent=False,
    history=None,
    trace=None,
):
    """Retrieve evidence and generate an answer with bounded expansion."""

    scope = _scope(
        version_id,
        workspace_id,
        vendors,
        domains,
        products,
    )

    question = resolve_follow_up(question, history or [])
    question = prepare_question(
        db,
        question,
        version_id=version_id,
        workspace_id=workspace_id,
    )

    wants_detail = question.endswith(DETAIL_SUFFIX)

    if wants_detail:
        limit = 10

    kind = intent(question)
    options = comparison_options(question)

    detailed = (
        kind not in {"definition", "explanation"}
        and not requested_words(question)
    )

    def lookup(state):
        rows = retrieve(
            db,
            question,
            workspace_id=workspace_id,
            version_id=version_id,
            vendors=vendors,
            domains=domains,
            products=products,
            limit=limit,
            comparison=comparison_pattern(question),
            trace=trace,
        )

        return {
            "rows": rows,
            "expanded": False,
        }

    def expand(state):
        rows = expand_neighbors(
            db,
            state["rows"],
            scope,
        )

        return {
            "rows": rows,
            "expanded": True,
            "added": len(rows) > len(state["rows"]),
        }

    def overlooked(rows, draft):
        """Identify relevant evidence not yet represented by citations."""

        target = requested_differences(question)

        if target and options:
            paired = counted_comparison(
                question,
                options,
                draft,
            )

            if len(paired.claims) == target * len(options):
                return []

        cited = {
            claim.passage
            for claim in draft.claims
        }

        pattern = comparison_pattern(
            question,
            postgres=False,
        )

        if kind == "prerequisites":
            pattern = (
                r"parameters for|field description|"
                r"\bconfiguration parameters\b"
            )

        elif kind != "comparison" or not pattern:
            return []

        def priority(index):
            row = rows[index]
            first = rows[0].source

            page = row.source.get("page_number")

            continuation = (
                isinstance(page, int)
                and first.get("page_number") == page - 1
                and first.get("version_id")
                == row.source.get("version_id")
            )

            both = all(
                option.lower() in row.content.lower()
                for option in options
            )

            return (
                not continuation
                if kind == "prerequisites"
                else not both,
                index,
            )

        indices = [
            index
            for index, row in enumerate(rows)
            if index + 1 not in cited
            and (
                re.search(pattern, row.content, re.I)
                or (
                    options
                    and all(
                        option.lower() in row.content.lower()
                        for option in options
                    )
                )
            )
        ]

        return sorted(
            indices,
            key=priority,
        )[:3]

    def generate(state):
        rows = state["rows"]

        # These passages contain only LLM-approved evidence fields.
        # Internal identifiers remain exclusively in the Hit objects.
        passages = [
            _build_evidence(row)
            for row in rows
        ]

        # Manual grouping uses request-local integers rather than UUIDs.
        groups = _manual_groups(rows)

        if trace is not None:
            trace.setdefault(
                "contexts",
                [],
            ).append([
                (
                    row.source["chunk_id"],
                    row.source.get("page_number"),
                )
                for row in rows
            ])

        try:
            try:
                draft = grounded_answer(
                    question,
                    passages,
                    options=options,
                    source_groups=groups,
                )

            except CitationError:
                # Retry once for every intent, including procedural answers.
                # Keep the same passage numbering and source evidence so the
                # replacement citations are checked against the original hits.
                draft = grounded_answer(
                    question,
                    passages,
                    options=options,
                    source_groups=groups,
                    citation_retry=True,
                )

            indices = (
                overlooked(rows, draft)
                if detailed and "answer" not in state
                else []
            )

            if indices:
                if trace is not None:
                    trace["supplement"] = [
                        rows[index].source["chunk_id"]
                        for index in indices
                    ]

                draft = supplement(
                    question,
                    passages,
                    draft,
                    indices,
                    options,
                    groups,
                )

            answer = (
                review_answer(
                    question,
                    passages,
                    draft,
                    groups,
                )
                if detailed
                else draft
            )

        except AnswerError as exc:
            if "answer" in state:
                return {
                    "answer": state["answer"],
                }

            # Keep original retrieval results available for API-level
            # error handling and citation diagnostics.
            exc.rows = rows
            raise

        answer = counted_comparison(
            question,
            options,
            answer,
        )

        if "answer" in state and (
            not answer.claims
            or (
                options
                and len(answer.claims)
                < len(state["answer"].claims)
            )
        ):
            return {
                "answer": state["answer"],
            }

        return {
            "answer": answer,
        }

    def initial(state):
        if state["rows"] and (
            adjacent
            or (
                detailed
                and kind in {"procedure", "prerequisites"}
            )
        ):
            return "expand"

        return "generate"

    def follow_up(state):
        answer = state["answer"]

        if (
            detailed
            and state["rows"]
            and not state["expanded"]
            and (
                not answer.claims
                or answer.missing_topics
            )
        ):
            return "expand"

        return END

    graph = StateGraph(State)

    graph.add_node("lookup", lookup)
    graph.add_node("expand", expand)
    graph.add_node("generate", generate)

    graph.add_edge(START, "lookup")

    graph.add_conditional_edges(
        "lookup",
        initial,
    )

    graph.add_conditional_edges(
        "expand",
        lambda state: (
            END
            if "answer" in state and not state["added"]
            else "generate"
        ),
    )

    graph.add_conditional_edges(
        "generate",
        follow_up,
    )

    return graph.compile().invoke({})
