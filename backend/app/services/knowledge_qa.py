"""Bounded question answering within a caller-authorized knowledge scope."""

import re
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from app.ai.services.knowledge_answer import (
    Answer, AnswerError, CitationError, counted_comparison, grounded_answer, requested_words, review_answer, supplement,
)
from app.services.knowledge_intent import comparison_options, comparison_pattern, intent, requested_differences
from app.services.knowledge_intent import DETAIL_SUFFIX
from app.services.knowledge_query import prepare_question
from app.services.knowledge_retrieval import Hit, _scope, expand_neighbors, retrieve


class State(TypedDict, total=False):
    rows: list[Hit]
    answer: Answer
    expanded: bool
    added: bool


def ask(db, question, *, workspace_id=None, version_id=None, vendors=(), domains=(),
        products=(), limit=5, adjacent=False, trace=None):
    """Retrieve once (per side for broad comparisons) with at most one neighbor expansion."""
    scope = _scope(version_id, workspace_id, vendors, domains, products)
    question = prepare_question(db, question, version_id=version_id, workspace_id=workspace_id)
    wants_detail = question.endswith(DETAIL_SUFFIX)
    if wants_detail:
        limit = 10
    kind = intent(question)
    options = comparison_options(question)
    detailed = kind not in {"definition", "explanation"} and not requested_words(question)

    def lookup(state):
        rows = retrieve(db, question, workspace_id=workspace_id, version_id=version_id,
                        vendors=vendors, domains=domains, products=products, limit=limit,
                        comparison=comparison_pattern(question), trace=trace)
        return {"rows": rows, "expanded": False}

    def expand(state):
        rows = expand_neighbors(db, state["rows"], scope)
        return {"rows": rows, "expanded": True, "added": len(rows) > len(state["rows"])}

    def overlooked(rows, draft):
        target = requested_differences(question)
        if target and options:
            paired = counted_comparison(question, options, draft)
            if len(paired.claims) == target * len(options):
                return []
        cited = {c.passage for c in draft.claims}
        pattern = comparison_pattern(question, postgres=False)
        if kind == "prerequisites":
            pattern = r"parameters for|field description|\bconfiguration parameters\b"
        elif kind != "comparison" or not pattern:
            return []

        def priority(i):
            row = rows[i]
            first = rows[0].source
            page = row.source.get("page_number")
            continuation = (isinstance(page, int) and first.get("page_number") == page - 1
                            and first.get("version_id") == row.source.get("version_id"))
            both = all(option.lower() in row.content.lower() for option in options)
            return (not continuation if kind == "prerequisites" else not both, i)

        indices = [i for i, row in enumerate(rows) if i + 1 not in cited and (
            re.search(pattern, row.content, re.I) or
            (options and all(o.lower() in row.content.lower() for o in options))
        )]
        return sorted(indices, key=priority)[:3]

    def generate(state):
        passages = [row.content for row in state["rows"]]
        manuals = {}
        groups = [manuals.setdefault(row.source.get("version_id"), len(manuals) + 1)
                  for row in state["rows"]]
        if trace is not None:
            trace.setdefault("contexts", []).append([
                (row.source["chunk_id"], row.source.get("page_number")) for row in state["rows"]
            ])
        try:
            try:
                draft = grounded_answer(question, passages, options=options, source_groups=groups)
            except CitationError:
                if kind != "definition" and not options:
                    raise
                # Keep the original passage numbering and check the replacement from scratch.
                draft = grounded_answer(question, passages, options=options, source_groups=groups,
                                        citation_retry=True)
            indices = overlooked(state["rows"], draft) if detailed and "answer" not in state else []
            if indices:
                if trace is not None:
                    trace["supplement"] = [state["rows"][i].source["chunk_id"] for i in indices]
                draft = supplement(question, passages, draft, indices, options, groups)
            answer = review_answer(question, passages, draft, groups) if detailed else draft
        except AnswerError as exc:
            if "answer" in state:
                return {"answer": state["answer"]}
            exc.rows = state["rows"]
            raise
        answer = counted_comparison(question, options, answer)
        if "answer" in state and (not answer.claims or (
            options and len(answer.claims) < len(state["answer"].claims)
        )):
            return {"answer": state["answer"]}
        return {"answer": answer}

    def initial(state):
        if state["rows"] and (adjacent or (detailed and kind in {"procedure", "prerequisites"})):
            return "expand"
        return "generate"

    def follow_up(state):
        answer = state["answer"]
        if detailed and state["rows"] and not state["expanded"] and (
            not answer.claims or answer.missing_topics
        ):
            return "expand"
        return END

    graph = StateGraph(State)
    graph.add_node("lookup", lookup)
    graph.add_node("expand", expand)
    graph.add_node("generate", generate)
    graph.add_edge(START, "lookup")
    graph.add_conditional_edges("lookup", initial)
    graph.add_conditional_edges("expand", lambda state: END if "answer" in state and
                                not state["added"] else "generate")
    graph.add_conditional_edges("generate", follow_up)
    return graph.compile().invoke({})
