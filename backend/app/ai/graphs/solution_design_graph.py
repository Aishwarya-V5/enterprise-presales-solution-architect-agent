
"""LangGraph workflow for enterprise solution design generation."""

import logging
from typing import Any, Literal, TypedDict
from uuid import UUID

from langgraph.graph import END, START, StateGraph

from app.ai.services.solution_design_generator import (
    SolutionDesignGenerationError,
    generate_solution_design_candidate,
    validate_baseline_snapshot,
)
from app.ai.services.solution_design_validator import (
    SolutionDesignValidationError,
    validate_solution_design,
)
from app.schemas.requirement_baseline import RequirementBaselineSnapshot
from app.schemas.solution_design import SolutionDesignOutput


logger = logging.getLogger(__name__)


class SolutionDesignGraphState(TypedDict, total=False):
    """State passed between solution-design workflow nodes."""

    baseline_id: UUID
    baseline_version: int
    baseline_snapshot: dict[str, Any]
    design_objectives: list[str] | None
    additional_constraints: list[str] | None

    baseline: RequirementBaselineSnapshot
    candidate: SolutionDesignOutput
    result: SolutionDesignOutput
    failure: Exception


def validate_context_node(
    state: SolutionDesignGraphState,
) -> dict[str, Any]:
    """Validate the supplied requirement baseline before generation."""

    try:
        baseline_id = state["baseline_id"]
        baseline_version = state["baseline_version"]

        if not isinstance(baseline_id, UUID) or baseline_version <= 0:
            raise SolutionDesignGenerationError(
                "Invalid solution design baseline identity."
            )

        baseline = validate_baseline_snapshot(
            state["baseline_snapshot"]
        )

        return {
            "baseline": baseline,
            "failure": None,
        }

    except (
        SolutionDesignGenerationError,
        KeyError,
        TypeError,
        ValueError,
    ) as exc:
        logger.warning(
            "Solution design context validation failed: %s",
            type(exc).__name__,
        )
        return {"failure": exc}


def generate_candidate_node(
    state: SolutionDesignGraphState,
) -> dict[str, Any]:
    """Generate a schema-valid design candidate using Gemini."""

    try:
        candidate = generate_solution_design_candidate(
            baseline_id=state["baseline_id"],
            baseline_version=state["baseline_version"],
            baseline=state["baseline"],
            design_objectives=state.get("design_objectives"),
            additional_constraints=state.get("additional_constraints"),
        )

        return {
            "candidate": candidate,
            "failure": None,
        }

    except SolutionDesignGenerationError as exc:
        logger.warning(
            "Solution design generation failed: %s",
            type(exc).__name__,
        )
        return {"failure": exc}


def validate_design_node(
    state: SolutionDesignGraphState,
) -> dict[str, Any]:
    """Validate requirement coverage and evidence traceability."""

    try:
        result = validate_solution_design(
            design=state["candidate"],
            baseline_id=state["baseline_id"],
            baseline_version=state["baseline_version"],
            baseline=state["baseline"],
        )

        return {
            "result": result,
            "failure": None,
        }

    except SolutionDesignValidationError as exc:
        logger.warning(
            "Solution design deterministic validation failed: %s",
            str(exc),
        )
        return {"failure": exc}


def route_after_context(
    state: SolutionDesignGraphState,
) -> Literal["generate", "failed"]:
    """Route validated context to generation."""

    return "failed" if state.get("failure") else "generate"


def route_after_generation(
    state: SolutionDesignGraphState,
) -> Literal["validate", "failed"]:
    """Route generated candidates to deterministic validation."""

    return "failed" if state.get("failure") else "validate"


def route_after_validation(
    state: SolutionDesignGraphState,
) -> Literal["complete", "failed"]:
    """Finish only when deterministic validation succeeds."""

    return "failed" if state.get("failure") else "complete"


def build_solution_design_graph():
    """Build and compile the solution-design state graph."""

    workflow = StateGraph(SolutionDesignGraphState)

    workflow.add_node(
        "validate_context",
        validate_context_node,
    )
    workflow.add_node(
        "generate_candidate",
        generate_candidate_node,
    )
    workflow.add_node(
        "validate_design",
        validate_design_node,
    )

    workflow.add_edge(START, "validate_context")

    workflow.add_conditional_edges(
        "validate_context",
        route_after_context,
        {
            "generate": "generate_candidate",
            "failed": END,
        },
    )

    workflow.add_conditional_edges(
        "generate_candidate",
        route_after_generation,
        {
            "validate": "validate_design",
            "failed": END,
        },
    )

    workflow.add_conditional_edges(
        "validate_design",
        route_after_validation,
        {
            "complete": END,
            "failed": END,
        },
    )

    return workflow.compile()


solution_design_graph = build_solution_design_graph()


def run_solution_design_graph(
    *,
    baseline_id: UUID,
    baseline_version: int,
    baseline_snapshot: dict[str, Any],
    design_objectives: list[str] | None = None,
    additional_constraints: list[str] | None = None,
) -> SolutionDesignOutput:
    """
    Execute the solution-design workflow.

    Raises the original generation or validation exception on failure.
    """

    initial_state: SolutionDesignGraphState = {
        "baseline_id": baseline_id,
        "baseline_version": baseline_version,
        "baseline_snapshot": baseline_snapshot,
        "design_objectives": design_objectives,
        "additional_constraints": additional_constraints,
    }

    final_state = solution_design_graph.invoke(initial_state)

    failure = final_state.get("failure")

    if failure is not None:
        raise failure

    result = final_state.get("result")

    if result is None:
        raise RuntimeError(
            "Solution design workflow completed without a validated result."
        )

    return result
