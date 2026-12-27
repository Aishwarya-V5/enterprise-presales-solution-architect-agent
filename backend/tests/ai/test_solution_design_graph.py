
"""Tests for solution-design LangGraph orchestration."""

from importlib import import_module
from uuid import uuid4

import pytest

from app.ai.services.solution_design_generator import (
    SolutionDesignGenerationError,
)
from app.ai.services.solution_design_validator import (
    SolutionDesignValidationError,
)


graph_module = import_module(
    "app.ai.graphs.solution_design_graph"
)


def run_graph():
    """Execute the graph with a minimal test context."""

    return graph_module.run_solution_design_graph(
        baseline_id=uuid4(),
        baseline_version=1,
        baseline_snapshot={},
    )


def test_graph_successfully_generates_and_validates_design(monkeypatch):
    """A valid candidate must pass through all three workflow stages."""

    baseline = object()
    candidate = object()
    calls = []

    monkeypatch.setattr(
        graph_module,
        "validate_baseline_snapshot",
        lambda snapshot: baseline,
    )

    def generate(**kwargs):
        calls.append("generate")
        assert kwargs["baseline"] is baseline
        return candidate

    def validate(**kwargs):
        calls.append("validate")
        assert kwargs["design"] is candidate
        assert kwargs["baseline"] is baseline
        return candidate

    monkeypatch.setattr(
        graph_module,
        "generate_solution_design_candidate",
        generate,
    )
    monkeypatch.setattr(
        graph_module,
        "validate_solution_design",
        validate,
    )

    result = run_graph()

    assert result is candidate
    assert calls == ["generate", "validate"]


def test_invalid_baseline_stops_before_generation(monkeypatch):
    """Invalid context must not trigger Gemini generation."""

    def reject_baseline(snapshot):
        raise SolutionDesignGenerationError(
            "Invalid requirement baseline snapshot."
        )

    def unexpected_generation(**kwargs):
        pytest.fail("Generation must not run for an invalid baseline.")

    monkeypatch.setattr(
        graph_module,
        "validate_baseline_snapshot",
        reject_baseline,
    )
    monkeypatch.setattr(
        graph_module,
        "generate_solution_design_candidate",
        unexpected_generation,
    )

    with pytest.raises(
        SolutionDesignGenerationError,
        match="Invalid requirement baseline snapshot",
    ):
        run_graph()


def test_generation_failure_stops_before_design_validation(monkeypatch):
    """A generation failure must not reach the validation node."""

    monkeypatch.setattr(
        graph_module,
        "validate_baseline_snapshot",
        lambda snapshot: object(),
    )

    def reject_generation(**kwargs):
        raise SolutionDesignGenerationError(
            "Gemini is temporarily unavailable."
        )

    def unexpected_validation(**kwargs):
        pytest.fail("Validation must not run without a candidate.")

    monkeypatch.setattr(
        graph_module,
        "generate_solution_design_candidate",
        reject_generation,
    )
    monkeypatch.setattr(
        graph_module,
        "validate_solution_design",
        unexpected_validation,
    )

    with pytest.raises(
        SolutionDesignGenerationError,
        match="temporarily unavailable",
    ):
        run_graph()


def test_deterministic_validation_failure_is_propagated(monkeypatch):
    """An invalid candidate must never be returned as a successful design."""

    baseline = object()
    candidate = object()

    monkeypatch.setattr(
        graph_module,
        "validate_baseline_snapshot",
        lambda snapshot: baseline,
    )
    monkeypatch.setattr(
        graph_module,
        "generate_solution_design_candidate",
        lambda **kwargs: candidate,
    )

    def reject_design(**kwargs):
        raise SolutionDesignValidationError(
            "Design references unknown evidence."
        )

    monkeypatch.setattr(
        graph_module,
        "validate_solution_design",
        reject_design,
    )

    with pytest.raises(
        SolutionDesignValidationError,
        match="unknown evidence",
    ):
        run_graph()
