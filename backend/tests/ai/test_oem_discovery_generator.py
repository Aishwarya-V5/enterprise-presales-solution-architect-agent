"""Tests for Gemini-based OEM discovery generation."""

import json

import pytest

from app.ai.services import oem_discovery_generator as generator


SOURCE_URL = "https://www.veeam.com/documentation.html"

VALID_OUTPUT = {
    "candidates": [
        {
            "oem_name": "Veeam",
            "product_name": "Veeam Data Platform",
            "category": "Backup",
            "description": "Enterprise data protection platform.",
            "capabilities": {
                "backup": "Documented backup capability"
            },
            "specifications": {},
            "requirement_mappings": [
                {
                    "requirement_id": "REQ-001",
                    "requirement_text": "Protect enterprise workloads",
                    "mapping_status": "supported",
                    "evidence_quotes": [
                        "Example supporting documentation"
                    ],
                    "source_urls": [SOURCE_URL],
                    "explanation": "Mapped to documented capability.",
                }
            ],
            "evidence_status": "partially_verified",
            "limitations": [],
            "missing_information": [],
            "source_urls": [SOURCE_URL],
            "confidence_score": 0.85,
        }
    ],
    "research_gaps": [],
    "summary": "One candidate identified.",
}


@pytest.fixture
def discovery_inputs():
    return {
        "requirement_context": {
            "requirements": [
                {
                    "requirement_id": "REQ-001",
                    "description": "Protect enterprise workloads",
                }
            ]
        },
        "retrieved_sources": [
            {
                "source_url": SOURCE_URL,
                "title": "Official documentation",
                "content": "Example documentation content",
            }
        ],
    }


def mock_generator_dependencies(monkeypatch, response_text):
    """Replace external Gemini calls with deterministic test output."""

    monkeypatch.setattr(
        generator,
        "get_gemini_client",
        lambda: object(),
    )

    monkeypatch.setattr(
        generator,
        "get_gemini_model",
        lambda: "test-model",
    )

    monkeypatch.setattr(
        generator,
        "_generate",
        lambda client, model_name, prompt: response_text,
    )


def test_generate_valid_oem_discovery_candidate(
    monkeypatch,
    discovery_inputs,
):
    mock_generator_dependencies(
        monkeypatch,
        json.dumps(VALID_OUTPUT),
    )

    result = generator.generate_oem_discovery_candidate(
        **discovery_inputs
    )

    assert len(result.candidates) == 1
    assert result.candidates[0].oem_name == "Veeam"
    assert result.candidates[0].evidence_status == "partially_verified"


def test_reject_invalid_json_response(
    monkeypatch,
    discovery_inputs,
):
    mock_generator_dependencies(
        monkeypatch,
        "{invalid-json",
    )

    with pytest.raises(
        generator.OEMDiscoveryGenerationError,
        match="invalid OEM discovery result",
    ):
        generator.generate_oem_discovery_candidate(
            **discovery_inputs
        )


def test_reject_unverified_candidate_source_url(
    monkeypatch,
    discovery_inputs,
):
    invalid_output = json.loads(json.dumps(VALID_OUTPUT))

    invalid_output["candidates"][0]["source_urls"] = [
        "https://unverified.example.com/product"
    ]

    mock_generator_dependencies(
        monkeypatch,
        json.dumps(invalid_output),
    )

    with pytest.raises(
        generator.OEMDiscoveryGenerationError,
        match="unverified source URLs",
    ):
        generator.generate_oem_discovery_candidate(
            **discovery_inputs
        )


def test_reject_unverified_requirement_mapping_source(
    monkeypatch,
    discovery_inputs,
):
    invalid_output = json.loads(json.dumps(VALID_OUTPUT))

    invalid_output["candidates"][0]["requirement_mappings"][0][
        "source_urls"
    ] = ["https://unverified.example.com/evidence"]

    mock_generator_dependencies(
        monkeypatch,
        json.dumps(invalid_output),
    )

    with pytest.raises(
        generator.OEMDiscoveryGenerationError,
        match="unverified source URLs",
    ):
        generator.generate_oem_discovery_candidate(
            **discovery_inputs
        )


def test_reject_malformed_candidate(
    monkeypatch,
    discovery_inputs,
):
    invalid_output = json.loads(json.dumps(VALID_OUTPUT))
    del invalid_output["candidates"][0]["oem_name"]

    mock_generator_dependencies(
        monkeypatch,
        json.dumps(invalid_output),
    )

    with pytest.raises(
        generator.OEMDiscoveryGenerationError,
        match="invalid OEM discovery result",
    ):
        generator.generate_oem_discovery_candidate(
            **discovery_inputs
        )


def test_reject_input_exceeding_generator_limit(
    monkeypatch,
    discovery_inputs,
):
    monkeypatch.setattr(
        generator,
        "build_oem_discovery_prompt",
        lambda **kwargs: "x" * generator.MAX_INPUT_CHARACTERS,
    )

    with pytest.raises(
        generator.OEMDiscoveryGenerationError,
        match="exceeds the input limit",
    ):
        generator.generate_oem_discovery_candidate(
            **discovery_inputs
        )


def test_propagate_transient_provider_failure(
    monkeypatch,
    discovery_inputs,
):
    monkeypatch.setattr(
        generator,
        "get_gemini_client",
        lambda: object(),
    )

    monkeypatch.setattr(
        generator,
        "get_gemini_model",
        lambda: "test-model",
    )

    def raise_transient(*args, **kwargs):
        raise generator.TransientOEMDiscoveryError(
            status_code=503,
            retry_after=5,
        )

    monkeypatch.setattr(
        generator,
        "_generate",
        raise_transient,
    )

    with pytest.raises(
        generator.TransientOEMDiscoveryError
    ) as exc_info:
        generator.generate_oem_discovery_candidate(
            **discovery_inputs
        )

    assert exc_info.value.status_code == 503
    assert exc_info.value.retry_after == 5
