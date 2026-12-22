import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from google.genai.errors import APIError

from app.ai.services.knowledge_answer import AnswerError, answer_question, requested_words
from app.knowledge_search import comparison_pattern, show_answer


ROWS = [
    ("Router manual", {"filename": "guide.pdf", "page_number": 1}, 0.2),
    ("It has four ports.", {"filename": "guide.pdf", "page_number": 7}, 0.3),
]
CLAIM = {"sentence": "There are four ports.", "passage": 2, "quote": "four ports"}


@pytest.fixture
def generate():
    with patch("app.ai.services.knowledge_answer.get_gemini_client") as client:
        yield client.return_value.models.generate_content


def test_answer_cites_original_page(generate, capsys):
    generate.return_value.text = json.dumps({"claims": [CLAIM]})
    assert show_answer("Port count?", ROWS)
    output = capsys.readouterr().out
    assert "There are four ports. [2]" in output
    assert "guide.pdf | page_number=7" in output
    assert '"four ports"' in output
    assert "guide.pdf" not in generate.call_args.kwargs["contents"]


@pytest.mark.parametrize("change", [
    {"passage": 0}, {"passage": 3}, {"passage": 1}, {"quote": "five ports"},
    {"sentence": "  "}, {"quote": " "},
])
def test_reject_entire_answer_on_bad_citation(generate, change):
    generate.return_value.text = json.dumps({"claims": [CLAIM, CLAIM | change]})
    with pytest.raises(AnswerError):
        answer_question("Ports?", [row[0] for row in ROWS])


def test_no_evidence(generate, capsys):
    assert show_answer("Price?", [])
    generate.assert_not_called()
    generate.return_value.text = '{"claims":[]}'
    assert show_answer("Price?", ROWS)
    assert "enough evidence" in capsys.readouterr().out


def test_safe_fallback(generate, capsys):
    generate.side_effect = RuntimeError("sensitive")
    assert not show_answer("Ports?", ROWS)
    assert "sensitive" not in capsys.readouterr().out


@pytest.mark.parametrize("question, expected", [
    ("Explain in 30 words.", 30),
    ("Using exactly 12 words, explain.", 12),
    ("Explain in at most 30 words.", None),
    ("Does the model accept 30 words?", None),
])
def test_exact_length_requests(question, expected):
    assert requested_words(question) == expected


def response(*claims, gaps=()):
    return SimpleNamespace(text=json.dumps({"claims": claims, "missing_topics": gaps}))


def revision(text, end=5, quote="four ports"):
    return SimpleNamespace(text=json.dumps({
        "words": text.split(),
        "citations": [{"end_word": end, "quote": quote, "passage": 2}],
    }))


def test_length_revision_preserves_gaps(generate, capsys):
    generate.side_effect = [
        response(CLAIM, gaps=["Port speed"]),
        revision("It has four ports available."),
    ]
    assert show_answer("Port count and speed in 5 words", ROWS)
    output = capsys.readouterr().out
    assert "It has four ports available. [2]" in output
    assert "Port speed" in output and "Requested" not in output
    prompt = json.loads(generate.call_args.kwargs["contents"])
    assert prompt["draft_word_count"] == 4 and prompt["word_target"] == 5
    words = generate.call_args.kwargs["config"].response_json_schema["properties"]["words"]
    assert words["minItems"] == words["maxItems"] == 5


@pytest.mark.parametrize("revision", [
    revision("It has five ports available.", quote="five ports"),
    revision("It has four ports available.", end=4),
    revision("It has four ports. Yes."),
    revision("It has four ports ."),
    revision("It has four ports.", end=4),
    response(), RuntimeError("private"),
])
def test_invalid_revision_retains_draft(generate, capsys, revision):
    generate.side_effect = [response(CLAIM), revision]
    assert show_answer("Answer in 5 words", ROWS)
    output = capsys.readouterr().out
    assert "There are four ports. [2]" in output and "Requested 5 words" in output
    assert "five ports" not in output and "private" not in output
    assert generate.call_count == 2


@pytest.mark.parametrize("result", [response(), response(CLAIM)])
def test_no_retry_for_insufficient_or_correct_length(generate, result):
    generate.return_value = result
    assert show_answer("Explain in 4 words", ROWS)
    generate.assert_called_once()


def test_scoped_comparison_and_missing_evidence(generate, capsys):
    rows = [
        ("File workloads support feature A.", {"filename": "x.pdf", "page_number": 22}, 0.1),
        ("Block workloads support feature B.", {"filename": "x.pdf", "page_number": 44}, 0.2),
    ]
    generate.return_value = response(
        *[dict(sentence=row[0], quote=row[0], passage=i) for i, row in enumerate(rows, 1)],
        gaps=["Feature B for file workloads"],
    )
    assert show_answer("Compare these in a table", rows)
    output = capsys.readouterr().out
    assert "File workloads support feature A. | [1]" in output
    assert "Block workloads support feature B. | [2]" in output
    assert "Feature B for file workloads" in output
    assert "page_number=22" in output and "page_number=44" in output


@pytest.mark.parametrize("failure", [True, False])
def test_partial_comparison_fallback(generate, capsys, failure):
    if failure:
        generate.side_effect = TimeoutError()
    else:
        generate.return_value = response()
    sentence = "Volumes contain file systems in a NAS environment and LUNs in a SAN environment."
    rows = [("Unrelated. " + sentence, {"filename": "guide.pdf", "page_number": 95}, 0.4)]
    assert show_answer("Compare NAS and SAN capabilities in a table.", rows)
    output = capsys.readouterr().out
    assert sentence in output and "page_number=95" in output
    assert "source excerpts only" in output and "Unrelated" not in output


def test_comparison_only_for_simple_terms(generate, capsys):
    assert comparison_pattern("Compare NAS.* and SAN") is None
    assert comparison_pattern("How does NAS work?") is None
    generate.return_value = response()
    assert show_answer("Compare NAS and SAN", [("NAS and SAN", {}, 0.2)])
    assert "enough evidence" in capsys.readouterr().out


def test_comparison_cells_with_missing_option(generate, capsys):
    generate.return_value = response(
        CLAIM | {"aspect": "Ports", "option": "RouterA", "sentence": "Four"}
    )
    assert show_answer("Compare RouterA and RouterB in a table", ROWS)
    output = capsys.readouterr().out
    assert "Capability | RouterA | RouterB" in output
    assert "Ports | Four [2] | Unknown" in output


def test_transient_retry_then_success(generate, monkeypatch, caplog):
    waits = []
    monkeypatch.setattr("app.ai.services.knowledge_answer.sleep", waits.append)
    generate.side_effect = [APIError(503, {"error": {"message": "private"}}), response(CLAIM)]
    assert answer_question("Ports?", [r[0] for r in ROWS])[0].sentence == CLAIM["sentence"]
    assert waits == [1] and generate.call_count == 2
    assert "status=503" in caplog.text and "private" not in caplog.text


def test_quota_hint_is_not_retried_early(generate, monkeypatch, caplog):
    waits = []
    monkeypatch.setattr("app.ai.services.knowledge_answer.sleep", waits.append)
    generate.side_effect = APIError(429, {"error": {"message": "private",
                                "details": [{"retryDelay": "120s"}]}})
    with pytest.raises(AnswerError):
        answer_question("Ports?", [r[0] for r in ROWS])
    assert not waits and generate.call_count == 1
    assert "status=429" in caplog.text and "private" not in caplog.text


def test_invalid_json_and_citation_are_logged_without_content(generate, caplog):
    generate.return_value.text = "private invalid json"
    with pytest.raises(AnswerError):
        answer_question("secret question", ["secret passage"])
    assert "category=structured_output" in caplog.text
    assert "private" not in caplog.text and "secret" not in caplog.text
    generate.return_value.text = json.dumps({"claims": [CLAIM]})
    with pytest.raises(AnswerError):
        answer_question("secret question", ["secret passage"])
    assert "category=citation" in caplog.text and "secret" not in caplog.text


def test_retry_limit_and_permanent_failure(generate, monkeypatch):
    waits = []
    monkeypatch.setattr("app.ai.services.knowledge_answer.sleep", waits.append)
    generate.side_effect = TimeoutError("private")
    with pytest.raises(AnswerError):
        answer_question("Ports?", [r[0] for r in ROWS])
    assert generate.call_count == 3 and waits == [1, 2]
    generate.reset_mock()
    waits.clear()
    generate.side_effect = APIError(400, {"error": {"message": "private"}})
    with pytest.raises(AnswerError):
        answer_question("Ports?", [r[0] for r in ROWS])
    assert generate.call_count == 1 and waits == []
