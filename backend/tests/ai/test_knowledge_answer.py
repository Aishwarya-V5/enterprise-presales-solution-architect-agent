import json
from unittest.mock import patch

import pytest

from app.ai.services.knowledge_answer import AnswerError, answer_question
from app.knowledge_search import show_answer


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
