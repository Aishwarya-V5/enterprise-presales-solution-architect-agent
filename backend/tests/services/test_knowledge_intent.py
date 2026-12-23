
import pytest

from app.services.knowledge_intent import resolve_question


@pytest.mark.parametrize(
    ("previous", "follow_up", "expected"),
    [
        (
            "Define ONTAP and explain its primary purpose.",
            "why is it used?",
            "why is ONTAP and explain its primary purpose used?",
        ),
        (
            "Define ONTAP.",
            "why is it used?",
            "why is ONTAP used?",
        ),
        (
            "Compare NAS and SAN capabilities.",
            "what about performance?",
            "Regarding NAS and SAN, what about performance?",
        ),
        (
            "Explain SnapMirror.",
            "tell me more.",
            "Explain SnapMirror. Explain in detail.",
        ),
    ],
)
def test_follow_up_resolution(previous, follow_up, expected):
    assert resolve_question(follow_up, previous) == expected


def test_independent_question_is_unchanged():
    assert resolve_question(
        "What is FlexClone?",
        "Define ONTAP.",
    ) == "What is FlexClone?"


def test_unresolvable_follow_up_returns_none():
    assert resolve_question("why is it used?") is None
