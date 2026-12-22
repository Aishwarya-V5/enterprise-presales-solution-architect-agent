import pytest

from app.ai.services.knowledge_answer import requested_words
from app.services.knowledge_intent import DETAIL_SUFFIX
from app.services.knowledge_query import correct_typos, normalize_request

VOCABULARY = {"snapmirror": 40, "replication": 30, "volume": 90, "storage": 80}


def test_typos_are_fixed_from_the_manual_vocabulary():
    assert correct_typos("explian snapmiror replicaton", VOCABULARY) == (
        "explain snapmirror replication")


def test_known_words_models_and_unknown_names_are_kept():
    question = "volumes on A900 with Veeam"
    assert correct_typos(question, VOCABULARY) == question


@pytest.mark.parametrize("phrase", [
    "in 100 words", "in hundred words", "within 100 words", "around 100 words",
    "100-word", "in 100 wrods",
])
def test_length_requests(phrase):
    assert requested_words(normalize_request(f"what is san {phrase}")) == 100


@pytest.mark.parametrize("question", [
    "explain san in detail", "explain san in detials", "give a detailed view of san",
])
def test_detail_requests(question):
    assert normalize_request(question).endswith(DETAIL_SUFFIX)


def test_plain_question_is_unchanged():
    assert normalize_request("what is san?") == "what is san?"
