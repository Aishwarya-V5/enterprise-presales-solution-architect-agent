from app.services.knowledge_retrieval import _qualified_definition


def test_each_term_may_be_the_one_defined():
    pattern, every_term = _qualified_definition(["nfs", "kerberos"])
    assert "(nfs|kerberos)" in pattern and every_term == "nfs & kerberos"


def test_single_terms_and_long_questions_are_unaffected():
    assert _qualified_definition(["kerberos"]) is None
    assert _qualified_definition(["a", "b", "c", "d"]) is None
