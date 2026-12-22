import pytest

from app.services import knowledge_retrieval as retrieval


def _hit(name):
    return retrieval.Hit(name, {"version_id": "v", "chunk_id": name}, None)


@pytest.mark.parametrize("question", [
    "4 differences between san and nas",
    "difference between SAN and NAS",
    "compare san vs nas in detail",
    "difference between SAN and NAS Explain in detail.",
])
def test_broad_comparisons(question):
    assert len(retrieval.broad_comparison(question)) == 2


@pytest.mark.parametrize("question", [
    "Compare SAN and NAS cluster node limits.",
    "Compare NAS and SAN volume contents.",
    "What is SAN?",
])
def test_narrow_questions_keep_paired_ranking(question):
    assert retrieval.broad_comparison(question) == ()


def test_each_side_gets_evidence_before_paired_notes(monkeypatch):
    def fake_rank(db, query, **kwargs):
        if kwargs.get("comparison"):
            return [_hit(f"paired-{i}") for i in range(10)]
        side = "san" if "san" in query.split() else "nas"
        kind = "def" if query.startswith("what is") else "access"
        return [_hit(f"{side}-{kind}-{i}") for i in range(10)]

    monkeypatch.setattr(retrieval, "_rank", fake_rank)
    hits = retrieval.retrieve(None, "4 differences between san and nas",
                              version_id="v", limit=10, comparison="x")
    names = [hit.content for hit in hits]
    assert len(names) == 10
    assert sum(n.startswith("san-") for n in names) == 4
    assert sum(n.startswith("nas-") for n in names) == 4
    assert sum(n.startswith("paired-") for n in names) == 2
    assert {"san-def-0", "nas-def-0", "san-access-0", "nas-access-0"} <= set(names)
