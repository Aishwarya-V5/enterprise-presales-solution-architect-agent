from app.ai.services.knowledge_answer import AnswerError
from app.services import knowledge_rerank as reranker
from app.services import knowledge_retrieval as retrieval


def _hits(n):
    return [retrieval.Hit(f"p{i}", {"chunk_id": str(i)}, None) for i in range(n)]


def test_reorders_and_ignores_bad_numbers(monkeypatch):
    monkeypatch.setattr(reranker, "_request", lambda *a: '{"order": [3, 3, 99, 1]}')
    assert [h.content for h in reranker.rerank("q", _hits(4))] == ["p2", "p0", "p1", "p3"]


def test_failure_keeps_order(monkeypatch):
    def fail(*args):
        raise AnswerError("down")

    monkeypatch.setattr(reranker, "_request", fail)
    assert reranker.rerank("q", _hits(3)) == _hits(3)


def test_retrieval_uses_a_larger_pool_only_when_enabled(monkeypatch):
    seen = []

    def fake_rank(db, question, **kwargs):
        seen.append(kwargs["limit"])
        return _hits(kwargs["limit"])

    monkeypatch.setattr(retrieval, "_rank", fake_rank)
    monkeypatch.setattr(reranker, "rerank", lambda q, hits: hits[::-1])
    assert retrieval.retrieve(None, "q", version_id="v", limit=5)[0].content == "p0"
    monkeypatch.setenv("KNOWLEDGE_RERANK", "1")
    assert retrieval.retrieve(None, "q", version_id="v", limit=5)[0].content == "p29"
    assert seen == [5, 30]
