import json
from types import SimpleNamespace as Obj

import pytest

from evals.run import cases, score, summary, VERSION


def sample(text="Supports 12 nodes.", quote="12 nodes", passage=1, version=str(VERSION)):
    return {"rows": [Obj(content="Supports 12 nodes.", source={
        "version_id": version, "chunk_id": "a"})],
        "answer": Obj(claims=[Obj(sentence=text, passage=passage, quote=quote)])}


def answerable():
    return dict(targets=[["a", "overlap"], ["b"]], version=str(VERSION),
                expected_facts=[["12 nodes", "twelve nodes"], ["capacity"]], refuse=False)


def test_golden():
    data = cases()
    assert len(data) >= 50
    assert {c["category"] for c in data} >= {
        "fact", "limit", "table", "two_way", "multi_way", "multi_part",
        "follow_up", "version", "unanswerable"
    }
    assert all(c.get("previous") for c in data if c["category"] == "follow_up")


def test_rank_boundaries_and_alternates():
    ranked = ["x"] * 9 + ["overlap", "a"] + ["x"] * 28 + ["b"]
    m = score(answerable(), ranked, sample())
    assert m["ranks"] == [10, 40]
    assert (m["recall10"], m["recall40"], m["rr"]) == (0.5, 1, 0.1)
    assert m["coverage"] == 0.5
    assert score(answerable(), ["extra"] + ranked, None)["recall40"] == 0.5


@pytest.mark.parametrize("bad", [dict(passage=0), dict(passage=2), dict(version="other"),
                                 dict(quote="12 other nodes"), dict(quote="")])
def test_invalid_citations_do_not_earn_facts(bad):
    m = score(answerable(), [], sample(**bad))
    assert m["claims"] == 1 and m["valid"] == m["coverage"] == 0


def test_refusal_requires_successful_empty_response():
    case = dict(targets=[], expected_facts=[], version=str(VERSION), refuse=True)
    assert "correct_refusal" not in score(case, [], None)
    assert not score(case, [], sample())["correct_refusal"]
    assert score(case, [], {"answer": Obj(claims=[]), "rows": []})["correct_refusal"]


def test_summary_has_no_implicit_perfect_score():
    rows = [dict(seconds=i, status="provider_unavailable", usage={}) for i in range(1, 21)]
    result = summary(rows)
    assert (result["p50"], result["p95"]) == (10, 19)
    assert result["citation_validity"] is result["correct_refusal"] is None
    assert result["generation_tokens_per_attempt"] is None
    assert "question" not in json.dumps(result)

def test_recheck_cannot_replace_a_scored_failure():
    from evals.report import merge
    original = {"Q": {"status": "CitationError", "targets": []}}
    retry = {"Q": {"status": "ok", "targets": []}}
    with pytest.raises(ValueError):
        merge(original, retry)
    original["Q"]["status"] = "provider_unavailable"
    assert merge(original, retry)["Q"]["status"] == "ok"
    assert original["Q"]["status"] == "provider_unavailable"


def test_audit_distinguishes_failures_from_refusals():
    from evals.report import audit
    data = [dict(id="Q", category="fact", refuse=False),
            dict(id="R", category="unanswerable", refuse=True)]
    rows = {k: dict(id=k, status="provider_unavailable", usage={}, seconds=1)
            for k in ("Q", "R")}
    rows["Q"].update(recall10=0, recall40=1, rr=1/11)
    report = audit(data, rows)
    assert report["all_answerable_coverage"] == 0
    assert report["coverage"] is None and report["correct_refusal"] is None
    assert report["failures"]["Q"] == ["below_top10", "provider_unavailable"]


def test_read_incomplete_run(tmp_path):
    from evals.report import read
    path = tmp_path / "partial.jsonl"
    path.write_text('{"metadata":{}}\n', encoding="utf-8")
    with pytest.raises(ValueError):
        read(path)
