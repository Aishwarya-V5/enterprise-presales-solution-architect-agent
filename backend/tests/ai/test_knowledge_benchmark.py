"""Fixed page-level ONTAP regression samples. No network or production DB required."""
import math
import os

import pytest

# Question, manually identified relevant PDF pages, before/after top ten anchor pages.
# Pages for different workflows are discovery targets, not interchangeable steps.
CASES = [
    ("Compare NAS and SAN capabilities in a table.", {81, 95, 96},
     [703, 95, 96, 81, 33, 2286, 2696, 2294, 2887, 2831],
     [2832, 2831, 96, 81, 95, 1943, 2715, 2887, 2898, 2836]),
    ("How does ONTAP configure SnapMirror disaster recovery?", {888, 2678, 2691, 2720, 2787},
     [108, 240, 55, 225, 106, 325, 107, 2714, 110, 2654],
     [2688, 2721, 2720, 236, 894, 2677, 2723, 2678, 2674, 2726]),
    ("What are the prerequisites for configuring NFS?", {1198, 1199},
     [1198, 243, 1333, 366, 1319, 68, 131, 1322, 1340, 507],
     [1198, 1202, 1204, 1199, 1205, 1200, 1397, 1211, 1322, 1773]),
    ("How does RAID-DP differ from RAID-TEC?", {90, 562, 563},
     [565, 563, 562, 564, 90, 566, 514, 232, 567, 566],
     [565, 563, 562, 564, 90, 2005, 520, 1415, 1196, 566]),
]


def metrics(relevant, pages):
    ranks = [pages.index(p) + 1 for p in relevant if p in pages[:10]]
    def dcg(positions):
        return sum(1 / math.log2(i + 1) for i in positions)
    return (sum(r <= 5 for r in ranks) / len(relevant), len(ranks) / len(relevant),
            1 / min(ranks) if ranks else 0, dcg(ranks) / dcg(range(1, min(10, len(relevant)) + 1)))


def answer_metrics(citation_relevant, covered_dimensions, supported_claims):
    """Use independent human labels. Empty samples are unscored, never perfect."""
    def rate(labels):
        return sum(labels) / len(labels) if labels else None
    return (rate(citation_relevant), rate(covered_dimensions),
            rate([not ok for ok in supported_claims]))


def test_samples():
    for _, relevant, before, after in CASES:
        assert metrics(relevant, after)[1] >= metrics(relevant, before)[1]
    assert answer_metrics([True, False], [True], [True, True]) == (0.5, 1, 0)
    assert answer_metrics([], [], []) == (None, None, None)


@pytest.mark.skipif(os.getenv("RUN_ONTAP_BENCHMARK") != "1",
                    reason="Optional read-only benchmark consumes Gemini quota")
def test_live_rankings():
    from uuid import UUID
    from sqlalchemy import text
    from app.database.session import SessionLocal
    from app.knowledge_search import search

    version = UUID("340fe869-bc25-438d-bda9-ee646428f588")
    with SessionLocal() as db:
        db.execute(text("SET TRANSACTION READ ONLY"))
        for question, relevant, before, _ in CASES:
            rows = search(db, version, question, limit=10)
            pages = [r.source["page_number"] for r in rows]
            print(question, pages, metrics(relevant, pages))
            assert metrics(relevant, pages)[1] >= metrics(relevant, before)[1]
