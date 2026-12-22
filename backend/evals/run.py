"""Operator-only evaluation of the supplied manual, no application writes."""
import argparse
import hashlib
import json
import math
import multiprocessing
import re
import time
import unicodedata
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from statistics import mean
from unittest.mock import patch
from uuid import UUID

ROOT = Path(__file__).parent
GOLD = ROOT / "golden.jsonl"
WORKSPACE = UUID("45dbecc0-030f-4f61-b043-94f79050504a")
VERSION = UUID("340fe869-bc25-438d-bda9-ee646428f588")
CHECKSUM = "758bfd02d37e29575b925e26d441a83f8112de07d0a1452b76df247765b2bb03"


def cases():
    rows = [json.loads(line) for line in GOLD.read_text(encoding="utf-8").splitlines()]
    if len({c["id"] for c in rows}) != len(rows):
        raise ValueError("Duplicate case")
    for c in rows:
        if (UUID(c["version"]) != VERSION or c["review"] not in {"unreviewed", "reviewed"}
                or bool(c["expected_passages"]) != (not c["refuse"])
                or bool(c["expected_facts"]) != (not c["refuse"])):
            raise ValueError(c["id"])
    return rows


@contextmanager
def corpus():
    from sqlalchemy import select, text
    from app.database.session import SessionLocal
    from app.services.knowledge_retrieval import Document, Version, _scope
    from app.models.workspace import Workspace
    from app.services.knowledge_document_service import can_access_knowledge

    with SessionLocal() as db:
        db.execute(text("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY"))
        latest = db.scalars(select(Version).join(Document).where(
            *_scope(None, WORKSPACE, (), (), ())
        )).all()
        if (len(latest) != 1 or latest[0].id != VERSION or latest[0].checksum_sha256 != CHECKSUM
                or not can_access_knowledge(db, db.get(Workspace, WORKSPACE),
                                            latest[0].uploaded_by, upload=False)):
            raise RuntimeError("Evaluation corpus or uploader permissions changed")
        yield db


def references(rows):
    from sqlalchemy import select
    from app.services.knowledge_retrieval import Block, Chunk, eligible_chunk, Embedding, MODEL
    with corpus() as db:
        chunks = db.execute(select(Chunk.id, Block.source_location, Chunk.content)
                            .select_from(Chunk).join(Block)
                            .where(Block.version_id == VERSION, eligible_chunk())).all()
        vectors = db.scalars(select(Embedding.chunk_id).join(Chunk).join(Block).where(
            Block.version_id == VERSION, Embedding.model_name == MODEL, eligible_chunk())).all()
    for c in rows:
        c["targets"] = []
        for ref in c["expected_passages"]:
            ids = [str(k) for k, src, body in chunks if src.get("page_number") == ref["page"]
                   and ref["anchor"] in body]
            if not ids:
                raise ValueError(f"Missing source for {c['id']} page {ref['page']}")
            c["targets"].append(ids)
    return {"eligible": len(chunks), "vectors": len(vectors),
            "index_digest": hashlib.sha256(" ".join(sorted(map(str, vectors))).encode()).hexdigest()}


def normalize(value):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", value).casefold()))


def score(case, ranked, result):
    ranks = [min((i for i, key in enumerate(ranked, 1) if key in group), default=0)
             for group in case["targets"]]
    metrics = {"ranks": ranks}
    if ranks:
        for k in (10, 40):
            metrics[f"recall{k}"] = mean(0 < r <= k for r in ranks)
        metrics["rr"] = 1 / min(filter(bool, ranks)) if any(ranks) else 0
    if result is None:
        return metrics
    claims = result["answer"].claims
    hits = result["rows"]
    valid = [c for c in claims if 1 <= c.passage <= len(hits)
             and hits[c.passage-1].source["version_id"] == case["version"]
             and c.quote.strip() and c.quote in hits[c.passage-1].content]
    texts = [f" {normalize(c.sentence)} " for c in valid]
    covered = [any(f" {normalize(alias)} " in t for alias in fact for t in texts)
               for fact in case["expected_facts"]]
    metrics.update(claims=len(claims), valid=len(valid), covered=covered,
                   cited=[hits[c.passage-1].source["chunk_id"] for c in valid])
    if case["refuse"]:
        metrics["correct_refusal"] = not claims
    elif covered:
        metrics["coverage"] = mean(covered)
    return metrics


def evaluate(case):
    from app.ai.gemini_client import get_gemini_client
    from app.services.knowledge_intent import resolve_question
    from app.services.knowledge_qa import ask
    from app.ai.services.knowledge_answer import AnswerError
    from app.ai.services.knowledge_embedder import EmbeddingError
    models = get_gemini_client().models
    usage = Counter()

    def meter(method, kind):
        def measured(*args, **kwargs):
            usage[kind + "_calls"] += 1
            try:
                response = method(*args, **kwargs)
            except Exception:
                usage[kind + "_failed"] += 1
                raise
            meta = getattr(response, "usage_metadata", None)
            tokens = getattr(meta, "total_token_count", None)
            if tokens is None:
                usage[kind + "_unmetered"] += 1
            else:
                usage[kind + "_tokens"] += tokens
            return response
        return measured

    trace = {}
    result = None
    question = resolve_question(case["question"], case.get("previous"))
    with corpus() as db, patch.object(models, "generate_content", meter(models.generate_content, "generation")), \
            patch.object(models, "embed_content", meter(models.embed_content, "embedding")):
        start = time.perf_counter()
        status = "ok"
        try:
            result = ask(db, question, workspace_id=WORKSPACE, adjacent=True, trace=trace)
        except (AnswerError, EmbeddingError) as exc:
            status = type(exc).__name__
            if "unavailable" in str(exc):
                status = "provider_unavailable"
        elapsed = time.perf_counter() - start
    ranked = [item["id"] for item in trace.get("candidates", [])]
    return dict(id=case["id"], status=status, seconds=round(elapsed, 3), usage=dict(usage),
                targets=case["targets"], **score(case, ranked, result))


def summary(rows):
    times = sorted(r["seconds"] for r in rows)
    claims = sum(r.get("claims", 0) for r in rows)
    usage = sum((Counter(r["usage"]) for r in rows), Counter())
    out = dict(count=len(rows), statuses=dict(Counter(r["status"] for r in rows)),
               p50=times[math.ceil(.50*len(rows))-1], p95=times[math.ceil(.95*len(rows))-1],
               citation_validity=sum(r.get("valid", 0) for r in rows)/claims if claims else None,
               claims=claims, usage=dict(usage),
               generation_tokens_per_attempt=usage["generation_tokens"]/len(rows)
               if usage["generation_tokens"] else None)
    for key in ("recall10", "recall40", "rr", "coverage", "correct_refusal"):
        values = [r[key] for r in rows if key in r]
        out[key] = mean(values) if values else None
        out[key + "_n"] = len(values)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true", help="Use live Gemini quota")
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--out", type=Path, default=ROOT / "results.jsonl")
    parser.add_argument("--retry-unavailable", type=Path,
                        help="Recheck only unavailable cases in an earlier run, refusals first")
    parser.add_argument("--pause", type=int, default=0, help="Seconds between serial cases")
    args = parser.parse_args()
    if args.pause < 0 or (args.pause and args.workers != 1):
        parser.error("Use a nonnegative pause with one worker")
    data = cases()
    meta = references(data)
    print(len(data), "cases verified", meta, flush=True)
    if not args.run:
        return
    from app.ai.gemini_client import get_gemini_model
    from app.ai.services.knowledge_embedder import MODEL
    meta.update(workers=args.workers, generation=get_gemini_model(), embedding=MODEL,
                golden_sha256=hashlib.sha256(GOLD.read_bytes()).hexdigest(),
                review=dict(Counter(c["review"] for c in data)))
    if args.retry_unavailable:
        previous = [json.loads(line) for line in args.retry_unavailable.read_text().splitlines()]
        prior = previous[0]["metadata"]
        if any(prior[k] != meta[k] for k in ("golden_sha256", "index_digest", "generation", "embedding")):
            parser.error("Corpus, models or cases changed")
        ids = {r["id"] for r in previous if r.get("status") == "provider_unavailable"}
        data = sorted((c for c in data if c["id"] in ids), key=lambda c: not c["refuse"])
        if not data:
            parser.error("No provider failures to retry")
        meta["retry_of"] = args.retry_unavailable.name
    meta["pause"] = args.pause
    with args.out.open("x", encoding="utf-8") as f, ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        print(json.dumps({"metadata": meta}), file=f, flush=True)
        rows = []
        def serial():
            for index, case in enumerate(data):
                if index:
                    time.sleep(args.pause)
                yield evaluate(case)

        for row in serial() if args.pause else pool.map(evaluate, data):
            rows.append(row)
            print(json.dumps(row), file=f, flush=True)
            print(row["id"], row["status"], row["seconds"], row["usage"], flush=True)
        report = summary(rows)
        print(json.dumps({"summary": report}), file=f)
        print(report)


if __name__ == "__main__":
    main()
