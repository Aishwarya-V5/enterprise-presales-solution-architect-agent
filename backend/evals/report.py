"""Produce an offline audit without sending questions or passages to a provider."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

from evals.run import GOLD, cases, summary


def read(path):
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if not records or "summary" not in records[-1]:
        raise ValueError(f"Incomplete results in {path}")
    meta = records[0]["metadata"]
    if meta["golden_sha256"] != hashlib.sha256(GOLD.read_bytes()).hexdigest():
        raise ValueError("Use the same golden file as the measurement.")
    rows = {r["id"]: r for r in records[1:-1]}
    if len(rows) != len(records) - 2 or len(rows) != records[-1]["summary"]["count"]:
        raise ValueError("Duplicate or missing cases")
    return meta, rows


def merge(first, checks):
    result = dict(first)
    for key, row in checks.items():
        if key not in first or first[key]["status"] != "provider_unavailable":
            raise ValueError("Only unavailable cases may be rechecked")
        if row["targets"] != first[key]["targets"]:
            raise ValueError("Evidence changed")
        result[key] = row
    return result


def audit(data, measurements):
    if set(measurements) != {c["id"] for c in data}:
        raise ValueError("Missing or unknown cases")
    rows = list(measurements.values())
    completed = [r for r in rows if r["status"] == "ok"]
    result = summary(rows)
    if completed:
        ok = summary(completed)
        result["completed_p50"] = ok["p50"]
        result["completed_p95"] = ok["p95"]
    result["all_answerable_coverage"] = mean(
        measurements[c["id"]].get("coverage", 0) for c in data if not c["refuse"])
    result["categories"] = {}
    for group in sorted({c["category"] for c in data}):
        subset = [measurements[c["id"]] for c in data if c["category"] == group]
        stats = summary(subset)
        result["categories"][group] = {k: stats[k] for k in (
            "count", "statuses", "recall10", "recall40", "coverage", "correct_refusal")}
    result["failures"] = {}
    for r in rows:
        issues = []
        if r.get("recall10", 1) < 1:
            issues.append("missing_from_top40" if r["recall40"] < 1 else "below_top10")
        if r["status"] != "ok":
            issues.append(r["status"])
        elif r.get("correct_refusal") is False:
            issues.append("incorrect_refusal_behavior")
        elif r.get("coverage", 1) < 1:
            issues.append("missing_terms" if r["claims"] else "no_claims")
        if r.get("claims") != r.get("valid"):
            issues.append("invalid_citation")
        if issues:
            result["failures"][r["id"]] = issues
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("first", type=Path)
    parser.add_argument("--recheck", type=Path)
    args = parser.parse_args()
    meta, rows = read(args.first)
    data = cases()
    report = {"first_pass": audit(data, rows)}
    if args.recheck:
        other, recheck = read(args.recheck)
        if any(meta[k] != other[k] for k in ("index_digest", "embedding", "generation")):
            raise ValueError("Different models or vector index")
        report["rechecked"] = audit(data, merge(rows, recheck))
        report["overall_usage"] = summary([*rows.values(), *recheck.values()])["usage"]
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
