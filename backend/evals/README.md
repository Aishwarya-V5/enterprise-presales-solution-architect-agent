# Phase 1 • Knowledge evaluation

These draft cases use the owner-supplied ONTAP 9 PDF only. They are **unreviewed**.
Do not treat these scores as a release gate or as evidence of cross-vendor performance.

## Run from the project root

With the API container running and the source material present, the following command checks
the references, runs the questions and saves one result per question. It consumes live Gemini
quota and sends the resolved question and retrieved passages using the application's existing clients.

```sh
docker exec enterprise-presales-agent-api python -B -m evals.run --run --pause 5 --out evals/results.jsonl
```

Choose a fresh output name on every run. Omit `--run` for a no-Gemini source check.
The files are under the mounted backend directory. Keep the current models, cases,
workspace contents, index state and concurrency fixed for comparisons. The first recorded
pass used `--workers 3`, which encountered rate limiting. Prefer serial runs with pauses
for a new reference after quota recovery. Pause time is excluded from latency.

To retry only provider-unavailable cases and audit both runs offline, use

```sh
docker exec enterprise-presales-agent-api python -B -m evals.run --run --pause 5 --retry-unavailable evals/results.jsonl --out evals/retry.jsonl
docker exec enterprise-presales-agent-api python -B -m evals.report evals/results.jsonl --recheck evals/retry.jsonl
docker exec enterprise-presales-agent-api python -B -m pytest evals/test_run.py -q
```

To reproduce the saved report, use `evals/baseline.jsonl` and `evals/recheck.jsonl`
as the two report inputs. Only unavailable results may be replaced in the separate
rechecked view. No best-of selection. The combined usage includes both passes.

## Scope and trust

This is an operator tool for the local database in the API container. Docker/DB access
is privileged. It is not an authenticated user endpoint. It checks uploader read
permission, workspace, latest version and checksum, and refuses to run if other latest
manuals are present. The application authorization code is unchanged. An isolated
single-workspace benchmark cannot certify tenant isolation.

Each question uses a read-only transaction. Expected facts and source labels never enter
the prompt. Follow-ups supply the previous question as a fixture to the current CLI
resolver. No previous answer becomes evidence. There is no persisted chat or simulated
user access. The application decides whether to use the previous question. Unresolved
pronouns in the current implementation can reduce recall.

Only the benchmark inputs include questions and short source fragments. Results include
identifiers, ranks, counts and durations, without raw generated responses or credentials.
The runner measures the existing answer path with five anchors and adjacent passages.
It makes no changes to the worker, source data, index, models or database schema.

## Owner review

Review each JSONL record against its source PDF, using the PDF viewer's page number.
The version and exact anchor identify the passage. Overlapping chunks containing
the same anchor on that page are equivalent. Each inner expected-facts array lists
alternative wordings of one required fact. Check units, version applicability, paired
values and conditions. Add valid alternate evidence and wording where appropriate.
For refusal cases, verify that the information really is unavailable in the supplied
scope. Mark a case `reviewed` only after owner confirmation. Keep a copy of the old
golden file with its matching results. Changes require a fresh baseline.

## Scoring

- Recall@10 and recall@40 average the fraction of expected passage groups found per
  answerable case. MRR averages the reciprocal of the first relevant rank, zero for a
  miss. Ranks come from the complete existing candidate trace before duplicate removal,
  the five-anchor cutoff and neighbor expansion. No second retrieval or extra model
  request is used for the ranking metrics. Other passages may also be relevant.
- Citation validity is micro-averaged over returned claims. It checks passage bounds,
  version and exact nonempty quoted substrings. A rejected draft or empty response
  contributes no claims. A matching quotation cannot establish semantic entailment.
- Fact coverage averages the fraction of expected facts with a normalized phrase match
  in a validly cited claim. Unicode compatibility, case, punctuation and spacing are
  normalized. This proxy can miss paraphrases and can count a wrong association or
  negation. It is not an independent semantic judgment. The audit also includes
  availability-adjusted coverage, assigning zero to unavailable answerable cases.
- Correct refusal is the share of successful unanswerable cases with no returned
  claims. Errors are reported separately. A refusal's prose is not graded.
- Latency is nearest-rank p50/p95 wall time from entering the Q&A path to completion
  or failure, including retries and excluding operator checks and inter-case pauses.
  The offline report also separates completed calls. Mixed-pass latency describes
  selected attempts only, not time spent waiting to retry.
- Token cost is provider-reported total tokens summed per question across successful
  generation calls, including supplemental and review calls. Embedding usage is
  separate when available. Failed and unmetered calls have unknown cost. No dollar
  estimate or invented token count is assigned. Per-attempt means divide observed
  usage by all attempts, so also inspect availability.
- A future change requires a comparable reviewed baseline, improved quality and no
  loss in citation validity or correct-refusal rate. Do not compare a keyword-only
  run directly to a healthy hybrid run for this decision.
