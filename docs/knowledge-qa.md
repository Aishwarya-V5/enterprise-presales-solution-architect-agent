# Workspace knowledge Q&A

Run the CLI from the project root. Enter the access token at the hidden prompt.

```sh
docker exec -it enterprise-presales-agent-api python -m app.knowledge_search --workspace WORKSPACE_UUID --ask --adjacent
```

Use `--debug-retrieval` for intent, added search terms, ranks, fusion scores, final scores, source pages and passage IDs. The diagnostic JSON excludes the question, passage text and tokens. The normal answer still displays source quotations.

In Swagger, authorize and use `POST /api/v1/workspaces/{workspace_id}/knowledge-documents/ask` with a body such as

```json
{"question":"Compare two documented networking options.", "top_k":5, "adjacent":true}
```

The API returns structured answer claims, missing topics and a sources map keyed by passage number. Each comparison cell includes an option and aspect when the two option names can be parsed. Empty claims indicate insufficient verified evidence. Only latest versions in the authorized workspace participate. The CLI can alternatively target a specific version.

## Cost and limitations

Search uses at most one query embedding. The extra keyword searches run in PostgreSQL. Answer mode defaults to five anchors with at most two neighbors each. Prerequisite and procedure questions can expand immediately. Other detailed questions can expand once after gaps are detected. A detailed question may use up to five generation requests before provider retries, including review and an optional pass over overlooked evidence. Short exact word requests use the existing length revision path. The question and selected passages are sent to Gemini. No answer history is stored.

The intent rules are English-language heuristics. Exact quotes, numeric checks and a second model review for detailed answers reduce errors. They cannot guarantee semantic support or completeness. Check cited steps, prerequisites and deployment scope before using an answer in a design. The 32-claim bound can require a narrower follow-up.

## Evaluation

The fixed sample in `backend/tests/ai/test_knowledge_benchmark.py` measures unique reference pages among the top ten anchors before adjacency. The four ONTAP questions are a small regression set. Other relevant pages exist. For example, procedures for SVM and volume replication have different scopes. A lower page rank does not by itself establish that an answer is wrong.

| Mean metric | Original | Updated |
| --- | ---: | ---: |
| Recall@5 | 0.625 | 0.800 |
| Recall@10 | 0.625 | 0.850 |
| Reciprocal rank | 0.500 | 0.542 |
| nDCG@10 | 0.515 | 0.621 |

To rerun the optional live retrieval test against the original document version, use the following command. It consumes query embedding quota. Run the full suite separately against an isolated migrated test database.

```sh
docker exec -e RUN_ONTAP_BENCHMARK=1 enterprise-presales-agent-api python -m pytest tests/ai/test_knowledge_benchmark.py -q -s
```

For each new manual, have a reviewer identify relevant pages and expected dimensions before scoring. Assess each citation for relevance and each claim for support in context. Pass these boolean labels and dimension coverage to `answer_metrics`. Do not use quote matches or the model's self-review as ground truth.
