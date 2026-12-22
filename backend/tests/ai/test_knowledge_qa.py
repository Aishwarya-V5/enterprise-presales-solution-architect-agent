import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from app.ai.services.knowledge_answer import AnswerError, grounded_answer
from app.services.knowledge_intent import comparison_options, evidence_bonus, intent
from app.services.knowledge_qa import ask
from app.services.knowledge_retrieval import Hit


@pytest.mark.parametrize("question,expected", [
    ("What is virtual networking?", "definition"),
    ("Compare RouterA and RouterB", "comparison"),
    ("How does RAID-DP differ from RAID-TEC?", "comparison"),
    ("What are the prerequisites for configuring NFS?", "prerequisites"),
    ("How does ONTAP configure SnapMirror disaster recovery?", "procedure"),
    ("Troubleshoot database latency", "troubleshooting"),
    ("Explain failover", "explanation"),
    ("Maximum supported capacity?", "specification"),
    ("Design a backup architecture", "architecture"),
    ("Which licensing editions exist?", "licensing"),
    ("Calculate backup sizing", "sizing"),
    ("Recommend routers", "recommendation"),
])
def test_intents(question, expected):
    assert intent(question) == expected


def test_detail_and_subject():
    assert comparison_options("How does RAID-DP differ from RAID-TEC?") == ("RAID-DP", "RAID-TEC")
    def score(content):
        return evidence_bonus("prerequisites", ["vpn"], content)
    assert score("VPN parameters for deployment -gateway -ip") > score("VPN overview")
    assert score("Parameters for a database") == 0


def response(**data):
    return SimpleNamespace(text=json.dumps(data))


def hit(text, page):
    return Hit(text, {"chunk_id": str(page), "page_number": page}, None)


def claim(text, passage=1):
    return dict(sentence=text, quote=text, passage=passage)


@pytest.fixture
def providers():
    with patch("app.services.knowledge_qa.retrieve") as lookup, patch(
        "app.services.knowledge_qa.expand_neighbors"
    ) as expand, patch("app.ai.services.knowledge_answer.get_gemini_client") as client:
        yield lookup, expand, client.return_value.models.generate_content


def test_worksheet_continuation_citations_and_review(providers):
    lookup, expand, generate = providers
    intro = "The worksheet collects information."
    fields = [f"Input {n} is required." for n in range(7)]
    lookup.return_value = [hit(intro, 1)]
    expand.return_value = lookup.return_value + [hit("Parameters for deployment " + " ".join(fields), 2)]
    generate.side_effect = [
        response(claims=[claim(intro)]),
        response(claims=[claim(x) for x in fields]),
        response(supported=[False] + [True] * 7, missing_topics=["Optional inputs"]),
    ]
    result = ask(None, "Prerequisites for configuring VPN?", workspace_id="test")
    assert [c.passage for c in result["answer"].claims] == [2] * 7
    assert result["answer"].missing_topics == ["Optional inputs"]
    assert generate.call_count == 3
    expand.assert_called_once()


def test_procedure_rejects_runtime_explanation(providers):
    lookup, expand, generate = providers
    text = "The appliance copies data nightly."
    lookup.return_value = expand.return_value = [hit(text, 1)]
    generate.side_effect = [response(claims=[claim(text)]),
                            response(supported=[False], missing_topics=["Setup steps"])]
    answer = ask(None, "How to configure replication?", workspace_id="test")["answer"]
    assert not answer.claims and answer.missing_topics == ["Setup steps"]


def test_review_fails_closed(providers):
    lookup, _, generate = providers
    lookup.return_value = [hit("Limit", 1)]
    generate.side_effect = [response(claims=[claim("Limit")]),
                            response(supported=[], missing_topics=[])]
    with pytest.raises(AnswerError):
        ask(None, "Maximum capacity?", workspace_id="test")


def test_reject_new_numeric_claim(providers):
    _, _, generate = providers
    generate.return_value = response(claims=[dict(sentence="Supports 500 TB.", passage=1,
                                                  quote="Supports 50 TB.")])
    with pytest.raises(AnswerError):
        grounded_answer("Capacity?", ["Supports 50 TB."])


def test_comparison_completion(providers):
    lookup, _, generate = providers
    texts = ["AA has one port and BB has two.", "AA uses copper while BB uses fiber."]
    lookup.return_value = [hit(t, i) for i, t in enumerate(texts)]
    def cells(aspect, text):
        return [claim(text) | dict(option=o, aspect=aspect, sentence=v)
                for o, v in zip(["AA", "BB"], ["one", "two"] if aspect == "ports"
                                else ["copper", "fiber"])]
    generate.side_effect = [
        response(claims=cells("ports", texts[0])),
        response(claims=cells("media", texts[1])),
        response(supported=[True]*4, missing_topics=[]),
    ]
    answer = ask(None, "Compare AA and BB", workspace_id="test")["answer"]
    assert [c.passage for c in answer.claims] == [1, 1, 2, 2]


def test_no_repeated_expansion_when_missing(providers):
    lookup, expand, generate = providers
    lookup.return_value = [hit("Appliance", 1)]
    expand.return_value = lookup.return_value + [hit("Index", 2)]
    generate.return_value = response(claims=[])
    assert not ask(None, "Maximum capacity?", workspace_id="test")["answer"].claims
    assert generate.call_count == 2
    expand.assert_called_once()


def test_multi_manual_boundaries_without_sensitive_metadata(providers):
    lookup, _, generate = providers
    lookup.return_value = [
        Hit("Device supports VLANs", {"filename": "private.pdf", "version_id": key}, None)
        for key in ["internal-1", "internal-2", "internal-1"]
    ]
    generate.return_value = response(claims=[])
    ask(None, "What is a VLAN?", workspace_id="test")
    payload = generate.call_args.kwargs["contents"]
    assert "private.pdf" not in payload and "internal-" not in payload
    assert [p["manual"] for p in json.loads(payload)["passages"]] == [1, 2, 1]


def test_procedure_steps_keep_source_order(providers):
    lookup, expand, generate = providers
    steps = ["Create the policy.", "Attach the policy."]
    lookup.return_value = expand.return_value = [hit(step, i) for i, step in enumerate(steps)]
    generate.side_effect = [
        response(claims=[claim(step, i) for i, step in enumerate(steps, 1)]),
        response(supported=[True, True], missing_topics=["Verification"]),
    ]
    answer = ask(None, "How to configure policy?", workspace_id="test")["answer"]
    assert [c.sentence for c in answer.claims] == steps
    assert answer.missing_topics == ["Verification"]


def test_answer_cap_disclosed(providers):
    lookup, expand, generate = providers
    values = [f"Field {i}." for i in range(32)]
    lookup.return_value = expand.return_value = [hit(" ".join(values), 1)]
    generate.side_effect = [
        response(claims=[claim(x) for x in values]),
        response(supported=[True] * 32, missing_topics=[]),
    ]
    answer = ask(None, "Prerequisites for VPN?", workspace_id="test")["answer"]
    assert "limit reached" in answer.missing_topics[0]


@pytest.mark.parametrize("number", ["4", "four", "4 key"])
def test_counted_comparison_search(number):
    from app.services.knowledge_intent import comparison_query, requested_differences
    from app.services.knowledge_retrieval import _keywords

    q = f"list {number} differences between san and nas"
    assert comparison_options(q) == ("san", "nas")
    assert requested_differences(q) == 4
    assert _keywords(comparison_query(q)) == ["san", "nas"]
    assert comparison_query("Compare IPv4 and IPv6") == "Compare IPv4 and IPv6"


def test_count_rows_after_review(providers):
    lookup, expand, generate = providers
    lookup.return_value = expand.return_value = [hit("one two three four shared", 1)]
    def cell(aspect, option, value):
        return claim(value) | dict(option=option, aspect=aspect)
    generate.side_effect = [
        response(claims=[
            cell("Ports", "AA", "one"), cell("ports", "BB", "two"),
            cell("Repeater", "AA", "one"), cell("Repeater", "BB", "two"),
            cell("Links", "AA", "three"), cell("Links", "BB", "four"),
            cell("Common", "AA", "shared"), cell("Common", "BB", "shared"),
        ]),
        response(supported=[True]*5 + [False, True, True], missing_topics=[]),
    ]
    result = ask(None, "List 4 differences between AA and BB", workspace_id="test")
    assert [c.aspect for c in result["answer"].claims] == ["Ports", "Ports"]
    assert "1 of 4" in result["answer"].missing_topics[0]


def test_exact_count_in_cli(providers, capsys):
    from app.knowledge_search import show_answer
    _, _, generate = providers
    generate.return_value = response(claims=[
        claim(f"{option} value {i}") | dict(option=option, aspect=f"Property {i}")
        for i in range(5) for option in ["san", "nas"]
    ])
    row = hit(" ".join(f"{o} value {i}" for o in ["san", "nas"] for i in range(5)), 1)
    row.source["filename"] = "guide.pdf"
    assert show_answer("list 4 differences between san and nas", [row])
    output = capsys.readouterr().out
    assert "Capability | san | nas" in output
    assert output.count("Property ") == 4 and "Property 4" not in output


@pytest.mark.parametrize("bad", [dict(passage=9), dict(quote="fabricated text")])
def test_definition_retries_bad_citation_once(providers, bad):
    lookup, _, generate = providers
    sentence = "A virtual private network (VPN) connects remote sites."
    lookup.return_value = [hit(sentence, 1)]
    generate.side_effect = [response(claims=[claim(sentence) | bad]),
                            response(claims=[claim(sentence)])]
    result = ask(None, "What is VPN?", workspace_id="test")
    assert result["answer"].claims[0].quote == sentence
    assert generate.call_count == 2
    lookup.assert_called_once()
    prompts = [json.loads(call.kwargs["contents"]) for call in generate.call_args_list]
    assert prompts[0]["passages"] == prompts[1]["passages"]
    assert "fabricated text" not in prompts[1]["guide"]


def test_definition_never_accepts_invalid_retry(providers):
    lookup, _, generate = providers
    lookup.return_value = [hit("Network manual", 1)]
    generate.return_value = response(claims=[claim("Unsupported text")])
    with pytest.raises(AnswerError, match="unverifiable citation"):
        ask(None, "what is san", workspace_id="test")
    assert generate.call_count == 2


def test_misspelled_comparison_preserves_names_and_count():
    from app.services.knowledge_intent import resolve_question, requested_differences

    for a, b in [("san", "nas"), ("IPv4", "IPv6")]:
        q = resolve_question(f"what is differnce betwwen {a} and {b} mention 4 points")
        assert intent(q) == "comparison"
        assert comparison_options(q) == (a, b)
        assert requested_differences(q) == 4


def test_cli_followup_context(monkeypatch, capsys):
    from app import knowledge_search as cli

    questions = iter(["what is san", "explain it in detail", "tell me more",
                      "what is VPN", "explain that", "/clear", "explain it", "exit"])
    monkeypatch.setattr("builtins.input", lambda _: next(questions))
    monkeypatch.setattr("sys.argv", ["search", "--ask", "--workspace",
                                   "00000000-0000-0000-0000-000000000001"])
    monkeypatch.setattr(cli, "getpass", lambda _: "test")
    with patch.object(cli, "SessionLocal"), patch.object(cli, "authorize") as auth, patch.object(
        cli, "ask"
    ) as ask_mock, patch.object(cli, "show_answer", return_value=True):
        ask_mock.return_value = {"rows": [hit("source", 1)],
                                 "answer": SimpleNamespace(claims=["a"])}
        cli.main()
    assert [call.args[1] for call in ask_mock.call_args_list] == [
        "what is san", "what is san Explain in detail.", "what is san Explain in detail.",
        "what is VPN", "what is VPN Explain in detail.",
    ]
    assert auth.call_count == 6
    assert "Which topic" in capsys.readouterr().out


def test_comparison_numeric_retry_still_validates(providers):
    lookup, _, generate = providers
    lookup.return_value = [hit("AA supports 2 ports", 1)]
    generate.return_value = response(claims=[
        claim("AA supports 2 ports") | dict(option="AA", aspect="ports", sentence="99 ports")
    ])
    with pytest.raises(AnswerError, match="numeric"):
        ask(None, "Compare AA and BB", workspace_id="test")
    assert generate.call_count == 2


def test_detailed_followup_retry_retains_detail(providers):
    lookup, _, generate = providers
    facts = ["VPN connects sites.", "VPN uses tunnels."]
    lookup.return_value = [hit(" ".join(facts), 1)]
    generate.side_effect = [response(claims=[claim("Wrong quote")]),
                            response(claims=[claim(f) for f in facts])]
    result = ask(None, "what is VPN Explain in detail.", workspace_id="test")
    assert [c.sentence for c in result["answer"].claims] == facts
    guide = json.loads(generate.call_args.kwargs["contents"])["guide"]
    assert "several" in guide and "only the core definition" not in guide
