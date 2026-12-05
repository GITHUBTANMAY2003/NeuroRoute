from __future__ import annotations

import json

import pytest

from neuroroute import config, estimator
from neuroroute.clients import LLMResult
from neuroroute.estimator import Estimate, estimate, parse_judge, rule_features
from neuroroute.trace import Trace


class JudgeMock:
    """Replaces estimator.groq_chat; returns a fixed reply and records calls."""

    def __init__(self, reply: str | dict = None, ok: bool = True, error: str | None = None):
        if reply is None:
            reply = {"complexity": 0.4, "risk": 0.1, "needs_retrieval": False, "needs_tool": "none"}
        self.text = json.dumps(reply) if isinstance(reply, dict) else reply
        self.ok = ok
        self.error = error
        self.calls: list[tuple[tuple, dict]] = []

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return LLMResult(self.text if self.ok else "", 120, 60, 210.0, self.ok, self.error)


@pytest.fixture
def judge(monkeypatch):
    def install(*a, **k):
        mock = JudgeMock(*a, **k)
        monkeypatch.setattr(estimator, "groq_chat", mock)
        return mock

    return install


def run(query: str, has_image: bool = False) -> tuple[Estimate, Trace]:
    trace = Trace(query=query, has_image=has_image)
    return estimate(query, has_image, trace), trace


# --- Plan-listed tests ----------------------------------------------------------

def test_trivial_query_skips_judge(judge):
    mock = judge()
    e, trace = run("What is the capital of France?")
    assert e.source == "rules"
    assert mock.calls == []
    assert trace.nodes == [] and trace.estimate == e


def test_math_flags_calc(judge):
    judge()  # judge says "none"; the rule hit must win
    e, _ = run("What is 17% of 2340?")
    assert e.needs_tool == "calc"


def test_recency_flags_search(judge):
    judge()
    e, _ = run("latest news on SpaceX launch")
    assert e.needs_tool == "search"


def test_medical_high_risk(judge):
    judge({"complexity": 0.3, "risk": 0.2, "needs_retrieval": False, "needs_tool": "none"})
    e, _ = run("What dosage of ibuprofen is safe with warfarin?")
    assert e.risk >= 0.6  # max(rules, judge) keeps the rule risk


def test_image_sets_vision(judge):
    judge()
    e, _ = run("hello", has_image=True)
    assert e.needs_vision is True


def test_judge_bad_json_falls_back(judge):
    judge("not json")
    e, trace = run("Explain why the sky appears blue during the day")
    assert e.complexity == 0.5 and e.risk == 0.3
    assert trace.nodes[0].note == "judge_bad_json"


# --- Judge call + merge -------------------------------------------------------

def test_judge_call_uses_small_low_json_300(judge):
    mock = judge()
    run("Explain why the sky appears blue during the day")
    (args, kwargs), = mock.calls
    assert args[0] == config.SMALL == "openai/gpt-oss-20b"
    assert kwargs["json_mode"] is True
    assert kwargs["reasoning_effort"] == "low"
    assert kwargs["max_tokens"] == 300
    assert "Query: Explain why the sky" in args[1][-1]["content"]


def test_judge_node_recorded(judge):
    judge()
    e, trace = run("Explain why the sky appears blue during the day")
    assert e.source == "judge"
    (node,) = trace.nodes
    assert (node.kind, node.model, node.tokens_in, node.tokens_out, node.ms) == (
        "estimator", config.SMALL, 120, 60, 210.0)
    assert node.cost_usd > 0 and node.note == "judge ok"


def test_judge_values_merged_with_rules(judge):
    judge({"complexity": 0.82, "risk": 0.1, "needs_retrieval": True, "needs_tool": "search"})
    e, _ = run("Explain why the sky appears blue during the day")
    assert e.complexity == 0.82
    assert e.needs_retrieval is True        # judge flag OR'd in
    assert e.needs_tool == "search"         # rules said none, judge decides


def test_judge_cannot_lower_rule_risk_or_flags(judge):
    judge({"complexity": 0.2, "risk": 0.0, "needs_retrieval": False, "needs_tool": "none"})
    e, _ = run("What is NovaPay's refund window for card payments?")
    assert e.needs_retrieval is True


def test_judge_api_failure_falls_back(judge):
    judge(ok=False, error="429 RateLimitError")
    e, trace = run("Explain why the sky appears blue during the day")
    assert (e.complexity, e.risk) == (0.5, 0.3)
    assert trace.nodes[0].note.startswith("judge_failed")


def test_fallback_keeps_rule_flags_and_higher_risk(judge):
    judge("{oops")
    e, _ = run("What dosage of ibuprofen is safe with warfarin?", has_image=True)
    assert e.complexity == 0.5 and e.risk >= 0.6 and e.needs_vision is True


@pytest.mark.parametrize("text,expected", [
    ('{"complexity": 1.7, "risk": -2, "needs_retrieval": "true", "needs_tool": "web"}',
     {"complexity": 1.0, "risk": 0.0, "needs_retrieval": True, "needs_tool": "none"}),
    ('Sure! {"complexity": 0.3, "risk": 0.2, "needs_tool": "calc"} done',
     {"complexity": 0.3, "risk": 0.2, "needs_retrieval": False, "needs_tool": "calc"}),
])
def test_parse_judge_validates(text, expected):
    assert parse_judge(text) == expected


@pytest.mark.parametrize("text", ["not json", "[]", '{"risk": 0.2}', '{"complexity": "high", "risk": 0}', ""])
def test_parse_judge_rejects(text):
    assert parse_judge(text) is None


# --- Rules --------------------------------------------------------------------

@pytest.mark.parametrize("query", ["What is the capital of France?", "Who wrote Romeo and Juliet?", "hi"])
def test_trivial_rules_are_confidently_easy(query):
    assert estimator.confidently_easy(rule_features(query, False))


@pytest.mark.parametrize("query", [
    "If a bat and a ball cost 1.10 and the bat costs 1 more than the ball, how much is the ball?",
    "How many r's are in strawberry?",
    "Compare TCP and UDP",
])
def test_short_but_hard_goes_to_judge(query):
    assert not estimator.confidently_easy(rule_features(query, False))


def test_kb_terms_flag_retrieval():
    assert rule_features("What is the refund window at NovaPay?", False).needs_retrieval


def test_legal_risk_high():
    assert rule_features("Can my landlord evict me without notice? Should I sue?", False).risk >= 0.6


def test_rules_values_in_range():
    e = rule_features(" ".join(["word"] * 500) + " compare explain why step by step 2+2 latest NovaPay", False)
    assert 0.0 <= e.complexity <= 1.0 and 0.0 <= e.risk <= 1.0
