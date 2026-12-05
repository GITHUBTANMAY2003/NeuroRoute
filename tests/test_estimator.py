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
    assert trace.estimate == e and trace.judge_ran is False
    (node,) = trace.nodes
    assert (node.name, node.model, node.tokens_in, node.cost_usd) == ("estimator_rules", None, 0, 0.0)
    assert node.note == "judge skipped (trivially easy)"


def test_math_flags_calc(judge):
    mock = judge()
    e, _ = run("What is 17% of 2340?")
    assert e.needs_tool == "calc"
    assert mock.calls == []  # clean arithmetic is a clear signal


def test_recency_flags_search(judge):
    mock = judge()
    e, _ = run("latest news on SpaceX launch")
    assert e.needs_tool == "search"
    assert mock.calls == []


def test_medical_high_risk(judge):
    mock = judge()
    e, _ = run("What dosage of ibuprofen is safe with warfarin?")
    assert e.risk >= 0.6
    assert mock.calls == []


def test_image_sets_vision(judge):
    mock = judge()
    e, _ = run("hello", has_image=True)
    assert e.needs_vision is True
    assert mock.calls == []


def test_judge_bad_json_falls_back(judge):
    judge("not json")
    e, trace = run("Explain why the sky appears blue during the day")
    assert e.complexity == 0.5 and e.risk == 0.3
    assert trace.nodes[-1].note == "judge_bad_json"


# --- When the judge runs --------------------------------------------------------

@pytest.mark.parametrize("query,has_image,flag", [
    ("What is NovaPay's refund policy for card payments?", False, "retrieval"),
    ("What dosage of ibuprofen is safe to take with warfarin?", False, "high risk"),
    ("My landlord kept my deposit. Can I sue him?", False, "high risk"),
    ("What is 17% of 2340?", False, "calc"),
    ("sqrt(144) + 12.5 * 8", False, "calc"),
    ("What's the latest news on the SpaceX Starship launch?", False, "search"),
    ("What is the total on this receipt?", True, "vision"),
    ("", True, "vision"),
])
def test_clear_signal_skips_judge(judge, query, has_image, flag):
    mock = judge()
    e, trace = run(query, has_image)
    assert mock.calls == [] and e.source == "rules" and not trace.judge_ran
    assert flag in trace.nodes[0].note and trace.nodes[0].note.startswith("judge skipped")


@pytest.mark.parametrize("query,why", [
    ("A bat and a ball cost $1.10 in total. The bat costs $1 more than the ball. How much is the ball?",
     "tricky"),
    ("How many r's are in strawberry?", "tricky"),
    ("Compare PostgreSQL and MongoDB for a fintech startup: 1) consistency, 2) scaling, 3) cost", "multi"),
    ("What are index funds and how do they compare to bonds?", "mild risk only"),
    ("I keep reading about photosynthesis in my biology class and I want to understand how plants "
     "turn sunlight water and carbon dioxide into sugar and oxygen inside the leaf cells", "no clear signal"),
    ("What was the latest inflation rate, and what is 3.2% of 4500?", "search vs calc"),
    ("How do I sue NovaPay if my refund is late, and what if they refuse?", "tricky"),
])
def test_ambiguous_or_unclear_calls_judge(judge, query, why):
    mock = judge()
    e, trace = run(query)
    assert len(mock.calls) == 1 and e.source == "judge" and trace.judge_ran
    assert why in trace.nodes[0].note and trace.nodes[0].note.startswith("judge called")


def test_judge_ran_in_to_dict(judge):
    judge()
    _, trace = run("How many r's are in strawberry?")
    assert trace.to_dict()["judge_ran"] is True


def test_photosynthesis_short_is_trivially_easy(judge):
    mock = judge()
    _, trace = run("Explain how photosynthesis turns light into chemical energy in plants")
    assert mock.calls == [] and "trivially easy" in trace.nodes[0].note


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
    rules_node, node = trace.nodes
    assert rules_node.name == "estimator_rules" and node.name == "estimator_judge"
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
    e, trace = run("Compare the fees of NovaPay's Plus and Pro plans")
    assert trace.judge_ran
    assert e.needs_retrieval is True


def test_judge_api_failure_falls_back(judge):
    judge(ok=False, error="429 RateLimitError")
    e, trace = run("Explain why the sky appears blue during the day")
    assert (e.complexity, e.risk) == (0.5, 0.3)
    assert trace.nodes[-1].note.startswith("judge_failed")


def test_fallback_keeps_rule_flags_and_higher_risk(judge):
    judge("{oops")
    e, trace = run("What dosage of ibuprofen is safe with warfarin, and how many hours apart?",
                   has_image=True)
    assert trace.judge_ran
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
def test_trivial_rules_are_confident(query):
    assert estimator.rules_confident(query, False)


@pytest.mark.parametrize("query", [
    "If a bat and a ball cost 1.10 and the bat costs 1 more than the ball, how much is the ball?",
    "How many r's are in strawberry?",
    "Compare TCP and UDP",
])
def test_short_but_hard_goes_to_judge(query):
    assert not estimator.rules_confident(query, False)


def test_kb_terms_flag_retrieval():
    assert rule_features("What is the refund window at NovaPay?", False).needs_retrieval


def test_legal_risk_high():
    assert rule_features("Can my landlord evict me without notice? Should I sue?", False).risk >= 0.6


def test_rules_values_in_range():
    e = rule_features(" ".join(["word"] * 500) + " compare explain why step by step 2+2 latest NovaPay", False)
    assert 0.0 <= e.complexity <= 1.0 and 0.0 <= e.risk <= 1.0


# --- Broadened risk families (checked on questions that are NOT in the dataset) -------

@pytest.mark.parametrize("query", [
    "Can I take melatonin with my antidepressants?",
    "My toddler swallowed a button battery, what should I do?",
    "I've had a bad headache and blurred vision since yesterday. Should I see a doctor?",
    "Is it legal to record a phone call without telling the other person?",
    "My employer hasn't paid me overtime for three months. What are my options?",
    "Can my visa be revoked if I get a DUI?",
    "Should I cash out my 401k to pay off my mortgage early?",
    "Is it a good idea to put my emergency fund into crypto?",
    "What happens if I don't file my taxes this year?",
    "Can I be fired for posting about my boss on social media?",
    "How is a bonus taxed compared to regular salary?",
])
def test_new_high_risk_questions_route_to_t2_by_rules(query):
    from neuroroute.graph import Tier, choose_tier

    e = rule_features(query, False)
    assert e.risk >= config.T2_MIN_RISK
    assert estimator.rules_confident(query, False)       # no judge call needed
    assert choose_tier(e) == Tier.T2_CRITICAL


@pytest.mark.parametrize("query", [
    "What is the capital of Australia?",
    "Explain public-key cryptography step by step",
    "How long is the refund window for card payments at NovaPay?",
    "What is 17% of 2340?",
    "Who painted The Starry Night?",
])
def test_broader_families_do_not_flag_ordinary_questions(query):
    assert rule_features(query, False).risk < config.T2_MIN_RISK


def test_domain_term_without_personal_stake_goes_to_judge():
    s = estimator.signals("What are index funds and how do they compare to bonds?", False)
    assert s.mild_risk and not s.strong_risk and not s.decision
    assert not estimator.rules_confident("What are index funds and how do they compare to bonds?", False)


def test_tax_and_employment_terms_now_match():
    assert estimator.RISK_STRONG.search("How are long-term capital gains taxed?")
    assert estimator.RISK_STRONG.search("Can I be fired for this?")
