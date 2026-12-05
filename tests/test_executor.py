from __future__ import annotations

import pytest

from neuroroute import config, executor
from neuroroute.clients import LLMResult
from neuroroute.estimator import Estimate
from neuroroute.executor import execute, extract_expression
from neuroroute.graph import Graph, Node, Tier, build_graph
from neuroroute.trace import Trace


class Calls:
    def __init__(self):
        self.answer = []
        self.vision = []
        self.retrieve = []
        self.search = []


@pytest.fixture
def mocks(monkeypatch):
    """Mock every external call the executor makes."""
    calls = Calls()
    state = {"vision": LLMResult("Receipt. TOTAL $43.84", 1100, 20, 900.0, True, None),
             "chunks": ["[NovaPay Refund Policy] Card refunds within 45 days."],
             "search": ["Starship flight 16 — launched Dec 4 (https://x)"],
             "answer": LLMResult("The answer.\nSecond line.", 300, 40, 250.0, True, None)}

    def fake_groq(model, messages, max_tokens=512, json_mode=False, temperature=0.2, reasoning_effort=None):
        calls.answer.append({"model": model, "messages": messages, "max_tokens": max_tokens,
                             "reasoning_effort": reasoning_effort})
        return state["answer"]

    def fake_vision(image, query):
        calls.vision.append((image, query))
        return state["vision"]

    def fake_retrieve(query, k=3):
        calls.retrieve.append((query, k))
        return [(c, state.get("similarity", 0.8)) for c in state["chunks"]]

    def fake_search(query, n=3, backends=None):
        calls.search.append((query, n))
        return state["search"], ("tavily" if state["search"] else "")

    monkeypatch.setattr(executor, "groq_chat", fake_groq)
    monkeypatch.setattr(executor, "describe_image", fake_vision)
    monkeypatch.setattr(executor, "retrieve_scored", fake_retrieve)
    monkeypatch.setattr(executor, "web_search_detailed", fake_search)
    calls.state = state
    return calls


def est(complexity=0.1, risk=0.0, retrieval=False, tool="none", vision=False) -> Estimate:
    return Estimate(complexity, risk, retrieval, tool, vision, "rules")


def run(graph: Graph, query: str, image: bytes | None = None) -> tuple[str, Trace]:
    trace = Trace(query=query, has_image=image is not None)
    return execute(graph, query, image, trace), trace


def prompt_of(calls: Calls) -> str:
    return calls.answer[-1]["messages"][-1]["content"]


# --- Plan-listed test -----------------------------------------------------------

def test_executor_records_every_node(mocks):
    graph = Graph(Tier.T1_STANDARD, [
        Node("retrieval", None, {"k": 3}),
        Node("tool", None, {"tool": "calc"}),
        Node("answer", config.LARGE, {"reasoning_effort": "low", "max_tokens": 512}),
    ], config.TIER_BUDGETS["T1_STANDARD"])
    answer, trace = run(graph, "What is 17% of 2340 in NovaPay fees?")
    assert len(trace.nodes) == 3
    assert [n.kind for n in trace.nodes] == ["retrieval", "tool", "answer"]
    assert answer == trace.answer == "The answer.\nSecond line."


# --- Context passing ------------------------------------------------------------

def test_answer_uses_tier_budget_and_gets_all_context(mocks):
    g = build_graph(est(risk=0.9, retrieval=True, tool="calc", vision=True))
    _, trace = run(g, "What is 17% of 2340 on this NovaPay receipt?", image=b"img")
    call = mocks.answer[-1]
    assert (call["model"], call["reasoning_effort"], call["max_tokens"]) == (config.LARGE, "medium", 2048)
    p = prompt_of(mocks)
    assert "Image notes" in p and "TOTAL $43.84" in p
    assert "45 days" in p
    assert "Calculator: 17% of 2340 = 397.8" in p
    assert p.rstrip().endswith("Question: What is 17% of 2340 on this NovaPay receipt?")
    assert "high-stakes" in call["messages"][0]["content"]
    # verify node is left to the confidence step (Phase 5)
    assert [n.kind for n in trace.nodes] == ["vision", "retrieval", "tool", "answer"]


def test_node_records_have_model_tokens_cost(mocks):
    _, trace = run(build_graph(est(vision=True)), "What is the total?", image=b"img")
    vision, answer = trace.nodes
    assert (vision.model, vision.tokens_in, vision.ms) == (config.VISION, 1100, 900.0)
    assert vision.cost_usd > 0
    assert (answer.model, answer.tokens_in, answer.tokens_out, answer.ms) == (config.SMALL, 300, 40, 250.0)
    assert answer.cost_usd > 0
    assert trace.total_ms == 1150.0


def test_t0_prompt_is_not_high_stakes(mocks):
    run(build_graph(est()), "What is the capital of France?")
    assert "high-stakes" not in mocks.answer[-1]["messages"][0]["content"]
    assert mocks.answer[-1]["model"] == config.SMALL


# --- Failures keep going --------------------------------------------------------

def test_vision_failure_noted_and_continues(mocks):
    mocks.state["vision"] = LLMResult("vision unavailable: GEMINI_API_KEY missing", 0, 0, 0.0, False,
                                      "GEMINI_API_KEY missing")
    answer, trace = run(build_graph(est(vision=True)), "What is the total?", image=b"img")
    assert trace.nodes[0].note.startswith("vision_failed")
    assert answer == "The answer.\nSecond line."
    assert "could not be analysed" in prompt_of(mocks)


def test_vision_node_without_image_is_noted(mocks):
    _, trace = run(build_graph(est(vision=True)), "What is the total?", image=None)
    assert trace.nodes[0].note.startswith("vision_failed") and mocks.vision == []


def test_search_empty_answers_from_knowledge(mocks):
    mocks.state["search"] = []
    answer, trace = run(build_graph(est(tool="search")), "latest news on SpaceX launch")
    tool = trace.nodes[0]
    assert tool.name == "tool:search" and tool.note.startswith("tool_failed")
    assert "live search wasn't available" in prompt_of(mocks)
    assert answer


def test_search_results_in_prompt(mocks):
    run(build_graph(est(tool="search")), "latest news on SpaceX launch")
    assert "Web search results:" in prompt_of(mocks) and "Starship flight 16" in prompt_of(mocks)
    assert mocks.search == [("latest news on SpaceX launch", config.SEARCH_RESULTS)]


def test_retrieval_records_similarity_and_coverage(mocks):
    ctx = executor.new_context()
    trace = Trace(query="q", has_image=False)
    execute(build_graph(est(retrieval=True)), "NovaPay card refund window?", None, trace, ctx)
    assert ctx["retrieval_best"] == 0.8 and ctx["retrieval_coverage"] == 0.667  # 'window' missing
    assert "best sim 0.80" in trace.nodes[0].note and "(weak match)" not in trace.nodes[0].note

    ctx2, trace2 = executor.new_context(), Trace(query="q", has_image=False)
    execute(build_graph(est(retrieval=True)), "NovaPay interest on savings balances?", None, trace2, ctx2)
    assert ctx2["retrieval_coverage"] == 0.0 and "(weak match)" in trace2.nodes[0].note


def test_search_failure_sets_flag(mocks):
    mocks.state["search"] = []
    ctx = executor.new_context()
    execute(build_graph(est(tool="search")), "latest news", None, Trace("q", False), ctx)
    assert ctx["search_failed"] is True


def test_truncation_flag(mocks):
    mocks.state["answer"] = LLMResult("A long answer that was cut", 300, 256, 250.0, True, None)
    ctx = executor.new_context()
    execute(build_graph(est()), "q", None, Trace("q", False), ctx)
    assert ctx["truncated"] is True


def test_retrieval_empty_noted(mocks):
    mocks.state["chunks"] = []
    _, trace = run(build_graph(est(retrieval=True)), "NovaPay refund window?")
    assert trace.nodes[0].note == "retrieval_failed: no chunks"
    assert "knowledge base returned nothing" in prompt_of(mocks)


def test_calc_without_clean_expression_skips_tool(mocks):
    q = "A bat and a ball cost $1.10 in total. The bat costs $1 more than the ball. How much is the ball?"
    _, trace = run(build_graph(est(tool="calc")), q)
    tool = trace.nodes[0]
    assert tool.note.startswith("calc_skipped")
    assert "No calculator was run" in prompt_of(mocks)
    assert "Calculator:" not in prompt_of(mocks)


def test_answer_failure_returns_empty_and_is_noted(mocks):
    mocks.state["answer"] = LLMResult("", 0, 0, 30.0, False, "429 RateLimitError")
    answer, trace = run(build_graph(est()), "hi")
    assert answer == "" and trace.nodes[-1].note.startswith("answer_failed")


def test_image_only_query_prompt(mocks):
    run(build_graph(est(vision=True)), "", image=b"img")
    assert "only sent an image" in prompt_of(mocks)
    assert mocks.vision == [(b"img", "")]


# --- Expression extraction ------------------------------------------------------

@pytest.mark.parametrize("query,expr", [
    ("What is 17% of 2340?", "17% of 2340"),
    ("What is 17% of 2,340?", "17% of 2,340"),
    ("Compute (12.5 + 7.5) * 4 please", "(12.5 + 7.5) * 4"),
    ("what is 2^10", "2^10"),
    ("What's sqrt(144)?", "sqrt(144)"),
    ("What is 7 squared?", "7 squared"),
    ("What is 3 x 4?", "3 x 4"),
    ("Add 40.50 * 8.25% tax", "40.50 * 8.25%"),
])
def test_extract_expression(query, expr):
    assert extract_expression(query) == expr


@pytest.mark.parametrize("query", [
    "A bat and a ball cost $1.10 in total. The bat costs $1 more than the ball. How much is the ball?",
    "What happened on 2025-12-05?",
    "Call 555-0148 for support",
    "Refunds take 5-7 days",
    "How many r's are in strawberry?",
    "What is the capital of France?",
    "",
])
def test_extract_expression_none(query):
    assert extract_expression(query) is None
