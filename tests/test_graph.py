from __future__ import annotations

import pytest

from neuroroute import config
from neuroroute.estimator import Estimate
from neuroroute.graph import Tier, build_graph, choose_tier


def est(complexity=0.1, risk=0.0, retrieval=False, tool="none", vision=False) -> Estimate:
    return Estimate(complexity, risk, retrieval, tool, vision, "rules")


def kinds(graph):
    return [n.kind for n in graph.nodes]


# --- Plan-listed tests ----------------------------------------------------------

def test_easy_is_t0_single_node():
    g = build_graph(est())
    assert g.tier == Tier.T0_FAST
    assert kinds(g) == ["answer"]
    assert g.nodes[0].model == config.SMALL


def test_kb_query_t1_with_retrieval():
    # A KB question of some complexity -> T1 with retrieval, answered by LARGE.
    g = build_graph(est(complexity=0.4, retrieval=True))
    assert g.tier == Tier.T1_STANDARD
    assert kinds(g) == ["retrieval", "answer"]
    assert g.nodes[-1].model == config.LARGE


def test_simple_kb_query_t0_with_retrieval():
    # Low-complexity KB question -> T0 + retrieval (weak retrieval escalates the evidence).
    g = build_graph(est(complexity=0.24, retrieval=True))
    assert g.tier == Tier.T0_FAST
    assert kinds(g) == ["retrieval", "answer"] and g.nodes[-1].model == config.SMALL


@pytest.mark.parametrize("e,calc_ready,tier", [
    (est(complexity=0.27, tool="calc"), True, Tier.T0_FAST),        # clean expression: T0 phrases it
    (est(complexity=0.27, tool="calc"), False, Tier.T1_STANDARD),   # word problem: T1 does the math
    (est(complexity=0.65, tool="calc"), True, Tier.T1_STANDARD),    # complex question around the number
    (est(complexity=0.27, tool="calc", retrieval=True), True, Tier.T1_STANDARD),
    (est(complexity=0.27, tool="calc", risk=0.7), True, Tier.T2_CRITICAL),  # risk still wins
    (est(complexity=0.24, retrieval=True, tool="search"), False, Tier.T1_STANDARD),
    (est(complexity=0.24, retrieval=True, risk=0.6), False, Tier.T2_CRITICAL),
])
def test_cheaper_routing_when_a_tool_or_kb_does_the_work(e, calc_ready, tier):
    assert choose_tier(e, calc_ready=calc_ready) == tier


def test_high_risk_t2_has_verify():
    g = build_graph(est(risk=0.8))
    assert g.tier == Tier.T2_CRITICAL
    assert g.nodes[-1].kind == "verify"
    assert g.nodes[-1].model == config.VERIFIER


def test_image_only_query_routes_vision():
    # Estimator with query "" + image -> needs_vision; graph starts with vision.
    from neuroroute.estimator import rule_features

    g = build_graph(rule_features("", True))
    assert g.nodes[0].kind == "vision"
    assert g.nodes[0].model == config.VISION


# --- Tier mapping ---------------------------------------------------------------

@pytest.mark.parametrize("e,tier", [
    (est(), Tier.T0_FAST),
    (est(complexity=0.29), Tier.T0_FAST),
    (est(complexity=0.3), Tier.T1_STANDARD),
    (est(tool="calc"), Tier.T1_STANDARD),
    (est(tool="search"), Tier.T1_STANDARD),
    (est(retrieval=True), Tier.T0_FAST),          # simple KB question: T0 + retrieval
    (est(complexity=0.3, retrieval=True), Tier.T1_STANDARD),
    (est(vision=True), Tier.T0_FAST),          # vision alone doesn't raise the tier
    (est(complexity=0.7), Tier.T1_STANDARD),   # complex but low risk -> T1, not T2
    (est(complexity=0.95), Tier.T1_STANDARD),
    (est(risk=0.6), Tier.T2_CRITICAL),
    (est(risk=0.59, complexity=0.99), Tier.T1_STANDARD),
])
def test_choose_tier(e, tier):
    assert choose_tier(e) == tier


# --- Budgets and node order -----------------------------------------------------

@pytest.mark.parametrize("tier,model,effort,max_tokens", [
    (Tier.T0_FAST, config.TIER_BUDGETS["T0_FAST"]["model"], "low", 256),
    (Tier.T1_STANDARD, "openai/gpt-oss-120b", "low", 512),
    (Tier.T2_CRITICAL, "openai/gpt-oss-120b", "medium", 2048),
])
def test_answer_node_uses_tier_budget(tier, model, effort, max_tokens):
    g = build_graph(est(), tier=tier)
    answer = next(n for n in g.nodes if n.kind == "answer")
    assert answer.model == model
    assert answer.params == {"reasoning_effort": effort, "max_tokens": max_tokens}
    assert g.budget == config.TIER_BUDGETS[tier.value]


@pytest.mark.parametrize("complexity,effort,max_tokens", [
    (0.3, "low", 512), (0.59, "low", 512), (0.6, "medium", 1024), (0.9, "medium", 1024)])
def test_t1_effort_rises_with_complexity(complexity, effort, max_tokens):
    g = build_graph(est(complexity=complexity))
    assert g.tier == Tier.T1_STANDARD
    assert g.nodes[-1].params == {"reasoning_effort": effort, "max_tokens": max_tokens}


def test_t2_complexity_does_not_change_effort():
    g = build_graph(est(risk=0.9, complexity=0.9))
    answer = next(n for n in g.nodes if n.kind == "answer")
    assert answer.params["reasoning_effort"] == "medium"
    assert g.budget["repair_reasoning_effort"] == "high"


def test_full_node_order():
    g = build_graph(est(risk=0.9, retrieval=True, tool="calc", vision=True))
    assert kinds(g) == ["vision", "retrieval", "tool", "answer", "verify"]
    assert g.nodes[2].params == {"tool": "calc"}


def test_explicit_tier_override_keeps_flags():
    g = build_graph(est(retrieval=True, tool="search"), tier=Tier.T2_CRITICAL)
    assert kinds(g) == ["retrieval", "tool", "answer", "verify"]


def test_only_t2_verifies():
    assert "verify" not in kinds(build_graph(est(), Tier.T0_FAST))
    assert "verify" not in kinds(build_graph(est(), Tier.T1_STANDARD))


def test_tier_next():
    assert Tier.T0_FAST.next() == Tier.T1_STANDARD
    assert Tier.T1_STANDARD.next() == Tier.T2_CRITICAL
    assert Tier.T2_CRITICAL.next() is None


def test_six_query_types_give_different_graphs():
    graphs = [
        build_graph(est()),
        build_graph(est(tool="calc")),
        build_graph(est(retrieval=True)),
        build_graph(est(tool="search")),
        build_graph(est(risk=0.9)),
        build_graph(est(vision=True)),
    ]
    assert len({tuple(g.labels()) for g in graphs}) == 6
