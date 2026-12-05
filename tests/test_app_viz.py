from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))

import viz  # noqa: E402


def node(name, kind, model=None, ms=0.0, cost=0.0, note="", tin=0, tout=0):
    return {"name": name, "kind": kind, "model": model, "tokens_in": tin, "tokens_out": tout, "ms": ms,
            "cost_usd": cost, "note": note}


ESCALATED = {
    "tiers_tried": ["T1_STANDARD", "T2_CRITICAL"], "escalations": 1, "confidence": 0.5,
    "confidence_source": "retrieval_weak", "stop_reason": "stopped after verification",
    "nodes": [
        node("estimator_rules", "estimator", note="judge skipped (clear signal: retrieval)"),
        node("retrieval", "retrieval", ms=90, note="3 chunks, best sim 0.46, term coverage 0.00 (weak match)"),
        node("answer", "answer", "openai/gpt-oss-120b", 500, 0.0002, "T1_STANDARD low", 300, 40),
        node("confidence", "confidence", note="0.50 set by retrieval_weak (also: self 0.99) < 0.70: escalate "
                                              "T1_STANDARD -> T2_CRITICAL"),
        node("retrieval", "retrieval", note="reused from T1_STANDARD (no new call)"),
        node("answer", "answer", "openai/gpt-oss-120b", 900, 0.0004, "T2_CRITICAL medium", 300, 90),
        node("verify", "verify", "qwen/qwen3.8-27b", 200, 0.0005, "score 0.95"),
        node("confidence", "confidence", note="stopped after verification: 0.50 set by retrieval_weak < 0.75"),
    ],
}


def test_pipeline_dot_clusters_and_escalation_edge():
    dot = viz.pipeline_dot(ESCALATED)
    assert dot.startswith("digraph G {") and "rank=same; n1; n2; n3;" in dot  # tier row left to right
    assert dot.count("subgraph cluster_") == 3                  # estimator + 2 tier attempts
    assert 'label="T1 Standard"' in dot and 'label="T2 Critical"' in dot
    assert "n3 -> n4 [label=\" escalate\"" in dot               # escalation edge out of the confidence node
    assert "rounded,filled,dashed" in dot and "↺ reused from T1" in dot   # reused retrieval
    assert "gpt-oss-120b · medium" in dot and "qwen3.8-27b" in dot
    assert "✕ escalate" in dot and "■ stop" in dot


def test_pipeline_dot_simple_t0():
    t = {"tiers_tried": ["T0_FAST"], "nodes": [
        node("estimator_rules", "estimator", note="judge skipped (trivially easy)"),
        node("answer", "answer", "openai/gpt-oss-20b", 600, 0.00004, "T0_FAST low"),
        node("confidence", "confidence", note="confident: 1.00 set by self >= 0.70 at T0_FAST")]}
    dot = viz.pipeline_dot(t)
    assert dot.count("subgraph cluster_") == 2 and "✓ confident" in dot and "escalate" not in dot


def test_escalation_steps_and_rules_note():
    assert viz.escalation_steps(ESCALATED) == [ESCALATED["nodes"][3]["note"]]
    assert viz.rules_note(ESCALATED).startswith("judge skipped")


def test_savings_pct():
    assert viz.savings_pct(25, 100) == 75.0
    assert viz.savings_pct(150, 100) == -50.0
    assert viz.savings_pct(1, 0) is None


def test_confidence_bar_html():
    out = viz.confidence_bar_html(0.5, 0.7, "retrieval_weak", {"self": 0.99, "retrieval_weak": 0.5})
    assert "0.50" in out and "retrieval_weak" in out and "below threshold" in out and "left:70.0%" in out
    ok = viz.confidence_bar_html(0.9, None, "self", {"self": 0.9})
    assert "no escalation" in ok


def test_node_rows_and_escalated_rows():
    rows = viz.node_rows(ESCALATED)
    assert len(rows) == 8 and rows[2]["model"] == "gpt-oss-120b" and rows[2]["cost $"] == 0.0002
    results = [{"id": "x", "category": "novapay_uncovered", "system": "neuroroute", "query": "CEO?",
                "correct": True, "trace": ESCALATED},
               {"id": "x", "category": "novapay_uncovered", "system": "fixed", "query": "CEO?",
                "correct": True, "trace": {**ESCALATED, "escalations": 0}}]
    (r,) = viz.escalated_rows(results)
    assert r["path"] == "T1 Standard → T2 Critical" and r["set by"] == "retrieval_weak" and r["correct"] == "✓ yes"


def test_figures_build():
    s = {"accuracy": 0.9, "avg_ms": 1000.0, "p95_ms": 2500.0, "total_cost": 0.01,
         "accuracy_by_category": {"easy": {"n": 2, "correct": 2, "accuracy": 1.0}},
         "tier_distribution": {"T0_FAST": 3, "T2_CRITICAL": 1}}
    systems = {"NeuroRoute": s, "Fixed": {**s, "accuracy_by_category": {"easy": {"n": 2, "correct": 1,
                                                                                  "accuracy": 0.5}}}}
    assert viz.system_bar({"NeuroRoute": 0.01, "Fixed": 0.02}, "Cost", "${:.4f}").data[0].text == ("$0.0100", "$0.0200")
    assert len(viz.latency_bars(systems).data) == 2
    acc = viz.accuracy_by_category(systems)
    assert [tr.name for tr in acc.data] == ["NeuroRoute", "Fixed"] and acc.data[1].y == (50.0,)
    tiers = viz.tier_distribution(s["tier_distribution"])
    assert list(tiers.data[0].y) == [3, 0, 1]


def test_evidence_escalation_labels():
    t = {"tiers_tried": ["T0_FAST", "T0_FAST"], "escalations": 1, "escalation_types": ["evidence"],
         "confidence": 0.5, "confidence_source": "retrieval_weak", "stop_reason": "missing_evidence: ...",
         "nodes": [
             node("estimator_rules", "estimator", note="judge skipped"),
             node("retrieval", "retrieval", ms=90, note="3 chunks (weak match)"),
             node("answer", "answer", "openai/gpt-oss-20b", 500, 0.00005, "T0_FAST low"),
             node("confidence", "confidence", note="0.50 set by retrieval_weak < 0.70: evidence escalation at "
                                                   "T0_FAST (widened retrieval to k=8: ... still weak)"),
             node("retrieval_wide", "retrieval", ms=80, note="evidence: widened retrieval to k=8"),
             node("retrieval", "retrieval", note="reused from T0_FAST (no new call)"),
             node("answer", "answer", "openai/gpt-oss-20b", 500, 0.00005, "T0_FAST low"),
             node("confidence", "confidence", note="missing_evidence: 0.50 set by retrieval_weak < 0.70")]}
    dot = viz.pipeline_dot(t)
    assert "↻ get more evidence" in dot and 'label=" more evidence"' in dot
    assert "T0 Fast · with more evidence" in dot
    assert viz.escalation_steps(t)[0].startswith("0.50 set by retrieval_weak")
    (r,) = viz.escalated_rows([{"id": "u", "category": "novapay_uncovered", "system": "neuroroute",
                                "query": "CEO?", "correct": True, "trace": t}])
    assert r["type"] == "evidence" and r["path"] == "T0 Fast → T0 Fast"
