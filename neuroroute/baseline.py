"""Fixed baseline: the "always big model" pipeline NeuroRoute is compared against.

Always [vision if image] -> retrieval -> LARGE (gpt-oss-120b) at medium reasoning
(config.BASELINE). No estimator, no tiers, no verifier, no escalation. The answer's
self-rating is still recorded so the benchmark can show it.
"""
from __future__ import annotations

from neuroroute import config
from neuroroute.confidence import evidence_confidence
from neuroroute.executor import execute, new_context
from neuroroute.graph import Graph, Node, Tier
from neuroroute.trace import Trace

FIXED = "FIXED"


def fixed_graph(has_image: bool) -> Graph:
    b = config.BASELINE
    nodes: list[Node] = []
    if has_image:
        nodes.append(Node("vision", config.VISION, {"max_tokens": config.VISION_MAX_TOKENS}))
    if b.get("retrieval", True):
        nodes.append(Node("retrieval", None, {"k": config.RETRIEVAL_K}))
    nodes.append(Node("answer", b["model"], {"reasoning_effort": b["reasoning_effort"],
                                             "max_tokens": b["max_tokens"]}))
    # Tier only selects the (non-high-stakes) answer prompt; the trace says FIXED.
    return Graph(tier=Tier.T1_STANDARD, nodes=nodes, budget=dict(b))


def run_fixed(query: str, image: bytes | None = None) -> Trace:
    trace = Trace(query=query, has_image=image is not None, tiers_tried=[FIXED])
    ctx = new_context()
    answer = execute(fixed_graph(image is not None), query, image, trace, ctx)
    # Same evidence-based score as NeuroRoute, for comparison only (no escalation).
    conf, source, signals = evidence_confidence(answer, ctx.get("rating_json", ""), ctx)
    trace.confidence, trace.confidence_source, trace.confidence_signals = conf, source, signals
    trace.answer = answer
    trace.stop_reason = "fixed pipeline (no escalation)"
    return trace
