"""Router: estimate -> tier -> graph -> execute -> confidence -> escalate / stop.

- T0/T1: the answer's self-rating is the confidence; threshold CONFIDENCE_THRESHOLD.
- T2: the VERIFIER (qwen) scores the answer and its score counts; threshold
  VERIFIER_THRESHOLD. If it fails verification, one repair pass gives the answer model
  the verifier's feedback, the repaired answer is verified once more, then we stop.
- Below threshold: move up one tier and re-run (max MAX_ESCALATIONS). Vision,
  retrieval and tool results from the earlier tier are reused, not re-run.
- Stop early once the request has spent LATENCY_BUDGET_MS.
- `strictness` raises every threshold (capped at MAX_THRESHOLD): the demo can show
  escalation honestly without special-casing any query.
"""
from __future__ import annotations

import time

from neuroroute import config
from neuroroute.components.retrieval import warm_up as _warm_retrieval
from neuroroute.confidence import self_confidence, verify_detailed
from neuroroute.estimator import estimate
from neuroroute.executor import context_text, execute, new_context, repair
from neuroroute.graph import Graph, Tier, build_graph, choose_tier
from neuroroute.trace import NodeRecord, Trace


def warm_up() -> float:
    """Load slow local resources (embedding model + index) once; call at app startup."""
    return _warm_retrieval()


def threshold_for(tier: Tier, strictness: float = 0.0) -> float:
    base = config.VERIFIER_THRESHOLD if tier == Tier.T2_CRITICAL else config.CONFIDENCE_THRESHOLD
    return round(min(base + max(strictness, 0.0), config.MAX_THRESHOLD), 3)


def _elapsed_ms(trace: Trace, start: float) -> float:
    return max(trace.total_ms, (time.perf_counter() - start) * 1000)


def _note(trace: Trace, text: str) -> None:
    trace.nodes.append(NodeRecord("confidence", "confidence", None, 0, 0, 0.0, 0.0, text))


def _confidence(graph: Graph, query: str, answer: str, trace: Trace, ctx: dict, threshold: float,
                start: float) -> tuple[str, float, str]:
    """(final answer, confidence, how it was scored) for one tier's run."""
    self_conf = self_confidence(answer, ctx.get("rating_json", ""))
    if not any(n.kind == "verify" for n in graph.nodes):
        return answer, self_conf, f"self-rated {self_conf:.2f}"

    verdict = verify_detailed(query, answer, context_text(ctx), trace)
    if not verdict.ok:
        return answer, self_conf, f"verifier failed, self-rated {self_conf:.2f}"
    if verdict.score >= threshold:
        return answer, verdict.score, f"verifier {verdict.score:.2f}"
    if _elapsed_ms(trace, start) >= config.LATENCY_BUDGET_MS:
        return answer, verdict.score, f"verifier {verdict.score:.2f}, no repair (latency budget)"

    # One repair pass with the verifier's feedback, verified once more, then stop.
    repaired = repair(graph, query, trace, ctx, previous=answer, feedback=verdict.feedback)
    if not repaired:
        return answer, verdict.score, f"verifier {verdict.score:.2f}, repair failed"
    second = verify_detailed(query, repaired, context_text(ctx), trace, name="verify_repair")
    score = second.score if second.ok else verdict.score
    return repaired, score, f"verifier {verdict.score:.2f} -> repaired -> {score:.2f}"


def run(query: str, image: bytes | None = None, strictness: float = 0.0) -> Trace:
    start = time.perf_counter()
    trace = Trace(query=query, has_image=image is not None)
    e = estimate(query, image is not None, trace)
    tier = choose_tier(e)
    ctx = new_context()
    answer, conf = "", 0.0

    while True:
        trace.tiers_tried.append(tier.value)
        graph = build_graph(e, tier)  # same flags, the tier's budget
        answer = execute(graph, query, image, trace, ctx)
        threshold = threshold_for(tier, strictness)
        answer, conf, how = _confidence(graph, query, answer, trace, ctx, threshold, start)
        verified = any(n.kind == "verify" for n in graph.nodes)

        if conf >= threshold:
            trace.stop_reason = f"confident: {how} >= {threshold:.2f} at {tier.value}"
            _note(trace, trace.stop_reason)
            break
        if verified:  # T2 already had its repair pass
            trace.stop_reason = f"stopped after verification: {how} < {threshold:.2f}"
            _note(trace, trace.stop_reason)
            break
        nxt = tier.next()
        if nxt is None or trace.escalations >= config.MAX_ESCALATIONS:
            trace.stop_reason = f"max escalations: {how} < {threshold:.2f} at {tier.value}"
            _note(trace, trace.stop_reason)
            break
        if _elapsed_ms(trace, start) >= config.LATENCY_BUDGET_MS:
            trace.stop_reason = f"latency budget ({config.LATENCY_BUDGET_MS / 1000:.0f} s): {how} < {threshold:.2f}"
            _note(trace, trace.stop_reason)
            break
        _note(trace, f"{how} < {threshold:.2f}: escalate {tier.value} -> {nxt.value}")
        trace.escalations += 1
        tier = nxt

    trace.confidence = conf
    trace.answer = answer
    return trace
