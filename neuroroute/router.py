"""Router: estimate -> tier -> graph -> execute -> confidence -> escalate / stop.

- Confidence is evidence-based: the LOWEST of the self-rating (T2: the VERIFIER score)
  and every evidence signal that fired (weak retrieval, failed search, truncation,
  hedging, "I don't know", empty). The trace records which signal set it.
- Thresholds: CONFIDENCE_THRESHOLD (T0/T1), VERIFIER_THRESHOLD (T2). If T2 fails,
  one repair pass at high reasoning gives the answer model the verifier's feedback,
  the repaired answer is verified once more, then we stop.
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
from neuroroute.confidence import evidence_confidence, verify_detailed
from neuroroute.estimator import estimate
from neuroroute.executor import context_text, execute, extract_expression, new_context, repair, widen_evidence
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


def _describe(conf: float, source: str, signals: dict) -> str:
    others = ", ".join(f"{k} {v:.2f}" for k, v in signals.items() if k != source)
    return f"{conf:.2f} set by {source}" + (f" (also: {others})" if others else "")


def _confidence(graph: Graph, query: str, answer: str, trace: Trace, ctx: dict, threshold: float,
                start: float, allow_repair: bool = True) -> tuple[str, float, str, str, dict]:
    """(final answer, confidence, description, source signal, all signals) for one tier.

    Confidence = the lowest of the self-rating (or, in T2, the verifier score) and every
    evidence signal that fired (weak retrieval, failed search, truncation, hedging...).
    A T2 repair pass only runs when allowed and the low score isn't missing evidence
    (a better-worded answer can't fix missing data; evidence escalation handles that).
    """
    rating = ctx.get("rating_json", "")
    if not any(n.kind == "verify" for n in graph.nodes):
        conf, source, signals = evidence_confidence(answer, rating, ctx)
        return answer, conf, _describe(conf, source, signals), source, signals

    verdict = verify_detailed(query, answer, context_text(ctx), trace)
    conf, source, signals = evidence_confidence(answer, rating, ctx, verdict.score if verdict.ok else None)
    if not verdict.ok:
        return answer, conf, "verifier failed; " + _describe(conf, source, signals), source, signals
    if conf >= threshold or any(c in signals for c in config.EVIDENCE_CAUSES) or not allow_repair:
        return answer, conf, _describe(conf, source, signals), source, signals
    if _elapsed_ms(trace, start) >= config.LATENCY_BUDGET_MS:
        return answer, conf, _describe(conf, source, signals) + "; no repair (latency budget)", source, signals

    # One repair pass (high reasoning) with the verifier's feedback, verified once more, then stop.
    feedback = verdict.feedback or f"confidence {conf:.2f} set by {source}"
    repaired = repair(graph, query, trace, ctx, previous=answer, feedback=feedback)
    if not repaired:
        return answer, conf, _describe(conf, source, signals) + "; repair failed", source, signals
    second = verify_detailed(query, repaired, context_text(ctx), trace, name="verify_repair")
    conf2, source2, signals2 = evidence_confidence(
        repaired, ctx.get("rating_json", ""), ctx, second.score if second.ok else verdict.score)
    return (repaired, conf2, f"{conf:.2f} -> repaired -> " + _describe(conf2, source2, signals2),
            source2, signals2)


def _stop(trace: Trace, reason: str) -> None:
    trace.stop_reason = reason
    _note(trace, reason)


def run(query: str, image: bytes | None = None, strictness: float = 0.0) -> Trace:
    """estimate -> tier -> graph -> execute -> confidence -> escalate by cause / stop.

    Low confidence caused by missing evidence (weak retrieval, failed search) gets ONE
    evidence escalation: widen retrieval / retry search, rerun the answer at the same
    tier, then stop ("missing_evidence" if it's still missing). Any other cause moves up
    one tier (max MAX_ESCALATIONS escalations in total).
    """
    start = time.perf_counter()
    trace = Trace(query=query, has_image=image is not None)
    e = estimate(query, image is not None, trace)
    calc_ready = e.needs_tool == "calc" and extract_expression(query) is not None
    tier = choose_tier(e, calc_ready=calc_ready)
    ctx = new_context()
    answer, conf = "", 0.0
    evidence_done = False

    while True:
        trace.tiers_tried.append(tier.value)
        graph = build_graph(e, tier)  # same flags, the tier's budget
        answer = execute(graph, query, image, trace, ctx)
        threshold = threshold_for(tier, strictness)
        answer, conf, how, source, signals = _confidence(
            graph, query, answer, trace, ctx, threshold, start, allow_repair=not evidence_done)
        trace.confidence_source, trace.confidence_signals = source, signals
        verified = any(n.kind == "verify" for n in graph.nodes)
        # Missing evidence explains a low score even when another signal is lower: an
        # honest "I don't have that" self-rating of 0.1 on a weak retrieval is still caused
        # by the missing data, so escalate the evidence, not the tier.
        evidence_cause = next((c for c in config.EVIDENCE_CAUSES if c in signals), None)
        missing_evidence = evidence_cause is not None

        if conf >= threshold:
            after = " after evidence escalation" if evidence_done else ""
            _stop(trace, f"confident{after}: {how} >= {threshold:.2f} at {tier.value}")
            break
        if evidence_done:  # evidence escalation already ran: answer honestly and stop
            label = "missing_evidence" if missing_evidence else "stopped after evidence escalation"
            _stop(trace, f"{label}: {how} < {threshold:.2f} at {tier.value}")
            break
        if trace.escalations >= config.MAX_ESCALATIONS:
            _stop(trace, f"max escalations: {how} < {threshold:.2f} at {tier.value}")
            break
        if _elapsed_ms(trace, start) >= config.LATENCY_BUDGET_MS:
            _stop(trace, f"latency budget ({config.LATENCY_BUDGET_MS / 1000:.0f} s): {how} < {threshold:.2f}")
            break
        if missing_evidence:
            desc = widen_evidence(evidence_cause, query, trace, ctx)
            _note(trace, f"{how} < {threshold:.2f}: evidence escalation at {tier.value} ({desc})")
            trace.escalations += 1
            trace.escalation_types.append("evidence")
            evidence_done = True
            continue  # same tier, more evidence
        if verified:  # T2 already had its repair pass
            _stop(trace, f"stopped after verification: {how} < {threshold:.2f}")
            break
        nxt = tier.next()
        if nxt is None:
            _stop(trace, f"top tier: {how} < {threshold:.2f} at {tier.value}")
            break
        _note(trace, f"{how} < {threshold:.2f}: escalate {tier.value} -> {nxt.value}")
        trace.escalations += 1
        trace.escalation_types.append("tier")
        tier = nxt

    trace.confidence = conf
    trace.answer = answer
    return trace
