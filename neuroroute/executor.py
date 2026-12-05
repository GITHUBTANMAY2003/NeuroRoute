"""Executor: run a graph's nodes in order and build the answer from their context.

vision -> retrieval -> tool -> answer. Each node appends a NodeRecord to the trace.
A failed vision or tool node is noted and the pipeline keeps going; the answer
prompt then tells the model what was missing. `verify` nodes are not run here: the
router's confidence step runs them, because their score decides escalation.

`ctx` carries what the nodes collected. Pass the same ctx to a re-run (escalation)
and vision / retrieval / tool results are reused, recorded as "reused", not re-run.
"""
from __future__ import annotations

import re
import time

from neuroroute import config
from neuroroute.clients import groq_chat
from neuroroute.confidence import CONFIDENCE_INSTRUCTION, split_answer
from neuroroute.components.retrieval import retrieve_scored, term_coverage
from neuroroute.components.tools import calculator, web_search_detailed
from neuroroute.components.vision import describe_image
from neuroroute.graph import Graph, Node, Tier
from neuroroute.trace import NodeRecord, Trace, cost_of

# --- Calculator expression extraction (pattern matching, no LLM) --------------

_NUM = r"\$?\d[\d,]*(?:\.\d+)?"
_OP = r"(?:\*\*|[-+*/×÷^]|\s[xX]\s)"
_PCT_OF = re.compile(rf"{_NUM}\s*%\s*of\s*{_NUM}", re.IGNORECASE)
_ARITH = re.compile(rf"\(*\s*{_NUM}%?\s*\)*(?:\s*{_OP}\s*\(*\s*{_NUM}%?\s*\)*)+")
_SQRT = re.compile(rf"(?:sqrt|square root of)\s*\(?\s*{_NUM}\s*\)?", re.IGNORECASE)
_POWER_WORD = re.compile(rf"{_NUM}\s*(?:squared|cubed)\b", re.IGNORECASE)
# Things that look like arithmetic but aren't: dates, times, phone numbers, ranges.
_NOT_MATH = re.compile(
    r"\b\d{4}-\d{1,2}-\d{1,2}\b|\b\d{1,2}/\d{1,2}/\d{2,4}\b|\b\d{1,2}:\d{2}\b|\b\d{3}-\d{4}\b"
    r"|\b\d+\s*-\s*\d+\s*(?:days?|weeks?|years?|hours?|minutes?|%)")


def extract_expression(query: str) -> str | None:
    """The longest clean arithmetic expression in the question, or None.

    A candidate only counts if the safe calculator can evaluate it.
    """
    text = _NOT_MATH.sub(" ", query or "")
    candidates: list[str] = []
    for rx in (_PCT_OF, _ARITH, _SQRT, _POWER_WORD):
        candidates += [m.group(0).strip(" ?.,") for m in rx.finditer(text)]
    for expr in sorted(candidates, key=len, reverse=True):
        if _balanced(expr) and not calculator(expr).startswith("error"):
            return expr
    return None


def _balanced(expr: str) -> bool:
    depth = 0
    for ch in expr:
        depth += (ch == "(") - (ch == ")")
        if depth < 0:
            return False
    return depth == 0


# --- Answer prompt ------------------------------------------------------------

ANSWER_SYSTEM = (
    "You are a helpful assistant. Answer the user's question directly and concisely: a few "
    "sentences unless more detail is genuinely needed. Use the context provided when it is "
    "relevant. For facts about the company NovaPay, rely on the knowledge-base excerpts, not memory. "
    "For current events, rely on the search results. If a calculator result is given, use it."
)
T2_SYSTEM = (
    " This question is high-stakes or complex. Be careful and precise, state the important caveats, "
    "and recommend consulting a qualified professional where appropriate."
)
NOTE_SEARCH_DOWN = (
    "Live web search was not available for this question. Answer from your own knowledge and say "
    "clearly that live search wasn't available, so the information may be out of date."
)
NOTE_CALC_SKIPPED = "No calculator was run. Do the arithmetic yourself carefully and show the key step."
NOTE_CALC_FAILED = "The calculator could not evaluate the expression. Do the arithmetic yourself carefully."
NOTE_VISION_DOWN = (
    "An image was attached but could not be analysed (vision unavailable). Say so, and answer as "
    "well as you can without it."
)
NOTE_KB_EMPTY = (
    "The NovaPay knowledge base returned nothing. If the answer needs NovaPay-specific details, say "
    "you don't have them instead of guessing."
)
NOTE_KB_MISSING = (
    "Even after a wider search, the NovaPay knowledge base has no passage that covers this question. "
    "Say clearly that the NovaPay documentation doesn't cover it; do not guess or invent details."
)
NOTE_SEARCH_STILL_DOWN = (
    "Live search found nothing, even after retrying the backup search source. Answer from your own "
    "knowledge and say clearly that you could not verify current information."
)


def context_text(ctx: dict) -> str:
    """Everything the nodes collected, as plain text (for the answer and the verifier)."""
    parts: list[str] = []
    if ctx.get("image_description"):
        parts.append(f"Image notes (from a vision model):\n{ctx['image_description']}")
    if ctx.get("chunks"):
        parts.append("NovaPay knowledge base excerpts:\n" + "\n".join(f"- {c}" for c in ctx["chunks"]))
    if ctx.get("calc"):
        expr, result = ctx["calc"]
        parts.append(f"Calculator: {expr} = {result}")
    if ctx.get("search"):
        parts.append("Web search results:\n" + "\n".join(f"- {r}" for r in ctx["search"]))
    if ctx.get("notes"):
        parts.append("Notes:\n" + "\n".join(f"- {n}" for n in ctx["notes"]))
    return "\n\n".join(parts)


def build_answer_messages(query: str, tier: Tier, ctx: dict, repair: tuple[str, str] | None = None
                          ) -> list[dict]:
    system = ANSWER_SYSTEM + (T2_SYSTEM if tier == Tier.T2_CRITICAL else "") + CONFIDENCE_INSTRUCTION
    parts = [p for p in [context_text(ctx)] if p]
    question = query.strip() or "(No text: the user only sent an image. Say briefly what it shows.)"
    parts.append(f"Question: {question}")
    if repair:
        previous, feedback = repair
        parts.append(
            f"A reviewer checked your previous answer and found this problem: {feedback or 'not specified'}\n"
            f"Previous answer:\n{previous}\n\nWrite a corrected, complete answer to the question.")
    return [{"role": "system", "content": system}, {"role": "user", "content": "\n\n".join(parts)}]


# --- Node runners -------------------------------------------------------------

def _record(trace: Trace, name: str, node: Node, ms: float, note: str = "",
            tokens_in: int = 0, tokens_out: int = 0) -> None:
    model = node.model
    trace.nodes.append(NodeRecord(
        name=name, kind=node.kind, model=model, tokens_in=tokens_in, tokens_out=tokens_out,
        ms=ms, cost_usd=cost_of(model, tokens_in, tokens_out) if model else 0.0, note=note))


def _run_vision(node: Node, query: str, image: bytes | None, trace: Trace, ctx: dict) -> None:
    if not image:
        _record(trace, "vision", node, 0.0, "vision_failed: no image attached")
        ctx["notes"].append(NOTE_VISION_DOWN)
        return
    r = describe_image(image, query)
    if r.ok and r.text:
        ctx["image_description"] = r.text
        _record(trace, "vision", node, r.ms, "", r.tokens_in, r.tokens_out)
    else:
        ctx["notes"].append(NOTE_VISION_DOWN)
        _record(trace, "vision", node, r.ms, f"vision_failed: {r.error or 'empty'}", r.tokens_in, r.tokens_out)


def _run_retrieval(node: Node, query: str, trace: Trace, ctx: dict) -> None:
    start = time.perf_counter()
    scored = retrieve_scored(query, k=node.params.get("k", config.RETRIEVAL_K))
    ms = (time.perf_counter() - start) * 1000
    ctx["retrieval_ran"] = True
    if scored:
        chunks = [c for c, _ in scored]
        ctx["chunks"] = chunks
        ctx["retrieval_best"] = scored[0][1]
        ctx["retrieval_coverage"] = term_coverage(query, chunks)
        weak = (ctx["retrieval_coverage"] < config.RETRIEVAL_MIN_TERM_COVERAGE
                or ctx["retrieval_best"] < config.RETRIEVAL_MIN_SIMILARITY)
        _record(trace, "retrieval", node, ms,
                f"{len(chunks)} chunks, best sim {ctx['retrieval_best']:.2f}, "
                f"term coverage {ctx['retrieval_coverage']:.2f}" + (" (weak match)" if weak else ""))
    else:
        ctx["notes"].append(NOTE_KB_EMPTY)
        _record(trace, "retrieval", node, ms, "retrieval_failed: no chunks")


def _run_tool(node: Node, query: str, trace: Trace, ctx: dict) -> None:
    tool = node.params.get("tool", "none")
    start = time.perf_counter()
    if tool == "calc":
        expr = extract_expression(query)
        if expr is None:
            ctx["notes"].append(NOTE_CALC_SKIPPED)
            _record(trace, "tool:calc", node, (time.perf_counter() - start) * 1000,
                    "calc_skipped: no clean expression; answer model does the math")
            return
        result = calculator(expr)
        ms = (time.perf_counter() - start) * 1000
        if result.startswith("error"):
            ctx["notes"].append(NOTE_CALC_FAILED)
            _record(trace, "tool:calc", node, ms, f"tool_failed: {expr} -> {result}")
        else:
            ctx["calc"] = (expr, result)
            _record(trace, "tool:calc", node, ms, f"{expr} = {result}")
    elif tool == "search":
        results, backend = web_search_detailed(query.strip(), n=config.SEARCH_RESULTS)
        ms = (time.perf_counter() - start) * 1000
        if results:
            ctx["search"] = results
            _record(trace, "tool:search", node, ms, f"{len(results)} results via {backend}")
        else:
            ctx["search_failed"] = True
            ctx["notes"].append(NOTE_SEARCH_DOWN)
            _record(trace, "tool:search", node, ms, "tool_failed: search returned nothing; answered from model knowledge")
    else:
        _record(trace, f"tool:{tool}", node, 0.0, f"tool_failed: unknown tool {tool!r}")


def _run_answer(node: Node, query: str, tier: Tier, trace: Trace, ctx: dict,
                repair: tuple[str, str] | None = None, effort: str | None = None) -> str:
    effort = effort or node.params.get("reasoning_effort")
    max_tokens = node.params.get("max_tokens", 512)
    r = groq_chat(
        node.model,
        build_answer_messages(query, tier, ctx, repair),
        max_tokens=max_tokens,
        reasoning_effort=effort,
    )
    answer, rating = split_answer(r.text) if r.ok else ("", "")
    ctx["answer"], ctx["rating_json"] = answer, rating
    # Completion tokens (incl. hidden reasoning) at the cap means the answer was cut off.
    ctx["truncated"] = bool(r.ok and r.tokens_out >= max_tokens)
    note = f"{tier.value} {effort or ''}".strip()
    if repair:
        note += " repair with verifier feedback"
    if not r.ok:
        note = f"answer_failed: {r.error}"
    else:
        if ctx["truncated"]:
            note += "; truncated at max_tokens"
        if not rating:
            note += "; no confidence JSON"
    _record(trace, "answer_repair" if repair else "answer", node, r.ms, note, r.tokens_in, r.tokens_out)
    return answer


def _node_key(node: Node) -> str:
    return f"tool:{node.params.get('tool')}" if node.kind == "tool" else node.kind


def _reuse(node: Node, trace: Trace, ctx: dict) -> bool:
    """Record a reuse and return True if this node already ran for this request."""
    key = _node_key(node)
    ran_in = ctx.setdefault("done", {}).get(key)
    if ran_in is None:
        return False
    trace.nodes.append(NodeRecord(
        name=key, kind=node.kind, model=None, tokens_in=0, tokens_out=0, ms=0.0, cost_usd=0.0,
        note=f"reused from {ran_in} (no new call)"))
    return True


def new_context() -> dict:
    return {"notes": [], "done": {}}


def execute(graph: Graph, query: str, image: bytes | None, trace: Trace, ctx: dict | None = None) -> str:
    """Run the graph; return the answer text with the confidence JSON stripped
    ("" if the answer model failed). The raw rating stays in ctx["rating_json"]."""
    ctx = ctx if ctx is not None else new_context()
    ctx.setdefault("notes", [])
    ctx.setdefault("done", {})
    answer = ""
    for node in graph.nodes:
        if node.kind in ("vision", "retrieval", "tool"):
            if _reuse(node, trace, ctx):
                continue
            if node.kind == "vision":
                _run_vision(node, query, image, trace, ctx)
            elif node.kind == "retrieval":
                _run_retrieval(node, query, trace, ctx)
            else:
                _run_tool(node, query, trace, ctx)
            ctx["done"][_node_key(node)] = graph.tier.value
        elif node.kind == "answer":
            answer = _run_answer(node, query, graph.tier, trace, ctx)
        # "verify" is run by the router's confidence step.
    trace.answer = answer
    return answer


def _retrieval_is_weak(ctx: dict) -> bool:
    return (not ctx.get("chunks")
            or ctx.get("retrieval_coverage", 1.0) < config.RETRIEVAL_MIN_TERM_COVERAGE
            or ctx.get("retrieval_best", 1.0) < config.RETRIEVAL_MIN_SIMILARITY)


def widen_evidence(cause: str, query: str, trace: Trace, ctx: dict) -> str:
    """Evidence escalation: fetch more evidence instead of calling a bigger model.

    retrieval_weak -> retrieve config.EVIDENCE_RETRIEVAL_K chunks; search_failed -> retry
    search with the backup source first. Updates ctx in place (the next execute() reuses
    it), records a trace node, and returns a one-line description.
    """
    start = time.perf_counter()
    if cause == "retrieval_weak":
        k = config.EVIDENCE_RETRIEVAL_K
        scored = retrieve_scored(query, k=k)
        ms = (time.perf_counter() - start) * 1000
        if scored:
            ctx["chunks"] = [c for c, _ in scored]
            ctx["retrieval_best"] = scored[0][1]
            ctx["retrieval_coverage"] = term_coverage(query, ctx["chunks"])
        weak = _retrieval_is_weak(ctx)
        if weak and NOTE_KB_MISSING not in ctx["notes"]:
            ctx["notes"].append(NOTE_KB_MISSING)
        desc = (f"widened retrieval to k={k}: best sim {ctx.get('retrieval_best', 0):.2f}, term coverage "
                f"{ctx.get('retrieval_coverage', 0):.2f}" + (" — still weak" if weak else " — now strong"))
        trace.nodes.append(NodeRecord("retrieval_wide", "retrieval", None, 0, 0, ms, 0.0, f"evidence: {desc}"))
        return desc
    if cause == "search_failed":
        backends = tuple(config.SEARCH_BACKENDS[1:]) + tuple(config.SEARCH_BACKENDS[:1])  # backup first
        results, backend = web_search_detailed(query.strip(), n=config.SEARCH_RESULTS, backends=backends)
        ms = (time.perf_counter() - start) * 1000
        if results:
            ctx["search"] = results
            ctx["search_failed"] = False
            ctx["notes"] = [n for n in ctx["notes"] if n != NOTE_SEARCH_DOWN]
            desc = f"retried search, backup source first: {len(results)} results via {backend}"
        else:
            ctx["notes"] = [n for n in ctx["notes"] if n != NOTE_SEARCH_DOWN]
            ctx["notes"].append(NOTE_SEARCH_STILL_DOWN)
            desc = "retried search, backup source first: still nothing"
        trace.nodes.append(NodeRecord("tool:search_retry", "tool", None, 0, 0, ms, 0.0, f"evidence: {desc}"))
        return desc
    raise ValueError(f"not an evidence cause: {cause}")


def repair(graph: Graph, query: str, trace: Trace, ctx: dict, previous: str, feedback: str) -> str:
    """One more answer pass that sees the verifier's feedback (same context, no re-runs).
    Uses the tier's repair_reasoning_effort (T2: high) if it has one."""
    node = next(n for n in graph.nodes if n.kind == "answer")
    answer = _run_answer(node, query, graph.tier, trace, ctx, repair=(previous, feedback),
                         effort=graph.budget.get("repair_reasoning_effort"))
    trace.answer = answer
    return answer
