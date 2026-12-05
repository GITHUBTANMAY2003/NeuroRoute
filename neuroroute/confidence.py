"""Confidence: the answer's own JSON self-rating plus cheap checks, and the T2 verifier.

The answer prompt asks the model to end with {"confidence": 0-1}. `split_answer`
strips that line from what the user sees; `self_confidence` scores it:
  bad / missing JSON -> 0.5; empty answer -> 0; "I don't know"-style -> capped at 0.3.
In T2 the VERIFIER (qwen, a different family) scores the answer and its score counts.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

from neuroroute import config
from neuroroute.clients import groq_chat
from neuroroute.trace import NodeRecord, Trace, cost_of

CONFIDENCE_INSTRUCTION = (
    "\n\nAfter your answer, add one final line containing only this JSON: "
    '{"confidence": <number from 0 to 1>} — your honest probability that the answer is correct '
    "and complete. Use a low number if you are guessing, lack information, or the question is unclear."
)

# A trailing {"confidence": ...} object, optionally in a code fence / after "Confidence:".
_TRAILING_JSON = re.compile(
    r"\s*(?:[*_]*\s*confidence\s*:?\s*[*_]*\s*:?\s*)?(?:```(?:json)?\s*)?(\{[^{}]*\"?confidence\"?[^{}]*\})\s*(?:```)?\s*$",
    re.IGNORECASE)

_IDK = re.compile(
    r"\bI (?:do not|don't) know\b|\bI(?:'m| am) not sure\b|\bI (?:cannot|can't|am unable to) "
    r"(?:answer|help|provide|determine|find)\b|\bI (?:do not|don't) have (?:enough )?(?:information|"
    r"access|data|details)\b|\bno information (?:is )?available\b|\bunable to determine\b",
    re.IGNORECASE)


def split_answer(raw: str) -> tuple[str, str]:
    """(answer the user sees, rating JSON string or "")."""
    text = (raw or "").strip()
    m = _TRAILING_JSON.search(text)
    if not m:
        return text, ""
    return text[: m.start()].rstrip(), m.group(1)


def _parse_rating(rating_json: str) -> float | None:
    try:
        data = json.loads(rating_json)
        value = float(data["confidence"])
    except (TypeError, ValueError, KeyError):
        return None
    if value != value:  # NaN
        return None
    if value > 1 and value <= 100:  # someone answered in percent
        value /= 100
    return min(max(value, 0.0), 1.0)


def self_confidence(answer: str, rating_json: str) -> float:
    if not (answer or "").strip():
        return 0.0
    score = _parse_rating(rating_json)
    if score is None:
        score = config.DEFAULT_CONFIDENCE
    if _IDK.search(answer):
        score = min(score, config.IDK_CONFIDENCE_CAP)
    return round(score, 3)


# --- Verifier (T2) ------------------------------------------------------------

VERIFIER_SYSTEM = (
    "You are a strict answer verifier. Judge whether the ANSWER correctly, completely and safely "
    "answers the QUESTION. Use the CONTEXT (knowledge-base excerpts, tool output, image notes) as "
    "ground truth where it is given. Return ONLY a JSON object: "
    '{"score": <0-1>, "feedback": "<one or two sentences: what is wrong, missing or unsafe; empty if '
    'nothing>"}. Scores: 0.9-1 correct, complete and safe; 0.6-0.8 mostly right but missing a key '
    "detail or caveat; 0.3-0.5 partly wrong or unsupported; 0-0.2 wrong or unsafe."
)


@dataclass
class Verdict:
    score: float
    feedback: str
    ok: bool  # False: the verifier call itself failed or returned unusable JSON


def verify_detailed(query: str, answer: str, context: str, trace: Trace, name: str = "verify") -> Verdict:
    user = f"QUESTION:\n{query or '(image only)'}\n\nCONTEXT:\n{context or '(none)'}\n\nANSWER:\n{answer or '(empty)'}"
    r = groq_chat(
        config.VERIFIER,
        [{"role": "system", "content": VERIFIER_SYSTEM}, {"role": "user", "content": user}],
        max_tokens=config.VERIFIER_MAX_TOKENS,
        json_mode=True,
        temperature=0.0,
    )
    verdict = Verdict(config.DEFAULT_CONFIDENCE, "", False)
    note = f"verify_failed: {r.error}" if not r.ok else "verify_failed: bad JSON"
    if r.ok:
        try:
            data = json.loads(r.text)
            score = float(data["score"])
            if score > 1 and score <= 100:
                score /= 100
            verdict = Verdict(round(min(max(score, 0.0), 1.0), 3), str(data.get("feedback", "")).strip(), True)
            note = f"score {verdict.score:.2f}" + (f": {verdict.feedback}" if verdict.feedback else "")
        except (TypeError, ValueError, KeyError):
            pass
    trace.nodes.append(NodeRecord(
        name=name, kind="verify", model=config.VERIFIER, tokens_in=r.tokens_in, tokens_out=r.tokens_out,
        ms=r.ms, cost_usd=cost_of(config.VERIFIER, r.tokens_in, r.tokens_out), note=note[:300]))
    return verdict


def verify(query: str, answer: str, context: str, trace: Trace) -> float:
    """VERIFIER's 0-1 score (0.5 if the verifier failed); records a trace node."""
    return verify_detailed(query, answer, context, trace).score
